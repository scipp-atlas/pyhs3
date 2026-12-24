"""Measure the build, compile and evaluation cost of a HistFactory likelihood.

The protocol of scipp-atlas/pyhs3#523: for one workspace and analysis,
record the size of the log-probability graph, the time to build it, the
PyTensor rewrite and link time of the NLL value+gradient function, the
median time of value and value+gradient calls, peak memory, and optionally
an iminuit strategy-0 fit with the analytic gradient, together with the
machine and package versions.

Subcommands (``python benchmarks/histfactory.py <command> --help``):

- ``generate``: write a seeded synthetic HistFactory workspace (HS3 v0.3)
  with N channels x B bins x S samples and chosen numbers of modifiers.
- ``run``: measure a workspace in a child process with a fresh PyTensor
  compile directory, ``OMP_NUM_THREADS=1``, and a watchdog on memory and
  wall time.  This is the protocol run.
- ``measure``: measure in this process, with PyTensor's configured compile
  directory (warm if it already holds the compiled modules).
- ``compare``: print the ratios of the numbers in two result files.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytensor
from pytensor.compile.debug import profiling as compile_profiling
from pytensor.compile.mode import Mode
from pytensor.graph.basic import Apply
from pytensor.graph.traversal import applys_between, explicit_graph_inputs
from pytensor.tensor.elemwise import Elemwise

import pyhs3
from pyhs3.compiled import CompiledNLL, default_nll_mode
from pyhs3.distributions import HistFactoryDistChannel

# iminuit and psutil are not pyhs3 dependencies (the pixi ``bench`` feature
# has them).  Without iminuit the fit is skipped; without psutil the watchdog
# reads memory with ``ps``.
try:
    import iminuit
except ImportError:
    iminuit = None
try:
    import psutil
except ImportError:
    psutil = None

#: Name of the measurement, and so of the analysis, of a synthetic workspace.
ANALYSIS = "synthetic"

Result = dict[str, Any]


# --------------------------------------------------------------------------
# Synthetic workspaces


@dataclass(frozen=True)
class SyntheticConfig:
    """Shape and modifiers of a synthetic HistFactory workspace.

    Every channel has the same ``samples`` samples of ``bins`` bins.

    - ``normfactors``: unconstrained normalisations ``mu`` (the parameter of
      interest), ``nf_1``, ...; normfactor ``k`` scales sample ``k mod S``
      in every channel.
    - ``normsys``, ``histosys``: number of nuisance parameters of each kind;
      every one acts on every sample of every channel, so the number of
      entries is ``normsys * N * S`` (as in large workspaces, where one
      parameter is shared by many samples).
    - ``staterror``: one ``staterror`` per channel, on every sample.
    - ``shapesys``: number of samples per channel (the first ones) that carry
      their own ``shapesys``.
    """

    channels: int = 1
    bins: int = 10
    samples: int = 3
    normfactors: int = 1
    normsys: int = 0
    histosys: int = 0
    staterror: bool = False
    shapesys: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.channels, self.bins, self.samples, self.normfactors) < 1:
            msg = "channels, bins, samples and normfactors must be at least 1"
            raise ValueError(msg)
        if min(self.normsys, self.histosys, self.shapesys) < 0:
            msg = "normsys, histosys and shapesys must not be negative"
            raise ValueError(msg)
        if self.shapesys > self.samples:
            msg = f"shapesys={self.shapesys} exceeds samples={self.samples}"
            raise ValueError(msg)


def synthetic_spec(config: SyntheticConfig) -> dict[str, Any]:
    """A pyhf workspace (HistFactory JSON) with the shape of ``config``.

    The contents are drawn from a generator seeded with ``config.seed``, so
    equal configurations give equal workspaces.  The observed counts are one
    Poisson toy of the nominal prediction, so a fit does not start at its
    minimum.  Convert with :func:`pyhs3.from_hifa` to get the HS3 workspace.
    """
    rng = np.random.default_rng(config.seed)
    bins = config.bins
    channels = []
    observations = []
    for c in range(config.channels):
        # (S, B) nominal yields of the channel's samples.
        nominal = rng.uniform(5.0, 50.0, size=(config.samples, bins))
        samples = []
        for s in range(config.samples):
            modifiers: list[dict[str, Any]] = [
                {
                    "name": "mu" if k == 0 else f"nf_{k}",
                    "type": "normfactor",
                    "data": None,
                }
                for k in range(s, config.normfactors, config.samples)
            ]
            for k in range(config.normsys):
                up = float(rng.uniform(0.01, 0.1))
                down = float(rng.uniform(0.01, 0.1))
                modifiers.append(
                    {
                        "name": f"ns_{k}",
                        "type": "normsys",
                        "data": {"hi": 1.0 + up, "lo": 1.0 - down},
                    }
                )
            for k in range(config.histosys):
                # (B,) relative shifts, different in each bin.
                shift = rng.uniform(0.01, 0.1, size=bins)
                modifiers.append(
                    {
                        "name": f"hs_{k}",
                        "type": "histosys",
                        "data": {
                            "hi_data": (nominal[s] * (1.0 + shift)).tolist(),
                            "lo_data": (nominal[s] * (1.0 - shift)).tolist(),
                        },
                    }
                )
            if config.staterror:
                modifiers.append(
                    {
                        "name": f"staterror_ch{c}",
                        "type": "staterror",
                        "data": np.sqrt(nominal[s]).tolist(),
                    }
                )
            if s < config.shapesys:
                modifiers.append(
                    {
                        "name": f"shapesys_ch{c}_s{s}",
                        "type": "shapesys",
                        "data": (0.1 * nominal[s]).tolist(),
                    }
                )
            samples.append(
                {"name": f"s{s}", "data": nominal[s].tolist(), "modifiers": modifiers}
            )
        channels.append({"name": f"ch{c}", "samples": samples})
        observed = rng.poisson(nominal.sum(axis=0)).astype(float)
        observations.append({"name": f"ch{c}", "data": observed.tolist()})
    return {
        "channels": channels,
        "observations": observations,
        "measurements": [{"name": ANALYSIS, "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    }


def write_workspace(ws: pyhs3.Workspace, path: Path) -> None:
    """Write ``ws`` as HS3 JSON."""
    path.write_text(
        json.dumps(ws.model_dump(mode="json", exclude_none=True)), encoding="utf-8"
    )


def modifier_entries(ws: pyhs3.Workspace) -> dict[str, int]:
    """Number of modifier entries of each type over every HistFactory sample."""
    counts: Counter[str] = Counter(
        modifier.type
        for dist in ws.distributions
        if isinstance(dist, HistFactoryDistChannel)
        for sample in dist.samples
        for modifier in sample.modifiers
    )
    return dict(sorted(counts.items()))


# --------------------------------------------------------------------------
# Measurement


def peak_rss_mib() -> float:
    """Peak resident memory of this process so far, in MiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in KiB on Linux.
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


class GcClock:
    """Time spent in the cyclic garbage collector while active."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self.collections = 0
        self._start = 0.0

    def _callback(self, phase: str, _info: dict[str, int]) -> None:
        if phase == "start":
            self._start = time.perf_counter()
        else:
            self.seconds += time.perf_counter() - self._start
            self.collections += 1

    @contextmanager
    def running(self) -> Iterator[GcClock]:
        gc.callbacks.append(self._callback)
        try:
            yield self
        finally:
            gc.callbacks.remove(self._callback)


def _op_label(node: Apply) -> str:
    """Op class name; an elementwise op also names its scalar op."""
    op = node.op
    if isinstance(op, Elemwise):
        return f"Elemwise{{{type(op.scalar_op).__name__}}}"
    return type(op).__name__


def _cpu_model() -> str:
    if sys.platform == "darwin":
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def environment() -> Result:
    """Machine, package versions and the settings that affect the numbers."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "pyhs3": pyhs3.__version__,
        "pytensor": pytensor.__version__,
        "numpy": np.__version__,
        "iminuit": iminuit.__version__ if iminuit is not None else None,
        "cxx": str(pytensor.config.cxx),
        "compiledir": str(pytensor.config.compiledir),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    }


def _median_ms(call: Callable[[np.ndarray], object], x0: np.ndarray, n: int) -> float:
    """Median wall time of ``n`` calls, each at a new parameter vector.

    :class:`pyhs3.compiled.CompiledNLL` returns its last result again for an
    unchanged vector, so every call shifts ``x0`` by a different amount; a
    shift of ``1e-9 * i`` does not change the cost of an evaluation.
    """
    times = []
    for i in range(1, n + 1):
        x = x0 + 1e-9 * i
        start = time.perf_counter()
        call(x)
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def measure(
    ws: pyhs3.Workspace,
    analysis: str | None = None,
    *,
    likelihood: str | None = None,
    domain: str | None = None,
    parameter_set: str | None = None,
    repeats: int = 20,
    fit: bool = False,
    backend: str = "c",
    linker: str = "cvm",
    fuse: bool = False,
    on_update: Callable[[Result], None] | None = None,
) -> Result:
    """Measure the cost of building, compiling and evaluating one likelihood.

    ``on_update`` is called with the result so far after every phase, so a
    run stopped part-way keeps the phases that finished.

    Keys of the result (times in seconds unless the name ends in ``_ms``):

    The model is ``ws.model(analysis, likelihood=..., domain=...,
    parameter_set=...)``: an analysis, or a likelihood (with an optional
    domain) for workspaces whose analyses break the HS3 section 2.7 rule.

    - ``build_s``: building the model; ``log_prob_s``: building
      :attr:`pyhs3.Model.log_prob`, the likelihood graph itself.
    - ``gc_build_s``, ``gc_build_collections``: cyclic GC during both.
    - ``nodes``, ``nodes_by_op``: apply nodes of ``log_prob`` before any
      rewrite, in total and by op.
    - ``compile_s``: :meth:`pyhs3.Model.compile_nll` (value and gradient, no
      on-disk cache), of which ``rewrite_s`` is PyTensor's graph rewriting
      and ``link_s`` the linker (C code generation, compilation and import
      of the modules); the rest is building the gradient graph and the
      function graph.  ``gc_compile_s`` is the cyclic GC within.
    - ``backend``, ``linker``, ``fuse``: how the function is compiled.
      ``backend="jax"`` transpiles to JAX.  With the C backend,
      ``linker="cvm"`` (pyhs3's default) builds one C module per distinct
      op and input types, ``linker="c"`` one module for the whole function;
      ``fuse`` keeps PyTensor's elementwise-fusion rewrites.
    - ``compiled_nodes``: apply nodes of the compiled function after
      rewrites (C backend only).
    - ``first_value_and_grad_s``: the first call, which includes any
      compilation deferred to it.
    - ``value_ms``, ``value_and_grad_ms``: median of ``repeats`` calls of
      :meth:`~pyhs3.compiled.CompiledNLL.value` and
      :meth:`~pyhs3.compiled.CompiledNLL.value_and_grad`.
    - ``peak_rss_mib``: peak resident memory of the process, and
      ``peak_rss_mib_after`` the peak after each phase.
    - ``fit``: an iminuit Migrad fit, strategy 0, analytic gradient, from
      :attr:`~pyhs3.compiled.CompiledNLL.initial` (with ``fit=True``).
    """
    if backend == "jax" and (linker != "cvm" or fuse):
        msg = "linker= and fuse= configure the C backend; not usable with JAX"
        raise ValueError(msg)
    result: Result = {
        "analysis": analysis,
        "likelihood": likelihood,
        "domain": domain,
        "parameter_set": parameter_set,
        "modifier_entries": modifier_entries(ws),
        "channels": sum(
            isinstance(d, HistFactoryDistChannel) for d in ws.distributions
        ),
        "repeats": repeats,
        "backend": backend,
        "linker": linker,
        "fuse": fuse,
        "peak_rss_mib_after": {},
    }

    def update(phase: str) -> None:
        result["peak_rss_mib"] = peak_rss_mib()
        result["peak_rss_mib_after"][phase] = result["peak_rss_mib"]
        if on_update is not None:
            on_update(result)

    with GcClock().running() as clock:
        start = time.perf_counter()
        model = ws.model(
            analysis,
            likelihood=likelihood,
            domain=domain,
            parameter_set=parameter_set,
            progress=False,
        )
        result["build_s"] = time.perf_counter() - start
        start = time.perf_counter()
        log_prob = model.log_prob
        result["log_prob_s"] = time.perf_counter() - start
    result["gc_build_s"] = clock.seconds
    result["gc_build_collections"] = clock.collections
    update("build")

    raw_nodes = list(
        applys_between(list(explicit_graph_inputs([log_prob])), [log_prob])
    )
    result["nodes"] = len(raw_nodes)
    result["nodes_by_op"] = dict(Counter(map(_op_label, raw_nodes)).most_common())
    del raw_nodes
    update("count")

    rewrite_before = compile_profiling.total_graph_rewrite_time
    link_before = compile_profiling.total_time_linker
    with GcClock().running() as clock:
        start = time.perf_counter()
        nll = model.compile_nll(**_compile_options(backend, linker, fuse))
        result["compile_s"] = time.perf_counter() - start
    result["rewrite_s"] = compile_profiling.total_graph_rewrite_time - rewrite_before
    result["link_s"] = compile_profiling.total_time_linker - link_before
    result["gc_compile_s"] = clock.seconds
    if backend == "c":
        # The C backend's compiled function is a PyTensor Function;
        # CompiledNLL exposes no public handle on it.
        result["compiled_nodes"] = len(nll._fn.maker.fgraph.apply_nodes)
    result["free_parameters"] = len(nll.parameter_names)
    update("compile")

    x0 = np.asarray(nll.initial, dtype=float)
    start = time.perf_counter()
    nll.value_and_grad(x0)
    result["first_value_and_grad_s"] = time.perf_counter() - start
    result["nll_at_initial"] = nll.value(x0)
    result["value_ms"] = _median_ms(nll.value, x0, repeats)
    result["value_and_grad_ms"] = _median_ms(nll.value_and_grad, x0, repeats)
    update("evaluate")

    if fit:
        result["fit"] = _fit(nll, x0)
        update("fit")
    return result


def _compile_options(backend: str, linker: str, fuse: bool) -> dict[str, Any]:
    """Keyword arguments of :meth:`pyhs3.Model.compile_nll` for a choice."""
    if linker == "c":
        # pyhs3's default rewrites, linked into a single C module.
        optimizer = default_nll_mode(fuse=fuse).provided_optimizer
        return {"backend": backend, "mode": Mode(linker="c", optimizer=optimizer)}
    return {"backend": backend, "fuse": fuse}


def _fit(nll: CompiledNLL, x0: np.ndarray) -> Result:
    if iminuit is None:
        return {"skipped": "iminuit is not importable"}
    minuit = iminuit.Minuit(nll.value, x0, grad=nll.grad, name=nll.parameter_names)
    minuit.limits = nll.bounds
    minuit.errordef = iminuit.Minuit.LIKELIHOOD
    minuit.strategy = 0
    start = time.perf_counter()
    minuit.migrad()
    return {
        "fit_s": time.perf_counter() - start,
        "strategy": 0,
        "nfcn": minuit.nfcn,
        "ngrad": minuit.ngrad,
        "valid": bool(minuit.valid),
        "fval": float(minuit.fval),
        "poi": {
            name: float(minuit.values[name]) for name in nll.parameters_of_interest
        },
    }


# --------------------------------------------------------------------------
# Isolated run with a watchdog


def _rss_mib(pid: int) -> float:
    """Current resident memory of process ``pid`` in MiB (0 if it is gone)."""
    if psutil is not None:
        try:
            return float(psutil.Process(pid).memory_info().rss) / 2**20
        except psutil.NoSuchProcess:
            return 0.0
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    text = out.stdout.strip()
    return int(text) / 2**10 if text else 0.0


def _child_env(compiledir: Path) -> dict[str, str]:
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    flags = [
        flag
        for flag in env.get("PYTENSOR_FLAGS", "").split(",")
        if flag and not flag.startswith(("compiledir=", "base_compiledir="))
    ]
    env["PYTENSOR_FLAGS"] = ",".join([*flags, f"compiledir={compiledir}"])
    return env


def run_isolated(
    measure_args: list[str],
    out: Path,
    *,
    max_rss_gib: float,
    timeout_min: float,
    compiledir: Path | None = None,
) -> Result:
    """Run ``measure`` in a child process with a fresh compile directory.

    With ``compiledir``, the child uses and keeps that directory instead, so
    a second run with the same directory measures a warm compile cache.

    The child is killed when its resident memory exceeds ``max_rss_gib`` or
    its wall time exceeds ``timeout_min``; the result file then holds the
    phases that finished, and ``terminated`` says why it stopped.
    """
    # A result file left by an earlier run must not pass for this one's.
    out.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="pyhs3-bench-") as tmp:
        command = [
            sys.executable,
            __file__,
            "measure",
            *measure_args,
            "--out",
            str(out),
            "--quiet",
        ]
        if compiledir is None:
            compiledir = Path(tmp) / "compiledir"
        child = subprocess.Popen(command, env=_child_env(compiledir))
        start = time.monotonic()
        terminated = None
        watched_rss = 0.0
        while child.poll() is None:
            watched_rss = max(watched_rss, _rss_mib(child.pid))
            if watched_rss > max_rss_gib * 2**10:
                terminated = f"resident memory above {max_rss_gib} GiB"
            elif time.monotonic() - start > timeout_min * 60:
                terminated = f"wall time above {timeout_min} min"
            if terminated is not None:
                child.kill()
                child.wait()
                break
            time.sleep(1.0)
        result: Result = (
            json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        )
        result["isolated"] = True
        result["compiledir"] = str(compiledir)
        result["wall_s"] = time.monotonic() - start
        if terminated is None and child.returncode != 0:
            terminated = f"exit status {child.returncode}"
        result["terminated"] = terminated
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


# --------------------------------------------------------------------------
# Reporting


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def compare(before: Result, after: Result) -> list[tuple[str, float, float, float]]:
    """``(key, before, after, after / before)`` for the shared top-level numbers."""
    return [
        (key, value, after[key], after[key] / value if value else math.nan)
        for key, value in before.items()
        if _is_number(value) and _is_number(after.get(key))
    ]


def _format_number(value: float) -> str:
    return f"{value:,}" if isinstance(value, int) else f"{value:.4g}"


def print_table(result: Result, top_ops: int = 10) -> None:
    """Short human-readable summary of a result."""
    rows = [(key, value) for key, value in result.items() if _is_number(value)]
    width = max((len(key) for key, _ in rows), default=0)
    for key, value in rows:
        print(f"{key:<{width}}  {_format_number(value)}")
    for key in ("modifier_entries", "fit"):
        if result.get(key):
            print(f"{key}: {json.dumps(result[key])}")
    if result.get("terminated"):
        print(f"terminated: {result['terminated']}")
    ops = list(result.get("nodes_by_op", {}).items())[:top_ops]
    if ops:
        print(f"top {len(ops)} ops in log_prob:")
        for name, count in ops:
            print(f"  {count:>10,}  {name}")


def print_comparison(before: Result, after: Result) -> None:
    rows = compare(before, after)
    width = max((len(key) for key, *_ in rows), default=0)
    print(f"{'':<{width}}  {'before':>12}  {'after':>12}  {'after/before':>12}")
    for key, old, new, ratio in rows:
        print(
            f"{key:<{width}}  {_format_number(old):>12}  {_format_number(new):>12}  {ratio:>12.3f}"
        )


# --------------------------------------------------------------------------
# Command line


def _resolve_analysis(ws: pyhs3.Workspace, args: argparse.Namespace) -> str | None:
    """The analysis to build: ``--analysis``, else the only one, unless a
    likelihood or domain was chosen instead."""
    if args.analysis is not None or args.likelihood or args.domain:
        return args.analysis
    names = [a.name for a in ws.analyses or []]
    if len(names) != 1:
        msg = (
            f"the workspace has analyses {names}; choose one with --analysis,"
            " or a --likelihood"
        )
        raise SystemExit(msg)
    return names[0]


def _add_measure_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("workspace", type=Path, help="HS3 workspace JSON")
    parser.add_argument("--analysis", help="analysis to build (default: the only one)")
    parser.add_argument(
        "--likelihood", help="likelihood to build instead of an analysis"
    )
    parser.add_argument("--domain", help="domain to use with --likelihood")
    parser.add_argument(
        "--parameter-set", help="parameter point replacing the analysis init"
    )
    parser.add_argument(
        "--repeats", type=int, default=20, help="calls per timing median"
    )
    parser.add_argument(
        "--fit", action="store_true", help="also run an iminuit strategy-0 fit"
    )
    parser.add_argument("--backend", choices=["c", "jax"], default="c")
    parser.add_argument(
        "--linker",
        choices=["cvm", "c"],
        default="cvm",
        help="C backend: one module per op (cvm) or one for the whole function (c)",
    )
    parser.add_argument(
        "--fuse", action="store_true", help="C backend: keep elementwise fusion"
    )
    parser.add_argument("--out", type=Path, help="write the result JSON here")


def _measure_flags(args: argparse.Namespace) -> list[str]:
    flags = [str(args.workspace), "--repeats", str(args.repeats)]
    if args.analysis:
        flags += ["--analysis", args.analysis]
    if args.likelihood:
        flags += ["--likelihood", args.likelihood]
    if args.domain:
        flags += ["--domain", args.domain]
    if args.parameter_set:
        flags += ["--parameter-set", args.parameter_set]
    if args.fit:
        flags.append("--fit")
    if args.backend != "c" or args.linker != "cvm":
        flags += ["--backend", args.backend, "--linker", args.linker]
    if args.fuse:
        flags.append("--fuse")
    return flags


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line of :func:`main`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="write a synthetic workspace")
    generate.add_argument("out", type=Path, help="HS3 workspace JSON to write")
    defaults = SyntheticConfig()
    for name, value in asdict(defaults).items():
        flag = f"--{name}"
        if isinstance(value, bool):
            generate.add_argument(flag, action="store_true")
        else:
            generate.add_argument(flag, type=int, default=value)
    generate.add_argument("--pyhf-out", type=Path, help="also write the pyhf JSON")

    measure_parser = commands.add_parser("measure", help="measure in this process")
    _add_measure_arguments(measure_parser)
    measure_parser.add_argument("--quiet", action="store_true", help="no table")

    run = commands.add_parser("run", help="measure in an isolated child process")
    _add_measure_arguments(run)
    run.add_argument("--max-rss-gib", type=float, default=8.0)
    run.add_argument("--timeout-min", type=float, default=60.0)
    run.add_argument(
        "--compiledir",
        type=Path,
        help="compile directory to use and keep (default: a fresh temporary one)",
    )

    compare_parser = commands.add_parser("compare", help="ratios of two results")
    compare_parser.add_argument("before", type=Path)
    compare_parser.add_argument("after", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    defaults = SyntheticConfig()

    if args.command == "generate":
        config = SyntheticConfig(
            **{name: getattr(args, name) for name in asdict(defaults)}
        )
        spec = synthetic_spec(config)
        if args.pyhf_out:
            args.pyhf_out.write_text(json.dumps(spec), encoding="utf-8")
        ws = pyhs3.from_hifa(spec)
        write_workspace(ws, args.out)
        print(f"{args.out}: {json.dumps(modifier_entries(ws))}")
    elif args.command == "measure":
        ws = pyhs3.Workspace.load(args.workspace)
        out: Path | None = args.out
        base = {"workspace": str(args.workspace), "environment": environment()}

        def write(partial: Result) -> None:
            if out is not None:
                out.write_text(
                    json.dumps({**base, **partial}, indent=1), encoding="utf-8"
                )

        result = {
            **base,
            **measure(
                ws,
                _resolve_analysis(ws, args),
                likelihood=args.likelihood,
                domain=args.domain,
                parameter_set=args.parameter_set,
                repeats=args.repeats,
                fit=args.fit,
                backend=args.backend,
                linker=args.linker,
                fuse=args.fuse,
                on_update=write,
            ),
        }
        write(result)
        if not args.quiet:
            print_table(result)
    elif args.command == "run":
        out = args.out or Path(f"{args.workspace.stem}.bench.json")
        result = run_isolated(
            _measure_flags(args),
            out,
            max_rss_gib=args.max_rss_gib,
            timeout_min=args.timeout_min,
            compiledir=args.compiledir,
        )
        print_table(result)
        print(f"result: {out}")
    else:
        before = json.loads(args.before.read_text(encoding="utf-8"))
        after = json.loads(args.after.read_text(encoding="utf-8"))
        print_comparison(before, after)


if __name__ == "__main__":
    main()

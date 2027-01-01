"""
Build, cache and load the compiled functions of :mod:`pyhs3.compiled`.

:func:`~pyhs3.compiled.compile_nll` compiles the likelihood with one of two
builders, each a :class:`FunctionBuilder`: :class:`CBuilder`, through a PyTensor mode (the C backend's, or the LLVM
backend's), or :class:`JaxBuilder`, by transpiling to JAX.  Each writes its
compiled function to the on-disk cache and loads it back on a later call
(:func:`load_or_build`), except a function of the LLVM backend, which cannot
be pickled and is never cached.

:meth:`pyhs3.Model.compile_nll` sorts the inputs of its likelihood for
:func:`~pyhs3.compiled.compile_nll` with :func:`nll_inputs` and
:func:`swappable_data`.
"""

from __future__ import annotations

import logging
import pickle
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pytensor.compile.maker import function
from pytensor.compile.mode import Mode, get_mode
from pytensor.configdefaults import config
from pytensor.gradient import jacobian
from pytensor.graph.basic import Variable
from pytensor.graph.replace import clone_replace
from pytensor.graph.traversal import explicit_graph_inputs

from pyhs3.base import stack_columns
from pyhs3.transpile import jaxify
from pyhs3.typing.aliases import TensorVar

if TYPE_CHECKING:
    from pytensor.tensor.variable import TensorConstant

    from pyhs3.parameter_context import ParameterContext

try:  # JAX is an optional dependency, needed only for backend="jax".
    import jax
    from jax import export as jax_export
except ImportError:  # pragma: no cover - exercised by the non-JAX CI variants
    jax = None
    jax_export = None

log = logging.getLogger(__name__)

# Takes the parameter vector, then one array per data input, in order.
EvalFn = Callable[..., list[npt.NDArray[np.float64]]]


def nll_cxxflags(cxxflags: str) -> str:
    """Compiler flags the C backend builds the likelihood's modules with.

    PyTensor passes ``-O3`` before ``config.gcc__cxxflags``, and the last
    optimization level given wins.  ``-O1`` is appended unless ``cxxflags``
    already sets a level: on the large HistFactory workspaces benchmarked in
    :issue:`523` it shortens the cold compile with no measurable change in
    evaluation time.  The flags are
    part of each compiled module's cache key, so modules built this way do
    not replace ones built with PyTensor's default.

    Args:
        cxxflags: The ``gcc__cxxflags`` setting in effect.

    Returns:
        str: ``cxxflags``, with ``-O1`` appended if it sets no ``-O`` level.
    """
    if any(flag.startswith("-O") for flag in cxxflags.split()):
        return cxxflags
    return f"{cxxflags} -O1".strip()


def load_or_build(builder: FunctionBuilder, path: Path | None) -> tuple[EvalFn, bool]:
    """Load the compiled function from ``path``, or build it and write it there.

    Returns the function and whether it was loaded.  Without a ``path``
    (no cache) the function is built and not written.
    """
    if path is None:
        return builder.build(), False
    if path.exists():
        fn = builder.load(path.read_bytes())
        log.debug("Loaded compiled function from %s", path)
        return fn, True
    fn = builder.build()
    publish(path, builder.dump)
    log.debug("Cached compiled function at %s", path)
    return fn, False


def use_xla_cache(directory: Path) -> None:
    """Point JAX's persistent compilation cache at ``directory`` unless one is set.

    JAX keeps one persistent compilation cache per process, set up at the
    first compile after ``jax_compilation_cache_dir`` is set; changing the
    option afterwards has no effect.  pyhs3 therefore never replaces a
    directory that is already set, whether by the user or by an earlier
    :func:`~pyhs3.compiled.compile_nll` call.
    """
    assert jax is not None
    if jax.config.jax_compilation_cache_dir is None:
        jax.config.update("jax_compilation_cache_dir", str(directory))


def publish(path: Path, write: Callable[[IO[bytes]], None]) -> None:
    """Write a cache file atomically.

    Each writer writes into its own temporary file in the cache directory and
    publishes it with an atomic rename, so concurrent writers never share or
    remove each other's temporary files and readers never see a partial
    file.  The temporary file is removed if writing fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f"{path.stem}.", suffix=".tmp", delete=False
    ) as sink:
        tmp = Path(sink.name)
        try:
            write(sink)
        except BaseException:
            sink.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


class FunctionBuilder(ABC):
    """Builds one compiled function, and writes it to and loads it from the on-disk cache.

    :func:`load_or_build` drives a builder: it calls :meth:`build` on a cache
    miss and then :meth:`dump`, or :meth:`load` on a cache hit.
    """

    #: File extension of the builder's cache entries.
    suffix: ClassVar[str]

    @abstractmethod
    def build(self) -> EvalFn:
        """Compile the graph and return the compiled function."""

    @abstractmethod
    def dump(self, sink: IO[bytes]) -> None:
        """Write the function :meth:`build` returned to ``sink``."""

    @abstractmethod
    def load(self, data: bytes) -> EvalFn:
        """Load a compiled function from the cache entry bytes ``data``."""


class CBuilder(FunctionBuilder):
    """Compile with a PyTensor mode; cache entries are pickled functions.

    The mode is the C backend's, or the LLVM backend's, whose functions are
    not cached.
    """

    suffix = "pkl"

    def __init__(
        self,
        outputs: list[TensorVar],
        givens: list[tuple[Variable[Any, Any], Variable[Any, Any]]],
        inputs: list[TensorVar],
        mode: Mode | str,
        *,
        hessian_wrt: Sequence[TensorVar] | None = None,
    ) -> None:
        """Hold the graph to compile.

        With ``hessian_wrt``, ``outputs`` is the ``(P,)`` gradient with
        respect to those ``P`` scalars, and the compiled function returns
        its ``(P, P)`` Jacobian, the Hessian, instead.
        """
        self._outputs = outputs
        self._givens = givens
        self._inputs = inputs
        self._mode = mode
        self._hessian_wrt = hessian_wrt
        self._fn: EvalFn | None = None

    def build(self) -> EvalFn:
        """Compile the graph (or its Hessian) with the C mode and return it."""
        outputs = self._outputs
        mode = self._mode
        if self._hessian_wrt is not None:
            # Vectorizing the backward pass turns the gradient's
            # IncSubtensors into Blockwise ones.  Rewriting those back into
            # plain IncSubtensors infers static shapes over the whole graph
            # each time, which on a large workspace makes the compile an
            # order of magnitude slower than the gradient's.  Kept as
            # Blockwise they loop over the P columns in Python instead: a
            # slower evaluation, but a Hessian is evaluated a few times per
            # fit, not once per minimizer step.
            mode = get_mode(mode).excluding("local_blockwise_inc_subtensor")
            wrt = list(self._hessian_wrt)
            hessian = cast(TensorVar, pt.zeros((0, 0), dtype=outputs[0].dtype))
            if wrt:
                # Column j of the Hessian is the (P,) derivative of the
                # gradient with respect to scalar j; vectorize=True computes
                # all P columns in one batched backward pass rather than a
                # scan over rows.
                columns = jacobian(outputs[0], wrt, vectorize=True)
                # Chunked, since clang refuses one Join of more than 256 inputs.
                hessian = stack_columns(cast(list[TensorVar], columns))
            outputs = [hessian]
        with config.change_flags(gcc__cxxflags=nll_cxxflags(config.gcc__cxxflags)):
            self._fn = cast(
                EvalFn,
                function(
                    self._inputs,
                    outputs,
                    givens=self._givens,
                    mode=mode,
                    on_unused_input="ignore",
                    trust_input=True,
                ),
            )
        return self._fn

    def dump(self, sink: IO[bytes]) -> None:
        """Write the compiled function to ``sink`` as a pickle."""
        pickle.dump(self._fn, sink)

    def load(self, data: bytes) -> EvalFn:
        """Load a compiled function from the pickle bytes ``data``."""
        # Unpickling links the function again, compiling any module missing
        # from PyTensor's compile directory.
        with config.change_flags(gcc__cxxflags=nll_cxxflags(config.gcc__cxxflags)):
            return cast(EvalFn, pickle.loads(data))


class JaxBuilder(FunctionBuilder):
    """Transpile to JAX and compile with XLA; cache entries are ``jax.export`` modules.

    The transpiled function is exported (``jax.export``) and compiled ahead
    of time from the exported module, both when it is freshly built and when
    it is loaded from the cache, so the XLA compilation happens in
    :func:`~pyhs3.compiled.compile_nll`, not on the first evaluation.  Loading a cached
    module skips the PyTensor-to-JAX transpilation and tracing; XLA still
    compiles it, and :func:`~pyhs3.compiled.compile_nll` points JAX's persistent compilation
    cache at the pyhs3 cache (see :func:`use_xla_cache`) so that later
    sessions load the XLA executable instead.  Both paths compile the same
    exported module, so they share that executable.
    """

    suffix = "jaxexport"

    def __init__(
        self,
        outputs: list[TensorVar],
        givens: list[tuple[Variable[Any, Any], Variable[Any, Any]]],
        inputs: list[TensorVar],
        n_free: int,
        *,
        gradient: bool,
        batched: bool,
        hessian: bool = False,
    ) -> None:
        """Hold the graph to transpile.

        With ``hessian=True``, ``outputs`` is ``[nll]`` and the compiled
        function returns its ``(P, P)`` Hessian (``(K, P, P)`` for a batch)
        from ``jax.hessian``.
        """
        assert jax is not None
        assert jax_export is not None
        # Likelihoods need double precision; JAX defaults to float32.  This
        # is a process-wide JAX setting.
        jax.config.update("jax_enable_x64", True)
        self._outputs = outputs
        self._givens = givens
        # The parameter vector x, then the data inputs.
        self._inputs = inputs
        # Batched input is (K, P) with a symbolic batch size, so one exported
        # module serves every K.  Data inputs have their static shapes, (B,)
        # or (), and are shared by every row of a batch.
        shape = jax_export.symbolic_shape(f"K, {n_free}") if batched else (n_free,)
        self._specs = [
            jax.ShapeDtypeStruct(shape, np.float64),
            *(jax.ShapeDtypeStruct(var.type.shape, np.float64) for var in inputs[1:]),
        ]
        self._gradient = gradient
        self._batched = batched
        self._hessian = hessian
        self._exported: Any = None

    def _compile(self, exported: Any) -> EvalFn:
        """Compile an exported module and wrap it for CompiledNLL.

        A one-point module is compiled ahead of time.  XLA needs concrete
        shapes, so a batched module is compiled by ``jax.jit`` once per batch
        size, at the first call with that size.
        """
        assert jax is not None
        self._exported = exported
        call = jax.jit(exported.call)
        compiled = call if self._batched else call.lower(*self._specs).compile()
        gradient = self._gradient
        hessian = self._hessian

        def evaluate(
            x: npt.NDArray[np.float64], *data: npt.NDArray[np.float64]
        ) -> list[npt.NDArray[np.float64]]:
            # [nll] or [nll, *grad] on the last axis: shape (1 + P,), or
            # (K, 1 + P) for a (K, P) batch.  A Hessian is (P, P), or
            # (K, P, P) for a batch.
            out = np.asarray(compiled(x, *data))
            if hessian:
                return [out]
            return [out[..., 0], out[..., 1:]] if gradient else [out[..., 0]]

        return evaluate

    def build(self) -> EvalFn:
        """Transpile the graph to JAX, export it and compile the exported module."""
        assert jax is not None
        assert jax_export is not None
        nll, *rest = cast(
            list[TensorVar], clone_replace(self._outputs, replace=self._givens)
        )
        joint = pt.concatenate([nll[None], rest[0]]) if self._gradient else nll[None]
        graph = jaxify(cast(TensorVar, joint), inputs=self._inputs)

        def evaluate_graph(xv: Any, *data: Any) -> Any:
            return cast(Sequence[Any], graph.call_positional(xv, *data))[0]

        # jax.hessian differentiates with respect to the parameter vector,
        # the first argument: forward-over-reverse on the (1,) NLL, then the
        # leading axis of length 1 is dropped.
        def hessian_at(xv: Any, *data: Any) -> Any:
            return jax.hessian(evaluate_graph)(xv, *data)[0]  # ty: ignore[missing-union-attribute]

        one_point = hessian_at if self._hessian else evaluate_graph

        # A batch maps the one-point function over the rows of x, with the
        # data shared by every row; this has to happen before export, since
        # JAX cannot vmap an exported module.
        in_axes = (0, *(None for _ in self._inputs[1:]))
        traced = jax.jit(
            jax.vmap(one_point, in_axes=in_axes) if self._batched else one_point
        )
        return self._compile(jax_export.export(traced)(*self._specs))

    def dump(self, sink: IO[bytes]) -> None:
        """Write the serialized exported module to ``sink``."""
        sink.write(self._exported.serialize())

    def load(self, data: bytes) -> EvalFn:
        """Compile the exported module serialized in ``data``."""
        assert jax_export is not None
        return self._compile(jax_export.deserialize(bytearray(data)))


@dataclass(frozen=True)
class NLLInputs:
    """The graph inputs of a model's likelihood, sorted for :func:`~pyhs3.compiled.compile_nll`.

    ``free`` holds the free parameters in the order of the parameter vector,
    with their starting values ``start`` and domain ``bounds``; ``baked``
    maps every other named input (the data, and the parameters held fixed)
    to the value baked into the compiled function.
    """

    free: list[TensorVar]
    baked: dict[TensorVar, npt.NDArray[np.float64]]
    start: list[float]
    bounds: list[tuple[float, float]]


def nll_inputs(
    log_prob: TensorVar,
    data: dict[str, npt.NDArray[np.float64]],
    context: ParameterContext,
    fixed: dict[str, float],
) -> NLLInputs:
    """Sort the named inputs of ``log_prob`` for :meth:`pyhs3.Model.compile_nll`.

    An input named in ``data`` is baked in at its data, a parameter named in
    ``fixed`` at its value there; every other input is a free parameter,
    starting at its value in ``context``.

    Raises:
        ValueError: If ``fixed`` names a ``const`` parameter or a name that
            is not a free parameter of ``log_prob``, if a free parameter is
            batched, or if one has no starting value in ``context``.
    """
    start = context.values
    if already_const := sorted(set(fixed) & context.const):
        msg = (
            f"Cannot fix parameter(s) {', '.join(already_const)}: they are "
            "const, so already baked in at their parameter-set values."
        )
        raise ValueError(msg)
    free: list[TensorVar] = []
    baked: dict[TensorVar, npt.NDArray[np.float64]] = {}
    names: list[str] = []
    inputs = [
        cast(TensorVar, var)
        for var in explicit_graph_inputs([log_prob])
        if var.name is not None
    ]
    for var in inputs:
        if var.name in data:
            baked[var] = data[var.name]
        elif var.ndim != 0:
            msg = (
                f"Free parameter '{var.name}' is batched (ndim={var.ndim}); "
                "compile_nll needs scalar free parameters, one entry each "
                "in the parameter vector."
            )
            raise ValueError(msg)
        elif var.name in fixed:
            value = np.float64(fixed[var.name])
            # Attributed to the caller of Model.compile_nll.
            context.warn_outside_domain(var.name, value, "is fixed at", stacklevel=3)
            baked[var] = np.asarray(value)
        else:
            free.append(var)
            names.append(cast(str, var.name))
    parameters = {var.name for var in inputs if var.name not in data}
    if unknown := sorted(set(fixed) - parameters):
        msg = (
            f"Cannot fix {', '.join(unknown)}: not free parameters of this likelihood."
        )
        raise ValueError(msg)
    if missing := sorted(set(names) - start.keys()):
        msg = (
            f"No starting value for free parameter(s): {', '.join(missing)}. "
            "Set them in the parameter point, or pass a complete "
            "parameter_set= to Workspace.model."
        )
        raise ValueError(msg)
    domain_bounds = context.bounds
    bounds = [domain_bounds.get(name, (-np.inf, np.inf)) for name in names]
    return NLLInputs(free, baked, [start[name] for name in names], bounds)


def swappable_data(
    observed_constants: Mapping[str, TensorConstant[Any]],
    observed_data: Mapping[str, npt.NDArray[np.float64]],
    auxdata_observables: Mapping[str, TensorConstant[Any]],
    auxdata: Mapping[str, npt.NDArray[np.float64]],
    *,
    data_inputs: bool,
    auxdata_inputs: bool,
) -> dict[str, tuple[TensorVar, npt.NDArray[np.float64]]]:
    """The constants :meth:`pyhs3.Model.compile_nll` makes inputs, with their defaults.

    With ``data_inputs``, the constant of each channel's observed counts
    (``observed_constants``) and its counts (``observed_data``); with
    ``auxdata_inputs``, the global observable of each constraint term
    (``auxdata_observables``) and its value (``auxdata``).  Keyed by
    channel or constraint name.

    Raises:
        ValueError: For ``data_inputs`` without a binned channel, or for
            ``auxdata_inputs`` without auxiliary data.
    """
    swappable: dict[str, tuple[TensorVar, npt.NDArray[np.float64]]] = {}
    if data_inputs:
        if not observed_constants:
            msg = (
                "data_inputs=True swaps the observed counts of binned "
                "channels; this likelihood has none."
            )
            raise ValueError(msg)
        swappable = {
            name: (observed_constants[name], counts)
            for name, counts in observed_data.items()
        }
    if auxdata_inputs:
        if not auxdata_observables:
            msg = (
                "auxdata_inputs=True swaps the auxiliary data of the "
                "constraint terms; this likelihood has none."
            )
            raise ValueError(msg)
        swappable.update(
            (name, (auxdata_observables[name], values))
            for name, values in auxdata.items()
        )
    return swappable

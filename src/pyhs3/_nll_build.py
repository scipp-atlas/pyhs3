"""
Build, cache and load the compiled functions of :mod:`pyhs3.compiled`.

:func:`~pyhs3.compiled.compile_nll` compiles the likelihood with one of two
builders: :class:`CBuilder`, through a PyTensor mode (the C backend's, or the LLVM
backend's), or :class:`JaxBuilder`, by transpiling to JAX.  Each writes its
compiled function to the on-disk cache and loads it back on a later call
(:func:`load_or_build`), except a function of the LLVM backend, which cannot
be pickled and is never cached.
"""

from __future__ import annotations

import logging
import pickle
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pytensor.compile.maker import function
from pytensor.compile.mode import Mode, get_mode
from pytensor.configdefaults import config
from pytensor.gradient import jacobian
from pytensor.graph.basic import Variable
from pytensor.graph.replace import clone_replace

from pyhs3.base import stack_columns
from pyhs3.transpile import jaxify
from pyhs3.typing.aliases import TensorVar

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


def load_or_build(
    builder: CBuilder | JaxBuilder, path: Path | None
) -> tuple[EvalFn, bool]:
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


class CBuilder:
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


class JaxBuilder:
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

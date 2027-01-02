"""
Compiled negative log-likelihood for minimizers.

:class:`CompiledNLL` is what :meth:`pyhs3.Model.compile_nll` returns: the
model's negative log-likelihood (and its gradient) compiled once as a function
of a single vector of free parameters, with every constant parameter baked in
and the observed and auxiliary data either baked in or passed per call.  Its Hessian is
compiled on the first call to :meth:`CompiledNLL.hessian`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import Mode, get_mode
from pytensor.configdefaults import config
from pytensor.gradient import grad
from pytensor.graph.basic import Constant, Variable
from pytensor.graph.rewriting.basic import in2out
from pytensor.graph.traversal import io_toposort
from pytensor.link.c.basic import OpWiseCLinker

from pyhs3._nll_build import (
    CBuilder,
    EvalFn,
    FunctionBuilder,
    JaxBuilder,
    load_or_build,
    nll_cxxflags,
    use_xla_cache,
)
from pyhs3._version import version as pyhs3_version
from pyhs3.nll_graph import (
    SPLIT_WIDE_ELEMWISE,
    SPLIT_WIDE_MAKE_VECTOR,
    on_parameter_vector,
)
from pyhs3.typing.aliases import TensorVar

try:  # JAX is an optional dependency, needed only for backend="jax".
    import jax
except ImportError:  # pragma: no cover - exercised by the non-JAX CI variants
    jax = None

# PyTensor's LLVM backend (mode="LLVM") is in no PyTensor release yet; it is
# needed only for backend="llvm".  Its linker ships with PyTensor, its code
# generator in the separate pytensor-llvm package (module pytensor_llvm).
try:
    # No released PyTensor has the module, so ty cannot resolve it.
    # pylint: disable-next=ungrouped-imports
    from pytensor.link.llvm.linker import LLVMLinker  # ty: ignore[import-not-found]
except ImportError:
    LLVMLinker = None
_HAS_PYTENSOR_LLVM = importlib.util.find_spec("pytensor_llvm") is not None

__all__ = [
    "BatchedCompiledNLL",
    "CompiledNLL",
    "compile_nll",
    "default_nll_mode",
    "llvm_nll_mode",
    "nll_cxxflags",
]

log = logging.getLogger(__name__)

Bounds = tuple[float, float]
Backend = Literal["c", "jax", "llvm"]
HessianMethod = Literal["autodiff", "gradient-differences"]


def default_nll_mode(*, fuse: bool = False) -> Mode:
    """PyTensor mode :meth:`pyhs3.Model.compile_nll` uses by default.

    The op-wise C linker with the rewrites of PyTensor's C mode (``"CVM"``),
    excluding the in-place rewrites and, unless ``fuse=True``, the
    elemwise-fusion rewrites.  ``"FAST_RUN"`` is not used: with PyTensor's
    ``config.linker`` set to ``"auto"`` (the default) or ``"numba"`` it
    resolves to the Numba mode, whose rewrite set targets the Numba linker;
    only with ``"cvm"`` does it resolve to ``"CVM"``.

    - Fusion merges elementwise operations into ``Composite`` ops, each a
      distinct kernel that the C compiler builds separately; on large
      workspaces there are thousands of them, and compiling them dominates
      the cold compile time.  Without fusion, elementwise operations are
      generic, so one compiled module serves many nodes.  Fused kernels
      evaluate faster, though: on large workspaces fusion makes the first
      compile several times slower and each evaluation faster.
      ``fuse=False`` therefore favours the time to a first result,
      ``fuse=True`` long fitting campaigns (with the compiled function cached
      on disk).
    - The in-place rewrites add compile time without speeding up evaluation
      of a likelihood.
    - ``pre_local_IncSubtensor_serialize`` chains the gradient's
      ``IncSubtensor`` nodes so that the in-place rewrites can apply to
      them.  With those excluded it has no effect on evaluation, and its
      cost grows faster than linearly with the number of parameters read
      as separate scalars.
    - A remaining ``MakeVector`` with more than 128 inputs is split into
      shorter vectors to keep the generated C within Clang's nesting limit.
    - An elementwise sum or product of more than eight inputs is split into
      a tree of narrower ones.  The C compiler builds one module per number
      of inputs, so a likelihood summing hundreds of terms would otherwise
      compile a module of its own for that sum.

    Args:
        fuse: Keep the elemwise-fusion rewrites.

    Returns:
        Mode: The PyTensor compile mode.
    """
    excluded = ["inplace", "pre_local_IncSubtensor_serialize"]
    if not fuse:
        excluded.append("fusion")
    mode = Mode(
        linker=OpWiseCLinker(),
        optimizer=get_mode("CVM").excluding(*excluded).provided_optimizer,
    )
    return cast(
        Mode,
        mode.register(
            # After the canonicalization and fusion rewrites, which would
            # merge the tree back into one wide node.
            # Separate walks keep the compiled mode pickleable.
            (in2out(SPLIT_WIDE_ELEMWISE, name="split_wide_elemwise"), 99),
            (in2out(SPLIT_WIDE_MAKE_VECTOR, name="split_wide_make_vector"), 99),
        ),
    )


def llvm_nll_mode() -> Mode:
    """PyTensor mode :meth:`pyhs3.Model.compile_nll` uses with ``backend="llvm"``.

    PyTensor's ``"LLVM"`` mode, excluding ``pre_local_IncSubtensor_serialize``
    as :func:`default_nll_mode` does.  The mode is taken from PyTensor's own
    ``"LLVM"`` mode rather than built from a rewrite query, so that it keeps
    the rewrites the LLVM linker requires, such as the one grouping nodes into
    compiled units.  The elemwise-fusion rewrites stay on, as in PyTensor's
    ``"LLVM"`` mode: :func:`default_nll_mode` drops them because the C
    compiler builds a module of its own for each fused kernel, a cost
    specific to the C backend.

    Returns:
        Mode: The PyTensor compile mode.
    """
    return cast(Mode, get_mode("LLVM").excluding("pre_local_IncSubtensor_serialize"))


def _is_llvm_mode(mode: Mode | str) -> bool:
    """Whether ``mode`` compiles with PyTensor's LLVM linker."""
    return LLVMLinker is not None and isinstance(get_mode(mode).linker, LLVMLinker)


def _graph_fingerprint(
    outputs: Sequence[Variable[Any, Any]],
    as_inputs: Mapping[Variable[Any, Any], str] | None = None,
) -> str:
    """Structural hash of a graph, independent of object identity.

    Each variable is identified by how it is computed: graph inputs by name
    and type, the keys of ``as_inputs`` (constants that the compiled
    function takes as inputs instead) by the input name they map to and
    type, other constants by type, shape and value, and apply nodes by
    their ``Op`` (class and properties) and the identities of their inputs.
    Two graphs with the same fingerprint compute the same outputs from
    inputs of the same names and types.  A constant in ``as_inputs`` is
    named by its input rather than by itself because it may be unnamed:
    two such constants swapped between inputs would otherwise hash alike.
    """
    ids: dict[Variable[Any, Any], str] = {}
    replaced = as_inputs or {}

    def ident(var: Variable[Any, Any]) -> str:
        if var not in ids:
            if isinstance(var, Constant) and var not in replaced:
                data = np.asarray(var.data)
                digest = hashlib.sha256(data.tobytes()).hexdigest()
                ids[var] = f"const:{var.type}:{data.shape}:{digest}"
            else:
                ids[var] = f"input:{replaced.get(var, var.name)}:{var.type}"
        return ids[var]

    hasher = hashlib.sha256()
    for node in io_toposort([], list(outputs)):
        op = node.op
        # _props_dict is how PyTensor itself compares and hashes Ops by value.
        props = op._props_dict() if hasattr(op, "__props__") else {}  # pylint: disable=protected-access
        op_id = (
            f"{type(op).__module__}.{type(op).__qualname__}:{sorted(props.items())!r}"
        )
        inputs = ",".join(ident(var) for var in node.inputs)
        node_id = hashlib.sha256(f"{op_id}({inputs})".encode()).hexdigest()
        for index, out in enumerate(node.outputs):
            ids[out] = f"{node_id}:{index}"
        hasher.update(node_id.encode())
    hasher.update(",".join(ident(out) for out in outputs).encode())
    return hasher.hexdigest()


def _mode_key(mode: Mode | str | None, *, fuse: bool) -> str:
    """Stable description of a compile mode for the cache key."""
    if mode is None:
        return f"default_nll_mode(fuse={fuse})"
    if isinstance(mode, str):
        return mode
    query = mode.provided_optimizer
    parts = [
        f"{name}={sorted(getattr(query, name, ()) or ())}"
        for name in ("include", "require", "exclude")
    ]
    return (
        f"{type(mode.linker).__qualname__}|{type(query).__qualname__}|{'|'.join(parts)}"
    )


def _default_cache_dir() -> Path:
    """``$XDG_CACHE_HOME/pyhs3`` (``~/.cache/pyhs3`` if unset)."""
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "pyhs3"


class CompiledNLL:
    """Negative log-likelihood compiled as a function of one parameter vector.

    Build it with :meth:`pyhs3.Model.compile_nll`.  The free parameters are
    ordered as :attr:`parameter_names`; every method takes or returns a 1-D
    ``float`` array of that length.  Constant parameters are baked into the
    compiled function.  The observed data are baked in too, unless the
    likelihood was compiled with ``data_inputs=True``, and so are the
    auxiliary data, unless it was compiled with ``auxdata_inputs=True``: then
    each method takes an optional ``data`` mapping that replaces the binned
    observed counts, the auxiliary data, or both, for that call (see
    :meth:`value`).

    :meth:`value`, :meth:`grad` and :meth:`value_and_grad` share one cached
    evaluation per parameter vector and data, so a minimizer that asks for
    the value and then the gradient at the same point (SciPy with separate
    ``fun`` and ``jac``, iminuit with ``grad``) pays for one evaluation.
    :meth:`hessian` is cached the same way, per method (see
    :attr:`hessian_method`).

    Examples:
        With SciPy:

        .. code-block:: python

            nll = model.compile_nll()
            result = scipy.optimize.minimize(
                nll.value_and_grad, nll.initial, jac=True, bounds=nll.bounds
            )
            best_fit = nll.to_dict(result.x)

        With iminuit:

        .. code-block:: python

            minuit = iminuit.Minuit(nll.value, nll.initial, grad=nll.grad, name=nll.parameter_names)
            minuit.limits = nll.bounds
            minuit.migrad()
    """

    def __init__(
        self,
        fn: EvalFn,
        parameter_names: Sequence[str],
        initial: Sequence[float],
        bounds: Sequence[Bounds],
        dtype: str,
        *,
        has_gradient: bool,
        build_hessian: Callable[[], EvalFn],
        hessian_method: HessianMethod = "autodiff",
        from_cache: bool = False,
        parameters_of_interest: Sequence[str] = (),
        data: Mapping[str, npt.ArrayLike] | None = None,
    ) -> None:
        """Wrap a compiled function of the parameter vector.

        Args:
            fn: Compiled function taking the ``(P,)`` parameter vector, then
                one array per entry of ``data`` in its order, and returning
                ``[nll]``, or ``[nll, grad]`` if ``has_gradient``.
            parameter_names: Names of the ``P`` free parameters, in vector
                order.
            initial: Starting value per parameter.
            bounds: ``(lower, upper)`` per parameter; ``-inf``/``inf`` for an
                open side.
            dtype: Dtype of the parameter vector expected by ``fn``.
            has_gradient: Whether ``fn`` also returns the gradient.
            build_hessian: Compiles the Hessian, a function with the
                arguments of ``fn`` returning ``[hessian]``; called at the
                first call to :meth:`hessian` with ``method="autodiff"``.
            hessian_method: Default ``method`` of :meth:`hessian`.
            from_cache: Whether ``fn`` was loaded from the on-disk cache.
            parameters_of_interest: Names of the parameters of interest; those
                that are not free parameters are left out.
            data: Default value of each data input of ``fn``, keyed by the
                name the ``data`` argument of :meth:`value` uses; empty or
                ``None`` if the data are baked into ``fn``.
        """
        self._fn = fn
        #: Free parameter names, in the order of every parameter vector.
        self.parameter_names: tuple[str, ...] = tuple(parameter_names)
        self._dtype = dtype
        #: Starting point from the model's parameter set, shape ``(P,)``.
        self.initial: npt.NDArray[np.float64] = np.asarray(initial, dtype=dtype)
        #: ``(lower, upper)`` per parameter from the domain; ``-inf``/``inf`` for
        #: an open side or a parameter outside the domain.
        self.bounds: list[Bounds] = list(bounds)
        self.has_gradient = has_gradient
        #: Default ``method`` of :meth:`hessian`: ``"gradient-differences"``
        #: for the C and LLVM backends, whose compile of the autodiff Hessian
        #: can take minutes on a large workspace; ``"autodiff"`` for JAX,
        #: which compiles it quickly, and for a likelihood compiled without
        #: the gradient.
        self.hessian_method: HessianMethod = hessian_method
        #: Whether the compiled function was loaded from the on-disk cache.
        self.from_cache = from_cache
        #: Parameters of interest that are free parameters, in the order given
        #: (for a model, the order the analysis lists them).  A parameter of
        #: interest held ``const`` is baked into the function and left out.
        self.parameters_of_interest: tuple[str, ...] = tuple(
            name for name in parameters_of_interest if name in self.parameter_names
        )
        #: Index in :attr:`parameter_names` (and in every parameter vector) of
        #: each of :attr:`parameters_of_interest`.
        self.poi_indices: tuple[int, ...] = tuple(
            self.parameter_names.index(name) for name in self.parameters_of_interest
        )
        self._data_names: tuple[str, ...] = tuple(data or {})
        self._default_data: tuple[npt.NDArray[np.float64], ...] = tuple(
            np.asarray(value, dtype=np.float64) for value in (data or {}).values()
        )
        self._last_x: bytes | None = None
        self._last_out: list[npt.NDArray[np.float64]] = []
        self._build_hessian = build_hessian
        self._hessian_fn: EvalFn | None = None
        self._last_hessian_x: bytes | None = None
        self._last_hessian: npt.NDArray[np.float64] = np.empty((0, 0))

    def __len__(self) -> int:
        return len(self.parameter_names)

    def to_vector(self, values: Mapping[str, float]) -> npt.NDArray[np.float64]:
        """Parameter vector from a ``{name: value}`` mapping of every free parameter."""
        unknown = set(values) - set(self.parameter_names)
        if unknown:
            msg = f"Not free parameters of this likelihood: {sorted(unknown)}"
            raise KeyError(msg)
        missing = [name for name in self.parameter_names if name not in values]
        if missing:
            msg = f"Missing values for free parameters: {missing}"
            raise KeyError(msg)
        return np.array(
            [values[name] for name in self.parameter_names], dtype=self._dtype
        )

    def to_dict(self, x: npt.ArrayLike) -> dict[str, float]:
        """``{name: value}`` mapping from a parameter vector."""
        return {
            name: float(value)
            for name, value in zip(self.parameter_names, self._check(x), strict=True)
        }

    def _check(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        array = np.asarray(x, dtype=self._dtype)
        if array.shape != (len(self.parameter_names),):
            msg = (
                f"Parameter vector has shape {array.shape}; expected "
                f"{len(self.parameter_names)} values ordered as parameter_names."
            )
            raise ValueError(msg)
        return array

    def _check_argument(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Validate the argument of :meth:`value` and :meth:`value_and_grad`."""
        return self._check(x)

    def _check_data(
        self, data: Mapping[str, npt.ArrayLike] | None
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Arrays to pass for the data inputs, in order; the defaults if ``data`` is ``None``."""
        if data is None:
            return self._default_data
        if not self._data_names:
            msg = (
                "This likelihood has its observed and auxiliary data baked "
                "in; compile it with data_inputs=True or auxdata_inputs=True "
                "to pass data=."
            )
            raise ValueError(msg)
        unknown = sorted(set(data) - set(self._data_names))
        if unknown:
            msg = (
                f"No data input for: {unknown}; the inputs are {list(self._data_names)}"
            )
            raise KeyError(msg)
        missing = [name for name in self._data_names if name not in data]
        if missing:
            msg = f"Missing data for: {missing}"
            raise KeyError(msg)
        arrays = []
        for name, default in zip(self._data_names, self._default_data, strict=True):
            array = np.asarray(data[name], dtype=np.float64)
            if array.shape != default.shape:
                msg = (
                    f"Data for '{name}' has shape {array.shape}; expected "
                    f"{default.shape}, as for the model's own."
                )
                raise ValueError(msg)
            arrays.append(array)
        return tuple(arrays)

    def _arguments(
        self, x: npt.ArrayLike, data: Mapping[str, npt.ArrayLike] | None
    ) -> tuple[bytes, tuple[npt.NDArray[np.float64], ...]]:
        """Results-cache key and the arguments of the compiled functions."""
        arrays = (self._check_argument(x), *self._check_data(data))
        # The data arrays have fixed shapes, so the concatenated bytes
        # identify the parameter vector (or batch) and the data together.
        return b"".join(item.tobytes() for item in arrays), arrays

    def _evaluate(
        self, x: npt.ArrayLike, data: Mapping[str, npt.ArrayLike] | None
    ) -> list[npt.NDArray[np.float64]]:
        key, (array, *arrays) = self._arguments(x, data)
        if key != self._last_x:
            self._last_out = self._fn(array, *arrays)
            self._last_x = key
        return self._last_out

    def value(
        self, x: npt.ArrayLike, data: Mapping[str, npt.ArrayLike] | None = None
    ) -> float:
        """Negative log-likelihood at ``x``.

        Args:
            x: Parameter vector, shape ``(P,)``, ordered as
                :attr:`parameter_names`.
            data: Data to evaluate on instead of the model's own, with one
                entry for every data input: with ``data_inputs=True``, the
                binned observed counts keyed like
                :attr:`pyhs3.Model.observed_data`, one ``(B,)`` array per
                HistFactory channel, ``B`` the channel's total number of
                bins; with ``auxdata_inputs=True``, the global observables
                keyed and shaped like :attr:`pyhs3.Model.auxdata`.
                ``None`` uses the model's own data.

        Raises:
            ValueError: If ``x`` or an array of ``data`` has the wrong shape,
                or if ``data`` is given to a likelihood compiled without
                ``data_inputs=True`` or ``auxdata_inputs=True``.
            KeyError: If ``data`` names something that is not a data input,
                or misses one.
        """
        return float(self._evaluate(x, data)[0])

    def grad(
        self, x: npt.ArrayLike, data: Mapping[str, npt.ArrayLike] | None = None
    ) -> npt.NDArray[np.float64]:
        """Gradient of the negative log-likelihood at ``x``, shape ``(P,)``.

        ``data`` is as for :meth:`value`.
        """
        return self.value_and_grad(x, data)[1]

    def value_and_grad(
        self, x: npt.ArrayLike, data: Mapping[str, npt.ArrayLike] | None = None
    ) -> tuple[float, npt.NDArray[np.float64]]:
        """Negative log-likelihood and its gradient at ``x`` from one evaluation.

        ``data`` is as for :meth:`value`.
        """
        if not self.has_gradient:
            msg = "This likelihood was compiled with gradient=False."
            raise RuntimeError(msg)
        out = self._evaluate(x, data)
        return float(out[0]), np.array(out[1])

    def hessian(
        self,
        x: npt.ArrayLike,
        data: Mapping[str, npt.ArrayLike] | None = None,
        *,
        method: HessianMethod | None = None,
    ) -> npt.NDArray[np.float64]:
        """Hessian of the negative log-likelihood at ``x``, shape ``(P, P)``.

        Entry ``[i, j]`` is the second derivative with respect to parameters
        ``i`` and ``j`` of :attr:`parameter_names`.  The matrix is float64
        and exactly symmetric.  At a minimum, its inverse is the covariance
        estimate of the fitted parameters.  ``data`` is as for :meth:`value`.

        Args:
            x: Parameter vector, as for :meth:`value`.
            data: Data to evaluate on, as for :meth:`value`.
            method: ``"autodiff"`` differentiates the gradient symbolically
                and compiles that Hessian at the first call, so a likelihood
                that never needs it pays nothing; later calls are one
                evaluation each.  ``"gradient-differences"`` takes central
                differences of :meth:`grad`, ``2P`` gradient evaluations per
                call and no compile.  The step for parameter ``i`` is
                ``eps**(1/3)`` times its scale: ``|x_i|``, at least 1 or the
                width of its bounds if narrower, and at most its distance to
                the nearest bound.  Every evaluated point lies inside the
                bounds; at a bound, the difference is one-sided.  A
                parameter that varies on a much smaller scale than this,
                with no bound near it to say so, needs ``"autodiff"``.
                ``None`` uses :attr:`hessian_method`.

        Raises:
            ValueError: If ``method`` is unknown, or if
                ``"gradient-differences"`` meets a parameter whose bounds
                leave no room for a step.
            RuntimeError: If ``"gradient-differences"`` is asked of a
                likelihood compiled with ``gradient=False``.
        """
        method = self.hessian_method if method is None else method
        if method not in ("autodiff", "gradient-differences"):
            msg = (
                f"Unknown Hessian method {method!r}; use 'autodiff' or "
                "'gradient-differences'."
            )
            raise ValueError(msg)
        key, arrays = self._arguments(x, data)
        key = method.encode() + b"|" + key
        if key != self._last_hessian_x:
            if method == "autodiff":
                if self._hessian_fn is None:
                    self._hessian_fn = self._build_hessian()
                out = np.asarray(self._hessian_fn(*arrays)[0], dtype=np.float64)
            else:
                out = self._gradient_difference_hessian(arrays[0], data)
            # The two derivative orders agree only up to rounding; averaging
            # with the transpose (of the last two axes, for a batch) makes the
            # result exactly symmetric.
            self._last_hessian = 0.5 * (out + np.swapaxes(out, -1, -2))
            self._last_hessian_x = key
        return self._last_hessian.copy()

    def _gradient_difference_hessian(
        self,
        x: npt.NDArray[np.float64],
        data: Mapping[str, npt.ArrayLike] | None,
    ) -> npt.NDArray[np.float64]:
        """Central differences of :meth:`grad`, one column per parameter.

        ``x`` is ``(P,)``, or ``(K, P)`` for a batch; the result is
        ``x.shape + (P,)``, column ``i`` holding the derivative of the
        gradient with respect to ``x_i``.
        """
        if not self.has_gradient:
            msg = "This likelihood was compiled with gradient=False."
            raise RuntimeError(msg)
        n_params = len(self.parameter_names)
        if n_params == 0:
            return np.zeros((*x.shape, 0), dtype=np.float64)
        # (P,) each; broadcast against the rows of a (K, P) batch.
        lower, upper = np.asarray(self.bounds, dtype=np.float64).reshape(-1, 2).T
        down_room = x - lower
        up_room = upper - x
        interior = (down_room > 0.0) & (up_room > 0.0)
        # A parameter's scale is its magnitude, floored at 1 or, for
        # narrower bounds, their width so that a parameter at 0 still gets
        # a step.  Inside the bounds, the distance to the nearest bound caps
        # it: a steep or singular NLL at the bound is then still resolved,
        # and every evaluated point stays well inside.
        scale = np.maximum(np.abs(x), np.minimum(1.0, upper - lower))
        scale = np.where(
            interior, np.minimum(scale, np.minimum(down_room, up_room)), scale
        )
        # Step eps**(1/3) * scale balances the O(h^2) truncation error of a
        # central difference against its O(eps/h) rounding error (Nocedal &
        # Wright, Numerical Optimization, 2nd ed., section 8.1).
        step = np.finfo(x.dtype).eps ** (1 / 3) * scale
        # On (or outside) a bound, a one-sided step into the domain, at most
        # half the room to the other bound.
        up_steps = np.where(
            interior,
            step,
            np.where(up_room > 0.0, np.minimum(step, 0.5 * up_room), 0.0),
        )
        down_steps = np.where(
            interior,
            step,
            np.where(down_room > 0.0, np.minimum(step, 0.5 * down_room), 0.0),
        )
        # Clipped so that rounding cannot carry a trial point past a bound;
        # a point already outside stays where it is.
        up_points = np.where(
            up_room >= 0.0, np.minimum(x + up_steps, upper), x + up_steps
        )
        down_points = np.where(
            down_room >= 0.0, np.maximum(x - down_steps, lower), x - down_steps
        )
        # The realised spacing, so that rounding of the trial points does
        # not bias the difference quotient.
        widths = up_points - down_points  # same shape as x
        stuck = np.any(widths.reshape(-1, n_params) <= 0.0, axis=0)
        if np.any(stuck):
            names = [
                name for name, s in zip(self.parameter_names, stuck, strict=True) if s
            ]
            msg = (
                f"Cannot take differences of the gradient for {names}: their "
                "bounds leave no room for a step. Use method='autodiff'."
            )
            raise ValueError(msg)
        hessian = np.empty((*x.shape, n_params), dtype=np.float64)
        for i in range(n_params):
            up, down = x.copy(), x.copy()
            up[..., i] = up_points[..., i]
            down[..., i] = down_points[..., i]
            hessian[..., :, i] = (self.grad(up, data) - self.grad(down, data)) / widths[
                ..., i, None
            ]
        return hessian


class BatchedCompiledNLL(CompiledNLL):
    """Negative log-likelihood evaluated at a batch of parameter vectors.

    Build it with ``Model.compile_nll(backend="jax", batched=True)``.
    :meth:`value`, :meth:`grad` and :meth:`value_and_grad` take a ``(K, P)``
    array, one parameter vector per row with columns ordered as
    :attr:`parameter_names`, for any batch size ``K``, and return one result
    per row: :meth:`value` gives shape ``(K,)`` and :meth:`grad` ``(K, P)``.
    :attr:`initial`, :attr:`bounds`, :meth:`to_vector` and :meth:`to_dict`
    describe one parameter vector, as on :class:`CompiledNLL`; stack such
    vectors as rows to build a batch.

    XLA compiles the function once per batch size, at the first call with
    that ``K``; later calls with the same ``K`` reuse it.

    With ``data_inputs=True`` or ``auxdata_inputs=True``, the ``data``
    argument holds one array per data input, as for :class:`CompiledNLL`,
    shared by every row of the batch.

    Example:
        A grid of 9 values of one parameter, the others at their initial
        values:

        .. code-block:: python

            nll = model.compile_nll(backend="jax", batched=True)
            X = np.tile(nll.initial, (9, 1))  # (K, P)
            X[:, nll.parameter_names.index("mu")] = np.linspace(0.0, 4.0, 9)
            values, grads = nll.value_and_grad(X)  # (9,), (9, P)
    """

    def _check_argument(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        array = np.asarray(x, dtype=self._dtype)
        if array.ndim != 2 or array.shape[1] != len(self.parameter_names):
            msg = (
                f"Parameter batch has shape {array.shape}; expected "
                f"(K, {len(self.parameter_names)}), one parameter vector per row "
                "ordered as parameter_names."
            )
            raise ValueError(msg)
        return array

    def value(  # ty: ignore[incompatible-method-override]
        self, x: npt.ArrayLike, data: Mapping[str, npt.ArrayLike] | None = None
    ) -> npt.NDArray[np.float64]:
        """Negative log-likelihood per row of ``x``, shape ``(K,)``."""
        return np.array(self._evaluate(x, data)[0])

    def value_and_grad(  # ty: ignore[incompatible-method-override]
        self, x: npt.ArrayLike, data: Mapping[str, npt.ArrayLike] | None = None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Negative log-likelihood ``(K,)`` and gradient ``(K, P)`` per row of ``x``."""
        if not self.has_gradient:
            msg = "This likelihood was compiled with gradient=False."
            raise RuntimeError(msg)
        out = self._evaluate(x, data)
        return np.array(out[0]), np.array(out[1])


def compile_nll(
    log_prob: TensorVar,
    free: Sequence[TensorVar],
    baked: Mapping[TensorVar, npt.ArrayLike],
    initial: Sequence[float],
    bounds: Sequence[Bounds],
    *,
    gradient: bool = True,
    backend: Backend = "c",
    fuse: bool = False,
    mode: Mode | str | None = None,
    cache: bool | str | os.PathLike[str] | None = None,
    batched: bool = False,
    parameters_of_interest: Sequence[str] = (),
    data: Mapping[str, tuple[TensorVar, npt.ArrayLike]] | None = None,
) -> CompiledNLL:
    """Compile ``-sum(log_prob)`` as a function of one vector of ``free`` scalars.

    This is the implementation behind :meth:`pyhs3.Model.compile_nll`; see
    that method for the user-facing description.

    Args:
        log_prob: Joint log-likelihood; summed over its (parameter-batch) axis.
        free: Scalar input variables to expose, in vector order.
        baked: Remaining inputs (e.g. observed data) and the values baked in.
        initial: Starting value per free parameter.
        bounds: ``(lower, upper)`` per free parameter.
        gradient: Also compile the gradient with respect to ``free``.
        backend: ``"c"`` for PyTensor's C linker, ``"jax"`` to transpile to
            JAX and compile with XLA, ``"llvm"`` for PyTensor's LLVM linker
            with :func:`llvm_nll_mode`.
        fuse: Keep the elemwise-fusion rewrites in the default mode (see
            :func:`default_nll_mode`).
        mode: PyTensor mode; ``default_nll_mode(fuse=fuse)`` if ``None``.
        cache: ``True`` for the default cache directory, a path for a
            specific one, ``None``/``False`` for no on-disk cache.  Functions
            compiled with PyTensor's LLVM linker cannot be pickled, so they
            are never cached.
        batched: Evaluate a ``(K, P)`` batch of parameter vectors per call
            (``backend="jax"`` only); returns a :class:`BatchedCompiledNLL`.
        parameters_of_interest: Names of the parameters of interest, exposed
            as :attr:`CompiledNLL.parameters_of_interest` with their
            :attr:`CompiledNLL.poi_indices`; names of variables not in
            ``free`` are left out.  They do not change the compiled function.
        data: Variables of ``log_prob`` (e.g. the constants holding observed
            bin counts or global observables) to replace by per-call inputs, each with its default
            value, keyed by the name the ``data`` argument of
            :meth:`CompiledNLL.value` uses.  The compiled function takes them
            after the parameter vector, in this order.

    Returns:
        CompiledNLL: The compiled likelihood.
    """
    if backend not in ("c", "jax", "llvm"):
        msg = f"Unknown backend {backend!r}; use 'c', 'jax' or 'llvm'."
        raise ValueError(msg)
    if backend != "c" and (fuse or mode is not None):
        msg = f"fuse= and mode= configure the C backend; they cannot be used with backend={backend!r}."
        raise ValueError(msg)
    if batched and backend != "jax":
        msg = "batched=True requires backend='jax'."
        raise ValueError(msg)
    if mode is not None and fuse:
        msg = "fuse=True selects the default mode with fusion; do not combine it with mode=."
        raise ValueError(msg)
    if backend == "jax" and jax is None:
        msg = "compile_nll(backend='jax') requires JAX. Install with `pip install pyhs3[jax]`."
        raise ImportError(msg)
    if backend == "llvm" and (LLVMLinker is None or not _HAS_PYTENSOR_LLVM):
        msg = (
            "compile_nll(backend='llvm') requires PyTensor's LLVM backend, which "
            "no PyTensor release includes yet: install PyTensor from its main "
            "branch and the pytensor-llvm package built for it."
        )
        raise ImportError(msg)

    dtype = str(config.floatX)
    # The static length makes the split of the gradient of
    # concatenate([x, constants]) back into x constant, as JAX needs.
    x = cast(TensorVar, pt.tensor("x", shape=(len(free),), dtype=dtype))
    fixed = {var: value for var, value in baked.items() if np.ndim(value) == 0}
    nll = on_parameter_vector(
        -pt.sum(log_prob),
        x,
        free,
        fixed,
        keep=[var for var, _ in (data or {}).values()],
    )
    # The gradient with respect to x is a (P,) vector; with no free
    # parameters it is an empty (0,) vector.
    gradient_graph = (
        cast(TensorVar, grad(nll, x))
        if free
        else cast(TensorVar, pt.zeros((0,), dtype=dtype))
    )
    outputs: list[TensorVar] = [nll, gradient_graph] if gradient else [nll]

    givens: list[tuple[Variable[Any, Any], Variable[Any, Any]]] = [
        (var, pt.constant(np.asarray(value, dtype=var.dtype)))
        for var, value in baked.items()
        if var not in fixed
    ]
    # Each data variable is replaced by a fresh variable of its type (and so
    # of its static shape), an input of the compiled function.  It is named
    # after its key, since the variable it replaces may be an unnamed
    # constant and the JAX transpiler needs unique input names.
    data = data or {}
    data_inputs: list[TensorVar] = []
    for name, (var, _) in data.items():
        data_inputs.append(cast(TensorVar, var.type(name=f"data[{name}]")))
        givens.append((var, data_inputs[-1]))
    defaults = {name: value for name, (_, value) in data.items()}
    names = [var.name or f"x[{index}]" for index, var in enumerate(free)]

    inputs = [x, *data_inputs]
    c_mode: Mode | str
    if backend == "llvm":
        c_mode = llvm_nll_mode()
    else:
        c_mode = default_nll_mode(fuse=fuse) if mode is None else mode
    builder: FunctionBuilder
    if backend == "jax":
        builder = JaxBuilder(
            outputs, givens, inputs, len(free), gradient=gradient, batched=batched
        )
    else:
        builder = CBuilder(outputs, givens, inputs, c_mode)

    cache_dir: Path | None = None
    if cache and _is_llvm_mode(c_mode):
        log.info(
            "Compiling with PyTensor's LLVM linker, whose functions cannot be "
            "pickled: compiling without the on-disk cache."
        )
    elif cache:
        cache_dir = _default_cache_dir() if cache is True else Path(cache)
        if backend == "jax":
            use_xla_cache(cache_dir / "xla")

    def cache_path(
        kind: str,
        graph: Sequence[TensorVar],
        variant: str,
        graph_givens: Sequence[tuple[Variable[Any, Any], Variable[Any, Any]]]
        | None = None,
    ) -> Path | None:
        """Cache file of the function of ``graph``; ``None`` without a cache.

        ``graph_givens`` are the substitutions compiled with ``graph``,
        ``givens`` by default.
        """
        if cache_dir is None:
            return None
        if graph_givens is None:
            graph_givens = givens
        key = hashlib.sha256(
            "|".join(
                [
                    backend,
                    _graph_fingerprint(
                        [*graph, *(new for _, new in graph_givens)],
                        as_inputs={var: name for name, (var, _) in data.items()},
                    ),
                    repr(names),
                    _mode_key(mode, fuse=fuse),
                    variant,
                    str(batched),
                    pyhs3_version,
                    pytensor.__version__,
                    jax.__version__ if backend == "jax" and jax is not None else "",
                ]
            ).encode()
        ).hexdigest()
        return cache_dir / f"{kind}-{key}.{builder.suffix}"

    def build_hessian() -> EvalFn:
        # JAX differentiates the transpiled NLL twice; the C backend takes
        # the Jacobian of the symbolic gradient.
        hessian_builder: FunctionBuilder
        if backend == "jax":
            hessian_builder = JaxBuilder(
                [nll],
                givens,
                inputs,
                len(free),
                gradient=False,
                batched=batched,
                hessian=True,
            )
            graph = nll
            hessian_givens = givens
        else:
            # The Jacobian of the gradient with respect to x holds Blockwise
            # nodes that cannot be pickled into the cache, so the Hessian
            # differentiates with respect to the free scalars and stacks.
            # Its graph keeps a MakeVector per stack of parameters, which
            # costs compile time once, at the first call of hessian().
            graph = (
                pt.stack(cast(list[TensorVar], grad(-pt.sum(log_prob), list(free))))
                if free
                else cast(TensorVar, pt.zeros((0,), dtype=dtype))
            )
            hessian_givens = [
                *(
                    (var, x[index])  # pylint: disable=unsubscriptable-object
                    for index, var in enumerate(free)
                ),
                *(
                    (var, pt.constant(np.asarray(value, dtype=var.dtype)))
                    for var, value in fixed.items()
                ),
                *givens,
            ]
            hessian_builder = CBuilder(
                [graph], hessian_givens, inputs, c_mode, hessian_wrt=free
            )
        return load_or_build(
            hessian_builder,
            cache_path("hessian", [graph], "hessian", hessian_givens),
        )[0]

    fn, from_cache = load_or_build(builder, cache_path("nll", outputs, str(gradient)))
    return (BatchedCompiledNLL if batched else CompiledNLL)(
        fn,
        names,
        initial,
        bounds,
        dtype,
        has_gradient=gradient,
        build_hessian=build_hessian,
        hessian_method="autodiff"
        if backend == "jax" or not gradient
        else "gradient-differences",
        from_cache=from_cache,
        parameters_of_interest=parameters_of_interest,
        data=defaults,
    )

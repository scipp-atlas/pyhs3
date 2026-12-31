# pylint: disable=too-many-lines
from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pytensor.compile.maker import function
from pytensor.compile.mode import Mode
from pytensor.configdefaults import config
from pytensor.graph.traversal import ancestors, applys_between, explicit_graph_inputs
from pytensor.tensor.variable import TensorConstant
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from pyhs3.base import HasInternalNodes
from pyhs3.compiled import CompiledNLL, compile_nll
from pyhs3.context import Context
from pyhs3.data import BinnedData
from pyhs3.distributions import (
    BinCountsDistribution,
    Distribution,
    Distributions,
    HistFactoryDistChannel,
)
from pyhs3.distributions.batching import BatchableDistribution
from pyhs3.distributions.core import SampleableDistribution
from pyhs3.distributions.histfactory import joint_log_likelihood
from pyhs3.exceptions import WorkspaceValidationError, object_label
from pyhs3.functions import Functions
from pyhs3.functions.core import BatchableFunction, Function
from pyhs3.graph_viz import (
    DEFAULT_OP_PARAMS,
    ConstArrayMode,
    OpParamMode,
    render_graph,
)
from pyhs3.networks import Family, build_dependency_graph, plan_families
from pyhs3.nll_graph import vectorize_stacks
from pyhs3.parameter_context import ParameterContext
from pyhs3.tensorutils import (
    ensure_array,
    merge_duplicate_nodes,
)
from pyhs3.typing.aliases import EntityType, TensorVar

if TYPE_CHECKING:
    from pyhs3.likelihoods import Likelihood

log = logging.getLogger(__name__)

# PyTensor mode a :class:`Model` uses unless built with another one.
_DEFAULT_MODE = "CVM"


def _constant_bounds(
    bounds: Mapping[str, tuple[float, float]],
) -> dict[str, tuple[TensorVar, TensorVar]]:
    """``bounds`` with each (lower, upper) pair as float64 PyTensor constants."""
    # PyTensor infers float32 for a bound float32 represents exactly (0.0,
    # 3.0); terms built from the bounds alone, such as a uniform density's
    # -log(upper - lower), would then lose float64 precision.
    return {
        name: (
            pt.constant(lower, dtype="float64"),
            pt.constant(upper, dtype="float64"),
        )
        for name, (lower, upper) in bounds.items()
    }


def _drop_view_axis(term: TensorVar) -> TensorVar:
    """Return a likelihood term as a scalar or an ``(M,)`` vector.

    Batched non-observable parameters reach distributions as ``(1, M)``
    views so that they broadcast against ``(N, 1)`` observables.  Per-event
    terms lose that leading axis when summed over events, but terms that are
    not summed (once-per-channel yields, constraints) keep it as ``(1, M)``,
    and adding them to an ``(M,)`` term would give ``(1, M)``.  Dropping the
    length-1 axis lets every term broadcast to the ``(M,)`` result; ``()``
    and ``(M,)`` terms are returned unchanged.
    """
    if term.ndim == 2:
        # Fails at graph construction if the leading axis is not length 1.
        return cast(TensorVar, pt.squeeze(term, axis=0))
    return term


@dataclass(frozen=True)
class _AuxdataTerm:
    """A constraint term of the likelihood and its global observable.

    ``distribution``'s field ``field_name``, in ``context``, is the constant
    ``observable``: the term's auxiliary datum, a scalar or ``(B',)`` array.
    """

    distribution: SampleableDistribution
    context: Context
    field_name: str
    observable: TensorConstant[Any]


class Model:
    """
    Probabilistic model with compiled tensor operations.

    A model represents a specific instantiation of a workspace with concrete
    parameter values and domain constraints. It builds symbolic computation
    graphs for distributions and functions, with optional compilation for
    performance optimization.

    The model handles dependency resolution between parameters, functions,
    and distributions, ensuring proper evaluation order through topological
    sorting of the computation graph.

    **Single log-space pipeline.** Every distribution node is built exactly
    once, in log space, as ``self.log_distributions[name]``; the
    probability-space counterpart ``self.distributions[name]`` is always
    derived as ``pt.exp(self.log_distributions[name])`` rather than built
    independently, so the two can never disagree on normalization or on their
    free inputs -- :meth:`pars` is therefore valid for both :meth:`pdf` and
    :meth:`logpdf` by construction.

    **HistFactory channels.** For ``HistFactoryDistChannel`` distributions,
    ``self.log_distributions[name]`` stores the summed per-bin Poisson
    log-pmf, and ``self._hfdc_log_poisson[name]`` the same term, which
    ``log_prob`` pairs with the channel's binned data.  ``log_prob`` builds
    the channels whose modifier parameters are all scalars as one term
    instead, from one kernel for their yields (see
    :func:`~pyhs3.distributions.histfactory.joint_log_likelihood`), which
    equals the sum of their terms.  A channel adds no
    constraint term: HS3 v0.3 has the likelihood list the constraint
    distributions its modifiers name, e.g. in ``aux_distributions``.

    HS3 Reference:
        Models are computational representations of :external+hs3:ref:`HS3 workspaces <hs3.file-format>`.
    """

    def __init__(
        self,
        *,
        context: ParameterContext,
        distributions: Distributions,
        functions: Functions,
        progress: bool = True,
        mode: str = _DEFAULT_MODE,
        observables: dict[str, tuple[float, float]] | None = None,
        likelihood: Likelihood | None = None,
        normalization_ranges: dict[str, tuple[float, float]] | None = None,
        batch_distributions: bool = True,
        vectorize: Iterable[str] = (),
    ):
        """
        Represents a probabilistic model composed of parameters, domains, distributions, and functions.

        Args:
            context (ParameterContext): The parameter context: starting
                values, ``const`` parameters (baked into the graph as
                constants), domain bounds and parameters of interest.  Use
                :meth:`pyhs3.Workspace.parameter_context` to derive it from an
                analysis.  The bounds are not applied in the graph; they are
                passed to the minimizer through
                :attr:`pyhs3.compiled.CompiledNLL.bounds`.
            distributions (Distributions): Set of distributions to include.
            functions (Functions): Set of functions that compute parameter values.
            progress (bool): Whether to show progress bar during dependency graph construction.
            mode (str): PyTensor compilation mode. Defaults to "CVM".
                       Options: "CVM" (apply all rewrites, use C implementations),
                       "FAST_RUN" (all rewrites; with PyTensor's config.linker
                       "auto" (the default) or "numba" it compiles with Numba, which
                       does not finish compiling large workspaces, and with "cvm"
                       it is "CVM"),
                       "FAST_COMPILE" (few rewrites, Python implementations),
                       "NUMBA" (compile using Numba), "JAX" (compile using JAX),
                       "PYTORCH" (compile using PyTorch), "DebugMode" (debugging),
                       "NanGuardMode" (NaN detection).
            observables (dict[str, tuple[float, float]] | None): Dictionary mapping observable names to (lower, upper) bounds.
            normalization_ranges (dict[str, tuple[float, float]] | None): Dictionary
                mapping variate names without a data axis to the (lower, upper)
                range a distribution with that variate is normalized over (HS3
                v0.3 section 2.1, "Normalization range"; see
                :attr:`pyhs3.distributions.Distribution.variates`).  Unlike
                ``observables``, these names stay scalar parameters.
                :meth:`pyhs3.Workspace.model` gives an analysis the continuous
                axes of its domains that have a bound here.
            batch_distributions (bool): Whether to build the distributions of
                each :class:`~pyhs3.distributions.BatchableDistribution` type
                that feed one likelihood channel as one family (see
                :doc:`/explanation/batched_families`).  ``False`` builds
                every distribution on its own, which compiles faster cold on
                the C backend; batchable functions form families either way.
            vectorize (Iterable[str]): Names of free parameters to build as
                1-D vectors on the parameter-batch axis, to evaluate many
                parameter points in one call (see
                :doc:`/explanation/broadcasting`).  Every other free
                parameter that is not an observable is a scalar.

        Attributes:
            context (ParameterContext): The parameter context the model was built from.
            vectorize (frozenset[str]): The free parameters built as vectors
                on the parameter-batch axis.
            normalization_ranges (dict[str, tuple[float, float]]): The
                ``normalization_ranges`` the model was built with.
            distributions (dict[str, pytensor.tensor.variable.TensorVariable]): Symbolic distribution expressions.
            parameters (dict[str, pytensor.tensor.variable.TensorVariable]): Symbolic parameter variables.
            functions (dict[str, pytensor.tensor.variable.TensorVariable]): Computed function values.
            log_distributions (dict[str, pytensor.tensor.variable.TensorVariable]): Log-space expression for
                each distribution, keyed by name; what :meth:`logpdf`/:meth:`logpdf_unsafe` evaluate.
            mode (str): PyTensor compilation mode.
            _compiled_functions (dict[str, Callable[..., npt.NDArray[np.float64]]]): Cache of compiled PyTensor functions.

        Raises:
            TypeError: If ``vectorize`` is a string rather than an iterable of names.
            ValueError: If ``vectorize`` names a ``const`` parameter (including
                one on a fixed axis of the domain), an observable, or a name
                that is not a parameter of the model.
        """
        if isinstance(vectorize, str):
            msg = f"vectorize takes an iterable of names, not the string {vectorize!r}"
            raise TypeError(msg)
        self.context = context
        self.vectorize = frozenset(vectorize)
        self._observables = _constant_bounds(observables or {})
        self.normalization_ranges = dict(normalization_ranges or {})
        self._normalization_ranges = _constant_bounds(self.normalization_ranges)
        # Store original distribution objects, with the distributions they
        # hold as internal nodes of the dependency graph (the factors of an
        # array_dist), so that every distribution node is found by name.
        self._distribution_objects = Distributions(
            [
                *distributions,
                *(
                    node
                    for dist in distributions
                    if isinstance(dist, HasInternalNodes)
                    for node in dist.get_internal_nodes()
                    if isinstance(node, Distribution)
                ),
            ]
        )
        self._function_objects = functions  # Store original function objects
        self.parameters: dict[str, TensorVar] = {}
        self.functions: dict[str, TensorVar] = {}
        self.distributions: dict[str, TensorVar] = {}
        self.mode = mode
        # Compiled-function caches: one per output (probability-space vs
        # log-space), since each compiles a different expression down to its
        # own Callable.  But the two expressions differ only by the trailing
        # pt.exp() wrapper (self.distributions[name] is always
        # pt.exp(self.log_distributions[name])), so their free inputs are
        # identical by construction -- _compiled_inputs/_compiled_input_names
        # are therefore a single cache shared by both compile paths (see
        # _compile_expression), populated by whichever of pdf()/logpdf()/
        # pars() compiles first.
        self._compiled_functions: dict[str, Callable[..., npt.NDArray[np.float64]]] = {}
        self._compiled_log_functions: dict[
            str, Callable[..., npt.NDArray[np.float64]]
        ] = {}
        self._compiled_inputs: dict[str, list[TensorVar]] = {}
        # Ordered input names cached alongside _compiled_inputs so that pars()
        # and _reorder_params() avoid rebuilding the list on every pdf/logpdf call.
        self._compiled_input_names: dict[str, list[str]] = {}
        # Log-space distribution expressions (dist.log_expression(context)), the
        # only expression built per distribution node.  self.distributions is
        # always pt.exp() of the corresponding entry here (see
        # _build_distribution_node).  logpdf and log_prob use these to
        # evaluate in log space so that log(prod(exp(...))) stays collapsed
        # and does not underflow to -inf.
        self.log_distributions: dict[str, TensorVar] = {}
        self._likelihood = likelihood
        auxiliary = likelihood.aux_distributions if likelihood is not None else None
        self._aux_names = {
            aux if isinstance(aux, str) else aux.name for aux in auxiliary or []
        }
        # Views used internally for broadcasting: leaf[:, None] for observables,
        # leaf[None, :] for the parameters named in vectorize.  Distributions see
        # these via Context; model.parameters[name] always holds the leaf.
        self._views: dict[str, TensorVar] = {}
        # Entity type of every user-facing name, for entity_type().  Family
        # nodes are excluded: their names are generated, not user-defined.
        self._entity_types: dict[str, EntityType] = {}
        # Log-space Poisson expression for each HFDC channel: the summed
        # per-bin Poisson log-pmf. log_prob uses this
        # instead of log(exp(...)) so the joint NLL stays finite where the
        # probability-space product would underflow.
        self._hfdc_log_poisson: dict[str, TensorVar] = {}
        # Copy of each HFDC channel a joint kernel can hold, as this Model
        # built it: log_prob builds the joint kernel on first access, and the
        # workspace's channel objects may have been edited by then.
        self._hfdc_joint_channels: dict[str, HistFactoryDistChannel] = {}
        # Constant holding the observed bin counts, shape (B,), of each channel
        # paired with binned data, keyed by channel name.  log_prob keeps each
        # one distinct from equal constants, so that compile_nll(data_inputs=True)
        # can replace exactly these.
        self._observed_constants: dict[str, TensorConstant[Any]] = {}
        # Constraint terms of the likelihood whose global observable is a
        # constant, keyed by constraint name in the order they enter log_prob;
        # log_prob keeps each observable distinct from equal constants, so
        # that compile_nll(auxdata_inputs=True) can replace exactly these.
        # The auxiliary distributions of the likelihood are collected when
        # log_prob is built.
        self._auxdata_terms: dict[str, _AuxdataTerm] = {}
        # Constraint terms with no global observable a toy can draw, mapped to
        # the distribution type, for sample_data's NotImplementedError.
        self._unsampleable_auxdata_terms: dict[str, str] = {}
        # The function sample_data() compiles for the parameters of the
        # auxiliary distributions on its first call with include_auxdata=True,
        # with the names of its inputs in positional order.
        self._auxdata_parameters_function: (
            tuple[Callable[..., list[npt.NDArray[np.float64]]], list[str]] | None
        ) = None
        # The context the graph was built in; constraint distributions of the
        # workspace evaluate their sampling parameters in it.
        self._build_context: Context | None = None
        # Expected Poisson mean of every bin of each HFDC channel, shape (B,)
        # per channel, keyed by channel name; what expected_data() evaluates.
        self._hfdc_expected_rates: dict[str, TensorVar] = {}
        # The function expected_data() compiles on its first call, with the
        # names of its inputs in positional order and of its outputs'
        # channels in output order.
        self._expected_data_function: (
            tuple[Callable[..., list[npt.NDArray[np.float64]]], list[str], list[str]]
            | None
        ) = None
        # (log-space, probability-space) expressions of each distinct
        # distribution, keyed by Distribution.structural_key(), so that
        # distributions identical apart from their name are built once.
        self._shared_expressions: dict[str, tuple[TensorVar, TensorVar]] = {}
        # Build dependency graph with proper entity identification.
        # PyTensor's rewrites concatenate the creation tracebacks of a node's
        # inputs onto the variable that replaces it, without deduplication; on a
        # graph with many shared subexpressions (thousands of HistFactory
        # modifiers) the lists grow until compilation runs out of memory.
        # The graph is therefore built without tracebacks.
        with config.change_flags(traceback__limit=0):
            self._build_dependency_graph(
                functions, distributions, progress, batch_distributions
            )

    @property
    def data(self) -> dict[str, npt.NDArray[np.float64]]:
        """Observed data arrays from the workspace, keyed by observable name.

        Only available when the model was built from an analysis or a
        likelihood (``ws.model("A")`` or ``ws.model(likelihood="L")``).
        Raises ``RuntimeError`` otherwise.

        Returns a dict suitable for passing directly to a compiled or JAX
        function alongside :attr:`free_params`::

            jg = pyhs3.jaxify(model.log_prob)
            jg(**model.data, **model.free_params)
        """
        if self._likelihood is None:
            msg = "data requires a likelihood context; build via ws.model(analysis_name) or ws.model(likelihood=...)"
            raise RuntimeError(msg)
        return self._likelihood.data_arrays()

    @property
    def observed_data(self) -> dict[str, npt.NDArray[np.float64]]:
        """Observed bin counts of each binned channel, keyed by channel name.

        Unlike :attr:`data`, which holds unbinned events keyed by observable,
        this holds the binned data each HistFactory channel or bin-count
        distribution (:class:`~pyhs3.distributions.BinCountsDistribution`)
        of the likelihood is paired with: for each channel, keyed by distribution name in the
        order of the workspace's distributions, a float64 array of shape
        ``(B,)``, ``B`` the channel's total number of bins.  These are the
        counts :attr:`log_prob` bakes in as constants, and the default
        ``data`` of a likelihood compiled with
        ``compile_nll(data_inputs=True)``, whose ``data`` argument takes a
        mapping of the same keys and shapes.  The arrays are copies.  The
        mapping is empty if the likelihood has no binned channel.

        Raises:
            RuntimeError: If the model was built without a likelihood.
        """
        if self._likelihood is None:
            msg = "observed_data requires a likelihood context; build via ws.model(analysis_name) or ws.model(likelihood=...)"
            raise RuntimeError(msg)
        return {
            dist.name: np.array(self._observed_constants[dist.name].data)
            for dist in self._distribution_objects
            if dist.name in self._observed_constants
        }

    @property
    def auxdata(self) -> dict[str, npt.NDArray[np.float64]]:
        """Observed global observables of the constraint terms, keyed by constraint name.

        HS3 v0.3 has no separate concept of a global observable: the observed
        value of an auxiliary measurement is a constant of a distribution the
        likelihood lists in ``aux_distributions``
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md).
        Each such distribution, keyed by its name, has an entry of shape
        ``()``: its ``x``, if that is a constant of :attr:`log_prob` (a
        number, a ``const`` parameter or a fixed axis of the domains), else,
        for a Gaussian, its ``mean`` (ROOT writes Gauss(alpha | nom_alpha,
        1)).  Terms with neither, or of another distribution type than
        Gaussian, Poisson or log-normal, have no entry, and neither do
        constraint terms listed in ``distributions``, whose observed values
        are data.

        These are the values :attr:`log_prob` bakes in, the default
        auxiliary data of a likelihood compiled with
        ``compile_nll(auxdata_inputs=True)``, and what
        ``sample_data(include_auxdata=True)`` draws.  The arrays are float64
        copies, in the order the terms enter :attr:`log_prob`.

        Raises:
            RuntimeError: If the model was built without a likelihood, or
                from a pure model (``data: null``).
        """
        if self._likelihood is None:
            msg = "auxdata requires a likelihood context; build via ws.model(analysis_name) or ws.model(likelihood=...)"
            raise RuntimeError(msg)
        _ = self.log_prob
        return {
            name: np.array(term.observable.data, dtype=np.float64)
            for name, term in self._auxdata_terms.items()
        }

    @property
    def nominal_params(self) -> dict[str, float]:
        """Default parameter values from the parameter context.

        Returns all parameters, including those marked ``const=True`` (which
        are baked as ``pytensor.tensor.constant`` in the symbolic graph
        and are therefore not free inputs to a jaxified expression).

        Use :attr:`free_params` when passing parameters to a jaxified callable
        to avoid supplying spurious keyword arguments.
        """
        return self.context.values

    @property
    def free_params(self) -> dict[str, float]:
        """Non-constant parameter values from the parameter context.

        Like :attr:`nominal_params` but excludes parameters whose
        ``ParameterPoint.const`` flag is ``True`` and observables (whose values
        come from :attr:`data`).  These are the parameters
        that remain as free symbolic inputs after model construction, making
        this dict the correct one to pass to a jaxified callable::

            jg = pyhs3.jaxify(model.log_prob)
            jg(**model.data, **model.free_params)
        """
        const = self.context.const
        return {
            name: value
            for name, value in self.context.values.items()
            if name not in const and name not in self._observables
        }

    def compile_nll(
        self,
        *,
        gradient: bool = True,
        backend: Literal["c", "jax", "llvm"] = "c",
        fuse: bool = False,
        mode: Mode | str | None = None,
        cache: bool | str | os.PathLike[str] | None = None,
        batched: bool = False,
        data_inputs: bool = False,
        auxdata_inputs: bool = False,
        fixed: Mapping[str, float] | None = None,
    ) -> CompiledNLL:
        """Compile the negative log-likelihood for a minimizer.

        Returns a :class:`~pyhs3.compiled.CompiledNLL`: ``-sum(log_prob)``
        and, by default, its gradient, compiled once as a function of a single
        1-D vector of the free parameters (ordered as
        :attr:`~pyhs3.compiled.CompiledNLL.parameter_names`).  Every
        ``const`` parameter, the observed data unless ``data_inputs=True``,
        and the auxiliary data unless ``auxdata_inputs=True``, are baked
        into the compiled function, so each call passes only the free
        parameters.  The result
        also carries the starting point (:attr:`free_params`), the domain
        bounds of each parameter, ready for SciPy or iminuit, and the
        positions of the analysis parameters of interest
        (:attr:`~pyhs3.compiled.CompiledNLL.poi_indices`).  Its Hessian
        (:meth:`~pyhs3.compiled.CompiledNLL.hessian`) is compiled at the
        first call, with the same backend, mode and cache.  The C backend
        compiles them with ``-O1`` unless PyTensor's ``gcc__cxxflags``
        already sets an optimization level; see
        :func:`~pyhs3.compiled.nll_cxxflags`.

        This is the recommended way to evaluate a likelihood repeatedly; see
        :doc:`/howto/fit_model`.

        Args:
            gradient: Also compile the gradient with respect to the free
                parameters.  The value and gradient then come from one
                compiled function.
            backend: ``"c"`` (default) compiles with PyTensor's C linker.
                ``"jax"`` transpiles the graph to JAX and compiles it with
                XLA, which needs the optional JAX dependency
                (``pip install pyhs3[jax]``) and enables JAX's float64 mode
                (a process-wide JAX setting).  On large workspaces it
                compiles faster than the C backend and evaluates the value
                and gradient several times faster.  ``"llvm"`` (opt-in)
                compiles with PyTensor's experimental LLVM backend, using
                :func:`~pyhs3.compiled.llvm_nll_mode`; no PyTensor release
                includes it yet, so it needs PyTensor installed from its main
                branch together with the ``pytensor-llvm`` package.
            fuse: Keep PyTensor's elemwise-fusion rewrites (C backend only).  Fused kernels
                evaluate faster but make the first compile of a large
                workspace several times slower; see
                :func:`~pyhs3.compiled.default_nll_mode`.  Use ``fuse=True``
                for long fitting campaigns, ideally with ``cache=True``.
            mode: PyTensor compile mode, replacing the default
                ``default_nll_mode(fuse=fuse)``; e.g. ``"CVM"`` (C
                backend only).  Cannot be combined with ``fuse=True``.
                With ``mode=None``, the C backend uses the ``mode`` the
                model was built with if that is not the default ``"CVM"``
                and ``fuse`` is ``False``; otherwise it uses
                ``default_nll_mode(fuse=fuse)``.  The JAX and LLVM backends ignore
                the model's ``mode``.
            cache: Cache the compiled function on disk and reuse it when the
                same likelihood is compiled again with the same options,
                pyhs3 and PyTensor versions.  ``True`` uses
                ``$XDG_CACHE_HOME/pyhs3`` (``~/.cache/pyhs3``); a path uses
                that directory; ``None`` or ``False`` disables caching.  The
                cached file refers to PyTensor's compiled C modules, so it is
                only valid on the machine (and PyTensor compile directory)
                that wrote it.  With ``backend="jax"`` the cache holds a
                serialized ``jax.export`` module, whose loading skips the
                PyTensor-to-JAX transpilation, and JAX's persistent
                compilation cache in its ``xla`` subdirectory holds the XLA
                executable.  JAX's cache directory is a process-wide setting:
                pyhs3 sets ``jax_compilation_cache_dir`` only if it is unset,
                so a directory you configured yourself is kept.  Functions
                compiled with the LLVM backend cannot be pickled, so with
                ``backend="llvm"`` (or an LLVM ``mode``) nothing is cached.
            batched: Evaluate many parameter vectors per call
                (``backend="jax"`` only).  Returns a
                :class:`~pyhs3.compiled.BatchedCompiledNLL`, whose methods take
                a ``(K, P)`` array with one parameter vector per row and
                return values ``(K,)`` and gradients ``(K, P)``; XLA compiles
                once per batch size ``K``, at the first call with that size.
            data_inputs: Make the binned observed counts of the HistFactory
                channels and bin-count distributions inputs of the compiled function instead of
                constants, so that one compiled likelihood evaluates on other
                datasets (toys, Asimov data) without recompiling: its
                ``value``, ``grad`` and ``value_and_grad`` then take a
                ``data`` mapping keyed and shaped like :attr:`observed_data`,
                which is the default.  The data of the other channels
                (unbinned data) stay baked in, and so
                do the constraint centres (auxiliary data) unless
                ``auxdata_inputs=True``.  Off by default, since
                data-dependent terms such as ``log(n!)`` are then computed on
                each call instead of folded once at compile time.
            auxdata_inputs: Make the global observables of the constraint
                terms (:attr:`auxdata`) inputs of the compiled
                function instead of constants, so that one compiled
                likelihood evaluates on toys that randomize them: the
                ``data`` mapping then also takes them, keyed and shaped like
                :attr:`auxdata`, which is the default.  With
                ``data_inputs=True`` as well, one mapping holds the observed
                counts and the auxiliary data, as
                ``sample_data(include_auxdata=True)`` returns them.  Constraint
                terms with no entry in :attr:`auxdata` stay baked in.
                A separate flag from ``data_inputs``, so that a likelihood
                compiled for swapped counts alone keeps folding its constraint
                terms at compile time, and its ``data`` keeps one key per
                channel.
            fixed: Free parameters to hold at the given values, keyed by
                name, e.g. ``{"mu": 0.0}`` for a fixed-POI or profile fit.
                Each is baked into the compiled function like a ``const``
                parameter, without rebuilding the model, and left out of
                :attr:`~pyhs3.compiled.CompiledNLL.parameter_names`, the
                starting point and the bounds.  A fixed parameter of interest
                is left out of
                :attr:`~pyhs3.compiled.CompiledNLL.parameters_of_interest`
                and :attr:`~pyhs3.compiled.CompiledNLL.poi_indices`, as a
                ``const`` one is.  A value outside the parameter's domain
                warns, as for ``const``.  Each distinct set of values
                compiles anew.

        Returns:
            CompiledNLL: The compiled likelihood.

        Raises:
            RuntimeError: If the model was built without a likelihood, or
                from a pure model (``data: null``).
            ValueError: If a free parameter has no starting value in the
                parameter set (the message lists every such name).  Also if a
                free parameter is batched (named in ``vectorize``);
                the parameter vector has one entry per scalar parameter.  Also
                for an unknown backend, for ``fuse=True`` combined with
                ``mode=``, for ``fuse``/``mode`` with ``backend="jax"`` or
                ``backend="llvm"``, and
                for ``batched=True`` without ``backend="jax"``, for
                ``data_inputs=True`` when the likelihood has no binned
                channel, and for ``auxdata_inputs=True`` when it
                has no auxiliary data.  Also if ``fixed`` names a ``const``
                parameter, or a name that is not a free parameter of the
                likelihood.
            ImportError: If ``backend="jax"`` and JAX is not installed, or
                ``backend="llvm"`` and PyTensor's LLVM backend is not.
        """
        if mode is None and backend == "c" and not fuse and self.mode != _DEFAULT_MODE:
            mode = self.mode
        log_prob = self.log_prob
        data = self.data
        start = self.context.values
        fixed = dict(fixed or {})
        if already_const := sorted(set(fixed) & self.context.const):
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
                self._warn_outside_domain(var.name, value, "is fixed at")
                baked[var] = np.asarray(value)
            else:
                free.append(var)
                names.append(cast(str, var.name))
        parameters = {var.name for var in inputs if var.name not in data}
        if unknown := sorted(set(fixed) - parameters):
            msg = (
                f"Cannot fix {', '.join(unknown)}: not free parameters of this "
                "likelihood."
            )
            raise ValueError(msg)
        if missing := sorted(set(names) - start.keys()):
            msg = (
                f"No starting value for free parameter(s): {', '.join(missing)}. "
                "Set them in the parameter point, or pass a complete "
                "parameter_set= to Workspace.model."
            )
            raise ValueError(msg)
        domain_bounds = self.context.bounds
        bounds = [domain_bounds.get(name, (-np.inf, np.inf)) for name in names]
        swappable: dict[str, tuple[TensorVar, npt.NDArray[np.float64]]] = {}
        if data_inputs:
            if not self._observed_constants:
                msg = (
                    "data_inputs=True swaps the observed counts of binned "
                    "channels; this likelihood has none."
                )
                raise ValueError(msg)
            swappable = {
                name: (self._observed_constants[name], counts)
                for name, counts in self.observed_data.items()
            }
        if auxdata_inputs:
            if not self._auxdata_terms:
                msg = (
                    "auxdata_inputs=True swaps the auxiliary data of the "
                    "constraint terms; this likelihood has none."
                )
                raise ValueError(msg)
            swappable.update(
                (name, (self._auxdata_terms[name].observable, values))
                for name, values in self.auxdata.items()
            )
        return compile_nll(
            log_prob,
            free,
            baked,
            [start[name] for name in names],
            bounds,
            gradient=gradient,
            backend=backend,
            fuse=fuse,
            mode=mode,
            cache=cache,
            batched=batched,
            parameters_of_interest=self.context.parameters_of_interest,
            data=swappable,
        )

    def expected_data(
        self, **parametervalues: float | npt.NDArray[np.float64]
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Expected Poisson mean of every bin of each binned channel.

        The binned channels are the HistFactory channels and the bin-count
        distributions (:class:`~pyhs3.distributions.BinCountsDistribution`)
        built in the model.  These are the rates the main Poisson terms of
        :attr:`log_prob` compare the observed bin counts with, evaluated at
        the given parameter values: the Asimov data of the main measurement.
        Every ``const`` parameter is baked in at its parameter-set value.

        HS3 v0.3 makes both forms of bin-count distribution a product of
        independent Poisson distributions, one per bin
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md).
        A bin's expected count is its rate: for ``bincounts_extended_dist``
        the global rate times the underlying distribution's integral over
        the bin, for ``bincounts_density_dist`` the rate density's integral
        over the bin.  Neither depends on the observed counts.

        The result covers only the main measurement.  It holds no auxiliary
        data (the Asimov values of the constraint terms' global observables,
        see :attr:`auxdata`).  Other distributions have no expected bin
        counts and are left out.

        The first call compiles one function for all channels, which later
        calls reuse.

        Args:
            **parametervalues: Scalar value of each free parameter, keyed by
                name.  Names the channels do not depend on are ignored, so a
                full parameter point, such as :attr:`free_params` or
                ``dict(zip(nll.parameter_names, x))`` for a
                :class:`~pyhs3.compiled.CompiledNLL` ``nll``, can be passed
                as is.

        Returns:
            dict[str, numpy.ndarray]: For each binned channel built in the
            model, keyed by distribution name in the order of the
            workspace's distributions, a float64 array of shape ``(B,)``,
            ``B`` the channel's total number of bins.

        Raises:
            ValueError: If the model has no HistFactory channel or bin-count
                distribution, or if a free parameter a channel depends on
                has no value (the message lists every such name).

        Examples:
            >>> import pyhs3
            >>> ws = pyhs3.from_hifa(
            ...     {
            ...         "channels": [
            ...             {
            ...                 "name": "SR",
            ...                 "samples": [
            ...                     {
            ...                         "name": "signal",
            ...                         "data": [5.0, 10.0],
            ...                         "modifiers": [
            ...                             {"name": "mu", "type": "normfactor", "data": None}
            ...                         ],
            ...                     },
            ...                     {"name": "background", "data": [50.0, 60.0], "modifiers": []},
            ...                 ],
            ...             }
            ...         ],
            ...         "observations": [{"name": "SR", "data": [52.0, 75.0]}],
            ...         "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
            ...         "version": "1.0.0",
            ...     }
            ... )
            >>> model = ws.model("meas", progress=False)
            >>> model.expected_data(mu=2.0)["model_SR"]  # shape (2,): one mean per bin
            array([60., 80.])
        """
        if self._expected_data_function is None:
            rates = self._expected_bin_rates()
            if not rates:
                msg = (
                    "The model has no HistFactory channel or bin-count "
                    "distribution; expected data is defined only for the bins "
                    "of those channels."
                )
                raise ValueError(msg)
            self._expected_data_function = (
                *self._compile_parameter_function(
                    list(rates.values()), "expected_data"
                ),
                list(rates),
            )
        compiled_function, names, channels = self._expected_data_function
        values = self._call_parameter_function(
            compiled_function, names, parametervalues
        )
        return dict(zip(channels, values, strict=True))

    def _expected_bin_rates(self) -> dict[str, TensorVar]:
        """Expected Poisson mean of every bin of each binned channel built in the model.

        Keyed by distribution name in the order of the workspace's
        distributions (the build order is the dependency graph's); each
        entry has shape ``(B,)``.  A HistFactory channel's rates are recorded
        when it is built; a bin-count distribution's are built here, in the
        context the graph was built in.
        """
        assert self._build_context is not None
        rates: dict[str, TensorVar] = {}
        for dist in self._distribution_objects:
            if dist.name in self._hfdc_expected_rates:
                rates[dist.name] = self._hfdc_expected_rates[dist.name]
            elif (
                isinstance(dist, BinCountsDistribution)
                and dist.name in self.log_distributions
            ):
                counts = dist.expected_counts(self._build_context)
                # (B,), or (B, 1) for a density on an observable's (N, 1)
                # view; reshaping to (B,) fails at evaluation for parameters
                # batched over M > 1 points, which expected_data does not take.
                rates[dist.name] = cast(TensorVar, counts.reshape((counts.shape[0],)))
        return rates

    def _compile_parameter_function(
        self, outputs: Sequence[TensorVar], name: str
    ) -> tuple[Callable[..., list[npt.NDArray[np.float64]]], list[str]]:
        """Compile ``outputs`` as a function of the free parameters they depend on.

        Returns the function and the names of its inputs in positional
        order.  Every ``const`` parameter is baked in.
        """
        inputs = [var for var in explicit_graph_inputs(outputs) if var.name is not None]
        compiled = function(
            inputs=inputs,
            outputs=list(outputs),
            mode=self.mode,
            on_unused_input="ignore",
            name=name,
        )
        return (
            cast(Callable[..., list[npt.NDArray[np.float64]]], compiled),
            [cast(str, var.name) for var in inputs],
        )

    @staticmethod
    def _call_parameter_function(
        compiled_function: Callable[..., list[npt.NDArray[np.float64]]],
        names: Sequence[str],
        parametervalues: Mapping[str, float | npt.NDArray[np.float64]],
    ) -> list[npt.NDArray[np.float64]]:
        """Evaluate a function of :meth:`_compile_parameter_function` at a parameter point."""
        if missing := sorted(set(names) - parametervalues.keys()):
            msg = f"No value for free parameter(s): {', '.join(missing)}."
            raise ValueError(msg)
        return compiled_function(
            *[np.asarray(parametervalues[name], dtype=np.float64) for name in names]
        )

    def sample_data(
        self,
        n: int,
        *,
        rng: np.random.Generator,
        include_auxdata: bool = False,
        **parametervalues: float | npt.NDArray[np.float64],
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Toy datasets: Poisson draws around :meth:`expected_data`, and optionally auxiliary data.

        Each bin of each binned channel (each HistFactory channel and
        bin-count distribution) is drawn independently from a Poisson
        distribution whose mean is the bin's :meth:`expected_data` at the
        given parameter values; HS3 v0.3 defines both forms of bin-count
        distribution as such a product of Poisson distributions, so the
        density form is not a multinomial draw at a fixed total.  Row ``i`` of every array together is
        one toy dataset, keyed like :attr:`observed_data`, so it can be passed
        as the ``data`` of a likelihood compiled with
        ``compile_nll(data_inputs=True)``::

            nll.value(x, data={name: counts[i] for name, counts in toys.items()})

        By default only the main measurement is randomized, and the
        auxiliary data (the global observables of the constraint terms) stay
        at their observed values: toys conditional on the observed auxiliary
        data, whose test statistic distribution leaves out the fluctuations
        of the auxiliary measurements.  With ``include_auxdata=True``, each
        global observable of :attr:`auxdata` is also drawn from its
        constraint distribution at the given parameter values, as pyhf's
        ``make_pdf(pars).sample`` does: Gauss(alpha, 1) for a ``Gauss``
        single-parameter constraint, Poisson(gamma * tau) for a ``Poisson``
        per-bin one, and so on.  These fully frequentist toys feed a
        likelihood compiled with ``compile_nll(data_inputs=True,
        auxdata_inputs=True)``.  The counts are drawn first, so a full toy
        has the counts of a main-measurement toy drawn with the same seed.

        Args:
            n: Number of toy datasets.
            rng: Source of the random draws; the draws advance its state.
                Seed it, e.g. ``numpy.random.default_rng(0)``, for
                reproducible toys.
            include_auxdata: Also draw the auxiliary data.
            **parametervalues: Scalar value of each free parameter, as for
                :meth:`expected_data`.

        Returns:
            dict[str, numpy.ndarray]: For each binned channel, keyed as
            :meth:`expected_data`, a float64 array of whole-number counts of
            shape ``(n, B)``, ``B`` the channel's total number of bins.  With
            ``include_auxdata=True``, also a float64 array per entry of
            :attr:`auxdata`, keyed alike, of shape ``(n,)`` for a
            scalar global observable and ``(n, B')`` for a per-bin one.

        Raises:
            ValueError: As for :meth:`expected_data`, or if an expected bin
                count is negative or NaN, which no Poisson distribution has
                as its mean.  With ``include_auxdata=True``, also if a
                constraint distribution's parameters are not finite or
                outside its domain (a negative Poisson rate, say).
            NotImplementedError: With ``include_auxdata=True``, if a
                constraint term of the likelihood has no global observable
                pyhs3 can draw: a distribution other than a Gaussian,
                Poisson or log-normal one, or one whose global observable is
                not a constant (a number or ``const`` parameter), or is held
                by another term.  The message names every such term.

        Examples:
            For the model of :meth:`expected_data`, three toys at ``mu = 2``:

            >>> import numpy as np
            >>> import pyhs3
            >>> ws = pyhs3.from_hifa(
            ...     {
            ...         "channels": [
            ...             {
            ...                 "name": "SR",
            ...                 "samples": [
            ...                     {
            ...                         "name": "signal",
            ...                         "data": [5.0, 10.0],
            ...                         "modifiers": [
            ...                             {"name": "mu", "type": "normfactor", "data": None}
            ...                         ],
            ...                     },
            ...                     {"name": "background", "data": [50.0, 60.0], "modifiers": []},
            ...                 ],
            ...             }
            ...         ],
            ...         "observations": [{"name": "SR", "data": [52.0, 75.0]}],
            ...         "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
            ...         "version": "1.0.0",
            ...     }
            ... )
            >>> model = ws.model("meas", progress=False)
            >>> toys = model.sample_data(3, rng=np.random.default_rng(0), mu=2.0)
            >>> toys["model_SR"].shape  # (n, B): 3 toys of 2 bins
            (3, 2)
        """
        toys = {}
        for name, rates in self.expected_data(**parametervalues).items():
            # NaN >= 0 is False, so this rejects NaN as well as negative means.
            if not np.all(rates >= 0):
                msg = (
                    f"Channel '{name}' has expected bin counts {rates}; a "
                    "Poisson mean must be non-negative and not NaN."
                )
                raise ValueError(msg)
            # rates has shape (B,); size (n, B) draws each row around it.
            toys[name] = rng.poisson(rates, size=(n, rates.shape[0])).astype(np.float64)
        if include_auxdata:
            toys.update(self._sample_auxdata(n, rng, parametervalues))
        return toys

    def _sample_auxdata(
        self,
        n: int,
        rng: np.random.Generator,
        parametervalues: Mapping[str, float | npt.NDArray[np.float64]],
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Draw ``n`` values of each global observable of :attr:`auxdata`.

        Each is drawn from its constraint distribution, whose parameters
        are evaluated at ``parametervalues`` by one function compiled at the
        first call.  Returns arrays of shape ``(n,)`` or ``(n, B')``.
        """
        _ = self.log_prob
        if self._unsampleable_auxdata_terms:
            terms = ", ".join(
                f"'{name}' ({kind})"
                for name, kind in self._unsampleable_auxdata_terms.items()
            )
            msg = (
                f"Cannot draw the auxiliary data of the constraint term(s) {terms}: "
                "pyhs3 draws only a Gaussian, Poisson or log-normal term whose "
                "global observable is a constant held by no other term. Use "
                "include_auxdata=False for toys conditional on the observed "
                "auxiliary data."
            )
            raise NotImplementedError(msg)
        # One dict of symbolic sampling parameters per term, flattened into
        # the outputs of one compiled function in the same order.
        layout = {
            name: term.distribution.sampling_parameters(term.context, term.field_name)
            for name, term in self._auxdata_terms.items()
        }
        if self._auxdata_parameters_function is None:
            outputs = [
                tensor
                for parameters in layout.values()
                for tensor in parameters.values()
            ]
            self._auxdata_parameters_function = self._compile_parameter_function(
                outputs, "auxdata_parameters"
            )
        values = iter(
            self._call_parameter_function(
                *self._auxdata_parameters_function, parametervalues
            )
        )
        toys = {}
        for name, parameters in layout.items():
            term = self._auxdata_terms[name]
            evaluated = {key: np.asarray(next(values)) for key in parameters}
            try:
                if not all(np.all(np.isfinite(v)) for v in evaluated.values()):
                    msg = f"parameters {evaluated} are not all finite"
                    raise ValueError(msg)
                # Shape (n,) for a scalar observable, (n, B') per bin.
                toys[name] = term.distribution.sample(
                    rng, evaluated, (n, *np.shape(term.observable.data))
                )
            except ValueError as err:
                msg = f"Cannot draw the auxiliary data of '{name}': {err}"
                raise ValueError(msg) from err
        return toys

    @cached_property
    def log_prob(self) -> TensorVar:
        """Symbolic joint log-probability expression for the full likelihood.

        A 0-d PyTensor ``TensorVar`` when every parameter is a scalar, and
        a 1-D one of shape ``(M,)`` when parameters are batched over ``M``
        points (e.g. a profile scan with a parameter named in ``vectorize``; see
        :doc:`/explanation/broadcasting`).  Observable data and parameters listed in
        :attr:`free_params` are symbolic free inputs; parameters with
        ``const=True`` are baked as compile-time constants and do not appear
        as free inputs.  The expression is suitable for JAX transpilation,
        gradient computation, or direct PyTensor compilation.

        Normalization denominators are fixed constants (axis bounds baked at
        ``Model`` construction time).  For unweighted data, the same compiled/JAX
        function can be evaluated against different event arrays.  **Weighted**
        ``UnbinnedData`` entries bake the weights as constants at construction time;
        to use different weights, a new ``Model`` must be built.

        The workspace defaults for evaluation are available via :attr:`data`
        and :attr:`free_params`.

        Only available when the model was built from an analysis or a
        likelihood (``ws.model("A")`` or ``ws.model(likelihood="L")``).
        Raises ``RuntimeError`` otherwise, and for a pure model
        (``data: null``), which has no terms until data is
        paired with its distributions.  Raises ``ValueError`` for a
        distribution pyhs3 cannot evaluate on its data, such as one paired
        with an in-line number or point data without ``axes`` (pyhs3 cannot
        determine a distribution's single variate) or with unbinned data none
        of whose axes it depends on.

        Example::

            model = ws.model("CombinedPdf_combData")
            nll = -2 * model.log_prob
            jg = pyhs3.jaxify(nll)
            val = jg(**model.data, **model.free_params)
        """
        with config.change_flags(traceback__limit=0):  # see __init__
            return self._build_log_prob()

    def _build_log_prob(self) -> TensorVar:
        """Build :attr:`log_prob`."""
        if self._likelihood is None:
            msg = "log_prob requires a likelihood context; build via ws.model(analysis_name) or ws.model(likelihood=...)"
            raise RuntimeError(msg)

        if self._likelihood.data is None:
            msg = (
                f"Likelihood '{self._likelihood.name}' is a pure model: its "
                "data is null, so its distributions are paired with no data "
                "and it has no terms to evaluate until data is supplied."
            )
            raise RuntimeError(msg)

        # The likelihood is exactly its listed terms (HS3 v0.3, section 2.4,
        # https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md):
        # one per pair of distribution and data, one per auxiliary
        # distribution, and nothing else.  A term listed twice enters twice.
        # Collect them into a flat list, then combine with a
        # single n-ary pt.add so that PyTensor sees one Elemwise{add} node rather
        # than a left-deep chain of binary Adds.  Summing over axis 0 (events)
        # yields shape (M,) per term — the parameter batch size.
        terms: list[TensorVar] = []
        # HistFactory channels whose yields one kernel can hold; their Poisson
        # terms enter as one joint term (see joint_log_likelihood).
        assert self._build_context is not None
        joint_channels: list[HistFactoryDistChannel] = []

        for dist_obj, datum in zip(
            self._likelihood.distributions, self._likelihood.data, strict=True
        ):
            if isinstance(datum, str):
                # A Workspace replaces each data reference with the data it
                # names; a string reaches here only from a Likelihood that no
                # workspace resolved, and there is no data to evaluate it on.
                msg = (
                    f"{object_label('likelihoods', self._likelihood.name)}: data "
                    f"'{datum}' is an unresolved reference; build the model "
                    f"through a Workspace so its data references resolve."
                )
                raise WorkspaceValidationError(msg)
            entries = getattr(datum, "entries", None)
            dist_name = (
                dist_obj.name if isinstance(dist_obj, Distribution) else str(dist_obj)
            )
            if isinstance(datum, int | float):
                # A number given in-line supplies the single variate of the
                # distribution.  HS3 v0.3 section 2.4 leaves determining that
                # variate to the implementation, which must reject the
                # document where it cannot; pyhs3 never determines it.
                msg = (
                    f"Distribution '{dist_name}' is paired with the in-line "
                    f"value {datum}, but pyhs3 cannot determine the "
                    f"distribution's single variate. Pair it with point data "
                    f"whose 'axes' name the variate."
                )
                # The document's content, not an argument's type, is what
                # pyhs3 cannot evaluate, as for point data without axes.
                raise ValueError(msg)  # noqa: TRY004

            if entries is None:
                # HFDC: log_prob uses the Poisson-only term here; the
                # constraint terms are listed terms of their own.  Bin-count
                # distributions add their summed Poisson log-pmf.  Other
                # distributions paired with BinnedData raise: HS3 does not define the
                # likelihood of a continuous pdf evaluated on binned data
                # (bin centers vs bin integrals), and ROOT exports do not record
                # which convention the original fit used.  Native support is
                # tracked in https://github.com/scipp-atlas/pyhs3/issues/242
                # (spec: hep-statistics-serialization-standard issue #93,
                # export: root-project/root issue #22598).
                if dist_name in self._hfdc_log_poisson:
                    # Log-space Poisson term: sum of per-bin log-pmfs, finite even
                    # where the probability-space product underflows to 0.0.
                    if dist_name in self._hfdc_joint_channels:
                        joint_channels.append(self._hfdc_joint_channels[dist_name])
                    else:
                        terms.append(self._hfdc_log_poisson[dist_name])
                elif isinstance(datum, BinnedData) and isinstance(
                    dist := self._distribution_objects[dist_name],
                    BinCountsDistribution,
                ):
                    # A distribution of bin counts (HS3 v0.3 section 2.1.2):
                    # its log-density is the summed Poisson log-pmf of the
                    # counts it reads from this data.
                    dist.check_data_binning(datum)
                    terms.append(self.log_distributions[dist_name])
                elif isinstance(datum, BinnedData):
                    msg = (
                        f"Distribution '{dist_name}' is paired with binned data "
                        f"'{datum.name}', but HS3 does not define the likelihood "
                        f"of a distribution on binned data other than a "
                        f"HistFactory or bin-count distribution "
                        f"(see https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/93). "
                        f"Convert the binned data to unbinned data instead: "
                        f"entries = bin centres, weights = bin contents."
                    )
                    raise ValueError(msg)
                else:
                    # Only PointData remains: UnbinnedData always has entries, and
                    # PointData only has entries when axes name the variate.
                    msg = (
                        f"Distribution '{dist_name}' is paired with point data "
                        f"'{datum.name}', but pyhs3 cannot determine the "
                        f"distribution's single variate. Give the point data "
                        f"'axes' naming the variate."
                    )
                    raise ValueError(msg)
                continue

            # Resolve weight tensor once for this datum.
            weights = getattr(datum, "weights", None)
            weights_t: TensorVar | None = None
            if weights is not None:
                warnings.warn(
                    f"'{datum.name}' has per-event weights; weights are baked as "
                    f"pt.constant and cannot be changed without rebuilding the model.",
                    UserWarning,
                    stacklevel=2,
                )
                weights_arr = np.asarray(weights, dtype=np.float64)
                total_weight = float(np.sum(weights_arr))
                if not np.isfinite(total_weight) or np.isclose(total_weight, 0.0):
                    msg = (
                        f"'{datum.name}' has invalid total weight ({total_weight}); "
                        "sum of weights must be finite and non-zero."
                    )
                    raise ValueError(msg)
                # (N,) → (N, 1) so it broadcasts against (N, M) log_pdf.
                weights_t = pt.constant(weights_arr)[:, None]

            # Each distribution describes its own structured contributions
            # (per-event log-density, once-per-channel scalars) via
            # Distribution.log_prob_terms; the model owns the channel-dataset
            # pairing and applies event weights and sums over events.
            contrib = self._distribution_objects[dist_name].log_prob_terms(
                self.log_distributions,
                self._distribution_objects,
            )

            # Sum the per-event log-density over events.  Weighted:
            # Σᵢ wᵢ log f(xᵢ); unweighted: Σᵢ log f(xᵢ).  No /total_weight:
            # that would give an average NLL (wrong scale).  The weighted form
            # is the HS3 pairing table's (densities raised to the weights), see
            # https://hep-statistics-serialization-standard.github.io/chapters/2.4_likelihoods/#sec:likelihood-pairings
            if contrib.per_event:
                log_pdf: TensorVar = (
                    pt.add(*contrib.per_event)
                    if len(contrib.per_event) > 1
                    else contrib.per_event[0]
                )
                # Observables enter as (N, 1) views, so a density on an axis
                # of the data has an event axis 0 that is not length-1; a
                # batched parameter's (1, M) view only adds a length-1 one.
                if log_pdf.ndim == 0 or log_pdf.type.broadcastable[0]:
                    msg = (
                        f"Distribution '{dist_name}' depends on no axis of its "
                        f"data '{datum.name}', so it has no density per entry; "
                        f"HS3 matches the variates of a distribution to the "
                        f"axes of its data by name."
                    )
                    raise ValueError(msg)
                if weights_t is not None:
                    terms.append(pt.sum(weights_t * log_pdf, axis=0))
                else:
                    terms.append(pt.sum(log_pdf, axis=0))

            # Once-per-channel scalar terms (e.g. the -nu yield term of an
            # extended mixture).
            terms.extend(contrib.channel)

        if joint_channels:
            # One kernel for all the channels: each operation of their yields
            # appears once in the graph, whatever the channels' shapes, so
            # the C backend compiles it once rather than once per channel.
            terms.append(joint_log_likelihood(joint_channels, self._build_context))

        # Auxiliary distributions (constraint terms) are scalars: their names
        # take values from the parameter point or fixed axes, never from data
        # (see Workspace._check_aux_distributions_use_no_data).  They broadcast
        # onto the parameter-scan axis when non-scalar params are present.
        # Stack the existing log densities by type. The rewrite below can
        # then batch common operations all the way to their scalar inputs.
        stacks: dict[type[Distribution], list[TensorVar]] = {}
        for aux in self._likelihood.aux_distributions or []:
            name = aux if isinstance(aux, str) else aux.name
            dist = self._distribution_objects[name]
            term = self.log_distributions[name]
            self._register_workspace_auxdata_term(name, term)
            if dist.stackable(self._build_context):
                stacks.setdefault(type(dist), []).append(term)
            else:
                terms.append(term)
        for group in stacks.values():
            terms.append(group[0] if len(group) == 1 else pt.stack(group).sum())

        terms = [_drop_view_axis(term) for term in terms]
        joint = (
            terms[0] if len(terms) == 1 else cast(TensorVar, pt.add(*terms))  # pylint: disable=no-value-for-parameter
        )
        # Observables are (N, 1) columns so that they broadcast against
        # batched (1, M) parameters; with only scalar parameters the per-event
        # sums are therefore (1,).  A static length of 1 means there is no
        # batch axis, so the joint term becomes 0-d, as it is for likelihoods
        # without per-event terms.  A batch of M points keeps shape (M,).
        if joint.type.shape == (1,):
            joint = cast(TensorVar, pt.squeeze(joint, axis=0))
        # Distributions that share parameters build identical subgraphs (e.g.
        # mixture summands with the same shape); merge them here so that
        # PyTensor's rewriter does not have to.  The observed-count constants
        # and the global observables are kept apart from equal constants (a
        # sample with the same contents, say, or the many 0s and 1s of the
        # graph) so that compile_nll can replace them alone.
        return merge_duplicate_nodes(
            vectorize_stacks(joint),
            keep=[
                *self._observed_constants.values(),
                *(term.observable for term in self._auxdata_terms.values()),
            ],
        )

    def _register_workspace_auxdata_term(self, name: str, log_term: TensorVar) -> None:
        """Record the global observable of a workspace distribution used as a constraint."""
        assert self._build_context is not None
        self._register_auxdata_term(
            name, self._distribution_objects[name], self._build_context, log_term
        )

    def _try_bake_hfdc_observed(self, node_name: str) -> TensorVar | None:
        """Return a baked constant for an HFDC ``{name}_observed`` parameter, or None.

        When a likelihood pairs an HFDC distribution with a BinnedData object,
        the observed bin counts are baked in as compile-time constants so that
        they are invisible to ``explicit_graph_inputs`` and JAX transpilation.
        """
        if self._likelihood is None:
            return None
        datum = self._likelihood.binned_observed_inputs().get(node_name)
        if datum is None:
            return None
        constant = pt.constant(
            np.asarray(datum.contents, dtype=np.float64), name=node_name
        )
        # The input is named "{channel}_observed" (see binned_observed_inputs).
        self._observed_constants[node_name.removesuffix("_observed")] = constant
        return constant

    def _build_parameter_node(self, node_name: str) -> TensorVar:
        """Build a parameter node: baked constant (const=True or a fixed axis) or free variable.

        Domain bounds are not applied to a free variable; they reach the
        minimizer through :attr:`pyhs3.compiled.CompiledNLL.bounds`.
        """
        baked = self._try_bake_hfdc_observed(node_name)
        if baked is not None:
            return baked

        if node_name in self.context.categories:
            msg = (
                f"Cannot build a model with the categorical parameter '{node_name}': "
                f"categorical parameters are parsed and validated, but not supported "
                f"in a model."
            )
            raise NotImplementedError(msg)

        param_point = self.context.parameter_set.get(node_name)
        # A fixed axis of the domain makes a parameter const at its value
        # (HS3 v0.3 section 2.5), as does const=True in the parameter point.
        const_value = self.context.fixed.get(node_name)
        if const_value is None and param_point and param_point.const:
            const_value = float(param_point.value)
        if const_value is not None:
            # Bake as a compile-time constant so it is invisible to
            # explicit_graph_inputs and JAX transpilation.
            val = np.float64(const_value)
            self._warn_outside_domain(node_name, val, "has const=True with value")
            return pt.constant(val, name=node_name)

        # Free variable: a vector for observables and the parameters named in
        # vectorize (_check_vectorize keeps the two apart), a scalar otherwise.
        is_observable = self._is_observable(node_name)
        if not is_observable and node_name not in self.vectorize:
            return pt.scalar(node_name)

        tensor = pt.vector(node_name)
        # Cache the ExpandDims view used internally for broadcasting, but
        # return the leaf so model.parameters[name] is 1-D:
        #   observables → leaf[:, None] cached as (N, 1) view
        #   vectorize → leaf[None, :] cached as (1, M) view
        # Scalars have no axes and broadcast trivially — no reshaping needed.
        view: TensorVar = tensor[:, None] if is_observable else tensor[None, :]
        view.name = node_name  # propagate name through shape op for readability
        self._views[node_name] = view
        return tensor

    def _is_observable(self, name: str) -> bool:
        """Whether ``name`` is an observable: a data axis, or a name ending in ``_observed``."""
        return name.endswith("_observed") or name in self._observables

    def _check_vectorize(self) -> None:
        """Reject a name in :attr:`vectorize` that is not a free, non-observable parameter.

        Runs once the parameters of the model are known and before any
        expression is built, so a wrong name fails before a long build.
        A ``const`` parameter is a graph constant with no axis to batch
        over, and an observable is already a vector, on the event axis.

        Raises:
            ValueError: For the first such name, in sorted order.
        """
        for name in sorted(self.vectorize):
            reason = None
            if self._entity_types.get(name) != "parameter":
                reason = "not a parameter of the model"
            elif name in self.context.const:
                reason = (
                    "it is const, so the model bakes it into the graph as a constant"
                )
            elif self._is_observable(name):
                reason = "it is an observable, which is a vector on the event axis"
            if reason is not None:
                msg = f"Cannot vectorize {object_label('parameters', name)}: {reason}"
                raise ValueError(msg)

    def _warn_outside_domain(self, name: str, value: float, held: str) -> None:
        """Warn if a parameter baked in at ``value`` lies outside its domain.

        ``held`` says how it is baked in, e.g. ``"has const=True with value"``.
        """
        lower, upper = self.context.domain.get(name, (None, None))
        if (lower is not None and value < lower) or (
            upper is not None and value > upper
        ):
            warnings.warn(
                f"Parameter '{name}' {held}"
                f" {value} outside domain [{lower}, {upper}];"
                f" using the specified value as-is.",
                stacklevel=3,
            )

    def _build_constant_node(
        self, node_name: str, constants_map: dict[str, TensorVar]
    ) -> TensorVar:
        """Build a constant node from the pre-computed constants map."""
        return constants_map[node_name]

    def _build_function_node(
        self, node_name: str, functions: Functions, context: Context
    ) -> TensorVar:
        """Build a function node by evaluating its symbolic expression."""
        return functions[node_name].expression(context)

    def _build_distribution_node(
        self, node_name: str, distributions: Distributions, context: Context
    ) -> TensorVar:
        """Build a distribution node from its log-space expression.

        Only the log-space expression is built per node; the probability-
        space counterpart stored in ``self.distributions`` is always
        ``pt.exp()`` of it, so the two agree by construction (no separate
        probability-space graph to keep in sync, and identical free inputs
        for :meth:`pars`).

        HistFactory channels are assembled by
        :meth:`_build_histfactory_channel_node`; every other distribution by
        :meth:`_build_generic_distribution_node`.
        """
        dist = distributions[node_name]
        if isinstance(dist, HistFactoryDistChannel):
            return self._build_histfactory_channel_node(node_name, dist, context)
        return self._build_generic_distribution_node(node_name, dist, context)

    def _build_generic_distribution_node(
        self, node_name: str, dist: Distribution, context: Context
    ) -> TensorVar:
        """Build a non-HistFactory distribution node, sharing identical ones.

        A distribution equal to an already built one in every field but its
        name (same :meth:`~pyhs3.distributions.Distribution.structural_key`)
        builds the identical expression, so it reuses those tensors instead
        of building (and later merging) a second copy.  The shared tensors
        keep the first distribution's name.
        """
        # Two equal literal observations on separate constraints must still
        # be replaceable independently through auxdata_inputs.
        share = dist.share_identical_expressions and not (
            node_name in self._aux_names and dist.constants
        )
        key = dist.structural_key() if share else None
        if key is not None and key in self._shared_expressions:
            log_expr, full = self._shared_expressions[key]
            self.log_distributions[node_name] = log_expr
            return full
        log_expr = dist.log_expression(context)
        full = self._register_log_expression(node_name, log_expr)
        if key is not None:
            self._shared_expressions[key] = (log_expr, full)
        return full

    def _register_log_expression(
        self, node_name: str, log_expr: TensorVar
    ) -> TensorVar:
        """Record a distribution's log-space expression and return ``pt.exp`` of it."""
        self.log_distributions[node_name] = log_expr
        full = cast(TensorVar, pt.exp(log_expr))
        full.name = node_name  # Evaluable.expression sets the name
        return full

    def _build_histfactory_channel_node(
        self, node_name: str, dist: HistFactoryDistChannel, context: Context
    ) -> TensorVar:
        """Build a HistFactory channel node directly in log space.

        The summed Poisson log-pmf is stored in ``self.log_distributions``
        and ``self._hfdc_log_poisson``, and the channel's expected rates in
        ``self._hfdc_expected_rates`` for :meth:`expected_data`.
        """
        try:
            log_poisson = dist.log_likelihood(context)
            # Reuses the expected-rates subgraph log_likelihood just built.
            self._hfdc_expected_rates[node_name] = dist.expected_rates(context)
        finally:
            # The captured TensorVar owns everything this Model needs. Do not
            # leave the shared workspace channel retaining the Context (and
            # therefore the complete model graph).
            dist._clear_expression_cache()  # pylint: disable=protected-access
        self._hfdc_log_poisson[node_name] = log_poisson
        if dist.vectorisable(context):
            self._hfdc_joint_channels[node_name] = dist.model_copy(deep=True)
        return self._register_log_expression(node_name, log_poisson)

    def _register_auxdata_term(
        self, name: str, dist: Distribution, context: Context, log_term: TensorVar
    ) -> None:
        """Record the global observable of the constraint term ``log_term``.

        The global observable is the first of the distribution's
        :attr:`~pyhs3.distributions.SampleableDistribution.sampled_fields`
        that is a constant ``log_term`` depends on; for a Gaussian written as
        Gauss(alpha | nom_alpha, sigma), as ROOT does, that is its ``mean``.
        A term without one, or whose observable an earlier term already
        holds, is recorded as unsampleable.
        """
        if isinstance(dist, SampleableDistribution):
            graph = set(ancestors([log_term]))
            for field_name in dist.sampled_fields:
                tensor = dist.field_tensor(context, field_name)
                if not isinstance(tensor, TensorConstant) or tensor not in graph:
                    continue
                if any(
                    term.observable is tensor for term in self._auxdata_terms.values()
                ):
                    break
                self._auxdata_terms[name] = _AuxdataTerm(
                    dist, context, field_name, tensor
                )
                return
        self._unsampleable_auxdata_terms[name] = type(dist).__name__

    def _build_dependency_graph(
        self,
        functions: Functions,
        distributions: Distributions,
        progress: bool = True,
        batch_distributions: bool = True,
    ) -> None:
        """
        Build and evaluate dependency graph for functions and distributions.

        This method properly handles cross-references between functions, distributions,
        and parameters by building a complete dependency graph first, then evaluating
        in topological order.  Distribution families are planned only when
        ``batch_distributions`` is true.
        """
        graph, constants_map = build_dependency_graph(
            self.context.parameter_set, functions, distributions
        )

        likelihood_roots: list[str] = []
        if self._likelihood is not None:
            likelihood_roots = self._likelihood.distribution_names()

        # Batchable functions or distributions of one type that feed the same
        # root distribution become one family node, built by a single
        # batch_expressions / batch_log_expressions call, so the graph does not
        # grow with the number of such entities.  Families are scoped by root
        # (the likelihood's distributions, else every distribution) so that one
        # distribution's pdf only evaluates its own channel's family.
        # Without batch_distributions, only functions are offered to the planner.
        families = {
            family.name: family
            for family in plan_families(
                graph,
                [*functions, *(distributions if batch_distributions else [])],
                likelihood_roots or [dist.name for dist in distributions],
            )
        }
        functions_by_name = {function.name: function for function in functions}
        family_outputs: dict[str, TensorVar] = {}

        sorted_nodes = graph.topological_sort()
        # A likelihood-rooted model only needs the distributions that
        # participate in that likelihood and their transitive dependencies.
        # The complete structural graph is still built first so dependency
        # resolution and cycle detection retain their existing behavior.
        # Legacy models without a likelihood continue to build every node.
        if self._likelihood is not None:
            # Workspace construction resolves and validates all likelihood
            # references. Direct Model construction may intentionally leave
            # string references unresolved, however; preserve its historical
            # behavior by pruning from roots that actually exist in the graph.
            resolved_roots = [name for name in likelihood_roots if name in graph]
            active_nodes = graph.ancestor_closure(resolved_roots)
            sorted_nodes = [idx for idx in sorted_nodes if idx in active_nodes]

        for node_idx in sorted_nodes:
            if graph[node_idx]["type"] != "family":
                self._entity_types[graph[node_idx]["name"]] = graph[node_idx]["type"]
        self._check_vectorize()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}", style="cyan"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            expand=True,
            transient=True,
            disable=not progress,
        ) as progress_bar:
            task = progress_bar.add_task(
                "Building expressions...", total=len(sorted_nodes)
            )

            # A single long-lived context is grown incrementally as nodes are
            # built.  Topological order guarantees every dependency is already
            # present before a node that uses it is built, so there is no need
            # to reconstruct (and re-validate) a fresh merged context per node.
            context = Context(
                parameters={},
                observables=self._observables,
                views=self._views,
                normalization_ranges=self._normalization_ranges,
            )

            for node_idx in sorted_nodes:
                node_data = graph[node_idx]
                node_type: Literal[
                    "parameter",
                    "constant",
                    "function",
                    "distribution",
                    "modifier",
                    "family",
                ] = node_data["type"]
                node_name = node_data["name"]

                max_name_length = 60
                display_name = (
                    node_name[: max_name_length - 3] + "..."
                    if len(node_name) > max_name_length
                    else node_name
                )
                progress_bar.update(
                    task,
                    description=f"Building {node_type:<12}: {display_name:<{max_name_length}}",
                )

                if node_type == "parameter":
                    built = self._build_parameter_node(node_name)
                    self.parameters[node_name] = built
                    # Vector parameters register a broadcasting view in
                    # self._views during the build; propagate it so later
                    # nodes resolve context[node_name] to the view.
                    if node_name in self._views:
                        context.add_view(node_name, self._views[node_name])
                elif node_type == "constant":
                    built = self._build_constant_node(node_name, constants_map)
                    self.parameters[node_name] = built
                elif node_type == "family":
                    # Builds every member; each member node below picks up
                    # its own expression.  A family is not itself a value, so
                    # it is not added to the context.
                    family = families[node_name]
                    family_outputs.update(
                        self._build_function_family(family, context, functions_by_name)
                        if issubclass(family.kind, BatchableFunction)
                        else self._build_distribution_family(
                            family, context, self._distribution_objects
                        )
                    )
                    progress_bar.advance(task)
                    continue
                elif node_type == "modifier":
                    # A modifier node only carries its parameters' edges in
                    # the graph; its HistFactory prediction builds the
                    # modifier's expression, so nothing reads one built here.
                    progress_bar.advance(task)
                    continue
                elif node_type == "function":
                    family_built = family_outputs.pop(node_name, None)
                    built = (
                        self._build_function_node(node_name, functions, context)
                        if family_built is None
                        else family_built
                    )
                    self.functions[node_name] = built
                    # A function standing in for a density (e.g. a mixture
                    # summand) is read in log space via context.log_density(),
                    # whether it was built on its own or by a family.
                    log_built = functions_by_name[node_name].log_density_expression(
                        context
                    )
                    if log_built is not None:
                        context.add_log_density(node_name, log_built)
                else:  # node_type == "distribution"
                    # A family member's log-space expression is already
                    # recorded by _build_distribution_family.
                    family_built = family_outputs.pop(node_name, None)
                    built = (
                        self._build_distribution_node(
                            node_name, self._distribution_objects, context
                        )
                        if family_built is None
                        else family_built
                    )
                    self.distributions[node_name] = built
                    # Composite distributions built later read their
                    # components in log space via context.log_density().
                    context.add_log_density(
                        node_name, self.log_distributions[node_name]
                    )

                # Make the freshly built node available to later nodes (any
                # broadcasting view was propagated above for parameter nodes).
                context.add_parameter(node_name, built)

                progress_bar.advance(task)

        self._build_context = context

    @staticmethod
    def _check_family_outputs(
        family: Family, outputs: Mapping[str, TensorVar], members: Sequence[str]
    ) -> None:
        """Raise if a family's batch call left out any of ``members``."""
        missing = [name for name in members if name not in outputs]
        if missing:
            msg = (
                f"{family.kind.__name__} family returned no expression for "
                f"{missing}; it must return one per member."
            )
            raise RuntimeError(msg)

    def _build_function_family(
        self,
        family: Family,
        context: Context,
        functions_by_name: Mapping[str, Function],
    ) -> dict[str, TensorVar]:
        """Build a function family with one ``batch_expressions`` call."""
        outputs = cast(type[BatchableFunction], family.kind).batch_expressions(
            [cast(BatchableFunction, functions_by_name[n]) for n in family.members],
            context,
            functions_by_name,
        )
        self._check_family_outputs(family, outputs, family.members)
        for name in family.members:
            # Named like Evaluable.expression names its result.
            outputs[name].name = name
        return {name: outputs[name] for name in family.members}

    def _build_distribution_family(
        self, family: Family, context: Context, distributions: Distributions
    ) -> dict[str, TensorVar]:
        """Build a distribution family with one ``batch_log_expressions`` call.

        Structural sharing applies as in :meth:`_build_generic_distribution_node`:
        a member identical to an already built distribution, or to an earlier
        member, reuses that distribution's tensors (and name) instead of
        becoming another row of the batch.  Records each member's log-space
        expression and returns the probability-space ones (``pt.exp`` of it).
        """
        built: dict[str, TensorVar] = {}
        first_with_key: dict[str, str] = {}
        aliases: dict[str, str] = {}
        rows: list[BatchableDistribution] = []
        keys: dict[str, str | None] = {}
        for name in family.members:
            dist = cast(BatchableDistribution, distributions[name])
            key = dist.structural_key() if dist.share_identical_expressions else None
            keys[name] = key
            if key is not None and key in self._shared_expressions:
                log_expr, built[name] = self._shared_expressions[key]
                self.log_distributions[name] = log_expr
            elif key is not None and key in first_with_key:
                aliases[name] = first_with_key[key]
            else:
                if key is not None:
                    first_with_key[key] = name
                rows.append(dist)
        if rows:
            outputs = cast(
                type[BatchableDistribution], family.kind
            ).batch_log_expressions(rows, context)
            self._check_family_outputs(family, outputs, [d.name for d in rows])
            for dist in rows:
                log_expr = outputs[dist.name]
                log_expr.name = dist.name
                built[dist.name] = self._register_log_expression(dist.name, log_expr)
                key = keys[dist.name]
                if key is not None:
                    self._shared_expressions[key] = (log_expr, built[dist.name])
        for name, first in aliases.items():
            self.log_distributions[name] = self.log_distributions[first]
            built[name] = built[first]
        return built

    def _compile_expression(
        self,
        name: str,
        expression: TensorVar,
        compiled_functions: dict[str, Callable[..., npt.NDArray[np.float64]]],
        fn_name: str,
    ) -> Callable[..., npt.NDArray[np.float64]]:
        """
        Get or create a compiled PyTensor function for a single expression.

        Shared by :meth:`_get_compiled_function` and
        :meth:`_get_compiled_log_function`, which differ only in which
        expression (probability-space ``self.distributions[name]`` or
        log-space ``self.log_distributions[name]``) they compile and which
        function cache they populate.

        The probability-space expression is always ``pt.exp()`` of the
        log-space one (see :meth:`_build_distribution_node`), so the two
        graphs share identical free inputs by construction.
        ``self._compiled_inputs``/``self._compiled_input_names`` are therefore
        a single cache shared by both compile paths, populated by whichever
        one compiles first; the second path validates (rather than
        recomputes) the ordering against that shared cache.

        Args:
            name (str): Key into ``compiled_functions`` and the shared input caches.
            expression: The distribution expression to compile.
            compiled_functions: Cache of compiled functions to read and populate
                (``self._compiled_functions`` or ``self._compiled_log_functions``).
            fn_name (str): Name to give the compiled PyTensor function.

        Returns:
            Callable: Compiled PyTensor function.

        Raises:
            RuntimeError: If this expression's free inputs do not match the
                already-cached ordering from the other compile path -- this
                would violate the pt.exp()-derivation invariant above.
        """
        if name not in compiled_functions:
            inputs = [
                var
                for var in explicit_graph_inputs([expression])
                if var.name is not None
            ]
            input_names = [var.name for var in inputs if var.name is not None]

            if name in self._compiled_input_names:
                cached_names = self._compiled_input_names[name]
                if input_names != cached_names:
                    msg = (
                        f"pdf/logpdf input mismatch for distribution '{name}': "
                        f"{input_names} vs already-cached {cached_names}. "
                        "The probability- and log-space expressions are expected "
                        "to share identical free inputs by construction."
                    )
                    raise RuntimeError(msg)
            else:
                # Cache the inputs list (and their names) for consistent ordering
                # so pars() and _reorder_params() don't rebuild the name list per
                # evaluation, and so the other compile path can validate against it.
                self._compiled_inputs[name] = cast(list[TensorVar], inputs)
                self._compiled_input_names[name] = input_names

            compiled_functions[name] = cast(
                Callable[..., npt.NDArray[np.float64]],
                function(
                    inputs=inputs,
                    outputs=expression,
                    mode=self.mode,
                    on_unused_input="ignore",
                    name=fn_name,
                    trust_input=True,
                ),
            )
        return compiled_functions[name]

    def _get_compiled_function(
        self, name: str
    ) -> Callable[..., npt.NDArray[np.float64]]:
        """
        Get or create a compiled PyTensor function for the specified distribution.

        The distribution expression already includes both the main likelihood
        and extended likelihood terms, so no additional combination is needed.

        Args:
            name (str): Name of the distribution.

        Returns:
            Callable: Compiled PyTensor function.
        """
        return self._compile_expression(
            name,
            self.distributions[name],
            self._compiled_functions,
            name,
        )

    def _get_compiled_log_function(
        self, name: str
    ) -> Callable[..., npt.NDArray[np.float64]]:
        """
        Get or create a compiled PyTensor function for a distribution's log-PDF.

        Mirrors :meth:`_get_compiled_function` but compiles the log-space
        expression (``self.log_distributions[name]``) instead of the
        probability-space one.  Evaluating in log space keeps
        ``log(prod(exp(...)))`` collapsed so it does not underflow to ``-inf``
        for HistFactory channels with many bins or large expected counts.

        Args:
            name (str): Name of the distribution.

        Returns:
            Callable: Compiled PyTensor function returning the log-PDF.
        """
        return self._compile_expression(
            name,
            self.log_distributions[name],
            self._compiled_log_functions,
            f"log_{name}",
        )

    def pdf_unsafe(
        self,
        name: str,
        **parametervalues: float | list[float] | npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the PDF with automatic type conversion (convenience method).

        This method automatically converts parameter values to numpy arrays before
        evaluation and, unlike :meth:`pdf`, does not check that each array has
        the dimensionality of its compiled input.  An array passed for a scalar
        parameter is then not rejected: the default C backend reads only its
        first element.  Use this for convenience in testing or interactive use.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter (floats, lists, or arrays).

        Returns:
            npt.NDArray[np.float64]: The evaluated PDF value.

        See Also:
            :meth:`pdf`: Type-safe version requiring numpy arrays
            :meth:`logpdf_unsafe`: Log PDF with automatic type conversion

        Example:
            >>> model.pdf_unsafe("gauss", x=1.5, mu=0.0, sigma=1.0)  # floats ok, also for a vector input  # doctest: +SKIP
            >>> model.pdf_unsafe("gauss", x=[1.5], mu=0.0, sigma=1.0)  # lists ok  # doctest: +SKIP
        """
        # Convert all parameter values to numpy arrays
        converted_params = {
            key: ensure_array(value) for key, value in parametervalues.items()
        }
        func = self._get_compiled_function(name)
        return func(
            *self._promote_inputs(name, self._reorder_params(name, converted_params))
        )

    def pdf(
        self, name: str, **parametervalues: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the probability density function of the specified distribution.

        This method requires all parameter values to be numpy arrays with dtype float64.
        For automatic type conversion, use :meth:`pdf_unsafe` instead.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter as numpy arrays.

        Returns:
            npt.NDArray[np.float64]: The evaluated PDF value.

        Raises:
            TypeError: If any parameter value is not a numpy array of the
                compiled input's dtype (float64).
            ValueError: If an array's dimensionality differs from its
                compiled input's (e.g. a vector passed for a scalar parameter).

        See Also:
            :meth:`pdf_unsafe`: Convenience version with automatic type conversion
            :meth:`logpdf`: Log PDF with strict type checking

        Example:
            >>> import numpy as np
            >>> model.pdf("gauss", x=np.array(1.5), mu=np.array(0.0), sigma=np.array(1.0))  # doctest: +SKIP
        """
        # Use compiled function for better performance
        func = self._get_compiled_function(name)
        positional_values = self._reorder_params(name, parametervalues)
        self._check_inputs(name, positional_values)
        return func(*positional_values)

    def logpdf_unsafe(
        self,
        name: str,
        **parametervalues: float | list[float] | npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the log PDF with automatic type conversion (convenience method).

        This method automatically converts parameter values to numpy arrays before
        evaluation and, unlike :meth:`logpdf`, does not check that each array
        has the dimensionality of its compiled input.  An array passed for a
        scalar parameter is then not rejected: the default C backend reads only
        its first element.  Use this for convenience in testing or interactive
        use.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter (floats, lists, or arrays).

        Returns:
            npt.NDArray[np.float64]: The log of the PDF.

        See Also:
            :meth:`logpdf`: Type-safe version requiring numpy arrays
            :meth:`pdf_unsafe`: PDF with automatic type conversion

        Example:
            >>> model.logpdf_unsafe("gauss", x=1.5, mu=0.0, sigma=1.0)  # floats ok  # doctest: +SKIP
        """
        # Convert all parameter values to numpy arrays
        converted_params = {
            key: ensure_array(value) for key, value in parametervalues.items()
        }
        func = self._get_compiled_log_function(name)
        return func(
            *self._promote_inputs(name, self._reorder_params(name, converted_params))
        )

    def logpdf(
        self, name: str, **parametervalues: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        Evaluates the natural logarithm of the PDF.

        This method requires all parameter values to be numpy arrays with dtype float64.
        For automatic type conversion, use :meth:`logpdf_unsafe` instead.

        The logarithm is evaluated in log space via a compiled log-PDF function
        (``log(prod(exp(...)))`` stays collapsed), so the result remains finite
        for HistFactory channels where the probability-space ``pdf`` underflows
        to ``0.0``.

        Args:
            name (str): Name of the distribution to evaluate.
            **parametervalues: Values for each parameter as numpy arrays.

        Returns:
            npt.NDArray[np.float64]: The log of the PDF.

        Raises:
            TypeError: If any parameter value is not a numpy array of the
                compiled input's dtype (float64).
            ValueError: If an array's dimensionality differs from its
                compiled input's (e.g. a vector passed for a scalar parameter).

        See Also:
            :meth:`logpdf_unsafe`: Convenience version with automatic type conversion
            :meth:`pdf`: PDF with strict type checking

        Example:
            >>> import numpy as np
            >>> model.logpdf("gauss", x=np.array(1.5), mu=np.array(0.0), sigma=np.array(1.0))  # doctest: +SKIP
        """
        func = self._get_compiled_log_function(name)
        positional_values = self._reorder_params(name, parametervalues)
        self._check_inputs(name, positional_values)
        return func(*positional_values)

    def pars(self, name: str) -> list[str]:
        """
        Get the ordered list of input parameter names for a distribution.

        This method returns the parameter names in the exact order expected
        by the compiled PDF function. Since the probability- and log-space
        expressions for a distribution share identical free inputs by
        construction (:meth:`pdf` evaluates ``pt.exp()`` of exactly what
        :meth:`logpdf` evaluates), this same ordering is valid for both
        :meth:`pdf` and :meth:`logpdf`.

        Args:
            name: Distribution name

        Returns:
            List of parameter names in the order expected by pdf() and logpdf()

        Example:
            >>> model.pars("model_singlechannel") # doctest: +SKIP
            ['uncorr_bkguncrt_1', 'uncorr_bkguncrt_0', 'model_singlechannel_observed', 'mu', 'Lumi']
        """
        if name not in self._compiled_input_names:
            # Trigger compilation to populate the shared cache.
            self._get_compiled_function(name)
        return self._compiled_input_names[name]

    def parsort(self, name: str, names: list[str]) -> list[int]:
        """
        Similar to numpy's argsort, returns the indices that would sort the parameters.

        Args:
            name: Distribution name
            names: Parameter names to sort

        Returns:
            List of indices that would sort the parameters

        Example:
            >>> model.parsort("model_singlechannel", ["mu", "Lumi", "uncorr_bkguncrt_0", "uncorr_bkguncrt_1", "model_singlechannel_observed"]) # doctest: +SKIP
            [3, 2, 4, 0, 1]

        """
        return [names.index(par) for par in self.pars(name)]

    def _check_inputs(self, name: str, values: Sequence[object]) -> None:
        """Raise if an argument is not an array of its compiled input's dtype and ndim.

        The compiled functions skip PyTensor's input validation
        (``trust_input=True``): the C backend reads only the first element of
        an array passed for a scalar input instead of raising, and rejects
        other types with messages that do not name the parameter.

        Args:
            name: Distribution name; its function must already be compiled.
            values: Parameter values in the order of :meth:`pars`.

        Raises:
            TypeError: If an argument is not a numpy array of the input's dtype.
            ValueError: If an array's dimensionality differs from the input's.
        """
        for var, value in zip(self._compiled_inputs[name], values, strict=True):
            if not isinstance(value, np.ndarray) or value.dtype != var.dtype:
                got = (
                    f"{value.dtype} array"
                    if isinstance(value, np.ndarray)
                    else type(value).__name__
                )
                msg = (
                    f"Parameter '{var.name}' of '{name}' expects a numpy array of "
                    f"dtype {var.dtype}, got {got}; use np.asarray(value, "
                    f"dtype=np.{var.dtype}) or the _unsafe variant."
                )
                raise TypeError(msg)
            if value.ndim != var.ndim:
                msg = (
                    f"Parameter '{var.name}' of '{name}' expects a "
                    f"{var.ndim}-dimensional array, got shape {value.shape}."
                )
                raise ValueError(msg)

    def _promote_inputs(
        self, name: str, values: Sequence[npt.NDArray[np.float64]]
    ) -> list[npt.NDArray[np.float64]]:
        """Give each array at least the dimensionality of its compiled input.

        The compiled functions skip PyTensor's input validation
        (``trust_input=True``), and the C backend reads an array with fewer
        dimensions than its input past the end of its buffer, which can crash
        the interpreter (e.g. a float for a vector observable). Leading
        length-1 axes are added, so a value of shape ``s`` for a ``k``-dimensional
        input becomes shape ``(1,) * (k - len(s)) + s``; a float for a vector
        input becomes shape ``(1,)``. Arrays with as many or more dimensions are
        passed unchanged.

        Args:
            name: Distribution name; its function must already be compiled.
            values: Parameter values in the order of :meth:`pars`.

        Returns:
            The values, each with at least its input's number of dimensions.
        """
        return [
            value.reshape((1,) * (var.ndim - value.ndim) + value.shape)
            if value.ndim < var.ndim
            else value
            for var, value in zip(self._compiled_inputs[name], values, strict=True)
        ]

    def _reorder_params(
        self,
        name: str,
        params: Mapping[str, npt.NDArray[np.float64]],
    ) -> list[npt.NDArray[np.float64]]:
        """
        Reorder parameters to match the expected input order for a distribution.

        Used by both :meth:`pdf` and :meth:`logpdf`: :meth:`pars` returns the
        same ordering for either compiled function.

        Args:
            name: Distribution name
            params: Dictionary of parameter values (numpy arrays)

        Returns:
            List of values in the correct order for the compiled function
        """
        input_order = self.pars(name)
        return [params[param_name] for param_name in input_order]

    def visualize_graph(
        self,
        name: str,
        fmt: str = "svg",
        outfile: str | None = None,
        path: str | None = None,
        *,
        op_params: OpParamMode | Mapping[str, OpParamMode] = DEFAULT_OP_PARAMS,
        show_id: bool = False,
        show_dtype: bool = False,
        show_shape: bool = False,
        const_arrays: ConstArrayMode = "elide",
        const_array_threshold: int = 8,
    ) -> str:
        """
        Visualize the computation graph for a distribution.

        The defaults favor a figure that's readable at a glance over one that
        exposes every implementation detail: dtype/shape annotations and
        toposort-index ids are hidden, single-input broadcasting plumbing ops
        (``ExpandDims``, ``DimShuffle``) are spliced out of the drawing, and
        constant arrays larger than ``const_array_threshold`` collapse to a
        ``const[shape]`` placeholder. Pass the corresponding kwarg to bring any
        of that detail back.

        Args:
            name (str): Distribution name.
            fmt (str): Output format ('svg', 'png', 'pdf'). Defaults to 'svg'.
            outfile (str | None): Output filename. If None, uses '{name}_graph.{fmt}'.
            path (str | None): Directory path for output. If None, uses current working directory.
            op_params: Per-op-name display mode, or one mode applied to every
                op. ``"orig"`` keeps the op's full label (e.g. ``Sum{axis=0}``);
                ``"none"`` drops the parameter block (``Sum``); ``"elide"``
                removes the node from the drawing entirely, rewiring its
                consumers to its own (sole) input - only sound for
                single-input ops. Op names absent from a mapping default to
                ``"orig"``. Defaults to eliding ``ExpandDims``/``DimShuffle``
                only.
            show_id: Append each op's toposort index to its label
                (e.g. ``Add id=9``). Defaults to ``False``.
            show_dtype: Keep the dtype portion of PyTensor's type annotations
                (e.g. ``Matrix(float32)``). Defaults to ``False``.
            show_shape: Keep the shape portion of PyTensor's type annotations
                (e.g. ``Matrix(shape=(1, 1))``). Defaults to ``False``.
            const_arrays: How to render constant arrays larger than
                ``const_array_threshold`` elements. ``"orig"`` leaves
                pydotprint's own (possibly mid-token-truncated) value dump
                untouched; ``"truncate"`` shows a deliberate
                ``[v0, v1, v2, ...] (shape)`` preview; ``"elide"`` collapses
                it to ``const[shape]``. Defaults to ``"elide"``.
            const_array_threshold: Element count above which ``const_arrays``
                applies. Defaults to 8.

        Returns:
            str: Path to the generated visualization file.

        Raises:
            ImportError: If pydot is not installed.
        """
        if name not in self.distributions:
            msg = f"Distribution '{name}' not found in model"
            raise ValueError(msg)

        dist = self.distributions[name]

        if outfile is not None:
            filename = outfile
        else:
            base_filename = f"{name}_graph.{fmt}"
            if path is not None:
                filename = str(Path(path) / base_filename)
            else:
                filename = base_filename

        return render_graph(
            dist,
            filename,
            fmt,
            op_params=op_params,
            show_id=show_id,
            show_dtype=show_dtype,
            show_shape=show_shape,
            const_arrays=const_arrays,
            const_array_threshold=const_array_threshold,
        )

    def __repr__(self) -> str:
        """Provide a concise overview of the model structure."""
        param_names = list(self.parameters.keys())
        dist_names = list(self.distributions.keys())
        func_names = list(self.functions.keys())

        param_display = ", ".join(param_names[:5]) + (
            "..." if len(param_names) > 5 else ""
        )
        dist_display = ", ".join(dist_names[:3]) + (
            "..." if len(dist_names) > 3 else ""
        )
        func_display = ", ".join(func_names[:3]) + (
            "..." if len(func_names) > 3 else ""
        )

        mode_status = self.mode

        return f"""Model(
    mode: {mode_status}
    parameters: {len(param_names)} ({param_display})
    distributions: {len(dist_names)} ({dist_display})
    functions: {len(func_names)} ({func_display})
)"""

    def entity_type(self, name: str) -> EntityType:
        """
        Get the kind of entity a name refers to.

        Args:
            name (str): Name of a distribution, function, parameter, constant,
                or HistFactory modifier in the model.

        Returns:
            EntityType: One of ``"distribution"``, ``"function"``,
            ``"parameter"``, ``"constant"``, or ``"modifier"``.

        Raises:
            ValueError: If the model has no entity with this name.

        Examples:
            >>> import pyhs3
            >>> ws = pyhs3.Workspace(
            ...     metadata={"hs3_version": "0.3"},
            ...     distributions=[
            ...         {
            ...             "name": "gauss",
            ...             "type": "gaussian_dist",
            ...             "x": "x",
            ...             "mean": "mu",
            ...             "sigma": 1.0,
            ...         }
            ...     ],
            ...     parameter_points=[
            ...         {
            ...             "name": "default_values",
            ...             "parameters": [
            ...                 {"name": "x", "value": 0.0},
            ...                 {"name": "mu", "value": 0.0},
            ...             ],
            ...         }
            ...     ],
            ...     domains=[{"name": "dom", "type": "product_domain", "axes": []}],
            ... )
            >>> model = ws.model(domain="dom", progress=False)
            >>> model.entity_type("gauss")
            'distribution'
            >>> model.entity_type("mu")
            'parameter'
        """
        try:
            return self._entity_types[name]
        except KeyError:
            msg = f"Entity '{name}' not found in model"
            raise ValueError(msg) from None

    def graph_summary(self, name: str) -> str:
        """
        Get a summary of the computation graph structure.

        Args:
            name (str): Distribution name.

        Returns:
            str: Summary of the graph structure.
        """
        if name not in self.distributions:
            msg = f"Distribution '{name}' not found in model"
            raise ValueError(msg)

        dist = self.distributions[name]
        inputs = list(explicit_graph_inputs([dist]))

        # Count different types of operations
        applies = list(applys_between(inputs, [dist]))

        op_types: dict[str, int] = {}
        for apply in applies:
            op_name = type(apply.op).__name__
            op_types[op_name] = op_types.get(op_name, 0) + 1

        compile_info = f"\n    Mode: {self.mode}\n    Compiled: {'Yes' if name in self._compiled_functions else 'No'}"

        return f"""Distribution '{name}':
    Input variables: {len(inputs)}
    Graph operations: {len(applies)}
    Operation types: {dict(sorted(op_types.items()))}{compile_info}
"""

"""
Construction of the PyTensor graph of a :class:`~pyhs3.Model`.

:class:`GraphBuilder` turns a model's parameters, functions and
distributions into PyTensor expressions, in the topological order of their
dependency graph (see :mod:`pyhs3.networks`), and returns them as a
:class:`BuiltGraph`.  The graph's leaves are the parameter tensors: a free
parameter is a symbolic input, a ``const`` one a constant.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytensor.tensor as pt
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

from pyhs3.context import Context
from pyhs3.distributions import (
    Distribution,
    Distributions,
    HistFactoryDistChannel,
)
from pyhs3.distributions.batching import BatchableDistribution
from pyhs3.exceptions import WorkspaceValidationError, object_label
from pyhs3.functions import Functions
from pyhs3.functions.core import BatchableFunction, Function
from pyhs3.networks import DependencyGraph, Family, plan_families
from pyhs3.parameter_context import ParameterContext
from pyhs3.typing.aliases import EntityType, TensorVar
from pyhs3.typing.annotations import ref_name

if TYPE_CHECKING:
    from pyhs3.likelihoods import Likelihood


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


@dataclass(frozen=True)
class BuiltGraph:
    """The PyTensor graph :meth:`GraphBuilder.build` returns, keyed by name.

    Attributes:
        distribution_objects: Every distribution of the graph, the
            distributions the workspace's distributions hold as internal
            nodes (the factors of an ``array_dist``) included.
        observables: Each observable's (lower, upper) bounds as float64
            constants.
        parameters: Each parameter's tensor: a free parameter's symbolic
            input, or a ``const`` one's constant.
        functions: Each function's expression.
        distributions: Each distribution's probability-space expression,
            ``pt.exp`` of its entry of ``log_distributions``.
        log_distributions: Each distribution's log-space expression.
        entity_types: The entity type of every name of the graph, family
            nodes left out.
        hfdc_log_poisson: Each HistFactory channel's summed per-bin Poisson
            log-pmf.
        hfdc_joint_channels: A copy of each HistFactory channel one joint
            kernel can hold.
        hfdc_expected_rates: Each HistFactory channel's expected bin
            counts, shape ``(B,)``.
        observed_constants: The constant holding the observed bin counts,
            shape ``(B,)``, of each channel paired with binned data.
        context: The context the graph was built in.
    """

    distribution_objects: Distributions
    observables: dict[str, tuple[TensorVar, TensorVar]]
    parameters: dict[str, TensorVar]
    functions: dict[str, TensorVar]
    distributions: dict[str, TensorVar]
    log_distributions: dict[str, TensorVar]
    entity_types: dict[str, EntityType]
    hfdc_log_poisson: dict[str, TensorVar]
    hfdc_joint_channels: dict[str, HistFactoryDistChannel]
    hfdc_expected_rates: dict[str, TensorVar]
    observed_constants: dict[str, TensorConstant[Any]]
    context: Context


class GraphBuilder:
    """Build the PyTensor graph of a model's parameters, functions and distributions.

    :meth:`build` builds the graph; a builder builds it once.

    Raises:
        ValueError: From :meth:`build`, if ``vectorize`` names a ``const``
            parameter, an observable, or a name that is not a parameter of
            the model.
        WorkspaceValidationError: From :meth:`build`, if the likelihood
            names a distribution that is not a distribution of the model.
    """

    def __init__(
        self,
        *,
        context: ParameterContext,
        distributions: Distributions,
        functions: Functions,
        dependency_graph: DependencyGraph,
        observables: Mapping[str, tuple[float, float]],
        normalization_ranges: Mapping[str, tuple[float, float]],
        likelihood: Likelihood | None,
        vectorize: frozenset[str],
        batch_distributions: bool,
    ):
        """Hold the inputs of the graph and the state its build shares.

        The arguments are those of :class:`pyhs3.Model` of the same names;
        ``observables`` and ``normalization_ranges`` hold plain (lower,
        upper) bounds.  ``dependency_graph`` is the graph of ``functions``
        and ``distributions`` (:func:`~pyhs3.networks.build_dependency_graph`).
        """
        self.context = context
        self.vectorize = vectorize
        self._batch_distributions = batch_distributions
        self._observables = _constant_bounds(observables)
        self._normalization_ranges = _constant_bounds(normalization_ranges)
        self._dependency_graph = dependency_graph
        # Store original distribution objects, with the distributions they
        # hold as internal nodes of the dependency graph (the factors of an
        # array_dist), so that every distribution node is found by name.
        self._distribution_objects = Distributions(
            [
                entity
                for entity in dependency_graph.entities.values()
                if isinstance(entity, Distribution)
            ]
        )
        self._workspace_distributions = distributions
        self._function_objects = functions  # Store original function objects
        self.parameters: dict[str, TensorVar] = {}
        self.functions: dict[str, TensorVar] = {}
        self.distributions: dict[str, TensorVar] = {}
        # Log-space distribution expressions (dist.log_expression(context)), the
        # only expression built per distribution node.  self.distributions is
        # always pt.exp() of the corresponding entry here (see
        # _build_distribution_node).  logpdf and log_prob use these to
        # evaluate in log space so that log(prod(exp(...))) stays collapsed
        # and does not underflow to -inf.
        self.log_distributions: dict[str, TensorVar] = {}
        self._likelihood = likelihood
        auxiliary = likelihood.aux_distributions if likelihood is not None else None
        self._aux_names = {ref_name(aux) for aux in auxiliary or []}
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
        # The context the graph was built in; constraint distributions of the
        # workspace evaluate their sampling parameters in it.
        self._build_context: Context | None = None
        # Expected Poisson mean of every bin of each HFDC channel, shape (B,)
        # per channel, keyed by channel name; what expected_data() evaluates.
        self._hfdc_expected_rates: dict[str, TensorVar] = {}
        # (log-space, probability-space) expressions of each distinct
        # distribution, keyed by Distribution.structural_key(), so that
        # distributions identical apart from their name are built once.
        self._shared_expressions: dict[str, tuple[TensorVar, TensorVar]] = {}

    def build(self, progress: bool = True) -> BuiltGraph:
        """Build the graph, showing a progress bar if ``progress``."""
        self._build_dependency_graph(
            self._function_objects,
            self._workspace_distributions,
            progress,
            self._batch_distributions,
        )
        assert self._build_context is not None
        return BuiltGraph(
            distribution_objects=self._distribution_objects,
            observables=self._observables,
            parameters=self.parameters,
            functions=self.functions,
            distributions=self.distributions,
            log_distributions=self.log_distributions,
            entity_types=self._entity_types,
            hfdc_log_poisson=self._hfdc_log_poisson,
            hfdc_joint_channels=self._hfdc_joint_channels,
            hfdc_expected_rates=self._hfdc_expected_rates,
            observed_constants=self._observed_constants,
            context=self._build_context,
        )

    def _try_bake_binned_observed(self, node_name: str) -> TensorVar | None:
        """Return a baked constant for a ``{name}_observed`` input, or None.

        When a likelihood pairs a distribution that reads its observed bin
        counts from ``{name}_observed`` (a HistFactory channel or a
        :class:`~pyhs3.distributions.BinCountsDistribution`) with a
        BinnedData object, the observed bin counts are baked in as
        compile-time constants so that they are invisible to
        ``explicit_graph_inputs`` and JAX transpilation.  Returns None for
        any other name.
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
        baked = self._try_bake_binned_observed(node_name)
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
            self.context.warn_outside_domain(
                node_name, val, "has const=True with value", stacklevel=2
            )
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
        and parameters through the dependency graph, evaluating in topological
        order.  Distribution families are planned only when
        ``batch_distributions`` is true.
        """
        self._dependency_graph.check_parameter_points(self.context.parameter_set)

        # A likelihood-rooted model only needs the distributions that
        # participate in that likelihood and their transitive dependencies,
        # so families are planned on, and the build walks, a copy of the
        # graph pruned to them.  Models without a likelihood build every node.
        # Pruning first leaves the families as they are: a family is keyed by
        # the first root that depends on its members, and every path from a
        # member to a root stays in the pruned graph.
        likelihood_roots: list[str] = []
        if self._likelihood is not None:
            likelihood_roots = self._likelihood.distribution_names()
            self._check_likelihood_roots(likelihood_roots)
            graph = self._dependency_graph.pruned(likelihood_roots)
        else:
            graph = self._dependency_graph.pruned()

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

        for node_idx in sorted_nodes:
            if graph[node_idx]["type"] != "family":
                self._entity_types[graph[node_idx]["name"]] = graph[node_idx]["type"]
        # The parameters of the pruned graph are those the model uses.
        self._dependency_graph.check_references_defined(
            (name for name, kind in self._entity_types.items() if kind == "parameter"),
            self.context.defined.union(self._observables, self._normalization_ranges),
        )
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
                    built = self._dependency_graph.constants[node_name]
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
                        functions[node_name].expression(context)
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

    def _check_likelihood_roots(self, likelihood_roots: Sequence[str]) -> None:
        """Reject a likelihood distribution that is not a distribution of the model.

        Workspace construction resolves the likelihood's references and
        reports the same message; a :class:`pyhs3.Model` built directly from
        a :class:`~pyhs3.likelihoods.Likelihood` reaches here unchecked, and
        pruning the graph to the roots it has would silently drop the term.

        Raises:
            WorkspaceValidationError: For the first name that is not a
                distribution of the model.
        """
        assert self._likelihood is not None
        for name in likelihood_roots:
            if name not in self._distribution_objects:
                msg = (
                    f"{object_label('likelihoods', self._likelihood.name)}: "
                    f"references unknown distribution '{name}'"
                )
                raise WorkspaceValidationError(msg)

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

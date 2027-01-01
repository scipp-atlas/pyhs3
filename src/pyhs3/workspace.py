# pylint: disable=too-many-lines
from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    ValidationError,
    field_validator,
    model_validator,
)
from pytensor.configdefaults import config

from pyhs3.analyses import Analyses, Analysis
from pyhs3.axes import CategoricalAxis
from pyhs3.base import Evaluable, HasInternalNodes, ResolutionModel
from pyhs3.collections import DOCUMENT_HS3_VERSION, NamedCollection, T
from pyhs3.data import CombinedData, Data, DataType, Datum
from pyhs3.distributions import (
    ArrayDist,
    BinCountsExtendedDist,
    CombinedDist,
    DecayDist,
    Distribution,
    Distributions,
    HistFactoryDistChannel,
    MixtureModel,
    RateExtendedDist,
)
from pyhs3.distributions.composite import ReferencedNames, pairs_of
from pyhs3.distributions.histfactory import HistFactoryPrediction
from pyhs3.domains import Domain, Domains, DomainType, ProductDomain
from pyhs3.exceptions import (
    MissingInitialValueError,
    UnknownParameterOfInterestError,
    UnlistedParameterError,
    WorkspaceValidationError,
    named_validation_error,
    object_label,
)
from pyhs3.functions import Function, Functions, IntegralFunction
from pyhs3.identifiers import check_identifier
from pyhs3.likelihoods import Likelihood, Likelihoods
from pyhs3.metadata import Metadata, declared_hs3_version
from pyhs3.model import Model
from pyhs3.model.core import DEFAULT_MODE
from pyhs3.networks import build_dependency_graph
from pyhs3.parameter_context import ParameterContext
from pyhs3.parameter_points import ParameterPoints, ParameterSet

log = logging.getLogger(__name__)


def _listed_names(collection: NamedCollection[Any] | None) -> str:
    """The names in *collection*, comma-separated, or ``none``, for an error message."""
    names = [item.name for item in collection or [] if item.name is not None]
    return ", ".join(names) or "none"


class Workspace(BaseModel):
    """
    Workspace for managing HS3 model specifications.

    A workspace contains parameter points, distributions, domains, and functions
    that define a probabilistic model. It provides methods to construct Model
    objects with specific parameter values and domain constraints.

    Attributes:
        metadata: Required metadata containing HS3 version and optional attribution
        distributions: List of distribution configurations
        functions: List of function configurations
        domains: List of domain configurations
        parameter_points: List of parameter point configurations
        data: Data specifications for observations
        likelihoods: Likelihood specifications mapping distributions to data
        analyses: Analysis configurations for automated analyses
        misc: Arbitrary user-created information
        parameter_collection (ParameterPoints): Named parameter sets.
        distribution_set (Distributions): Available distributions.
        domain_collection (Domains): Domain constraints for parameters.
        function_set (Functions): Available functions for parameter computation.

    HS3 Reference:
        See :external+hs3:ref:`HS3 file format specification <hs3.file-format>` for the complete workspace structure.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Required field
    metadata: Metadata

    # Optional fields using discriminated unions
    distributions: Distributions | None = Field(
        default_factory=lambda: Distributions([])
    )
    functions: Functions | None = Field(default_factory=lambda: Functions([]))
    domains: Domains | None = Field(default_factory=lambda: Domains([]))
    parameter_points: ParameterPoints | None = Field(
        default_factory=lambda: ParameterPoints([])
    )
    data: Data | None = Field(default_factory=lambda: Data([]))
    likelihoods: Likelihoods | None = Field(default_factory=lambda: Likelihoods([]))
    analyses: Analyses | None = Field(default_factory=lambda: Analyses([]))
    misc: dict[str, Any] | None = Field(default_factory=dict)

    @field_validator("distributions", "functions")
    @classmethod
    def _require_identifier_names(
        cls, collection: Distributions | Functions | None
    ) -> Distributions | Functions | None:
        """Require the names of the document's distributions and functions to be identifiers.

        Generic expressions can refer to them (HS3 v0.3, "Identifiers",
        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/1_introduction.md).
        The rule applies to the names the document defines, not to internal
        nodes such as the factors of an ``array_dist``.
        """
        for item in collection or []:
            check_identifier(item.name)
        return collection

    @model_validator(mode="wrap")
    @classmethod
    def _bind_hs3_version(
        cls, data: Any, handler: ModelWrapValidatorHandler[Workspace]
    ) -> Workspace:
        """Validate the document with its HS3 version in force.

        Each component checks its type against the version as pydantic builds
        it (:class:`~pyhs3.collections.HS3Item`). The version is read from
        the input before the metadata is validated, so only a supported
        version string is set; otherwise the metadata fails validation.
        Resetting the token restores the version of an enclosing workspace.
        Each error names the objects it is about
        (:func:`~pyhs3.exceptions.named_validation_error`).
        """
        metadata = (
            data.get("metadata")
            if isinstance(data, Mapping)
            else getattr(data, "metadata", None)
        )
        token = DOCUMENT_HS3_VERSION.set(declared_hs3_version(metadata))
        try:
            return handler(data)
        except ValidationError as exc:
            raise named_validation_error(exc, data) from None
        finally:
            DOCUMENT_HS3_VERSION.reset(token)

    def model_post_init(self, __context: Any, /) -> None:
        """Check the global namespace, then resolve foreign key references on the workspace's own copies."""
        self._check_global_namespace()
        self._own_rebound_objects()
        self._resolve_foreign_keys()

    def _own_rebound_objects(self) -> None:
        """Replace the objects resolution rebinds with copies the workspace owns.

        Resolution assigns objects to the fields of likelihoods and analyses,
        sets the target of each component of a combined distribution or
        data set, and sets the resolution models of a decay distribution or a
        mixture model. The objects passed in can belong to the caller or to
        another workspace, so the workspace resolves copies and loading,
        failed or not, leaves the caller's objects as they were. A shallow
        copy is enough for a likelihood, an analysis, a decay distribution or
        a mixture model: resolution assigns new values to their fields and
        never changes a list in place, and an analysis names its likelihood,
        which resolves to the workspace's copy. An integral function's domain
        is rebound too, and a shallow copy of the integral is enough for the
        same reason. Nothing else is rebound, so nothing else is copied.
        """

        def own(item: Any) -> Any:
            if isinstance(item, CombinedDist | CombinedData):
                return item.model_copy(
                    update={"components": [c.model_copy() for c in item.components]}
                )
            if isinstance(
                item,
                Likelihood | Analysis | DecayDist | MixtureModel | IntegralFunction,
            ):
                return item.model_copy()
            return item

        if self.distributions is not None:
            self.distributions = Distributions([own(d) for d in self.distributions])
        if self.data is not None:
            self.data = Data([own(d) for d in self.data])
        if self.functions is not None:
            self.functions = Functions([own(f) for f in self.functions])
        if self.likelihoods is not None:
            self.likelihoods = Likelihoods([own(lk) for lk in self.likelihoods])
        if self.analyses is not None:
            self.analyses = Analyses([own(an) for an in self.analyses])

    def _check_global_namespace(self) -> None:
        """Require every name the document defines to be defined once.

        HS3 v0.3
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/1_introduction.md,
        "Global namespace"): the names of distributions, functions, data,
        likelihoods, parameters, variables, domains and parameter points "form
        a single namespace and must be unique within an HS3 document". Only
        the definition of an object introduces a name. The document has no
        definition of a parameter or variable other than the continuous or
        fixed domain axes that list it, so a name listed in several domains is
        one parameter. Parameter point entries, analyses, data axes and
        categorical domain axes introduce no name.

        Raises:
            WorkspaceValidationError: naming each clash and its definitions.
        """
        # name -> [label of each definition, as object_label gives it]
        definitions: dict[str, list[str]] = {}
        # The likelihoods and parameter points have no type.
        typed: list[tuple[str, Iterable[Any]]] = [
            ("distributions", self.distributions or []),
            ("functions", self.functions or []),
            ("data", self.data or []),
            ("domains", self.domains or []),
        ]
        untyped: list[tuple[str, Iterable[Any]]] = [
            ("likelihoods", self.likelihoods or []),
            ("parameter_points", self.parameter_points or []),
        ]
        for collection, items in typed:
            for item in items:
                definitions.setdefault(item.name, []).append(
                    object_label(collection, item.name, item.type)
                )
        for collection, items in untyped:
            for item in items:
                definitions.setdefault(item.name, []).append(
                    object_label(collection, item.name)
                )
        # parameter or variable -> the domains listing it
        listed: dict[str, list[str]] = {}
        for domain in self.domains or []:
            for axis in domain.axes:
                if not isinstance(axis, CategoricalAxis):
                    listed.setdefault(axis.name, []).append(
                        object_label("domains", domain.name, domain.type)
                    )
        for name, domains in listed.items():
            definitions.setdefault(name, []).append(
                f"parameter or variable '{name}' (axis of {', '.join(domains)})"
            )

        clashes = [
            f"'{name}' is defined {len(where)} times: as {' and as '.join(where)}"
            for name, where in definitions.items()
            if len(where) > 1
        ]
        if clashes:
            msg = (
                "Workspace violates the HS3 global namespace, in which every "
                "name must be unique:\n" + "\n".join(f"  - {c}" for c in clashes)
            )
            raise WorkspaceValidationError(msg)

    def _resolve_foreign_keys(self) -> None:
        """Resolve string references to actual objects with referential integrity checking."""
        errors: list[str] = []

        # Resolve Likelihood fields first (analyses reference likelihoods)
        resolved: list[Likelihood] = []
        for likelihood in self.likelihoods or []:
            count = len(errors)
            self._resolve_likelihood_fields(likelihood, errors)
            if len(errors) == count:
                resolved.append(likelihood)

        self._resolve_integral_domains(errors)

        # Resolve the components of the combined distributions and data sets,
        # check them and the arrays, then the pairs of each resolved
        # likelihood, with its combined and array distributions replaced by
        # their factors
        count = len(errors)
        self._resolve_combined_components(errors)
        self._resolve_resolution_models(errors)
        # One list of components for the whole pass: collecting it reads the
        # internal nodes of every distribution that holds some.
        components = self._components()
        self._check_underlying_distributions_unshared(components, errors)
        referenced_names = self._reference_walk(components)
        try:
            self._validate_selection_columns()
            for dist in self.distributions or []:
                if isinstance(dist, ArrayDist):
                    dist.check_parameter_dependencies(referenced_names)
        except ValueError as exc:
            errors.append(str(exc))
        factorable: list[Likelihood] = []
        # id of each listed likelihood -> whether it factors; its errors are
        # reported already when it does not
        factors_by_id: dict[int, bool] = {
            id(likelihood): False for likelihood in self.likelihoods or []
        }
        if len(errors) == count:
            for likelihood in resolved:
                try:
                    factored = self._factor_likelihood(likelihood, referenced_names)
                    factored.validate_unique_axis_names(self)
                    self._check_aux_distributions_use_no_data(
                        factored, referenced_names
                    )
                except (TypeError, ValueError) as exc:
                    errors.append(str(exc))
                else:
                    factorable.append(likelihood)
                    factors_by_id[id(likelihood)] = True

        # Validate the constraints the HistFactory modifiers name, counted
        # on the likelihoods whose pairings are valid
        try:
            self._validate_histfactory_constraints(factorable, referenced_names)
        except ValueError as exc:
            errors.append(str(exc))

        # Resolve Analysis fields
        if self.analyses is not None:
            for analysis in self.analyses:
                self._resolve_analysis(analysis, factors_by_id, errors)

        if errors:
            msg = "Workspace has unresolved references:\n" + "\n".join(
                f"  - {e}" for e in errors
            )
            raise WorkspaceValidationError(msg)

    def _resolve_integral_domains(self, errors: list[str]) -> None:
        """Resolve the domain each integral function names to the workspace's domain."""
        for func in self.functions or []:
            if isinstance(func, IntegralFunction) and func.domain is not None:
                resolved = self._resolve_fk_list(
                    [func.domain],
                    self.domains or Domains([]),
                    object_label("functions", func.name, func.type),
                    "domain",
                    errors,
                )
                if resolved:
                    func.domain = resolved[0]

    def _resolve_analysis(
        self,
        analysis: Analysis,
        factors_by_id: dict[int, bool],
        errors: list[str],
    ) -> None:
        """Resolve the fields of an analysis and check the data ranges of its likelihood.

        The likelihood, one the workspace lists, is checked when it factors,
        as ``factors_by_id`` records.
        """
        count = len(errors)
        self._resolve_analysis_fields(analysis, errors)
        if len(errors) > count:
            return
        likelihood = cast(Likelihood, analysis.likelihood)
        if factors_by_id[id(likelihood)]:
            errors.extend(analysis.data_domain_range_errors(likelihood))

    def _resolve_fk_list(
        self,
        refs: Iterable[Any],
        collection: Distributions | Data | Domains,
        parent_label: str,
        entity_label: str,
        errors: list[str],
    ) -> list[Any]:
        """Resolve the references in a list against a named collection, by name.

        A reference given as an object resolves by its name too, so the result
        holds this workspace's objects even when the object came from another
        workspace; names are unique across the document (HS3 v0.3, "Global
        namespace"). Numbers given in-line in a likelihood's data are values,
        not references, and are kept.
        """
        resolved: list[Any] = []
        for ref in refs:
            if isinstance(ref, int | float):
                resolved.append(ref)
                continue
            name = ref if isinstance(ref, str) else ref.name
            obj = collection.get(name)
            if obj is None:
                errors.append(
                    f"{parent_label}: references unknown {entity_label} '{name}'"
                )
            else:
                resolved.append(obj)
        return resolved

    def _validate_histfactory_constraints(
        self, likelihoods: list[Likelihood], referenced_names: ReferencedNames
    ) -> None:
        """Check the constraints the HistFactory modifiers name.

        HS3 v0.3
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md):
        ``constraints`` "names one or more distributions defined in the
        top-level component ``distributions``", and "Modifiers that share a
        parameter [...] must name the same constraint term". A modifier
        without ``constraints`` names none for each of its parameters. Every
        likelihood containing the HistFactory model must have each named
        constraint "contribute a factor exactly once"; ``likelihoods`` are
        the likelihoods of the workspace whose pairings are valid
        (:meth:`_factor_likelihood`), and ``referenced_names`` walks the
        workspace (:meth:`_reference_walk`).

        Raises:
            ValueError: For a constraint that is no distribution of the
                workspace or is a ``histfactory_dist``, modifiers naming
                different constraints for one parameter, or a likelihood
                listing a named constraint other than exactly once.
        """
        distributions = self.distributions or Distributions()
        # parameter -> (constraint, modifier description) of its first use
        first_use: dict[str, tuple[str | None, str]] = {}
        # prediction name -> {constraint: description of the modifier naming it}
        named: dict[str, dict[str, str]] = {}
        for prediction in [*(self.functions or []), *distributions]:
            if not isinstance(prediction, HistFactoryPrediction):
                continue
            named[prediction.name] = {}
            channel = object_label(
                "functions" if isinstance(prediction, Function) else "distributions",
                prediction.name,
                prediction.type,
            )
            for sample_index, sample in enumerate(prediction.samples):
                for modifier_index, modifier in enumerate(sample.modifiers):
                    where = " > ".join(
                        [
                            channel,
                            object_label("samples", sample.name, index=sample_index),
                            object_label(
                                "modifiers",
                                modifier.name,
                                modifier.type,
                                index=modifier_index,
                                parameters=modifier.parameters,
                            ),
                        ]
                    )
                    constraints = modifier.constraints or [None] * len(
                        modifier.parameters
                    )
                    for parameter, constraint in zip(
                        modifier.parameters, constraints, strict=True
                    ):
                        if constraint is not None:
                            self._check_constraint_target(
                                distributions, constraint, where
                            )
                            named[prediction.name].setdefault(constraint, where)
                        first, first_where = first_use.setdefault(
                            parameter, (constraint, where)
                        )
                        if first != constraint:
                            msg = (
                                f"Parameter '{parameter}' is constrained by "
                                f"{first!r} in {first_where} but by "
                                f"{constraint!r} in {where}; modifiers sharing a "
                                "parameter must name the same constraint"
                            )
                            raise ValueError(msg)
        for likelihood in likelihoods:
            self._check_constraints_listed_once(likelihood, named, referenced_names)

    def _reference_walk(
        self, components: list[Evaluable] | None = None
    ) -> ReferencedNames:
        """:meth:`_referenced_names` over the components of the workspace as it is.

        Builds the map from name to component once, for every walk of one
        operation, such as a validation pass. The map holds the functions,
        the distributions, and the distributions a component holds as
        internal nodes, such as the factors of an ``array_dist``. The
        workspace can be edited in place, so an operation builds its own
        walk and does not keep it. A pass that collected the components
        already (:meth:`_components`) passes them in.
        """
        if components is None:
            components = self._components()
        by_name = {component.name: component for component in components}
        return partial(self._referenced_names, by_name)

    def _components(self) -> list[Evaluable]:
        """The functions, the distributions, and the distributions they hold as internal nodes."""
        distributions = self.distributions or Distributions()
        return [
            *(self.functions or []),
            *distributions,
            *(
                node
                for dist in distributions
                if isinstance(dist, HasInternalNodes)
                for node in dist.get_internal_nodes()
                if isinstance(node, Distribution)
            ),
        ]

    def _check_underlying_distributions_unshared(
        self, components: list[Evaluable], errors: list[str]
    ) -> None:
        """Require each extended distribution to be the only reference to its underlying distribution.

        HS3 v0.3, Poisson point process
        (https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#dist:poisson-point-process):
        for a ``rate_extended_dist``, "The underlying distribution must not
        be referred to from other components of the statistical model." HS3
        v0.3, Bin-count distribution
        (https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#dist:bin-counts)
        states the same of a ``bincounts_extended_dist``. A
        function or distribution refers to it through one of its fields, a
        likelihood by listing it in ``distributions`` or
        ``aux_distributions``. ``components`` are those of
        :meth:`_components`.
        """
        for dist in self.distributions or []:
            if not isinstance(dist, (RateExtendedDist, BinCountsExtendedDist)):
                continue
            referrers = [
                object_label(
                    "functions" if isinstance(component, Function) else "distributions",
                    component.name,
                    component.type,
                )
                for component in components
                if component is not dist and dist.dist in component.parameters
            ]
            referrers += [
                object_label("likelihoods", likelihood.name)
                for likelihood in self.likelihoods or []
                if dist.dist in likelihood.distribution_names()
            ]
            if referrers:
                errors.append(
                    f"{object_label('distributions', dist.name, dist.type)}: its "
                    f"underlying distribution '{dist.dist}' is also referred to "
                    f"by {', '.join(referrers)}; HS3 requires that no other "
                    "component refers to the underlying distribution of a "
                    f"{dist.type}"
                )

    @staticmethod
    def _referenced_names(
        components: Mapping[str, Evaluable], roots: Iterable[str]
    ) -> list[str]:
        """Names ``roots`` refer to, directly or through ``components``, roots included.

        Returns the names in the order of a depth-first walk, each once.
        """
        seen: dict[str, None] = {}
        pending = list(roots)
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen[name] = None
            if name in components:
                pending.extend(components[name].parameters)
        return list(seen)

    def _check_constraints_listed_once(
        self,
        likelihood: Likelihood,
        named: dict[str, dict[str, str]],
        referenced_names: ReferencedNames,
    ) -> None:
        """Require each constraint the likelihood's HistFactory models name once.

        A constraint counts by its own name, once for each time the
        likelihood contributes it (:meth:`_contributed_names`): a channel
        or constraint under a key of a combined distribution counts when the
        key has a sub-data set, and not otherwise (HS3 v0.3, section 2.1.2:
        such a key "contributes no factor"). A factor that a constraint
        shares with another distribution does not count for it. The
        likelihood contains a HistFactory model when one of the
        distributions it contributes is a ``histfactory_dist`` or depends,
        directly or through other functions, on a ``histfactory`` function.
        """
        distributions = self.distributions or Distributions()
        contributed = self._contributed_names(likelihood)
        counts = Counter(contributed)
        # A combined distribution paired with data contains only the
        # components its data selects, which are among the contributed
        # names; the walk does not pass through the others.
        roots = (
            contributed
            if likelihood.data is None
            else [
                name
                for name in contributed
                if not isinstance(distributions[name], CombinedDist)
            ]
        )
        for name in referenced_names(roots):
            for constraint, where in named.get(name, {}).items():
                count = counts[constraint]
                if count == 1:
                    continue
                if count == 0:
                    msg = (
                        f"{object_label('likelihoods', likelihood.name)}: does not "
                        f"list the constraint '{constraint}' that {where} "
                        "names in its distributions or aux_distributions"
                    )
                else:
                    msg = (
                        f"{object_label('likelihoods', likelihood.name)}: lists the "
                        f"constraint '{constraint}' that {where} names {count} "
                        "times in its distributions and aux_distributions"
                    )
                msg += "; HS3 requires each named constraint to contribute exactly once"
                raise ValueError(msg)

    @staticmethod
    def _contributed_names(likelihood: Likelihood) -> list[str]:
        """Names of the distributions the likelihood contributes, once per contribution.

        Each distribution the likelihood lists counts by its name. A
        combined distribution paired with data also contributes, once per
        listing, each component it reaches through a key with a sub-data
        set, recursively: the components
        :meth:`~pyhs3.distributions.CombinedDist.expand` enters.
        """
        names = likelihood.distribution_names()
        if likelihood.data is not None:
            for dist, datum in zip(
                cast(list[Distribution], likelihood.distributions),
                cast(list[Datum | float], likelihood.data),
                strict=True,
            ):
                if isinstance(dist, CombinedDist):
                    # (component name, sub-data set name) -> its pairs
                    memo: dict[tuple[str, str], list[tuple[Distribution, Datum]]] = {}
                    dist.expand(datum, memo)
                    names.extend(dict.fromkeys(name for name, _ in memo))
        return names

    def _check_aux_distributions_use_no_data(
        self, likelihood: Likelihood, referenced_names: ReferencedNames
    ) -> None:
        """Require the auxiliary distributions to refer to no axis of the data.

        HS3 v0.3
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md):
        "Every name it refers to, including the name in its variate
        component [...], takes its value from a fixed axis of the domains in
        use or from the parameter point in use."

        Raises:
            ValueError: For an auxiliary distribution that refers, directly or
                through other components, to an axis of the likelihood's data.
        """
        axes = {
            name
            for datum in likelihood.data or []
            if not isinstance(datum, str | int | float)
            for name in datum.axis_values()
        }
        for aux in likelihood.aux_distributions or []:
            aux_name = aux if isinstance(aux, str) else aux.name
            # The factors of an array_dist are no top-level distributions, so
            # the walk starts from what each refers to.
            roots = [aux] if isinstance(aux, str) else sorted(aux.parameters)
            used = [name for name in referenced_names(roots) if name in axes]
            if used:
                msg = (
                    f"{object_label('likelihoods', likelihood.name)}: aux "
                    f"distribution '{aux_name}' "
                    f"refers to {', '.join(repr(name) for name in used)}, an axis "
                    "of the likelihood's data; the names of an aux distribution "
                    "take their values from the domains or the parameter point, "
                    "not from data"
                )
                raise ValueError(msg)

    def _resolve_combined_components(self, errors: list[str]) -> None:
        """Resolve the components of the combined distributions and data sets."""
        distributions = self.distributions or Distributions()
        data = self.data or Data([])
        for item in [*distributions, *data]:
            if isinstance(item, CombinedDist):
                for component in item.components:
                    for target in self._resolve_fk_list(
                        [component.dist],
                        distributions,
                        object_label("distributions", item.name, item.type),
                        "distribution",
                        errors,
                    ):
                        component.resolve(target)
            elif isinstance(item, CombinedData):
                for sub in item.components:
                    for target in self._resolve_fk_list(
                        [sub.dataset],
                        data,
                        object_label("data", item.name, item.type),
                        "data",
                        errors,
                    ):
                        sub.resolve(target)

    def _resolve_resolution_models(self, errors: list[str]) -> None:
        """Resolve the resolution models of the mixture models and decay distributions.

        HS3 v0.3, Decay distribution: ``resolutionModel`` is the "name of the
        resolution model", a function or distribution of the document that is
        a :class:`~pyhs3.base.ResolutionModel`. A mixture model whose
        summands are all resolution models is one itself; one with another
        summand is a weighted sum of densities and has nothing to resolve.
        """
        candidates: list[Evaluable] = [
            *(self.functions or []),
            *(self.distributions or []),
        ]
        models = {
            item.name: item for item in candidates if isinstance(item, ResolutionModel)
        }
        for dist in self.distributions or []:
            if isinstance(dist, MixtureModel):
                # A mixture copied from another workspace carries that
                # workspace's targets; resolve or clear them against this one.
                dist.resolve(
                    [models[name] for name in dist.summands]
                    if all(name in models for name in dist.summands)
                    else None
                )
        for dist in self.distributions or []:
            if not isinstance(dist, DecayDist):
                continue
            target = models.get(dist.resolutionModel)
            if target is None:
                errors.append(
                    f"{object_label('distributions', dist.name, dist.type)}: names "
                    f"'{dist.resolutionModel}' as "
                    "its resolution model, which is no resolution model of the "
                    "workspace"
                )
                continue
            dist.resolve(target)

    def _validate_selection_columns(self) -> None:
        """Check the columns and keys of the combined distributions and data sets.

        HS3 v0.3, Selection keys
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.5_domains.md):
        each column is a categorical axis that "must be declared in a domain
        of the document; if several domains declare an axis of the same
        name, their categories must agree", and "key[i] must be one of the
        categories of the axis named in position i".

        Raises:
            ValueError: For domains disagreeing on a categorical axis, a
                column no domain declares, or a label outside its column's
                categories.
        """
        # column -> (domain, categories) of its first declaration
        categories: dict[str, tuple[str, list[str]]] = {}
        for domain in self.domains or []:
            for axis in domain.axes:
                if not isinstance(axis, CategoricalAxis):
                    continue
                first, labels = categories.setdefault(
                    axis.name, (domain.name, axis.categories)
                )
                if labels != axis.categories:
                    msg = (
                        f"{object_label('domains', domain.name, domain.type)}: "
                        f"declares the categorical axis '{axis.name}' with "
                        f"categories other than domains['{first}'] gives it"
                    )
                    raise ValueError(msg)

        selections = [
            (object_label("distributions", item.name, item.type), item)
            for item in self.distributions or []
            if isinstance(item, CombinedDist)
        ] + [
            (object_label("data", item.name, item.type), item)
            for item in self.data or []
            if isinstance(item, CombinedData)
        ]
        for owner, item in selections:
            for column in item.columns:
                if column not in categories:
                    msg = (
                        f"{owner}: the column '{column}' is declared by no "
                        "categorical axis in the domains"
                    )
                    raise ValueError(msg)
            for component in item.components:
                for label, column in zip(component.key, item.columns, strict=True):
                    allowed = categories[column][1]
                    if label not in allowed:
                        msg = (
                            f"{owner}: in the key {component.key}, '{label}' is "
                            f"not one of the categories {allowed} of '{column}'"
                        )
                        raise ValueError(msg)

    def _factor_likelihood(
        self, likelihood: Likelihood, referenced_names: ReferencedNames | None = None
    ) -> Likelihood:
        """The likelihood with its combined and array distributions replaced by their factors.

        HS3 v0.3, Composition of factors
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):
        a combined distribution paired with a combined data set becomes the
        pairs of its factors with their sub-data sets, identical ones once
        (:meth:`~pyhs3.distributions.CombinedDist.factor_pairs`); an array
        distribution becomes its factors, each paired with the array's data.
        Union composition applies within a listed distribution, not across
        the terms of the likelihood (section 2.4), so a term listed twice
        still enters twice. Every other pair, and every other aux
        distribution, is kept as it is. ``referenced_names`` walks the
        workspace (:meth:`_reference_walk`); without it, the call builds its
        own walk.

        Raises:
            TypeError: For a combined_dist listed in ``aux_distributions``,
                or a pairing of combined and other data or distributions.
            ValueError: For a pairing the combined distribution rejects.
        """
        aux: list[Distribution] = []
        for dist in cast(list[Distribution], likelihood.aux_distributions or []):
            if isinstance(dist, CombinedDist):
                msg = (
                    f"{object_label('likelihoods', likelihood.name)}: "
                    f"{object_label('distributions', dist.name, dist.type)} is listed "
                    "in aux_distributions, but a combined_dist is "
                    "evaluated only paired with combined data"
                )
                raise TypeError(msg)
            aux.extend(dist.factors if isinstance(dist, ArrayDist) else [dist])
        if referenced_names is None:
            referenced_names = self._reference_walk()
        update: dict[str, Any] = {
            "aux_distributions": None if likelihood.aux_distributions is None else aux
        }
        if likelihood.data is not None:
            pairs: list[tuple[Distribution, Datum | float]] = []
            for dist, datum in zip(
                cast(list[Distribution], likelihood.distributions),
                cast(list[Datum | float], likelihood.data),
                strict=True,
            ):
                if isinstance(dist, CombinedDist):
                    pairs.extend(dist.factor_pairs(datum, referenced_names))
                else:
                    pairs.extend(pairs_of(dist, datum))
            update["distributions"] = [dist for dist, _ in pairs]
            update["data"] = [datum for _, datum in pairs]
        return likelihood.model_copy(update=update)

    @staticmethod
    def _check_constraint_target(
        distributions: Distributions, constraint: str, where: str
    ) -> None:
        """Require ``constraint`` to name a distribution that is not a channel."""
        target = distributions.get(constraint)
        if target is None:
            msg = f"{where}: names unknown constraint distribution '{constraint}'"
            raise ValueError(msg)
        if isinstance(target, HistFactoryDistChannel):
            msg = (
                f"{where}: constraint '{constraint}' is a "
                "histfactory_dist, not a constraint term"
            )
            # A reference error, collected with the other ValueErrors of
            # _resolve_foreign_keys.
            raise ValueError(msg)  # noqa: TRY004

    def _resolve_likelihood_fields(
        self, likelihood: Likelihood, errors: list[str]
    ) -> None:
        """Resolve foreign key fields on a Likelihood."""
        # Resolve distributions into plain lists: a term listed twice enters
        # the likelihood twice (HS3 v0.3, section 2.4).
        if self.distributions is not None:
            likelihood.distributions = self._resolve_fk_list(
                likelihood.distributions,
                self.distributions,
                object_label("likelihoods", likelihood.name),
                "distribution",
                errors,
            )

            if likelihood.aux_distributions is not None:
                likelihood.aux_distributions = self._resolve_fk_list(
                    likelihood.aux_distributions,
                    self.distributions,
                    object_label("likelihoods", likelihood.name),
                    "aux_distribution",
                    errors,
                )
        else:
            errors.append(
                f"{object_label('likelihoods', likelihood.name)}: references unknown "
                "distributions"
            )

        # Resolve data; a pure model (data null) has none, and numbers given
        # in-line stay numbers.
        if likelihood.data is None:
            return
        if self.data is not None:
            likelihood.data = cast(
                list[DataType | float],
                self._resolve_fk_list(
                    likelihood.data,
                    self.data,
                    object_label("likelihoods", likelihood.name),
                    "data",
                    errors,
                ),
            )
        else:
            errors.append(
                f"{object_label('likelihoods', likelihood.name)}: references unknown data"
            )

    def _resolve_analysis_fields(self, analysis: Analysis, errors: list[str]) -> None:
        """Resolve foreign key fields on an Analysis."""
        # Resolve likelihood: HS3 v0.3, section 2.7, "name as reference to a
        # likelihood defined in the top-level component likelihoods". A
        # likelihood given as an object resolves by its name, as the other
        # references do (_resolve_fk_list).
        name = (
            analysis.likelihood
            if isinstance(analysis.likelihood, str)
            else analysis.likelihood.name
        )
        lk = self.likelihoods.get(name) if self.likelihoods is not None else None
        if lk is None:
            listed = (
                "the likelihoods "
                + ", ".join(f"'{likelihood.name}'" for likelihood in self.likelihoods)
                if self.likelihoods
                else "no likelihoods"
            )
            errors.append(
                f"{object_label('analyses', analysis.name)}: references unknown likelihood "
                f"'{name}'; the workspace lists {listed}"
            )
        else:
            analysis.likelihood = lk

        # Resolve domains
        if self.domains is not None:
            resolved = self._resolve_fk_list(
                analysis.domains,
                self.domains,
                object_label("analyses", analysis.name),
                "domain",
                errors,
            )
            analysis.domains = Domains(cast(list[DomainType], resolved))
            errors.extend(analysis.domain_conflict_errors())
            if analysis.init is not None and self.parameter_points is not None:
                init = self.parameter_points.get(analysis.init)
                # An unknown init is reported when the analysis's model is built.
                if init is not None:
                    errors.extend(analysis.categorical_value_errors(init))
        else:
            errors.append(
                f"{object_label('analyses', analysis.name)}: references unknown domains"
            )

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        verbose: bool = False,
    ) -> Workspace:
        """
        Load workspace from a JSON file.

        Args:
            path: Path to the JSON file containing the HS3 specification
            verbose: If True, show all errors. If False, show first 20 and summarize rest.

        Returns:
            Workspace: The loaded workspace instance

        Raises:
            WorkspaceValidationError: If the file is not a valid workspace.
                The pydantic error it summarizes is not chained to it; how
                much of the traceback to show is left to the caller.
        """
        path_obj = Path(path)
        with path_obj.open("r", encoding="utf-8") as f:
            spec_dict = json.load(f)

        try:
            return cls(**spec_dict)
        except ValidationError as e:
            error_summary = cls.format_validation_error(e, path, verbose)
            raise WorkspaceValidationError(error_summary) from None

    @classmethod
    def format_validation_error(
        cls,
        validation_error: ValidationError,
        path: str | os.PathLike[str],
        verbose: bool,
    ) -> str:
        """
        Format a ValidationError into a readable error summary.

        Args:
            validation_error: The ValidationError to format
            path: Path to the file that caused the error
            verbose: If True, show all errors. If False, show first 20 and summarize rest.

        Returns:
            Formatted error message string
        """
        errors = validation_error.errors()
        error_count = len(errors)
        error_types: Counter[str] = Counter()
        loc_errors: Counter[tuple[str, ...]] = Counter()

        for error in errors:
            error_types[error["type"]] += 1
            loc_errors[
                tuple("#" if isinstance(key, int) else key for key in error["loc"])
            ] += 1

        # Build error summary using list for efficient string concatenation
        parts = [
            f"Workspace validation failed with {error_count} errors from {path}\n",
            "\nError breakdown by type:\n",
        ]

        for error_type, count in error_types.most_common():
            parts.append(f"  {error_type}: {count}\n")

        parts.append("\nError breakdown by component:\n")
        for loc, count in loc_errors.most_common():
            loc_str = ".".join(loc)
            parts.append(f"  {loc_str}: {count}\n")

        # Show detailed errors with improved formatting
        errors_to_show = errors if verbose else errors[:20]
        parts.append(f"\nErrors for debugging ({'all' if verbose else 'first 20'}):\n")
        for i, error in enumerate(errors_to_show):
            # Each message names the objects it is about
            # (pyhs3.exceptions.named_validation_error).
            msg = error.get("msg", "Unknown error")
            parts.append(f"  {i + 1}. {msg}\n")

        if not verbose and error_count > 20:
            parts.append(
                f"  ... and {error_count - 20} more errors (use verbose=True to see all)\n"
            )

        return "".join(parts)

    def _compute_observables(self) -> dict[str, tuple[float, float]]:
        """
        Resolve observables for model paths built without an explicit likelihood.

        Observables are a per-likelihood concept: an axis is only an observable
        of the data actually loaded by a given likelihood, and every analysis
        references exactly one likelihood, so axes from different likelihoods
        are never combined in one calculation. The full-graph
        ``model(domain=...)`` path has no likelihood to scope to, so
        observables are resolved from each likelihood independently (via
        :meth:`_extract_observables`, the same resolution the analysis and
        likelihood paths use) and only used when every likelihood implies the
        same result.

        Returns:
            Dictionary mapping observable names to (min, max) tuples; empty
            when the workspace has no likelihoods.

        Raises:
            ValueError: If the workspace's likelihoods imply different
                observables, since a model built without a likelihood has no
                principled way to choose between them.
        """
        if not self.likelihoods:
            return {}

        first = self.likelihoods[0]
        observables = self._extract_observables(self._factor_likelihood(first))
        for likelihood in self.likelihoods:
            candidate = self._extract_observables(self._factor_likelihood(likelihood))
            if candidate != observables:
                msg = (
                    f"Cannot determine observables for a model built without a "
                    f"likelihood: likelihood '{first.name}' implies {observables} "
                    f"but likelihood '{likelihood.name}' implies {candidate}. "
                    f"Observables are resolved per likelihood; build the model "
                    f"from a specific likelihood instead, e.g. "
                    f"workspace.model(likelihood={likelihood.name!r})."
                )
                raise ValueError(msg)
        return observables

    @staticmethod
    def _extract_observables(likelihood: Likelihood) -> dict[str, tuple[float, float]]:
        """Return {axis_name: (min, max)} for all data axes in a likelihood.

        Raises:
            NotImplementedError: If a data set of the likelihood has a
                categorical axis, which a model cannot use yet.
        """
        observables: dict[str, tuple[float, float]] = {}
        for datum in likelihood.data or []:
            # Unresolved references and numbers given in-line have no axes,
            # and neither has combined data, whose sub-data sets the likelihood
            # pairs once its combined distributions are factored.
            if isinstance(datum, str | int | float | CombinedData):
                continue
            for axis in datum.axes or []:
                if isinstance(axis, CategoricalAxis):
                    msg = (
                        f"{object_label('likelihoods', likelihood.name)}: data set "
                        f"'{datum.name}' "
                        f"has the categorical axis '{axis.name}'; categorical data "
                        f"axes are parsed and validated, but not supported in a model."
                    )
                    raise NotImplementedError(msg)
                observables[axis.name] = (axis.min, axis.max)
        return observables

    def _likelihood_parameters(
        self, likelihood: Likelihood, parameterset: ParameterSet
    ) -> set[str]:
        """Names of the parameter nodes in the dependency closure of *likelihood*.

        The walk covers the structural dependency graph only, so it needs no
        expression to be built.
        """
        # The walk creates the entities' cached constant tensors, which the
        # model's graph reuses; like that graph (see Model), they carry no
        # creation tracebacks.
        with config.change_flags(traceback__limit=0):
            graph, _ = build_dependency_graph(
                parameterset,
                self.functions or Functions(),
                self.distributions or Distributions(),
            )
        roots = [name for name in likelihood.distribution_names() if name in graph]
        return {
            graph[idx]["name"]
            for idx in graph.ancestor_closure(roots)
            if graph[idx]["type"] == "parameter"
        }

    def _check_initial_values(
        self,
        analysis: Analysis,
        likelihood: Likelihood,
        context: ParameterContext,
    ) -> None:
        """Require a starting value for every free parameter of an analysis.

        A free parameter is a likelihood parameter that is neither ``const`` in
        ``context`` (``const`` in the referenced parameter point, or given by
        a fixed axis of the domains) nor an observable or observed-data input
        of a binned channel.

        Raises:
            MissingInitialValueError: naming the free parameters that
                the parameter point of ``context`` does not set.
        """
        parameterset = context.parameter_set
        free = (
            self._likelihood_parameters(likelihood, parameterset)
            - set(self._extract_observables(likelihood))
            - set(likelihood.binned_observed_inputs())
            - context.const
        )
        missing = sorted(free - {point.name for point in parameterset})
        if not missing:
            return
        msg = (
            f"{object_label('analyses', analysis.name)}: {len(missing)} free "
            "parameter(s) with no "
            f"starting value in the parameter point '{parameterset.name}': "
            f"{', '.join(missing)}. Every free parameter needs a value in the "
            f"analysis init, or in the parameter point passed as parameter_set=."
        )
        raise MissingInitialValueError(msg, missing)

    def _check_parameters_of_interest(
        self,
        analysis: Analysis,
        likelihood: Likelihood,
        parameterset: ParameterSet,
    ) -> None:
        """Require every parameter of interest to be a parameter of the likelihood.

        A ``const`` parameter of interest is accepted.

        Raises:
            UnknownParameterOfInterestError: naming the parameters of interest
                that the likelihood does not use.
        """
        unknown = sorted(
            set(analysis.parameters_of_interest or ())
            - self._likelihood_parameters(likelihood, parameterset)
        )
        if not unknown:
            return
        msg = (
            f"{object_label('analyses', analysis.name)}: names parameter(s) of "
            "interest that its "
            f"likelihood '{likelihood.name}' does not use: {', '.join(unknown)}."
        )
        raise UnknownParameterOfInterestError(msg, unknown)

    def _check_analysis_parameters(
        self,
        analysis: Analysis,
        likelihood: Likelihood,
        domain: Domain,
        parameterset: ParameterSet,
    ) -> None:
        """Enforce HS3 section 2.7 for an analysis before building its model.

        Every parameter of the likelihood's distributions must be listed in one of
        the analysis domains or be ``const`` in the referenced parameter point
        (``parameterset``: the analysis ``init``, or the caller's override).
        Observables and the observed-data inputs of binned channels are data, not
        parameters. The check walks the structural dependency graph only, so it
        fails before any expression is built.

        Raises:
            UnlistedParameterError: naming the offending parameters, and any
                parameter points in which every parameter outside the domains
                and data is ``const``.
        """
        parameters = self._likelihood_parameters(likelihood, parameterset)
        # Parameters the domains and data do not account for: each must be const
        # in the referenced parameter point.
        unlisted = (
            parameters
            - {axis.name for axis in getattr(domain, "axes", [])}
            - set(self._extract_observables(likelihood))
            - set(likelihood.binned_observed_inputs())
        )
        offending = sorted(
            unlisted - {point.name for point in parameterset if point.const}
        )
        if not offending:
            return

        shown = ", ".join(offending[:5])
        if len(offending) > 5:
            shown += f", ... ({len(offending) - 5} more)"
        referenced = (
            f"the referenced parameter point '{parameterset.name}'"
            if parameterset.parameters
            else "a referenced parameter point (the analysis has no init)"
        )
        msg = (
            f"{object_label('analyses', analysis.name)}: violates HS3 section 2.7: "
            "every parameter of "
            f"the likelihood must be listed in one of the analysis domains or be const "
            f"in the referenced parameter point. {len(offending)} parameter(s) are "
            f"neither in the domains nor const in {referenced}: {shown}."
        )
        # A selected parameter set replaces init entirely, so a suggestion must hold
        # every unlisted parameter const, not only the ones init leaves free.
        candidates = [
            pset.name
            for pset in self.parameter_points or []
            if {point.name for point in pset if point.const}.issuperset(unlisted)
        ]
        if candidates:
            options = " or ".join(f"parameter_set='{name}'" for name in candidates)
            msg += (
                f" Every parameter outside the domains is const in "
                f"{', '.join(repr(c) for c in candidates)}: "
                f"pass ws.model({analysis.name!r}, {options}) to use it."
            )
        raise UnlistedParameterError(msg, offending, candidates)

    @staticmethod
    def _named(collection: NamedCollection[T] | None, name: object) -> T | None:
        """The item of *collection* called *name*, or ``None``.

        Only a ``str`` names an item: an index or an object built in Python
        finds nothing, so every target is one the workspace lists.
        """
        if collection is None or not isinstance(name, str):
            return None
        return collection.get(name)

    def _available_targets(self) -> str:
        """The analyses, likelihoods and domains of the workspace, for an error message."""
        return (
            f"analyses: {_listed_names(self.analyses)}; "
            f"likelihoods: {_listed_names(self.likelihoods)}; "
            f"domains: {_listed_names(self.domains)}"
        )

    def _select_target(
        self,
        name: str | None,
        *,
        analysis: str | None,
        likelihood: str | None,
        domain: str | None,
    ) -> Analysis | Likelihood | None:
        """Resolve the target of :meth:`model` and :meth:`parameter_context`.

        Returns:
            The named analysis or likelihood, or ``None`` when only ``domain``
            is given, for the full workspace graph.

        Raises:
            ValueError: If more than one target is given, none is, a name is
                unknown, or ``domain`` is given with an analysis.
        """
        if sum(target is not None for target in (name, analysis, likelihood)) > 1:
            msg = (
                f"more than one target given: pass one analysis name "
                f"(positionally or as analysis=) or one likelihood=. "
                f"The workspace has {self._available_targets()}."
            )
            raise ValueError(msg)
        if name is not None:
            analysis = name
        if analysis is not None:
            if domain is not None:
                msg = (
                    "domain= cannot be given with an analysis: the analysis gives "
                    "its own domains"
                )
                raise ValueError(msg)
            analysis_obj = self._named(self.analyses, analysis)
            if analysis_obj is None:
                msg = (
                    f"no analysis named {analysis!r} in the workspace. "
                    f"It has {self._available_targets()}."
                )
                raise ValueError(msg)
            return analysis_obj
        if likelihood is not None:
            likelihood_obj = self._named(self.likelihoods, likelihood)
            if likelihood_obj is None:
                msg = (
                    f"no likelihood named {likelihood!r} in the workspace. "
                    f"It has {self._available_targets()}."
                )
                raise ValueError(msg)
            return likelihood_obj
        if domain is None:
            msg = (
                f"no analysis, likelihood or domain given: pass an analysis name, "
                f"likelihood= or domain=. The workspace has "
                f"{self._available_targets()}."
            )
            raise ValueError(msg)
        return None

    def _select_parameterset(
        self,
        parameter_set: str | None,
        *,
        fallback_first: bool = True,
    ) -> ParameterSet:
        """Resolve the name *parameter_set* to a :class:`~pyhs3.parameter_points.ParameterSet`.

        Args:
            parameter_set: The name of one of ``self.parameter_points``, or
                ``None`` to fall back.
            fallback_first: When *parameter_set* is ``None`` and ``fallback_first``
                is ``True`` (the default), fall back to ``parameter_points[0]``.
                Pass ``False`` to return an empty default instead (used by the
                ``Analysis`` path which manages its own ``init`` fallback).

        Raises:
            ValueError: If the workspace has no parameter point *parameter_set*.
        """
        if parameter_set is not None:
            parameterset = self._named(self.parameter_points, parameter_set)
            if parameterset is None:
                msg = (
                    f"no parameter point named {parameter_set!r} in the workspace "
                    f"(parameter points: {_listed_names(self.parameter_points)})"
                )
                raise ValueError(msg)
            return parameterset
        if fallback_first and self.parameter_points:
            return self.parameter_points[0]
        return ParameterSet(name="default", parameters=[])

    def _select_domain(self, domain: str | None) -> Domain:
        """Resolve the name *domain* to a :class:`~pyhs3.domains.Domain`.

        Args:
            domain: The name of one of ``self.domains``, or ``None`` to prefer
                ``default_domain`` when present before falling back to the
                first domain. If no domain collection exists, returns a
                default ``ProductDomain``.

        Raises:
            ValueError: If the workspace has no domain *domain*.
        """
        if domain is not None:
            domain_obj = self._named(self.domains, domain)
            if domain_obj is None:
                msg = (
                    f"no domain named {domain!r} in the workspace. "
                    f"It has {self._available_targets()}."
                )
                raise ValueError(msg)
            return domain_obj
        if self.domains:
            default_domain = self.domains.get("default_domain")
            if default_domain is not None:
                return default_domain
            return self.domains[0]
        return ProductDomain(name="default")

    def _analysis_context(
        self, target: Analysis, parameter_set: str | None
    ) -> ParameterContext:
        """The :class:`~pyhs3.parameter_context.ParameterContext` of an analysis.

        See :meth:`parameter_context`.
        """
        # _resolve_foreign_keys guarantees both are resolved objects by construction.
        likelihood_obj = self._factor_likelihood(cast(Likelihood, target.likelihood))
        analysis_domain = target.domain()

        if target.init:
            if self.parameter_points is None:
                msg = f"{object_label('analyses', target.name)}: requires parameter set '{target.init}' but workspace has no parameter_points"
                raise ValueError(msg)
            param_set = self.parameter_points.get(target.init)
            if param_set is None:
                msg = f"{object_label('analyses', target.name)}: references unknown parameter set '{target.init}'"
                raise ValueError(msg)
        else:
            param_set = None

        # Explicit override takes priority; otherwise use analysis.init param_set or empty default.
        # Do NOT fall back to parameter_points[0] when neither init nor override was given —
        # that would silently impose workspace defaults that the caller did not request.
        if parameter_set is not None:
            parameterset = self._select_parameterset(
                parameter_set, fallback_first=False
            )
        else:
            parameterset = param_set or ParameterSet(name="default", parameters=[])

        context = ParameterContext(
            parameter_set=parameterset,
            domain=analysis_domain,
            parameters_of_interest=tuple(target.parameters_of_interest or ()),
        )
        self._check_analysis_parameters(
            target, likelihood_obj, analysis_domain, parameterset
        )
        self._check_initial_values(target, likelihood_obj, context)
        self._check_parameters_of_interest(target, likelihood_obj, parameterset)

        return context

    def _target_context(
        self,
        target: Analysis | Likelihood | None,
        *,
        domain: str | None,
        parameter_set: str | None,
    ) -> ParameterContext:
        """The context of a target resolved by :meth:`_select_target`."""
        if isinstance(target, Analysis):
            return self._analysis_context(target, parameter_set)
        return ParameterContext(
            parameter_set=self._select_parameterset(parameter_set),
            domain=self._select_domain(domain),
        )

    def parameter_context(
        self,
        name: str | None = None,
        /,
        *,
        analysis: str | None = None,
        likelihood: str | None = None,
        domain: str | None = None,
        parameter_set: str | None = None,
    ) -> ParameterContext:
        """
        Resolve the :class:`~pyhs3.parameter_context.ParameterContext` of a target.

        The context is what :meth:`model` builds the model from: the
        referenced parameter point, the domain bounds and the parameters of
        interest.  The target is named by keyword, as for :meth:`model`, and
        every name resolves to an object the workspace lists:

        - an analysis (``name`` or ``analysis=``) -- the analysis domains,
          merged into one when there are several; its ``init`` parameter
          point (an empty one when it has none) unless ``parameter_set``
          replaces it; and its ``parameters_of_interest``.  The analysis must
          satisfy HS3 section 2.7 with that parameter point.  ``domain``
          cannot be given.
        - ``likelihood=`` -- ``domain`` falls back to ``default_domain`` then
          the first domain, and ``parameter_set`` to the first parameter
          point; no parameters of interest.
        - ``domain=`` alone -- the named domain, and ``parameter_set`` falls
          back to the first parameter point; no parameters of interest.

        Args:
            name: The name of an analysis, the same as ``analysis=``.
            analysis: The name of an analysis.
            likelihood: The name of a likelihood.
            domain: The name of a domain (not for analyses).
            parameter_set: The name of a parameter point.

        Returns:
            :class:`~pyhs3.parameter_context.ParameterContext`: The resolved context.

        Raises:
            UnlistedParameterError: If an analysis violates HS3 section 2.7.
            MissingInitialValueError: If a free parameter of an analysis has
                no starting value in the parameter point.
            UnknownParameterOfInterestError: If an analysis names a parameter
                of interest that its likelihood does not use.
            ValueError: If no target or more than one is given (the message
                lists the analyses, likelihoods and domains), if a name is not
                in the workspace, if ``domain`` is given with an analysis, if
                an analysis references an unknown ``init``, or if the
                parameter point disagrees with the domain (see
                :class:`~pyhs3.parameter_context.ParameterContext`).
        """
        target = self._select_target(
            name, analysis=analysis, likelihood=likelihood, domain=domain
        )
        return self._target_context(target, domain=domain, parameter_set=parameter_set)

    def model(
        self,
        name: str | None = None,
        /,
        *,
        analysis: str | None = None,
        likelihood: str | None = None,
        domain: str | None = None,
        parameter_set: str | None = None,
        progress: bool = True,
        mode: str = DEFAULT_MODE,
        batch_distributions: bool = True,
        vectorize: Iterable[str] = (),
    ) -> Model:
        """
        Constructs a :class:`~pyhs3.Model` of a target.

        The kind of target is always explicit, so no name is ambiguous (HS3
        keeps analyses outside the global namespace, so an analysis may share
        its name with a likelihood or a domain).  Exactly one of these is the
        target, and every name resolves to an object the workspace lists:

        - an analysis, ``ws.model("A")`` or ``ws.model(analysis="A")`` — all
          context (domains, parameter point, observables) is derived from the
          analysis, and ``parameter_set`` may replace its ``init``; gains
          access to :attr:`~pyhs3.Model.log_prob`, :attr:`~pyhs3.Model.data`,
          and :attr:`~pyhs3.Model.free_params`. Only the likelihood's
          distributions and their transitive dependencies are built.
        - ``likelihood=`` — observable bounds are derived from the
          likelihood's data; ``domain`` falls back to ``default_domain`` then
          the first domain, and ``parameter_set`` to the first parameter
          point. Only the likelihood's distributions and their transitive
          dependencies are built.
        - ``domain=`` alone — the complete workspace graph is built with that
          domain; ``parameter_set`` falls back to the first parameter point.

        In the likelihood of the analysis and likelihood paths, a
        ``combined_dist`` paired with combined data enters as its components,
        each paired with the sub-data set of its key and identical ones once,
        and an ``array_dist`` as its factors (see
        :class:`~pyhs3.distributions.CombinedDist` and
        :class:`~pyhs3.distributions.ArrayDist`).

        Args:
            name: The name of an analysis, the same as ``analysis=``.
            analysis: The name of an analysis.
            likelihood: The name of a likelihood.
            domain: The name of a domain (likelihood and domain targets only).
            parameter_set: The name of a parameter point.
            progress: Whether to show a progress bar during graph construction.
            mode: PyTensor compilation mode (default ``"CVM"``; see
                :class:`~pyhs3.Model`).
            batch_distributions: Whether to batch the distributions of each
                batchable type in a likelihood channel (default ``True``;
                see :class:`~pyhs3.Model`).
            vectorize: Names of free parameters to build as 1-D vectors on
                the parameter-batch axis (default none; see
                :class:`~pyhs3.Model` and :doc:`/explanation/broadcasting`).
                It applies to this model only; the workspace is unchanged.

        Returns:
            :class:`~pyhs3.Model`: The constructed model.

        Raises:
            TypeError: If ``vectorize`` is a string rather than an iterable of names.
            ValueError: If no target or more than one is given, or a name is
                not in the workspace; see :meth:`parameter_context`, which
                resolves the context the same way.  Also if ``vectorize``
                names a ``const`` parameter, an observable, or a name that
                is not a parameter of the model.
        """
        target = self._select_target(
            name, analysis=analysis, likelihood=likelihood, domain=domain
        )
        context = self._target_context(
            target, domain=domain, parameter_set=parameter_set
        )
        if target is None:
            likelihood_obj = None
            observables = self._compute_observables()
        else:
            # _resolve_foreign_keys guarantees an analysis's likelihood is a
            # resolved object.
            likelihood_obj = self._factor_likelihood(
                cast(Likelihood, target.likelihood)
                if isinstance(target, Analysis)
                else target
            )
            observables = self._extract_observables(likelihood_obj)
        return Model(
            context=context,
            distributions=self.distributions or Distributions(),
            functions=self.functions or Functions(),
            progress=progress,
            mode=mode,
            observables=observables,
            likelihood=likelihood_obj,
            batch_distributions=batch_distributions,
            vectorize=vectorize,
            normalization_ranges=(
                self._domain_normalization_ranges(context, observables)
                if isinstance(target, Analysis)
                else None
            ),
        )

    @staticmethod
    def _domain_normalization_ranges(
        context: ParameterContext, observables: Mapping[str, tuple[float, float]]
    ) -> dict[str, tuple[float, float]]:
        """Normalization ranges the domains of an analysis give variates without a data axis.

        HS3 v0.3 section 2.1 ("Normalization range") takes the range of a
        variate from the axis of the paired data set, and "without such an
        axis, the range is given by the axis of that name in the domains of
        the analysis".  Only an analysis has such domains, so the likelihood
        and domain targets of :meth:`model` give none.  A fixed axis "gives a
        value but no range", and an axis with neither bound gives none either,
        so both leave the natural support.  An axis open on one side stays in,
        so that normalizing over it raises :class:`NotImplementedError`
        instead of silently using the natural support on the bounded side
        too.  A distribution takes from these only the ranges of its own
        variates (:attr:`~pyhs3.distributions.Distribution.variates`).

        Args:
            context: The parameter context of the analysis.
            observables: The analysis's data axes, which take precedence.

        Returns:
            Dictionary mapping names to (lower, upper), ``-inf``/``inf`` for an open side.
        """
        return {
            name: (lower, upper)
            for name, (lower, upper) in context.bounds.items()
            if name not in observables
            and (math.isfinite(lower) or math.isfinite(upper))
        }

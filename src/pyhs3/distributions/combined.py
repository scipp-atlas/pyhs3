"""
Combined and array distribution implementations.

Provides the combined and array distributions of HS3 v0.3 and the pairing of
their factors with data sets.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, cast

import pytensor.tensor as pt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    model_validator,
)

from pyhs3.base import HasInternalNodes, balanced_sum
from pyhs3.context import Context
from pyhs3.data import BinnedData, CombinedData, Datum, check_selection_keys
from pyhs3.distributions import basic, mathematical
from pyhs3.distributions.core import Distribution
from pyhs3.typing.aliases import TensorVar


class CombinedDistComponent(BaseModel):
    """
    The distribution a combined distribution uses for one key.

    Attributes:
        key: One label per entry of the combined distribution's ``columns``
        dist: Name of the sub-distribution used for this key
    """

    model_config = ConfigDict(extra="forbid")

    key: list[str]
    dist: str
    _target: Distribution | None = PrivateAttr(default=None)

    @property
    def target(self) -> Distribution:
        """The distribution ``dist`` names, as the workspace resolved it."""
        if self._target is None:
            msg = f"The distribution '{self.dist}' is not resolved; a Workspace resolves it"
            raise RuntimeError(msg)
        return self._target

    def resolve(self, target: Distribution) -> None:
        """Set the distribution ``dist`` names."""
        self._target = target


#: The names a list of names refers to, directly or through other components,
#: those names included; :meth:`pyhs3.Workspace._reference_walk` builds one.
ReferencedNames = Callable[[Iterable[str]], Iterable[str]]


class CombinedDist(Distribution):
    r"""
    Combined distribution: sub-distributions selected by key.

    HS3 v0.3, Combined distribution
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):

    .. math::

        \text{CombinedPdf}(\{x_c\}) = \prod_{c} \text{PDF}(m_c(\theta), x_c),

    where the product runs over the keys with a sub-data set in the paired
    combined data set. Paired in a likelihood, each component is evaluated on
    the sub-data set with its ``key`` exactly as if paired with it directly,
    and identical factors enter once (union composition); see
    :meth:`pyhs3.Workspace.model`. A combined distribution has no expected
    event count, so it rejects the component ``extended``.

    Evaluated on its own, outside a likelihood, its density is the product
    of its components' densities, each distinct component name once.

    Parameters:
        columns: Names of the selection columns, equal to the ``columns`` of
            the paired combined data set
        components: The sub-distribution of each key
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.sec:combined-distribution"

    model_config = ConfigDict(extra="forbid")

    type: Literal["combined_dist"] = "combined_dist"
    columns: list[str] = Field(..., json_schema_extra={"preprocess": False})
    components: list[CombinedDistComponent] = Field(
        ..., json_schema_extra={"preprocess": False}
    )
    # The components are already-normalized densities, each over its own
    # variates.
    _normalizable: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _depend_on_components(self) -> CombinedDist:
        """Check the keys, and depend on the component distributions."""
        check_selection_keys(
            f"combined_dist '{self.name}'",
            self.columns,
            [component.key for component in self.components],
        )
        self._parameters = {
            f"components[{index}]": component.dist
            for index, component in enumerate(self.components)
        }
        return self

    def factor_pairs(
        self, datum: Datum | float, referenced_names: ReferencedNames
    ) -> list[tuple[Distribution, Datum]]:
        """The factors paired with ``datum``, each with its sub-data set, identical ones once.

        HS3 v0.3, Composition of factors and Combined distribution
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):
        "Identical factors [...] are contained in the set once", and their
        sub-data sets "must supply the same observed values for the variates
        of these factors"; "Two factors of such a set that are not identical
        must not share a variate". Two factors are identical if they have the
        same name or the same
        :meth:`~pyhs3.distributions.Distribution.structural_key`, unless
        their type shares no expressions, which leaves only the name.

        Raises:
            ValueError: For identical factors whose sub-data sets hold
                different values of their variates, non-identical factors
                sharing a variate, or a pairing :meth:`expand` rejects.
            TypeError: For a pairing :meth:`expand` rejects.
        """
        # identity -> (factor, its sub-data set, its variates)
        kept: dict[str, tuple[Distribution, Datum, dict[str, Any]]] = {}
        # variate -> name of the kept factor it belongs to
        users: dict[str, str] = {}
        for factor, sub in self.expand(datum):
            variates = _variates(factor, sub, referenced_names)
            identity = (
                factor.structural_key()
                if factor.share_identical_expressions
                else factor.name
            )
            if identity in kept:
                first, first_sub, first_variates = kept[identity]
                if variates != first_variates:
                    msg = (
                        f"combined_dist '{self.name}': the identical factors "
                        f"'{first.name}' and '{factor.name}' are paired with "
                        f"'{first_sub.name}' and '{sub.name}', which hold "
                        "different observed values for their variates"
                    )
                    raise ValueError(msg)
                continue
            for name in variates:
                if name in users:
                    msg = (
                        f"combined_dist '{self.name}': the factors '{users[name]}' "
                        f"and '{factor.name}' share the variate '{name}' but are "
                        "not identical"
                    )
                    raise ValueError(msg)
                users[name] = factor.name
            kept[identity] = (factor, sub, variates)
        return [(factor, sub) for factor, sub, _ in kept.values()]

    def expand(
        self,
        datum: Datum | float,
        memo: dict[tuple[str, str], list[tuple[Distribution, Datum]]] | None = None,
    ) -> list[tuple[Distribution, Datum]]:
        """Pair each factor with its sub-data set of ``datum``, recursively, each pair once.

        HS3 v0.3, Combined distribution
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):
        ``columns`` "must equal the columns of the paired combined data set,
        in the same order"; "The paired combined data set must not list a
        key that has no entry in components"; a component that is itself a
        combined distribution pairs with a combined sub-data set. A key
        without a sub-data set contributes no factor.

        A component paired with a sub-data set is expanded once, however many
        keys share them: ``memo`` holds the pairs of each (component, sub-data
        set) by name, so components shared through many levels of nesting do
        not multiply out.

        Raises:
            TypeError: For ``datum`` that is no combined data, or a pairing
                ``pairs_of`` rejects.
            ValueError: For different columns, or a key of the data with no
                component.
        """
        if not isinstance(datum, CombinedData):
            paired = repr(datum) if isinstance(datum, int | float) else repr(datum.name)
            msg = (
                f"combined_dist '{self.name}' must be paired with combined data, "
                f"not {paired}"
            )
            raise TypeError(msg)
        if self.columns != datum.columns:
            msg = (
                f"The columns {self.columns} of combined_dist '{self.name}' differ "
                f"from the columns {datum.columns} of the combined data "
                f"'{datum.name}' it is paired with; they must be equal, in the "
                "same order"
            )
            raise ValueError(msg)
        by_key = {tuple(c.key): c for c in self.components}
        memo = {} if memo is None else memo
        # (factor name, data set name) -> the pair
        pairs: dict[tuple[str, str], tuple[Distribution, Datum]] = {}
        for sub in datum.components:
            component = by_key.get(tuple(sub.key))
            if component is None:
                msg = (
                    f"combined data '{datum.name}' lists the key {sub.key}, "
                    "which has no entry in the components of combined_dist "
                    f"'{self.name}'"
                )
                raise ValueError(msg)
            shared = (component.dist, sub.dataset)
            if shared not in memo:
                memo[shared] = cast(
                    list[tuple[Distribution, Datum]],
                    pairs_of(component.target, sub.target, memo),
                )
            for factor, factor_datum in memo[shared]:
                pairs.setdefault(
                    (factor.name, factor_datum.name), (factor, factor_datum)
                )
        return list(pairs.values())

    def _component_names(self) -> list[str]:
        """Each distinct component name once, in order."""
        return list(dict.fromkeys(component.dist for component in self.components))

    def likelihood(self, context: Context) -> TensorVar:
        """Product of the component densities."""
        return cast(
            TensorVar,
            pt.mul(*[context[name] for name in self._component_names()]),
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        """Sum of the component log-densities."""
        return balanced_sum(
            [context.log_density(name) for name in self._component_names()],
            default=cast(TensorVar, pt.constant(0.0)),
        )


class ArrayDistComponent(BaseModel):
    """
    One component of an array distribution.

    Attributes:
        x: Name of the component's observable
        **parameters: The parameters of the component type, each a number
            or a name
    """

    model_config = ConfigDict(extra="allow")

    x: str


#: Fundamental distributions pyhs3 implements, by type, for array_dist.
_FUNDAMENTAL_DISTRIBUTIONS: dict[str, type[Distribution]] = {
    **basic.distributions,
    **mathematical.distributions,
}


class ArrayDist(Distribution, HasInternalNodes):
    r"""
    Array distribution: a product of univariate distributions of one type.

    HS3 v0.3, Array distribution
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):

    .. math::

        \text{ArrayPdf}(\vec{x}) = \prod_{i=1}^{n} m(x_i; p_{i,1},\cdots,p_{i,k}).

    Each component is one factor: a distribution of the type
    ``component_type`` with the component's ``x`` and its parameters, those
    it omits taken from ``default_parameters``. The factors are
    :attr:`factors`, named ``{name}[{x}]``, and enter the model's
    dependency graph as distributions of their own; a likelihood evaluates
    each factor as its own term (union composition).

    Parameters:
        component_type: Type of every component; one of the univariate
            fundamental distributions with the variate ``x``
        components: One entry per component, with its ``x`` and parameters
        default_parameters: Parameters for the components that omit them

    Examples:
        >>> from pyhs3.distributions import ArrayDist
        >>> constraints = ArrayDist(
        ...     name="gauss_constraints",
        ...     component_type="gaussian_dist",
        ...     default_parameters={"sigma": 1.0},
        ...     components=[
        ...         {"x": "nom_alpha_1", "mean": "alpha_1"},
        ...         {"x": "nom_alpha_2", "mean": "alpha_2", "sigma": 0.5},
        ...     ],
        ... )
        >>> [(factor.name, factor.sigma) for factor in constraints.factors]
        [('gauss_constraints[nom_alpha_1]', 1.0), ('gauss_constraints[nom_alpha_2]', 0.5)]
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.sec:array-distribution"

    type: Literal["array_dist"] = "array_dist"
    component_type: Literal[
        "chebychev_dist",
        "uniform_dist",
        "exponential_dist",
        "gaussian_dist",
        "normal_dist",
        "generalized_normal_dist",
        "lognormal_dist",
        "landau_dist",
        "poisson_dist",
        "poisson_continuous_dist",
        "polynomial_dist",
    ] = Field(..., json_schema_extra={"preprocess": False})
    components: list[ArrayDistComponent] = Field(
        ..., json_schema_extra={"preprocess": False}
    )
    default_parameters: dict[str, Any] | None = Field(
        default=None, json_schema_extra={"preprocess": False}
    )
    # The factors are normalized, each over its own observable.
    _normalizable: bool = PrivateAttr(default=False)
    _factors: list[Distribution] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _build_factors(self) -> ArrayDist:
        """Build one distribution of ``component_type`` per component."""
        kind = _FUNDAMENTAL_DISTRIBUTIONS[self.component_type]
        fields = set(kind.model_fields) - {"name", "type", "x"}
        required = {name for name in fields if kind.model_fields[name].is_required()}
        defaults = self.default_parameters or {}
        self._check_parameter_names(defaults, fields, "default_parameters")

        observables: set[str] = set()
        factors: list[Distribution] = []
        for component in self.components:
            if component.x in observables:
                msg = f"array_dist '{self.name}' names the observable '{component.x}' more than once"
                raise ValueError(msg)
            observables.add(component.x)
            self._check_parameter_names(
                component.model_extra or {}, fields, f"component '{component.x}'"
            )
            parameters = self.component_parameters(component)
            missing = sorted(required - set(parameters))
            if missing:
                msg = (
                    f"array_dist '{self.name}': component '{component.x}' sets no "
                    f"{', '.join(repr(name) for name in missing)}, and "
                    "default_parameters declares no default for it"
                )
                raise ValueError(msg)
            # The name {array}[{x}] is no identifier, which keeps the factor
            # apart from every name of the document.
            factors.append(
                kind.model_validate(
                    {
                        "name": f"{self.name}[{component.x}]",
                        "type": self.component_type,
                        "x": component.x,
                        **parameters,
                    }
                )
            )
        self._factors = factors
        self._parameters = {
            f"components[{index}]": factor.name for index, factor in enumerate(factors)
        }
        return self

    def check_parameter_dependencies(self, referenced_names: ReferencedNames) -> None:
        """Require the parameters of the components not to depend on the observables.

        HS3 v0.3, Array distribution
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):
        "The parameters must not depend, directly or through functions, on
        any observable x_k of the same Array distribution".

        Raises:
            ValueError: For a component whose parameters refer, directly or
                through other components, to an observable of the array.
        """
        observables = {component.x for component in self.components}
        for component in self.components:
            names = [
                name
                for value in self.component_parameters(component).values()
                for name in (value if isinstance(value, list) else [value])
                if isinstance(name, str)
            ]
            used = [name for name in referenced_names(names) if name in observables]
            if used:
                msg = (
                    f"array_dist '{self.name}': component '{component.x}' "
                    f"depends on {', '.join(repr(name) for name in used)}; the "
                    "parameters of its components must not depend on its "
                    "observables"
                )
                raise ValueError(msg)

    def component_parameters(self, component: ArrayDistComponent) -> dict[str, Any]:
        """The parameters of ``component``, those it omits from ``default_parameters``."""
        return {**(self.default_parameters or {}), **(component.model_extra or {})}

    def _check_parameter_names(
        self, parameters: Mapping[str, Any], fields: set[str], where: str
    ) -> None:
        """Require every name in ``parameters`` to be a parameter of the component type."""
        for name in parameters:
            if name not in fields:
                msg = (
                    f"array_dist '{self.name}': '{name}' is no parameter of "
                    f"{self.component_type}, in {where}"
                )
                raise ValueError(msg)

    @property
    def factors(self) -> list[Distribution]:
        """One distribution of ``component_type`` per component, in order."""
        return self._factors

    def get_internal_nodes(self) -> list[Any]:
        """The factors, which the dependency graph holds as distributions."""
        return list(self._factors)

    def likelihood(self, context: Context) -> TensorVar:
        """Product of the factor densities."""
        return cast(
            TensorVar, pt.mul(*[context[factor.name] for factor in self._factors])
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        """Sum of the factor log-densities."""
        return balanced_sum(
            [context.log_density(factor.name) for factor in self._factors],
            default=cast(TensorVar, pt.constant(0.0)),
        )


def pairs_of(
    dist: Distribution,
    datum: Datum | float,
    memo: dict[tuple[str, str], list[tuple[Distribution, Datum]]] | None = None,
) -> list[tuple[Distribution, Datum | float]]:
    """The factors of ``dist``, each paired with its data set of ``datum``.

    A combined distribution pairs its factors with the sub-data sets of
    ``datum`` (:meth:`CombinedDist.expand`, passing on ``memo``), an array
    distribution each of its factors with ``datum``, and any other
    distribution itself.

    Raises:
        TypeError: For combined data paired with a distribution that is no
            combined distribution, or a pairing :meth:`CombinedDist.expand`
            rejects.
    """
    if isinstance(dist, CombinedDist):
        return cast(list[tuple[Distribution, Datum | float]], dist.expand(datum, memo))
    if isinstance(datum, CombinedData):
        msg = (
            f"combined data '{datum.name}' is paired with '{dist.name}', "
            "which is no combined_dist"
        )
        raise TypeError(msg)
    factors = dist.factors if isinstance(dist, ArrayDist) else [dist]
    return [(factor, datum) for factor in factors]


def _variates(
    factor: Distribution, datum: Datum, referenced_names: ReferencedNames
) -> dict[str, Any]:
    """The observed values ``datum`` supplies for the variates of ``factor``.

    The variates of a distribution paired with binned data are its bin
    counts, so they are all of the data set's
    :meth:`~pyhs3.data.Datum.axis_values`; otherwise they are the axes the
    distribution refers to, directly or through other components.
    """
    values = datum.axis_values()
    if isinstance(datum, BinnedData):
        return values
    referenced = set(referenced_names(sorted(factor.parameters)))
    return {name: value for name, value in values.items() if name in referenced}


# Registry of combined and array distributions
distributions: dict[str, type[Distribution]] = {
    "combined_dist": CombinedDist,
    "array_dist": ArrayDist,
}

# Define what should be exported from this module
__all__ = [
    "ArrayDist",
    "ArrayDistComponent",
    "CombinedDist",
    "CombinedDistComponent",
    "ReferencedNames",
    "distributions",
    "pairs_of",
]

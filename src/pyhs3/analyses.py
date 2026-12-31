"""
HS3 Analysis implementations.

Provides Pydantic classes for handling HS3 analysis specifications
including analysis configurations with parameters of interest and domains.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Annotated, Any, cast

from pydantic import Field, model_validator

from pyhs3.axes import CategoricalAxis, FixedAxis
from pyhs3.collections import NamedCollection, NamedModel
from pyhs3.data import BinnedData, CombinedData, PointData, UnbinnedData
from pyhs3.domains import Domain, Domains, ProductDomain
from pyhs3.exceptions import object_label
from pyhs3.likelihoods import Likelihood
from pyhs3.parameter_points import ParameterSet
from pyhs3.typing.annotations import (
    FKListSchema,
    FKListSerializer,
    FKSchema,
    FKSerializer,
    FKValidator,
    make_fk_list_validator,
)


def _data_sets(
    data: Iterable[Any], seen: set[str]
) -> Iterator[PointData | UnbinnedData | BinnedData]:
    """Each data set of ``data`` once, with a combined one replaced by its sub-data sets.

    ``seen`` holds the names of the data sets already given; names are unique
    across the document (HS3 v0.3, "Global namespace").
    """
    for datum in data:
        # Numbers given in-line are no data sets.
        if (
            not isinstance(datum, PointData | UnbinnedData | BinnedData | CombinedData)
            or datum.name in seen
        ):
            continue
        seen.add(datum.name)
        if isinstance(datum, CombinedData):
            yield from _data_sets([sub.target for sub in datum.components], seen)
        else:
            yield datum


class Analysis(NamedModel):
    """
    Analysis specification defining automated analysis parameters.

    Represents a complete analysis configuration that specifies which likelihood
    to use, parameters of interest, parameter domains, and optional priors.
    All parameters from the likelihood distributions must either be in the
    referenced domain or set to 'const' in the parameter point.

    Attributes:
        name: Custom string identifier for the analysis
        likelihood: Name referencing a likelihood in the likelihoods component
        parameters_of_interest: Optional array of parameter names of interest
        domains: Array of domain names from domains component
        init: Optional name of initial values from parameter_points component
        prior: Optional name of prior distribution from distributions component
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:analyses"

    likelihood: Annotated[str | Likelihood, FKValidator, FKSerializer, FKSchema] = (
        Field(..., repr=False)
    )
    parameters_of_interest: list[str] | None = Field(default=None, repr=False)
    domains: Annotated[
        list[str] | Domains,
        make_fk_list_validator(Domain),
        FKListSerializer,
        FKListSchema,
    ] = Field(..., repr=False)
    init: str | None = Field(default=None, repr=False)
    prior: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_non_empty_domains(self) -> Analysis:
        """Validate that domains is non-empty."""
        if len(self.domains) == 0:
            # A workspace names the analysis in front of the message.
            msg = "must have at least one domain"
            raise ValueError(msg)
        return self

    def _joined_axes(self) -> tuple[list[Any], list[str]]:
        """The axes of all the analysis's domains, each parameter once, and the conflicts.

        Returns:
            The axes in the order the domains list them, an axis repeated
            identically by a later domain left out, and one message per
            parameter a later domain gives a different axis.
        """
        axes: dict[str, Any] = {}
        owners: dict[str, str] = {}
        errors: list[str] = []
        for domain in cast(Domains, self.domains):
            for axis in domain.axes:
                first = axes.get(axis.name)
                if first is None:
                    axes[axis.name] = axis
                    owners[axis.name] = domain.name
                # Pydantic models are equal when their type and fields are.
                elif first != axis:
                    errors.append(
                        f"{object_label('analyses', self.name)}: domains "
                        f"'{owners[axis.name]}' and '{domain.name}' give parameter "
                        f"'{axis.name}' different axes; the domains of an analysis "
                        "may share a parameter only with an identical axis"
                    )
        return list(axes.values()), errors

    def domain_conflict_errors(self) -> list[str]:
        """Check that the analysis's domains give each shared parameter one axis.

        HS3 v0.3 leaves open what an analysis listing several domains that
        share a parameter means
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/180).
        The domains of one analysis are taken not to share parameters: a
        parameter repeated with an identical axis (same type and the same
        bounds, categories or fixed value) is accepted, and one repeated
        with a different axis is ambiguous.

        Returns:
            One message per parameter two of the resolved ``domains`` give
            different axes.
        """
        return self._joined_axes()[1]

    def domain(self) -> Domain:
        """The one domain the analysis's resolved ``domains`` span together.

        A single domain is returned as it is. Several are joined into one
        :class:`~pyhs3.domains.ProductDomain` named ``<analysis>_merged``
        that lists each parameter once (see :meth:`domain_conflict_errors`).

        Raises:
            ValueError: If two domains give a parameter different axes.
        """
        domains = cast(Domains, self.domains)
        if len(domains) == 1:
            return domains[0]
        axes, errors = self._joined_axes()
        if errors:
            raise ValueError("\n".join(errors))
        return ProductDomain(name=f"{self.name}_merged", axes=axes)

    def data_domain_range_errors(self, likelihood: Likelihood) -> list[str]:
        """Check that each data axis gives the range of the domain axes of its name.

        HS3 v0.3, Normalization range
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1_distributions.md):
        if the paired data set and the domains of the analysis both contain
        an axis for the same variate, the two give the same lower and upper
        bound, where an absent bound equals only an absent bound.

        The range of a categorical axis is its set of categories, in any order
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/176),
        so it never equals the range of a continuous or binned axis. A fixed
        domain axis gives a value but no range, so it may not name a variate
        with a data axis
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/175).

        Every sub-data set of a combined data set is checked, also one whose
        factor ``Workspace._factor_likelihood`` drops as identical to
        another: identical factors agree only on their variates, so the
        sub-data sets may give other axes different ranges.

        Args:
            likelihood: The analysis's own likelihood, with its data sets
                and the components of its combined data sets resolved by the
                workspace.

        Returns:
            One message per data axis and resolved domain that give the same
            variate different ranges, or where the domain fixes the variate.
        """
        errors: list[str] = []
        for datum in _data_sets(likelihood.data or [], set()):
            for axis in datum.axes or []:
                # An absent bound is an infinite one on both kinds of axis, and
                # a binned axis gives its first and last edge. Categories are
                # unique, so sorting them compares them as a set.
                data_range = (
                    sorted(axis.categories)
                    if isinstance(axis, CategoricalAxis)
                    else (axis.min, axis.max)
                )
                for domain in cast(Domains, self.domains):
                    domain_axis = domain.axes.get(axis.name)
                    if domain_axis is None:
                        continue
                    if isinstance(domain_axis, FixedAxis):
                        errors.append(
                            f"{object_label('analyses', self.name)}: data set '{datum.name}' "
                            f"has axis '{axis.name}', but domain '{domain.name}' "
                            "fixes it"
                        )
                        continue
                    domain_range = (
                        sorted(domain_axis.categories)
                        if isinstance(domain_axis, CategoricalAxis)
                        else (domain_axis.min, domain_axis.max)
                    )
                    # The spec requires the same bounds, so they compare exactly.
                    if domain_range != data_range:
                        errors.append(
                            f"{object_label('analyses', self.name)}: data set '{datum.name}' "
                            f"gives axis '{axis.name}' the range {data_range}, "
                            f"but domain '{domain.name}' gives it {domain_range}"
                        )
        return errors

    def categorical_value_errors(self, init: ParameterSet) -> list[str]:
        """Check the string values of ``init`` against the analysis's domains.

        HS3 v0.3, Parameter points
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.6_parameter_points.md):
        "A string value must be one of the ``categories`` of a categorical
        axis of the same name in the domain(s) the parameter point is used
        with, e.g. the ``domains`` of an analysis that references it as
        ``init``". A value passes if any categorical axis of its name lists
        it, so the order of the domains does not matter.

        Args:
            init: The parameter point the analysis references as ``init``.

        Returns:
            One message per string value that no categorical axis of its
            name in the resolved ``domains`` lists.
        """
        errors: list[str] = []
        for point in init:
            if not isinstance(point.value, str):
                continue
            axes = [
                axis
                for domain in cast(Domains, self.domains)
                for axis in domain.axes
                if axis.name == point.name
            ]
            categorical = [axis for axis in axes if isinstance(axis, CategoricalAxis)]
            if any(point.value in axis.categories for axis in categorical):
                continue
            where = (
                f"{object_label('analyses', self.name)}: parameter point '{init.name}' gives "
                f"'{point.name}' the string value {point.value!r}"
            )
            if not axes:
                errors.append(
                    f"{where}, but its domains have no categorical axis '{point.name}'"
                )
            elif not categorical:
                errors.append(
                    f"{where}, but '{point.name}' is not a categorical axis in its domains"
                )
            else:
                categories = list(
                    dict.fromkeys(c for axis in categorical for c in axis.categories)
                )
                errors.append(
                    f"{where}, which is not one of the categories "
                    f"{categories} of '{point.name}'"
                )
        return errors


class Analyses(NamedCollection[Analysis]):
    """
    Collection of HS3 analysis specifications.

    Manages a set of analysis instances that define automated analysis
    configurations with likelihoods, parameters of interest, and domains.
    Provides dict-like access to analyses by name.
    """

    # Analyses are outside the global namespace, but unique among themselves
    # (HS3 v0.3 section 1, "Global namespace").
    _enforce_unique_names: bool = True

    root: list[Analysis] = Field(default_factory=list)

"""
HS3 Analysis implementations.

Provides Pydantic classes for handling HS3 analysis specifications
including analysis configurations with parameters of interest and domains.
"""

from __future__ import annotations

from typing import Annotated, cast

from pydantic import Field, model_validator

from pyhs3.axes import CategoricalAxis
from pyhs3.collections import NamedCollection, NamedModel
from pyhs3.domains import Domain, Domains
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
            msg = f"Analysis '{self.name}': must have at least one domain"
            raise ValueError(msg)
        return self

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
                f"Analysis '{self.name}': parameter point '{init.name}' gives "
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

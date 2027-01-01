"""
HS3 Parameter Point implementations.

Provides Pydantic classes for handling HS3 parameter point specifications including
individual parameters and parameter sets for defining model parameter values.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from pydantic import ConfigDict, Field, PrivateAttr, model_validator

from pyhs3.collections import NamedCollection, NamedModel


class ParameterPoint(NamedModel):
    """
    Individual parameter specification with name and value.

    Represents a single parameter specification with its value and optional configuration.
    Used within parameter sets to specify concrete parameter values for model
    evaluation and fitting.

    Parameters:
        name: Name identifier for the parameter
        value: Value of the parameter: a number, or for a categorical
            parameter one of the ``categories`` of the categorical axis of
            that name in the domain the point is used with (see
            https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.6_parameter_points.md)
        const: Whether parameter is constant (optional, defaults to False)
        nbins: Number of bins for binned parameters (optional)
    """

    # HS3 defines only name, value and const here; a key it does not
    # define (e.g. a leftover ``kind``) is an error rather than ignored.
    model_config = ConfigDict(extra="forbid")

    hs3_since = "0.2"

    value: float | str = Field(..., repr=False)
    const: bool = Field(default=False, repr=False)
    nbins: int | None = Field(default=None, repr=False)


class ParameterSet(NamedModel):
    """
    Named collection of parameter specifications (matches HS3Spec structure).

    Represents a complete set of parameter values that can be used to
    evaluate a model. Each parameter set contains multiple individual
    parameter points with their names and values.

    Parameters:
        name: Name identifier for the parameter set
        parameters: List of ParameterPoint specifications
    """

    model_config = ConfigDict(extra="forbid")

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:parameterpoints"

    parameters: list[ParameterPoint] = Field(default_factory=list, repr=False)
    _points: dict[str, ParameterPoint] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check_unique_names(self) -> ParameterSet:
        """Reject a parameter named twice.

        A second entry would silently shadow the first in name lookups, so
        which value a parameter takes would depend on list order.

        Raises:
            ValueError: If two parameters share a name.
        """
        seen: set[str] = set()
        duplicates: list[str] = []
        for param in self.parameters:
            if param.name in seen and param.name not in duplicates:
                duplicates.append(param.name)
            seen.add(param.name)
        if duplicates:
            names = ", ".join(repr(name) for name in duplicates)
            msg = (
                f"Parameter point '{self.name}' contains duplicate parameter "
                f"name(s): {names}"
            )
            raise ValueError(msg)
        return self

    def model_post_init(self, __context: Any, /) -> None:
        """Build the name-to-parameter mapping once after validation."""
        self._points = {param.name: param for param in self.parameters}

    @property
    def points(self) -> dict[str, ParameterPoint]:
        """Compatibility property for core.py access."""
        return self._points

    def __len__(self) -> int:
        """Number of parameters in this set."""
        return len(self.parameters)

    def __contains__(self, param_name: str) -> bool:
        """Check if a parameter with the given name exists in this set."""
        return param_name in self.points

    def __getitem__(self, item: str | int) -> ParameterPoint:
        """Get a parameter by name or index."""
        if isinstance(item, int):
            return self.parameters[item]
        return self.points[item]

    def get(
        self, param_name: str, default: ParameterPoint | None = None
    ) -> ParameterPoint | None:
        """Get a parameter by name, returning default if not found."""
        return self.points.get(param_name, default)

    def __iter__(self) -> Iterator[ParameterPoint]:  # ty: ignore[incompatible-method-override]
        """Iterate over the parameters."""
        return iter(self.parameters)


class ParameterPoints(NamedCollection[ParameterSet]):
    """
    Collection of HS3 parameter sets for model configuration.

    Manages a set of parameter set instances that define parameter values
    for model evaluation. Provides dict-like access to parameter sets by
    name and handles parameter set creation from configuration dictionaries.

    Attributes:
        parameter_sets: Mapping from parameter set names to ParameterSet instances.
    """

    root: list[ParameterSet] = Field(default_factory=list)

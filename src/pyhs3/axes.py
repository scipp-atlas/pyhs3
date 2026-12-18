"""
HS3 Axis implementations.

Provides Pydantic classes for handling HS3 axis specifications: continuous
axes (with optional min/max bounds), binned axes (with regular or irregular
binning), categorical axes, and the fixed axes of domains.

The type of an axis follows from its fields, see
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.5_axes.md
and, for domains,
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.5_domains.md.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Annotated, Any, ClassVar

import hist
import numpy as np
from pydantic import (
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    field_validator,
    model_validator,
)

from pyhs3.collections import NamedCollection, NamedModel
from pyhs3.exceptions import custom_error_msg


class Axis(NamedModel):
    """
    Base axis specification for data coordinates.

    Each subclass lists in ``forbidden_fields`` the fields that the HS3
    standard does not permit on that type of axis; validation rejects an
    input mapping that contains any of them, since the type of an axis is
    determined structurally by its fields.

    Attributes:
        name: Name of the axis/variable
    """

    forbidden_fields: ClassVar[tuple[str, ...]] = ()

    @model_validator(mode="before")
    @classmethod
    def reject_forbidden_fields(cls, data: Any) -> Any:
        """Reject fields the HS3 standard does not permit on this type of axis."""
        if isinstance(data, dict):
            for field in cls.forbidden_fields:
                if field in data:
                    msg = (
                        f"{cls.__name__} '{data.get('name')}' must not contain "
                        f"'{field}'"
                    )
                    raise ValueError(msg)
        return data


def _check_nbins(axis: Axis, nbins: int) -> None:
    """Require a positive number of bins."""
    if nbins <= 0:
        msg = f"{type(axis).__name__} '{axis.name}' must have positive number of bins, got {nbins}"
        raise ValueError(msg)


def _check_edges(axis: Axis, edges: list[float]) -> None:
    """Require at least two bin edges in strictly ascending order."""
    if len(edges) < 2:
        msg = f"{type(axis).__name__} '{axis.name}' must have at least 2 edges"
        raise ValueError(msg)
    for prev, curr in pairwise(edges):
        if curr <= prev:
            msg = (
                f"{type(axis).__name__} '{axis.name}' edges must be in ascending order"
            )
            raise ValueError(msg)


class BoundedAxis(Axis):
    """
    Axis with required finite min/max bounds.

    Attributes:
        name: Name of the axis/variable
        min: Minimum value (required)
        max: Maximum value (required)
    """

    min: float = Field(..., repr=False)
    max: float = Field(..., repr=False)

    @model_validator(mode="after")
    def check_min_le_max(self) -> BoundedAxis:
        """Validate that max >= min."""
        if self.max < self.min:
            msg = f"{type(self).__name__} '{self.name}': max ({self.max}) must be >= min ({self.min})"
            raise ValueError(msg)
        return self


class RegularAxis(BoundedAxis):
    """
    Attributes:
        name: Name of the axis/variable
        min: Minimum value (inherited from BoundedAxis)
        max: Maximum value (inherited from BoundedAxis)
        nbins: Number of bins (for regular binning)
    """

    forbidden_fields: ClassVar[tuple[str, ...]] = (
        "edges",
        "categories",
        "value",
        "const",
    )

    nbins: int = Field(repr=False)

    @model_validator(mode="after")
    def check_binning(self) -> RegularAxis:
        """Validate that the number of bins is positive."""
        _check_nbins(self, self.nbins)
        return self

    @property
    def edges(self) -> list[float]:
        """Get the bin edges for this axis.

        Returns:
            List of bin edges. Generates edges using linspace.
        """
        return list(np.linspace(self.min, self.max, self.nbins + 1))

    def to_hist(self) -> hist.axis.Regular:
        """
        Convert this axis to a hist.axis object.

        Returns:
            A hist.axis.Regular object
        """
        return hist.axis.Regular(self.nbins, self.min, self.max, name=self.name)


class IrregularAxis(Axis):
    """
    Binned axis with irregular binning.

    The first and last edges are the bounds of the domain; ``min`` and
    ``max`` must not appear alongside ``edges``.

    Attributes:
        name: Name of the axis/variable
        edges: Bin edges array (length n+1)
    """

    forbidden_fields: ClassVar[tuple[str, ...]] = (
        "min",
        "max",
        "nbins",
        "categories",
        "value",
        "const",
    )

    edges: list[float] = Field(repr=False)

    @model_validator(mode="after")
    def validate_binning(self) -> IrregularAxis:
        """Ensure proper binning specification for binned data."""
        _check_edges(self, self.edges)
        return self

    @property
    def min(self) -> float:
        """Return lower edge."""
        return self.edges[0]

    @property
    def max(self) -> float:
        """Return upper edge."""
        return self.edges[-1]

    @property
    def nbins(self) -> int:
        """Get the nbins for this axis.

        Returns:
            Number of bins.
        """
        return len(self.edges) - 1

    def to_hist(self) -> hist.axis.Variable:
        """
        Convert this axis to a hist.axis object.

        Returns:
            A hist.axis.Variable object
        """
        return hist.axis.Variable(self.edges, name=self.name)


class ContinuousAxis(Axis):
    """
    Axis for a real-valued variable with optional bounds.

    An absent ``min`` (``max``) means the domain is unbounded from below
    (above); the JSON value ``null`` is not defined for either, see
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.5_axes.md.

    Attributes:
        name: Name of the axis/variable
        min: Minimum value (optional, defaults to -inf)
        max: Maximum value (optional, defaults to +inf)
    """

    model_config = ConfigDict(serialize_by_alias=True)

    v_min: float | None = Field(
        default=None, alias="min", repr=False, exclude_if=lambda v: v is None
    )
    v_max: float | None = Field(
        default=None, alias="max", repr=False, exclude_if=lambda v: v is None
    )

    @model_validator(mode="before")
    @classmethod
    def reject_null_bounds(cls, data: Any) -> Any:
        """Reject ``null`` bounds: an unbounded side omits the field."""
        if isinstance(data, dict):
            for field in ("min", "max"):
                if field in data and data[field] is None:
                    msg = (
                        f"{cls.__name__} '{data.get('name')}': {field} must not be "
                        f"null; omit it for an unbounded domain"
                    )
                    raise ValueError(msg)
        return data

    @property
    def min(self) -> float:
        """Returns defined minimum or (negative) :data:`np.inf <numpy.inf>`"""
        return -np.inf if self.v_min is None else self.v_min

    @property
    def max(self) -> float:
        """Returns defined maximum or (positive) :data:`np.inf <numpy.inf>`"""
        return np.inf if self.v_max is None else self.v_max

    @model_validator(mode="after")
    def check_min_le_max(self) -> ContinuousAxis:
        """Validate that max >= min when both are provided."""
        if self.max < self.min:
            msg = f"{type(self).__name__} '{self.name}': max ({self.max}) must be >= min ({self.min})"
            raise ValueError(msg)
        return self

    def __repr__(self) -> str:
        # Determine interval brackets
        left_bracket = "[" if self.min > -np.inf else "("
        right_bracket = "]" if self.max < np.inf else ")"

        # Determine displayed bounds
        min_str = f"{self.min:g}" if self.min > -np.inf else "-∞"
        max_str = f"{self.max:g}" if self.max < np.inf else "+∞"

        return f"{type(self).__name__}({self.name} ∈ {left_bracket}{min_str}, {max_str}{right_bracket})"


class UnbinnedAxis(ContinuousAxis):
    """
    Continuous axis of a data set.

    Data sets define observable domains, never fit parameters, so the axis
    carries no ``value`` or ``const``; and it carries no binning
    (``nbins``/``edges``), which would make it a binned axis.

    Attributes:
        name: Name of the axis/variable
        min: Minimum value (optional, defaults to -inf)
        max: Maximum value (optional, defaults to +inf)
    """

    forbidden_fields: ClassVar[tuple[str, ...]] = (
        "nbins",
        "edges",
        "categories",
        "value",
        "const",
    )

    def to_hist(self) -> Any:
        """
        Convert this axis to a hist.axis object.

        This is a base implementation that should be overridden by subclasses
        that have specific binning information (like BinnedAxis).

        Returns:
            A hist.axis object

        Raises:
            ValueError: If axis has insufficient binning information
        """
        msg = f"UnbinnedAxis '{self.name}' does not have binning information for histogram conversion"
        raise ValueError(msg)


class CategoricalAxis(Axis):
    """
    Axis for a discrete variable taking one of a finite set of named states.

    In binned data, a categorical axis with ``n`` categories behaves like a
    binned axis with ``n`` bins, the bin index being the position of the
    category in ``categories``.

    Attributes:
        name: Name of the axis/variable
        categories: Unique names of the allowed states
    """

    forbidden_fields: ClassVar[tuple[str, ...]] = (
        "min",
        "max",
        "nbins",
        "edges",
        "value",
        "const",
    )

    categories: list[str] = Field(repr=False)

    @field_validator("categories")
    @classmethod
    def check_categories(cls, categories: list[str]) -> list[str]:
        """Require at least one category and no duplicates."""
        if not categories:
            msg = "a categorical axis needs at least one category"
            raise ValueError(msg)
        if len(set(categories)) != len(categories):
            msg = f"categories must be unique, got {categories}"
            raise ValueError(msg)
        return categories

    @property
    def nbins(self) -> int:
        """Number of categories, the number of bins of the axis in binned data."""
        return len(self.categories)

    def to_hist(self) -> hist.axis.StrCategory:
        """
        Convert this axis to a hist.axis object.

        Returns:
            A hist.axis.StrCategory object with the categories in order
        """
        return hist.axis.StrCategory(self.categories, name=self.name)


class FixedAxis(Axis):
    """
    Domain axis fixing a parameter to a single value.

    The parameter is constant at ``value`` and not free; a parameter point
    used with the domain must not assign it a different value. Fixed axes
    appear only in domains, see
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.5_domains.md.

    Attributes:
        name: Name of the parameter
        value: The value of the parameter
    """

    forbidden_fields: ClassVar[tuple[str, ...]] = (
        "min",
        "max",
        "nbins",
        "edges",
        "categories",
        "const",
    )

    value: float = Field(repr=False)


class DomainCoordinateAxis(ContinuousAxis):
    """
    Continuous axis of a domain, with optional bounds and default binning.

    Represents a coordinate axis in a parameter domain, where bounds
    may be fully specified, partially specified, or unbounded (infinite).
    ``nbins`` or ``edges`` give a default binning, e.g. for plotting; the
    axis stays continuous. ``nbins`` requires both bounds, and with
    ``edges`` the first and last edges are the bounds.

    Attributes:
        name: Name of the axis/variable
        min: Minimum value (optional, defaults to -inf)
        max: Maximum value (optional, defaults to +inf)
        nbins: Number of equal-width bins of the default binning (optional)
        edges: Bin edges of the default binning (optional)

    Examples:
        Create an unbounded domain axis:

        >>> from pyhs3.axes import DomainCoordinateAxis
        >>> axis = DomainCoordinateAxis(name="x")
        >>> axis
        DomainCoordinateAxis(x ∈ (-∞, +∞))

        Create a lower-bounded domain:

        >>> axis = DomainCoordinateAxis(name="x", min=-5)
        >>> axis
        DomainCoordinateAxis(x ∈ [-5, +∞))

        Create an upper-bounded domain:

        >>> axis = DomainCoordinateAxis(name="x", max=10)
        >>> axis
        DomainCoordinateAxis(x ∈ (-∞, 10])

        Create a fully bounded domain:

        >>> axis = DomainCoordinateAxis(name="x", min=0, max=1)
        >>> axis
        DomainCoordinateAxis(x ∈ [0, 1])

        Integers are displayed without trailing .0:

        >>> axis = DomainCoordinateAxis(name="x", min=0.0, max=5.0)
        >>> axis
        DomainCoordinateAxis(x ∈ [0, 5])

        The edges of a default binning give the bounds:

        >>> axis = DomainCoordinateAxis(name="x", edges=[0, 1, 2, 5, 10])
        >>> axis
        DomainCoordinateAxis(x ∈ [0, 10])
    """

    forbidden_fields: ClassVar[tuple[str, ...]] = ("categories", "value", "const")

    nbins: int | None = Field(default=None, repr=False, exclude_if=lambda v: v is None)
    edges: list[float] | None = Field(
        default=None, repr=False, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def check_default_binning(self) -> DomainCoordinateAxis:
        """Validate the default binning against the bounds."""
        if self.nbins is not None and self.edges is not None:
            msg = f"DomainCoordinateAxis '{self.name}' must not contain both nbins and edges"
            raise ValueError(msg)
        if self.nbins is not None:
            if self.v_min is None or self.v_max is None:
                msg = f"DomainCoordinateAxis '{self.name}': nbins requires both min and max"
                raise ValueError(msg)
            _check_nbins(self, self.nbins)
        if self.edges is not None:
            for field, bound in (("min", self.v_min), ("max", self.v_max)):
                if bound is not None:
                    msg = f"DomainCoordinateAxis '{self.name}' must not contain '{field}' alongside edges"
                    raise ValueError(msg)
            _check_edges(self, self.edges)
        return self

    @property
    def min(self) -> float:
        """Returns the first edge, the defined minimum or (negative) :data:`np.inf <numpy.inf>`"""
        if self.edges is not None:
            return self.edges[0]
        return super().min

    @property
    def max(self) -> float:
        """Returns the last edge, the defined maximum or (positive) :data:`np.inf <numpy.inf>`"""
        if self.edges is not None:
            return self.edges[-1]
        return super().max


def _binned_axis_discriminator(v: Any) -> str | None:
    if isinstance(v, dict):
        if "edges" in v and "nbins" not in v:
            return "irregular"
        if "nbins" in v and "edges" not in v:
            return "regular"
        return None

    # Already-constructed model case
    if isinstance(v, IrregularAxis):
        return "irregular"
    if isinstance(v, RegularAxis):
        return "regular"

    return None


BinnedAxis = Annotated[
    (
        Annotated[RegularAxis, Tag("regular")]
        | Annotated[IrregularAxis, Tag("irregular")]
    ),
    Discriminator(_binned_axis_discriminator),
    custom_error_msg(
        {
            "union_tag_not_found": "Unknown axis {input}'. You must specify either regular binning (nbins/min/max) or irregular binning (edges).",
            "missing": "{input_value['name']} is missing {loc}",
        }
    ),
]


class BinnedAxes(NamedCollection[BinnedAxis]):
    """
    Collection of binned axis.
    """

    def get_total_bins(self) -> int:
        """Calculate total number of bins across all axes."""
        total = 1
        for axis in self:
            total *= axis.nbins
        return total


def _data_axis_discriminator(v: Any) -> str | None:
    """Type an axis of a data set by its fields (HS3 v0.3 section 3.5).

    ``categories`` makes an axis categorical; otherwise ``nbins`` makes it
    regular binned and ``edges`` irregular binned; otherwise it is continuous.
    """
    if isinstance(v, dict):
        if "categories" in v:
            return "categorical"
        if "nbins" in v and "edges" in v:
            return None
        if "nbins" in v:
            return "regular"
        if "edges" in v:
            return "irregular"
        return "continuous"

    # Already-constructed model case
    for tag, cls in (
        ("categorical", CategoricalAxis),
        ("regular", RegularAxis),
        ("irregular", IrregularAxis),
        ("continuous", UnbinnedAxis),
    ):
        if isinstance(v, cls):
            return tag

    return None


UnbinnedDataAxis = Annotated[
    (
        Annotated[UnbinnedAxis, Tag("continuous")]
        | Annotated[CategoricalAxis, Tag("categorical")]
    ),
    Discriminator(_data_axis_discriminator),
    custom_error_msg(
        {
            "union_tag_invalid": "An unbinned data set takes continuous or categorical axes, not a {tag} binned axis.",
            "union_tag_not_found": "An axis must not contain both nbins and edges.",
        }
    ),
]
"""Axis of unbinned data, which is continuous or categorical."""

BinnedDataAxis = Annotated[
    (
        Annotated[RegularAxis, Tag("regular")]
        | Annotated[IrregularAxis, Tag("irregular")]
        | Annotated[CategoricalAxis, Tag("categorical")]
    ),
    Discriminator(_data_axis_discriminator),
    custom_error_msg(
        {
            "union_tag_invalid": "A binned data set takes binned (nbins or edges) or categorical axes, not a {tag} axis.",
            "union_tag_not_found": "An axis must not contain both nbins and edges.",
        }
    ),
]
"""Axis of binned data, which is regular binned, irregular binned or categorical."""


def _domain_axis_discriminator(v: Any) -> str | None:
    """Type a domain axis by its fields (HS3 v0.3 section 2.5).

    ``categories`` makes an axis categorical, ``value`` fixed, and any other
    axis is continuous, also with a default binning (``nbins``/``edges``).
    """
    if isinstance(v, dict):
        if "categories" in v:
            return "categorical"
        if "value" in v:
            return "fixed"
        return "continuous"

    # Already-constructed model case
    for tag, cls in (
        ("categorical", CategoricalAxis),
        ("fixed", FixedAxis),
        ("continuous", DomainCoordinateAxis),
    ):
        if isinstance(v, cls):
            return tag

    return None


DomainAxis = Annotated[
    (
        Annotated[DomainCoordinateAxis, Tag("continuous")]
        | Annotated[FixedAxis, Tag("fixed")]
        | Annotated[CategoricalAxis, Tag("categorical")]
    ),
    Discriminator(_domain_axis_discriminator),
]
"""Axis of a domain, which is continuous, fixed or categorical."""


class UnbinnedAxes(NamedCollection[UnbinnedAxis]):
    """
    Collection of UnbinnedAxis.
    """

    root: list[UnbinnedAxis] = Field(default_factory=list)


class Axes(NamedCollection[BinnedAxis | UnbinnedAxis]):
    """
    Collection of BinnedAxis | UnbinnedAxis.
    """

    root: list[BinnedAxis | UnbinnedAxis] = Field(default_factory=list)


class DomainAxes(NamedCollection[DomainAxis]):
    """
    Collection of DomainAxis.
    """

    root: list[DomainAxis] = Field(default_factory=list)

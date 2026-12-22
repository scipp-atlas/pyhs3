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
from typing import Annotated, Any

import hist
import numpy as np
from pydantic import (
    ConfigDict,
    Discriminator,
    Field,
    PositiveInt,
    Tag,
    field_validator,
    model_validator,
)

from pyhs3.collections import NamedCollection, NamedModel
from pyhs3.exceptions import custom_error_msg


class Axis(NamedModel):
    """
    Base axis specification for data coordinates.

    The type of an axis is determined structurally by its fields, so each
    type of axis rejects any field it does not define.

    Attributes:
        name: Name of the axis/variable
    """

    model_config = ConfigDict(extra="forbid")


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

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:axes-binned"

    nbins: PositiveInt = Field(repr=False)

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

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:axes-binned"

    edges: list[float] = Field(min_length=2, repr=False)

    @model_validator(mode="after")
    def validate_binning(self) -> IrregularAxis:
        """Require the bin edges in strictly ascending order."""
        for prev, curr in pairwise(self.edges):
            if curr <= prev:
                msg = f"{type(self).__name__} '{self.name}' edges must be in ascending order"
                raise ValueError(msg)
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

    v_min: float = Field(
        default=-np.inf, alias="min", repr=False, exclude_if=lambda v: v == -np.inf
    )
    v_max: float = Field(
        default=np.inf, alias="max", repr=False, exclude_if=lambda v: v == np.inf
    )

    @property
    def min(self) -> float:
        """Returns defined minimum or (negative) :data:`np.inf <numpy.inf>`"""
        return self.v_min

    @property
    def max(self) -> float:
        """Returns defined maximum or (positive) :data:`np.inf <numpy.inf>`"""
        return self.v_max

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

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:axes-continuous"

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

    hs3_since = "0.3"
    hs3_ref = "hs3.sec:axes-categorical"

    categories: list[str] = Field(min_length=1, repr=False)

    @field_validator("categories")
    @classmethod
    def check_categories(cls, categories: list[str]) -> list[str]:
        """Require unique categories."""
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

    hs3_since = "0.3"

    value: float = Field(repr=False)


class DomainCoordinateAxis(ContinuousAxis):
    """
    Continuous axis of a domain, with optional bounds.

    Represents a coordinate axis in a parameter domain, where bounds
    may be fully specified, partially specified, or unbounded (infinite).

    Attributes:
        name: Name of the axis/variable
        min: Minimum value (optional, defaults to -inf)
        max: Maximum value (optional, defaults to +inf)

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
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:axes-continuous"


def _axis_discriminator(v: Any) -> str | None:
    """Type an axis by its fields (HS3 v0.3 sections 2.5 and 3.5).

    ``categories`` makes an axis categorical, ``value`` fixed, ``nbins``
    regular binned and ``edges`` irregular binned; any other axis is
    continuous.  Each axis union accepts only some of these tags, and
    pydantic reports any other tag as ``union_tag_invalid``.
    """
    if isinstance(v, dict):
        if "categories" in v:
            return "categorical"
        if "value" in v:
            return "fixed"
        if "nbins" in v:
            return "regular"
        if "edges" in v:
            return "irregular"
        return "continuous"

    # Already-constructed model case
    for tag, cls in (
        ("categorical", CategoricalAxis),
        ("fixed", FixedAxis),
        ("regular", RegularAxis),
        ("irregular", IrregularAxis),
        ("continuous", ContinuousAxis),
    ):
        if isinstance(v, cls):
            return tag

    return None


BinnedAxis = Annotated[
    (
        Annotated[RegularAxis, Tag("regular")]
        | Annotated[IrregularAxis, Tag("irregular")]
    ),
    Discriminator(_axis_discriminator),
    custom_error_msg(
        {
            "union_tag_invalid": "Unknown axis {input}'. You must specify either regular binning (nbins/min/max) or irregular binning (edges).",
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


UnbinnedDataAxis = Annotated[
    (
        Annotated[UnbinnedAxis, Tag("continuous")]
        | Annotated[CategoricalAxis, Tag("categorical")]
    ),
    Discriminator(_axis_discriminator),
    custom_error_msg(
        {
            "union_tag_invalid": "An unbinned data set takes continuous or categorical axes, not a {tag} axis.",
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
    Discriminator(_axis_discriminator),
    custom_error_msg(
        {
            "union_tag_invalid": "A binned data set takes binned (nbins or edges) or categorical axes, not a {tag} axis.",
        }
    ),
]
"""Axis of binned data, which is regular binned, irregular binned or categorical."""


# A domain axis with nbins or edges remains continuous (HS3 v0.3 section 2.5):
# the binning is only a default binning, e.g. for plotting, so a regular or
# irregular binned domain axis bounds a parameter like a continuous one.
DomainAxis = Annotated[
    (
        Annotated[DomainCoordinateAxis, Tag("continuous")]
        | Annotated[RegularAxis, Tag("regular")]
        | Annotated[IrregularAxis, Tag("irregular")]
        | Annotated[FixedAxis, Tag("fixed")]
        | Annotated[CategoricalAxis, Tag("categorical")]
    ),
    Discriminator(_axis_discriminator),
]
"""Axis of a domain, which is continuous (optionally with a default binning), fixed or categorical."""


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

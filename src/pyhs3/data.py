"""
HS3 Data implementations.

Provides Pydantic classes for handling HS3 data specifications
including point data, unbinned data, binned data with uncertainties, and
combined data sets.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal

import hist
import numpy as np
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    model_validator,
)

from pyhs3.axes import (
    Axis,
    BinnedDataAxis,
    CategoricalAxis,
    UnbinnedAxis,
    UnbinnedDataAxis,
)
from pyhs3.collections import HS3Item, NamedCollection, NamedModel
from pyhs3.exceptions import custom_error_msg


def _unique_axis_names[AxisT: Axis](axes: list[AxisT]) -> list[AxisT]:
    """Require each axis name once: an axis name identifies one variate."""
    names = [axis.name for axis in axes]
    for name in names:
        if names.count(name) > 1:
            msg = f"the axes list the axis name {name!r} more than once"
            raise ValueError(msg)
    return axes


class GaussianUncertainty(HS3Item):
    """
    Gaussian uncertainty specification for data.

    Attributes:
        type: Must be "gaussian_uncertainty"
        sigma: Standard deviations for each data point
        correlation: Correlation matrix or 0 for no correlation
    """

    hs3_since = "0.2"

    type: Literal["gaussian_uncertainty"] = Field(
        default="gaussian_uncertainty", repr=False
    )
    sigma: list[float] = Field(..., repr=False)
    correlation: list[list[float]] | Literal[0] = Field(default=0, repr=False)

    @model_validator(mode="after")
    def validate_correlation(self) -> GaussianUncertainty:
        """Validate correlation matrix dimensions."""
        if self.correlation != 0:
            n = len(self.sigma)
            if len(self.correlation) != n:
                msg = f"Correlation matrix must be {n}x{n} to match sigma length"
                raise ValueError(msg)
            for row in self.correlation:  # pylint: disable=not-an-iterable
                if len(row) != n:
                    msg = f"Correlation matrix must be {n}x{n} to match sigma length"
                    raise ValueError(msg)
        return self


class Datum(NamedModel):
    """
    Base class for HS3 data specifications.

    Provides the foundation for all data implementations,
    handling common properties like name and type identification.

    Attributes:
        name: Custom string identifier for the data
        type: Type identifier for the data format
    """

    type: str = Field(..., repr=False)

    def axis_values(self) -> dict[str, tuple[Axis, tuple[Any, ...]]]:
        """The observed values of each axis, keyed by axis name.

        Two data sets that agree on an axis and on these values supply the
        same observed values for it. A data set without axes has none.
        """
        return {}


def check_selection_keys(
    owner: str, columns: Sequence[str], keys: Sequence[Sequence[str]]
) -> None:
    """Require one label per column in every key, and no key twice.

    HS3 v0.3, Selection keys
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.5_domains.md):
    a ``key`` holds one label per entry of ``columns``, and no two
    ``components`` of a structure may have the same ``key``.

    Raises:
        ValueError: For a key of the wrong length or a repeated key.
    """
    seen: set[tuple[str, ...]] = set()
    for key in keys:
        if len(key) != len(columns):
            msg = (
                f"{owner}: key {list(key)} has {len(key)} label(s), but columns "
                f"{list(columns)} need one per column"
            )
            raise ValueError(msg)
        if tuple(key) in seen:
            msg = f"{owner}: key {list(key)} is listed more than once"
            raise ValueError(msg)
        seen.add(tuple(key))


class PointData(Datum):
    """
    Point data specification for single measurements.

    Represents a single measured value with optional uncertainty.

    Attributes:
        name: Custom string identifier
        type: Must be "point"
        value: Measured value
        uncertainty: Optional uncertainty/error
        axes: Optional axes for observable bounds (for normalization)
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.point-data"

    type: Literal["point"] = Field(default="point", repr=False)
    value: float = Field(..., repr=False)
    uncertainty: float | None = Field(default=None, repr=False)
    axes: list[UnbinnedAxis] | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_point_axes(self) -> PointData:
        """Validate that a point has at most one axis, naming its variate."""
        if self.axes is not None and len(self.axes) != 1:
            msg = f"Point data '{self.name}' must have exactly one axis, got {len(self.axes)}"
            raise ValueError(msg)
        return self

    @property
    def entries(self) -> list[list[float]] | None:
        """
        The point as a one-entry unbinned dataset, shape (1, 1).

        ``None`` without ``axes``: only the axis name identifies which variate
        of the paired distribution the value belongs to, and HS3 allows
        ``axes`` to be absent.
        """
        if self.axes is None:
            return None
        return [[self.value]]

    def axis_values(self) -> dict[str, tuple[Axis, tuple[Any, ...]]]:
        """The value of the point for its axis, if it has one."""
        return {axis.name: (axis, (self.value,)) for axis in self.axes or []}


class UnbinnedData(Datum):
    """
    Unbinned data specification for multiple data points.

    Represents individual data points in multi-dimensional space
    with optional weights and uncertainties.

    Attributes:
        name: Custom string identifier
        type: Must be "unbinned"
        entries: Array of coordinate arrays for each data point; the column of
            a categorical axis holds one of its ``categories`` per entry
        axes: Axis specifications defining coordinate system: continuous
            (:class:`~pyhs3.axes.UnbinnedAxis`, optional bounds) or
            :class:`~pyhs3.axes.CategoricalAxis`
        weights: Optional weights for each entry
        entries_uncertainties: Optional uncertainties for each coordinate
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.unbinned-data"

    type: Literal["unbinned"] = Field(default="unbinned", repr=False)
    entries: list[list[float | str]] = Field(..., repr=False)
    axes: Annotated[list[UnbinnedDataAxis], AfterValidator(_unique_axis_names)] = Field(
        ..., repr=False
    )
    weights: list[float] | None = Field(default=None, repr=False)
    entries_uncertainties: list[list[float]] | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_unbinned_data(self) -> UnbinnedData:
        """Validate consistency of unbinned data arrays."""
        n_entries = len(self.entries)

        # Check weights length
        if self.weights is not None and len(self.weights) != n_entries:
            msg = f"Weights array length ({len(self.weights)}) must match entries length ({n_entries})"
            raise ValueError(msg)

        # Check uncertainties shape
        if self.entries_uncertainties is not None:
            if len(self.entries_uncertainties) != n_entries:
                msg = f"Uncertainties array length ({len(self.entries_uncertainties)}) must match entries length ({n_entries})"
                raise ValueError(msg)

            # Check each entry has same dimensionality
            if n_entries > 0:
                expected_dims = len(self.entries[0])
                for i, entry_unc in enumerate(self.entries_uncertainties):
                    if len(entry_unc) != expected_dims:
                        msg = f"Entry uncertainties[{i}] has {len(entry_unc)} dimensions, expected {expected_dims}"
                        raise ValueError(msg)

        # Check entries dimensionality matches axes
        if n_entries > 0:
            entry_dims = len(self.entries[0])
            if entry_dims != len(self.axes):
                msg = f"Entry dimensionality ({entry_dims}) must match number of axes ({len(self.axes)})"
                raise ValueError(msg)

            # Check all entries have same dimensionality
            for i, entry in enumerate(self.entries):
                if len(entry) != entry_dims:
                    msg = (
                        f"Entry[{i}] has {len(entry)} dimensions, expected {entry_dims}"
                    )
                    raise ValueError(msg)

            self._check_entry_types()

        return self

    def _check_entry_types(self) -> None:
        """Require a category string in categorical columns and a number elsewhere.

        Raises ``ValueError`` rather than ``TypeError`` for a wrong type, since
        pydantic turns only ``ValueError`` into a validation error.
        """
        for i, entry in enumerate(self.entries):
            for axis, value in zip(self.axes, entry, strict=True):
                if isinstance(axis, CategoricalAxis):
                    if not isinstance(value, str):
                        msg = f"Entry[{i}] column '{axis.name}' must hold a category string, got {value!r}"
                        raise ValueError(msg)  # noqa: TRY004
                    if value not in axis.categories:
                        msg = f"Entry[{i}] column '{axis.name}': {value!r} is not one of the categories {axis.categories}"
                        raise ValueError(msg)
                elif isinstance(value, str):
                    msg = f"Entry[{i}] column '{axis.name}' must hold a number, got {value!r}"
                    raise ValueError(msg)  # noqa: TRY004

    def axis_values(self) -> dict[str, tuple[Axis, tuple[Any, ...]]]:
        """The column of each axis, one value per entry."""
        return {
            axis.name: (axis, tuple(entry[i] for entry in self.entries))
            for i, axis in enumerate(self.axes)
        }

    @property
    def weighted_entries(self) -> np.ndarray:
        """
        Entries array with each row multiplied by its event weight.

        Returns a numpy array of shape ``(n_events, n_axes)`` — the same
        structure as ``entries`` — where each row ``i`` is scaled by
        ``weights[i]``.  When no weights are present the result equals
        ``np.array(self.entries)``.

        Axis values can be extracted with standard numpy indexing, e.g.
        ``data.weighted_entries[:, 0]`` for the first observable.  Threshold
        filtering and sorting are left to the caller::

            vals = data.weighted_entries[:, 0]
            vals = np.sort(vals[np.abs(vals) > 1e-6])

        Returns:
            ndarray of shape (n_events, n_axes)
        """
        if not self.entries:
            return np.empty((0, len(self.axes)), dtype=np.float64)
        arr = np.asarray(self.entries, dtype=np.float64)
        if self.weights is not None:
            arr = arr * np.asarray(self.weights, dtype=np.float64)[:, np.newaxis]
        return arr

    def to_hist(
        self, nbins: int = 50
    ) -> hist.Hist[hist.storage.Weight | hist.storage.Double]:
        """
        Convert to scikit-hep hist.Hist object by binning entries.

        Creates a hist.Hist histogram by binning the unbinned entries according
        to the axis specifications. The resulting histogram can be plotted using
        matplotlib or other visualization tools.

        Args:
            nbins: Number of bins to use for each continuous axis (default: 50)

        Returns:
            hist.Hist: Histogram representation with:
                - Axes matching the data axes
                - Values from binned entries
                - Weights if provided

        Examples:
            >>> entries = [[0.5], [1.2], [1.8]]
            >>> axes = [UnbinnedAxis(name="x", min=0, max=3)]
            >>> data = UnbinnedData(
            ...     name="example",
            ...     type="unbinned",
            ...     entries=entries,
            ...     axes=axes
            ... )
            >>> data.to_hist(nbins=3)
            Hist(Regular(3, 0, 3, name='x'), storage=Double()) # Sum: 3.0
        """
        # Convert axes to hist.axis objects
        # UnbinnedAxis doesn't have to_hist(), so create Regular axes manually
        hist_axes: list[hist.axis.Regular | hist.axis.StrCategory] = []
        for axis in self.axes:
            if isinstance(axis, CategoricalAxis):
                hist_axes.append(axis.to_hist())
            else:
                hist_axes.append(
                    hist.axis.Regular(nbins, axis.min, axis.max, name=axis.name)
                )

        # Create histogram with appropriate storage
        storage = (
            hist.storage.Weight() if self.weights is not None else hist.storage.Double()
        )
        h = hist.Hist(*hist_axes, storage=storage)  # ty: ignore[invalid-argument-type]

        # Transpose entries from [[x1, y1], [x2, y2]] to [[x1, x2], [y1, y2]]
        if len(self.entries) > 0:
            entries_transposed = list(zip(*self.entries, strict=True))
            # Convert to numpy arrays for filling
            fill_args = [np.array(coord_list) for coord_list in entries_transposed]

            # Fill the histogram
            if self.weights is not None:
                h.fill(*fill_args, weight=np.array(self.weights))
            else:
                h.fill(*fill_args)

        return h


class BinnedData(Datum):
    """
    Binned data specification for histogram data.

    Represents binned/histogram data in multi-dimensional space
    with optional uncertainties and correlations.

    Attributes:
        name: Custom string identifier
        type: Must be "binned"
        contents: Bin contents array
        axes: Axis specifications defining binning: binned
            (:class:`~pyhs3.axes.RegularAxis`, :class:`~pyhs3.axes.IrregularAxis`)
            or :class:`~pyhs3.axes.CategoricalAxis`, one bin per category
        uncertainty: Optional uncertainty specification
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:binned-data"

    type: Literal["binned"] = Field(default="binned", repr=False)
    contents: list[float] = Field(..., repr=False)
    axes: Annotated[list[BinnedDataAxis], AfterValidator(_unique_axis_names)] = Field(
        ..., repr=False
    )
    uncertainty: GaussianUncertainty | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_binned_data(self) -> BinnedData:
        """Validate binned data consistency."""
        # Calculate expected number of bins
        # BinnedAxis.validate_binning already ensures each axis has valid binning
        expected_bins = 1
        for axis in self.axes:
            expected_bins *= axis.nbins

        # Check contents length
        if len(self.contents) != expected_bins:
            msg = f"Contents array length ({len(self.contents)}) must match expected number of bins ({expected_bins})"
            raise ValueError(msg)

        # Check uncertainty consistency
        if self.uncertainty is not None and len(self.uncertainty.sigma) != len(
            self.contents
        ):
            msg = f"Uncertainty sigma length ({len(self.uncertainty.sigma)}) must match contents length ({len(self.contents)})"
            raise ValueError(msg)

        return self

    def axis_values(self) -> dict[str, tuple[Axis, tuple[Any, ...]]]:
        """The bin contents, for each axis.

        The observed values of binned data are its bin counts, which no
        single axis holds.
        """
        contents = tuple(self.contents)
        return {axis.name: (axis, contents) for axis in self.axes}

    def to_hist(self) -> hist.Hist[hist.storage.Weight | hist.storage.Double]:
        """
        Convert to scikit-hep hist.Hist object for visualization.

        Creates a hist.Hist histogram from this binned data. The resulting
        histogram can be plotted using matplotlib or other visualization tools.

        Note:
            Correlation matrices in uncertainties are not preserved. Only the
            sigma values (standard deviations) are included as histogram variances.

        Returns:
            hist.Hist: Histogram representation with:
                - Axes matching the data axes
                - Values from contents
                - Variances from uncertainties if present

        Examples:
            >>> data = BinnedData(
            ...     name="example",
            ...     type="binned",
            ...     contents=[10, 20, 15],
            ...     axes=[{"name": "x", "min": 0, "max": 3, "nbins": 3}]
            ... )
            >>> data.to_hist()
            Hist(Regular(3, 0, 3, name='x'), storage=Double()) # Sum: 45.0
        """
        # Convert axes to hist.axis objects
        hist_axes = [axis.to_hist() for axis in self.axes]

        # Create histogram with appropriate storage
        storage = (
            hist.storage.Weight()
            if self.uncertainty is not None
            else hist.storage.Double()
        )
        h = hist.Hist(*hist_axes, storage=storage)  # ty: ignore[invalid-argument-type]

        # Calculate shape from axes; contents are flattened row-major (last
        # axis fastest, HS3 v0.3 section 3.5), which is numpy's C order.
        shape = tuple(axis.nbins for axis in self.axes)

        # Reshape contents for assignment
        if self.uncertainty is not None:
            # Reshape both contents and variances
            contents_nd = np.array(self.contents).reshape(shape)
            variances_nd = np.square(self.uncertainty.sigma).reshape(shape)

            stacked = np.stack([contents_nd, variances_nd], axis=-1)
            h[...] = stacked
        else:
            # Reshape and set contents using view
            contents_nd = np.array(self.contents).reshape(shape)
            h[...] = contents_nd

        return h


class CombinedDataComponent(BaseModel):
    """
    One sub-data set of a combined data set.

    Attributes:
        key: One label per entry of the combined data set's ``columns``
        dataset: Name of the referenced data set
    """

    model_config = ConfigDict(extra="forbid")

    key: list[str]
    dataset: str
    _target: Datum | None = PrivateAttr(default=None)

    @property
    def target(self) -> Datum:
        """The data set ``dataset`` names, as the workspace resolved it."""
        if self._target is None:
            msg = f"The data set '{self.dataset}' is not resolved; a Workspace resolves it"
            raise RuntimeError(msg)
        return self._target

    def resolve(self, target: Datum) -> None:
        """Set the data set ``dataset`` names."""
        self._target = target


class CombinedData(Datum):
    """
    Combined data set: sub-data sets selected by key.

    HS3 v0.3, Combined data set
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.3_data.md):
    each entry of ``components`` assigns a data set to one ``key``, for the
    component of a ``combined_dist`` with the same ``key``. The labels of
    each column are the ``categories`` of a categorical axis of that name in
    the domains, which introduces no observable. A combined data set has no
    ``axes`` of its own, and its ``components`` need not cover every key.

    Attributes:
        name: Custom string identifier
        type: Must be "combined"
        columns: Names of the selection columns
        components: The sub-data set of each key
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.combined-data-set"

    model_config = ConfigDict(extra="forbid")

    type: Literal["combined"] = Field(default="combined", repr=False)
    columns: list[str] = Field(..., repr=False)
    components: list[CombinedDataComponent] = Field(..., repr=False)

    @model_validator(mode="after")
    def validate_keys(self) -> CombinedData:
        """Require one label per column in each key, and each key once."""
        check_selection_keys(
            f"Combined data '{self.name}'",
            self.columns,
            [component.key for component in self.components],
        )
        return self


# Type alias for all data types using discriminated union
DataType = Annotated[
    PointData | UnbinnedData | BinnedData | CombinedData, Field(discriminator="type")
]


class Data(NamedCollection[DataType]):
    """
    Collection of HS3 data specifications.

    Manages a set of data instances that define observed data
    for likelihood evaluations. Provides dict-like access to data by name.
    """

    root: Annotated[
        list[DataType],
        custom_error_msg(
            {
                "union_tag_not_found": "Data entry missing required 'type' field. Expected one of: 'point', 'unbinned', 'binned', 'combined'",
                "union_tag_invalid": "Unknown data type '{tag}' does not match any of the expected types: {expected_tags}",
            }
        ),
    ] = Field(default_factory=list)

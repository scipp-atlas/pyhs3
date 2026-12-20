"""
Tests for axis module.

Test axis classes including Axis, UnbinnedAxis, BinnedAxis discriminated union
functionality with RegularAxis and IrregularAxis.
"""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from pyhs3.axes import (
    Axes,
    Axis,
    BinnedAxes,
    BinnedAxis,
    BoundedAxis,
    CategoricalAxis,
    ContinuousAxis,
    DomainAxis,
    DomainCoordinateAxis,
    FixedAxis,
    IrregularAxis,
    RegularAxis,
    UnbinnedAxis,
    _binned_axis_discriminator,
)

hist = pytest.importorskip("hist", reason="hist not installed")

binned_axis_adapter = TypeAdapter(BinnedAxis)
domain_axis_adapter = TypeAdapter(DomainAxis)


def make_binned_axis(**kwargs):
    return binned_axis_adapter.validate_python(kwargs)


class TestAxis:
    """Tests for the base Axis class."""

    def test_axis_rejects_fields_it_does_not_define(self):
        """An axis is typed by its fields, so a field of another axis type is an error."""
        with pytest.raises(
            ValidationError, match="min\n  Extra inputs are not permitted"
        ):
            Axis(name="test_var", min=0.0, max=10.0)


class TestBoundedAxis:
    """Tests for the BoundedAxis class."""

    def test_bounded_axis_creation(self):
        """Test BoundedAxis creation with required min/max."""
        axis = BoundedAxis(name="x", min=0.0, max=5.0)
        assert axis.name == "x"
        assert axis.min == 0.0
        assert axis.max == 5.0

    def test_bounded_axis_min_required(self):
        """Test that BoundedAxis requires min."""
        with pytest.raises(ValidationError, match="Field required"):
            BoundedAxis(name="x", max=5.0)

    def test_bounded_axis_max_required(self):
        """Test that BoundedAxis requires max."""
        with pytest.raises(ValidationError, match="Field required"):
            BoundedAxis(name="x", min=0.0)

    def test_bounded_axis_validation_max_less_than_min_raises_error(self):
        """Test that BoundedAxis validation raises ValueError when max < min."""
        with pytest.raises(
            ValueError,
            match=r"BoundedAxis 'test_param': max \(5\.0\) must be >= min \(10\.0\)",
        ):
            BoundedAxis(name="test_param", min=10.0, max=5.0)

    def test_bounded_axis_validation_max_equal_min_allowed(self):
        """Test that BoundedAxis allows max == min."""
        axis = BoundedAxis(name="test_param", min=5.0, max=5.0)
        assert axis.min == 5.0
        assert axis.max == 5.0

    def test_bounded_axis_validation_max_greater_than_min_allowed(self):
        """Test that BoundedAxis allows max > min."""
        axis = BoundedAxis(name="test_param", min=5.0, max=10.0)
        assert axis.min == 5.0
        assert axis.max == 10.0

    def test_unbinned_axis_is_continuous_axis(self):
        """UnbinnedAxis is a continuous axis, whose bounds are optional."""
        axis = UnbinnedAxis(name="x", min=0.0, max=5.0)
        assert isinstance(axis, ContinuousAxis)
        assert not isinstance(axis, BoundedAxis)

    def test_regular_axis_is_bounded_axis(self):
        """Test that RegularAxis is an instance of BoundedAxis."""
        axis = RegularAxis(name="x", min=0.0, max=5.0, nbins=10)
        assert isinstance(axis, BoundedAxis)


class TestUnbinnedAxis:
    """Tests for the UnbinnedAxis class."""

    def test_unbinned_axis_creation(self):
        """Test UnbinnedAxis creation with required min/max."""
        axis = UnbinnedAxis(name="x", min=0.0, max=5.0)
        assert axis.name == "x"
        assert axis.min == 0.0
        assert axis.max == 5.0

    def test_unbinned_axis_creation_name_only(self):
        """A continuous axis without bounds is unbounded on both sides (HS3 v0.3 section 3.5)."""
        axis = UnbinnedAxis(name="test_param")
        assert axis.min == float("-inf")
        assert axis.max == float("inf")
        assert axis.model_dump() == {"name": "test_param"}

    def test_unbinned_axis_min_only(self):
        """An absent max means unbounded from above."""
        axis = UnbinnedAxis(name="x", min=0.0)
        assert axis.min == 0.0
        assert axis.max == float("inf")
        assert axis.model_dump() == {"name": "x", "min": 0.0}

    def test_unbinned_axis_max_only(self):
        """An absent min means unbounded from below."""
        axis = UnbinnedAxis(name="x", max=5.0)
        assert axis.min == float("-inf")
        assert axis.max == 5.0
        assert axis.model_dump() == {"name": "x", "max": 5.0}

    @pytest.mark.parametrize(
        "field",
        [
            {"nbins": 3},
            {"edges": [0.0, 1.0]},
            {"categories": ["a"]},
            {"value": 1.0},
            {"const": True},
        ],
        ids=["nbins", "edges", "categories", "value", "const"],
    )
    def test_unbinned_axis_rejects_non_continuous_fields(self, field):
        """A continuous data axis carries no binning, categories, value or const."""
        with pytest.raises(
            ValidationError,
            match=f"{next(iter(field))}\n  Extra inputs are not permitted",
        ):
            UnbinnedAxis(name="x", min=0.0, max=5.0, **field)

    def test_unbinned_axis_rejects_null_bound(self):
        """JSON null is not defined for min/max; an unbounded side omits the field."""
        with pytest.raises(ValidationError, match="must not be null"):
            UnbinnedAxis.model_validate({"name": "x", "min": None, "max": 1.0})

    def test_unbinned_axis_creation_with_range(self):
        """Test Axis creation with min and max values."""
        axis = UnbinnedAxis(name="test_param", min=0.0, max=10.0)
        assert axis.name == "test_param"
        assert axis.min == 0.0
        assert axis.max == 10.0

    def test_unbinned_axis_validation_max_less_than_min_raises_error(self):
        """Test that Axis validation raises ValueError when max < min."""
        with pytest.raises(
            ValueError,
            match=r"UnbinnedAxis 'test_param': max \(5\.0\) must be >= min \(10\.0\)",
        ):
            UnbinnedAxis(name="test_param", min=10.0, max=5.0)

    def test_unbinned_axis_validation_max_equal_min_allowed(self):
        """Test that Axis allows max == min."""
        axis = UnbinnedAxis(name="test_param", min=5.0, max=5.0)
        assert axis.min == 5.0
        assert axis.max == 5.0

    def test_unbinned_axis_validation_max_greater_than_min_allowed(self):
        """Test that Axis allows max > min."""
        axis = UnbinnedAxis(name="test_param", min=5.0, max=10.0)
        assert axis.min == 5.0
        assert axis.max == 10.0

    def test_unbinned_axis_to_hist_raises_not_implemented(self):
        """Test that base Axis.to_hist() raises ValueError."""
        axis = UnbinnedAxis(name="test_param", min=0.0, max=10.0)
        with pytest.raises(
            ValueError,
            match=r"UnbinnedAxis 'test_param' does not have binning information for histogram conversion",
        ):
            axis.to_hist()

    def test_unbinned_axis_validation_negative_values(self):
        """Test Axis validation with negative values."""
        # Valid: both negative, max > min
        axis1 = UnbinnedAxis(name="param1", min=-10.0, max=-5.0)
        assert axis1.min == -10.0
        assert axis1.max == -5.0

        # Valid: min negative, max positive
        axis2 = UnbinnedAxis(name="param2", min=-5.0, max=5.0)
        assert axis2.min == -5.0
        assert axis2.max == 5.0

        # Invalid: max < min with negative values
        with pytest.raises(
            ValueError, match=r"Axis 'param3': max \(-10\.0\) must be >= min \(-5\.0\)"
        ):
            UnbinnedAxis(name="param3", min=-5.0, max=-10.0)

    def test_unbinned_axis_from_dict(self):
        """Test Axis creation from dictionary."""
        config = {"name": "test_param", "min": 0.0, "max": 10.0}
        axis = UnbinnedAxis(**config)
        assert axis.name == "test_param"
        assert axis.min == 0.0
        assert axis.max == 10.0

    def test_unbinned_axis_from_dict_validation_error(self):
        """Test that Axis.from_dict also validates range constraints."""
        config = {"name": "test_param", "min": 10.0, "max": 5.0}
        with pytest.raises(
            ValueError,
            match=r"Axis 'test_param': max \(5\.0\) must be >= min \(10\.0\)",
        ):
            UnbinnedAxis(**config)


class TestFixedAxis:
    """Tests for the FixedAxis class (HS3 v0.3 section 2.5)."""

    def test_fixed_axis_creation(self):
        axis = FixedAxis(name="x", value=0.5)
        assert axis.name == "x"
        assert axis.value == 0.5
        assert axis.model_dump() == {"name": "x", "value": 0.5}

    def test_fixed_axis_value_required(self):
        with pytest.raises(ValidationError, match="Field required"):
            FixedAxis(name="x")

    @pytest.mark.parametrize(
        "field",
        [
            {"min": 0.0},
            {"max": 1.0},
            {"nbins": 3},
            {"edges": [0.0, 1.0]},
            {"categories": ["a"]},
            {"const": True},
        ],
        ids=["min", "max", "nbins", "edges", "categories", "const"],
    )
    def test_fixed_axis_rejects_other_fields(self, field):
        """A fixed axis must not contain min, max, nbins, edges or categories."""
        with pytest.raises(
            ValidationError,
            match=f"{next(iter(field))}\n  Extra inputs are not permitted",
        ):
            FixedAxis(name="x", value=0.0, **field)


class TestCategoricalAxis:
    """Tests for the CategoricalAxis class (HS3 v0.3 section 3.5)."""

    def test_categorical_axis_creation(self):
        axis = CategoricalAxis(name="channel", categories=["SR", "CR"])
        assert axis.categories == ["SR", "CR"]
        assert axis.nbins == 2
        assert axis.model_dump() == {"name": "channel", "categories": ["SR", "CR"]}

    def test_categorical_axis_to_hist(self):
        hist_axis = CategoricalAxis(name="channel", categories=["SR", "CR"]).to_hist()
        assert isinstance(hist_axis, hist.axis.StrCategory)
        assert list(hist_axis) == ["SR", "CR"]
        assert hist_axis.name == "channel"

    def test_categorical_axis_requires_unique_categories(self):
        with pytest.raises(ValidationError, match="categories must be unique"):
            CategoricalAxis(name="channel", categories=["SR", "SR"])

    def test_categorical_axis_requires_categories(self):
        with pytest.raises(ValidationError, match="at least one category"):
            CategoricalAxis(name="channel", categories=[])

    def test_categorical_axis_requires_string_categories(self):
        with pytest.raises(ValidationError):
            CategoricalAxis(name="channel", categories=[1, 2])

    @pytest.mark.parametrize(
        "field",
        [
            {"min": 0.0},
            {"max": 1.0},
            {"nbins": 3},
            {"edges": [0.0, 1.0]},
            {"value": 1.0},
            {"const": True},
        ],
        ids=["min", "max", "nbins", "edges", "value", "const"],
    )
    def test_categorical_axis_rejects_other_fields(self, field):
        with pytest.raises(
            ValidationError,
            match=f"{next(iter(field))}\n  Extra inputs are not permitted",
        ):
            CategoricalAxis(name="channel", categories=["SR"], **field)


class TestRegularAxis:
    """Test RegularAxis functionality."""

    def test_valid_binned_axis_range(self):
        """Test valid RegularAxis creation."""
        axis = RegularAxis(name="x", min=0.0, max=10.0, nbins=5)
        assert axis.name == "x"
        assert axis.edges == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        assert axis.min == 0.0
        assert axis.max == 10.0
        assert axis.nbins == 5

    def test_binned_axis_range_missing_min(self):
        """Test RegularAxis raises error when min is missing."""
        with pytest.raises(ValidationError):
            RegularAxis(name="x", max=10.0, nbins=5)

    def test_binned_axis_range_missing_max(self):
        """Test RegularAxis raises error when max is missing."""
        with pytest.raises(ValidationError):
            RegularAxis(name="x", min=0.0, nbins=5)

    def test_binned_axis_range_invalid_range(self):
        """Test RegularAxis raises error when min >= max."""
        with pytest.raises(
            ValidationError, match=r"Axis 'x': max \(5\.0\) must be >= min \(10\.0\)"
        ):
            RegularAxis(name="x", min=10.0, max=5.0, nbins=5)

    def test_binned_axis_range_equal_min_max(self):
        """Test RegularAxis allows equal min and max (though not very useful)."""
        # The base Axis class allows min == max, so this should work
        axis = RegularAxis(name="x", min=5.0, max=5.0, nbins=5)
        assert axis.min == 5.0
        assert axis.max == 5.0
        assert axis.nbins == 5

    def test_binned_axis_range_zero_bins(self):
        """Test RegularAxis raises error when nbins is zero."""
        with pytest.raises(
            ValueError,
            match="RegularAxis 'x' must have positive number of bins, got 0",
        ):
            RegularAxis(name="x", min=0.0, max=10.0, nbins=0)

    def test_binned_axis_range_negative_bins(self):
        """Test RegularAxis raises error when nbins is negative."""
        with pytest.raises(
            ValueError,
            match="RegularAxis 'x' must have positive number of bins, got -5",
        ):
            RegularAxis(name="x", min=0.0, max=10.0, nbins=-5)


class TestRegularAxisForbiddenFields:
    """A regular binned axis carries no categories, value or const."""

    @pytest.mark.parametrize(
        "field",
        [{"categories": ["a"]}, {"value": 1.0}, {"const": True}],
        ids=["categories", "value", "const"],
    )
    def test_regular_axis_rejects_field(self, field):
        with pytest.raises(
            ValidationError,
            match=f"{next(iter(field))}\n  Extra inputs are not permitted",
        ):
            RegularAxis(name="x", min=0.0, max=1.0, nbins=2, **field)


class TestIrregularAxis:
    """Test IrregularAxis functionality."""

    def test_valid_binned_axis_edges(self):
        """Test valid IrregularAxis creation."""
        axis = IrregularAxis(name="x", edges=[0.0, 2.5, 5.0, 7.5, 10.0])
        assert axis.name == "x"
        assert axis.edges == [0.0, 2.5, 5.0, 7.5, 10.0]
        assert axis.min == 0.0
        assert axis.max == 10.0
        assert axis.nbins == 4

    def test_binned_axis_edges_minimum_edges(self):
        """Test IrregularAxis with minimum valid edges."""
        axis = IrregularAxis(name="x", edges=[0.0, 10.0])
        assert axis.edges == [0.0, 10.0]
        assert axis.nbins == 1

    def test_binned_axis_edges_too_few_edges(self):
        """Test IrregularAxis raises error with too few edges."""
        with pytest.raises(
            ValueError, match="IrregularAxis 'x' must have at least 2 edges"
        ):
            IrregularAxis(name="x", edges=[5.0])

    def test_binned_axis_edges_empty_edges(self):
        """Test IrregularAxis raises error with empty edges."""
        with pytest.raises(
            ValueError, match="IrregularAxis 'x' must have at least 2 edges"
        ):
            IrregularAxis(name="x", edges=[])

    def test_binned_axis_edges_not_ascending(self):
        """Test IrregularAxis raises error when edges are not in ascending order."""
        with pytest.raises(
            ValueError, match="IrregularAxis 'x' edges must be in ascending order"
        ):
            IrregularAxis(name="x", edges=[0.0, 10.0, 5.0])

    @pytest.mark.parametrize(
        "field",
        [{"min": 0.0}, {"max": 10.0}],
        ids=["min", "max"],
    )
    def test_irregular_axis_rejects_min_max(self, field):
        """HS3 v0.3 documents must not contain min or max alongside edges."""
        with pytest.raises(
            ValidationError,
            match=f"{next(iter(field))}\n  Extra inputs are not permitted",
        ):
            IrregularAxis.model_validate(
                {"name": "x", "edges": [0.0, 5.0, 10.0], **field}
            )

    def test_irregular_axis_dump_has_edges_only(self):
        axis = IrregularAxis(name="x", edges=[0.0, 5.0, 10.0])
        assert axis.model_dump() == {"name": "x", "edges": [0.0, 5.0, 10.0]}

    def test_binned_axis_edges_equal_edges(self):
        """Test IrregularAxis raises error when edges are equal."""
        with pytest.raises(
            ValueError, match="IrregularAxis 'x' edges must be in ascending order"
        ):
            IrregularAxis(name="x", edges=[0.0, 5.0, 5.0, 10.0])


class TestBinnedAxisDiscriminatedUnion:
    """Test BinnedAxis discriminated union functionality."""

    def test_discriminator_selects_range_with_nbins(self):
        """Test discriminator selects RegularAxis when nbins is present."""
        axis_data = {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5}
        axis = binned_axis_adapter.validate_python(axis_data)
        assert isinstance(axis, RegularAxis)
        assert axis.name == "x"
        assert axis.nbins == 5

    def test_discriminator_selects_edges_with_edges(self):
        """Test discriminator selects IrregularAxis when edges is present."""
        axis_data = {"name": "x", "edges": [0.0, 2.5, 5.0, 7.5, 10.0]}
        axis = binned_axis_adapter.validate_python(axis_data)
        assert isinstance(axis, IrregularAxis)
        assert axis.name == "x"
        assert axis.edges == [0.0, 2.5, 5.0, 7.5, 10.0]

    def test_discriminator_errors_when_nothing_specified(self):
        """Test discriminator does not default to RegularAxis when neither nbins nor edges specified."""
        axis_data = {"name": "x", "min": 0.0, "max": 10.0}
        with pytest.raises(ValidationError, match="must specify either"):
            binned_axis_adapter.validate_python(axis_data)

    def test_binned_axis_validation_no_binning_with_bounds_fails(self):
        """Test that BinnedAxis requires binning, not just bounds."""
        with pytest.raises(
            ValidationError, match="must specify either regular binning"
        ):
            make_binned_axis(name="test", min=0.0, max=10.0)

    def test_both_nbins_and_edges_raises_validation_error(self):
        """Test that having both nbins and edges fails at validation level."""
        # The discriminator will choose 'range' when both are present (nbins takes precedence)
        # But this should be caught by validation logic if we want to prevent it
        axis_data = {
            "name": "x",
            "min": 0.0,
            "max": 10.0,
            "nbins": 5,
            "edges": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        }
        with pytest.raises(ValidationError, match="must specify either"):
            binned_axis_adapter.validate_python(axis_data)

    def test_discriminator_with_pydantic_instance(self):
        """Test discriminator works with already instantiated objects."""
        range_axis = RegularAxis(name="x", min=0.0, max=10.0, nbins=5)
        edges_axis = IrregularAxis(name="y", edges=[0.0, 5.0, 10.0])

        # Test that both instances work correctly
        assert isinstance(range_axis, RegularAxis)
        assert isinstance(edges_axis, IrregularAxis)
        assert range_axis.nbins == 5
        assert edges_axis.nbins == 2

    def test_discriminator_with_generic_objects(self):
        """Test discriminator function with generic objects"""

        # Create a mock object that has nbins attribute
        class MockRangeObject:
            def __init__(self):
                self.nbins = 5
                self.name = "mock_range"

        mock_range = MockRangeObject()
        assert _binned_axis_discriminator(mock_range) is None

    def test_nbins_works_for_both_types(self):
        """Test that nbins method works for both axis types."""
        range_axis_data = {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5}
        edges_axis_data = {"name": "y", "edges": [0.0, 2.5, 5.0, 7.5, 10.0]}

        range_axis = binned_axis_adapter.validate_python(range_axis_data)
        edges_axis = binned_axis_adapter.validate_python(edges_axis_data)

        assert range_axis.nbins == 5
        assert edges_axis.nbins == 4

    def test_validation_errors_for_range_type(self):
        """Test validation errors are properly raised for RegularAxis."""
        # Missing min/max
        with pytest.raises(ValidationError):
            binned_axis_adapter.validate_python({"name": "x", "nbins": 5})

        # Invalid range
        with pytest.raises(
            ValidationError, match=r"Axis 'x': max \(5\.0\) must be >= min \(10\.0\)"
        ):
            binned_axis_adapter.validate_python(
                {"name": "x", "min": 10.0, "max": 5.0, "nbins": 5}
            )

    def test_validation_errors_for_edges_type(self):
        """Test validation errors are properly raised for IrregularAxis."""
        # Too few edges
        with pytest.raises(
            ValueError, match="IrregularAxis 'x' must have at least 2 edges"
        ):
            binned_axis_adapter.validate_python({"name": "x", "edges": [5.0]})

        # Not ascending
        with pytest.raises(
            ValueError, match="IrregularAxis 'x' edges must be in ascending order"
        ):
            binned_axis_adapter.validate_python(
                {"name": "x", "edges": [0.0, 10.0, 5.0]}
            )


class TestBinnedAxisEdges:
    """Test BinnedAxis edges property."""

    def test_binned_axis_edges_regular_binning(self):
        """Test edges property with regular binning."""
        axis = make_binned_axis(name="mass", min=0.0, max=10.0, nbins=5)

        # Should return 6 edges for 5 bins: [0, 2, 4, 6, 8, 10]
        expected_edges = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        assert len(axis.edges) == 6
        assert axis.edges == pytest.approx(expected_edges)

    def test_binned_axis_edges_irregular_binning(self):
        """Test edges property with irregular binning."""
        custom_edges = [0.0, 1.0, 5.0, 12.0, 25.0]
        axis = make_binned_axis(name="pt", edges=custom_edges)

        # Should return the provided edges exactly
        assert axis.edges == custom_edges

    def test_binned_axis_edges_single_bin(self):
        """Test edges property with single bin."""
        axis = make_binned_axis(name="single", min=1.0, max=2.0, nbins=1)

        # Should return 2 edges for 1 bin: [1.0, 2.0]
        assert len(axis.edges) == 2
        assert axis.edges == pytest.approx([1.0, 2.0])

    def test_binned_axis_edges_zero_range(self):
        """Test edges property with zero range (min=max)."""
        axis = make_binned_axis(name="zero_range", min=5.0, max=5.0, nbins=1)

        # Should return [5.0, 5.0] for zero range
        assert len(axis.edges) == 2
        assert axis.edges == pytest.approx([5.0, 5.0])

    def test_binned_axis_edges_negative_range(self):
        """Test edges property with negative values."""
        axis = make_binned_axis(name="negative", min=-10.0, max=-2.0, nbins=4)

        # Should handle negative values correctly: [-10, -8, -6, -4, -2]
        expected_edges = [-10.0, -8.0, -6.0, -4.0, -2.0]
        assert len(axis.edges) == 5
        assert axis.edges == pytest.approx(expected_edges)

    def test_binned_axis_edges_large_number_of_bins(self):
        """Test edges property with large number of bins."""
        axis = make_binned_axis(name="many_bins", min=0.0, max=100.0, nbins=1000)

        # Should return 1001 edges for 1000 bins
        assert len(axis.edges) == 1001
        assert axis.edges[0] == pytest.approx(0.0)
        assert axis.edges[-1] == pytest.approx(100.0)
        assert axis.edges[500] == pytest.approx(50.0)  # Middle should be 50.0


class TestBinnedAxisHistConversion:
    """Test BinnedAxis to_hist() conversion."""

    def test_binned_axis_to_hist_regular(self):
        """Test to_hist() method with regular binning."""
        axis = make_binned_axis(name="x", min=0.0, max=10.0, nbins=5)
        hist_axis = axis.to_hist()

        assert hist_axis.name == "x"
        assert len(hist_axis.edges) == 6  # 5 bins + 1

    def test_binned_axis_to_hist_irregular(self):
        """Test to_hist() method with irregular binning."""
        edges = [0.0, 1.0, 5.0, 10.0]
        axis = make_binned_axis(name="y", edges=edges)
        hist_axis = axis.to_hist()

        assert hist_axis.name == "y"
        assert len(hist_axis.edges) == 4


class TestAxes:
    """Test Axes collection functionality."""

    def test_axes_creation_empty(self):
        """Test empty Axes creation."""
        axes = BinnedAxes([])
        assert len(axes) == 0
        assert axes.get_total_bins() == 1  # No axes means 1 bin total

    def test_axes_creation_with_data(self):
        """Test Axes creation with initial data."""
        axes_data = [
            {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5},
            {"name": "y", "edges": [0.0, 2.5, 5.0, 10.0]},
        ]
        axes = Axes(axes_data)
        assert len(axes) == 2

    def test_axes_getitem(self):
        """Test Axes.__getitem__ functionality."""
        axes_data = [
            {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5},
            {"name": "y", "edges": [0.0, 2.5, 5.0, 10.0]},
        ]
        axes = Axes(axes_data)

        # Test access by index
        first_axis = axes[0]
        assert first_axis.name == "x"

        second_axis = axes[1]
        assert second_axis.name == "y"

    def test_axes_iteration(self):
        """Test Axes.__iter__ functionality."""
        axes_data = [
            {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5},
            {"name": "y", "edges": [0.0, 2.5, 5.0, 10.0]},
        ]
        axes = Axes(axes_data)

        names = [axis.name for axis in axes]
        assert names == ["x", "y"]

    def test_axes_get_total_bins_single_axis(self):
        """Test get_total_bins with single axis."""
        axes_data = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 5}]
        axes = BinnedAxes(axes_data)
        assert axes.get_total_bins() == 5

    def test_axes_get_total_bins_multiple_axes(self):
        """Test get_total_bins with multiple axes (should multiply)."""
        axes_data = [
            {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5},
            {"name": "y", "edges": [0.0, 2.5, 5.0, 10.0]},  # 3 bins
        ]
        axes = BinnedAxes(axes_data)
        assert axes.get_total_bins() == 15  # 5 * 3

    def test_axes_mixed_types(self):
        """Test Axes with mixed RegularAxis and IrregularAxis."""
        axes_data = [
            {"name": "x", "min": 0.0, "max": 10.0, "nbins": 2},
            {"name": "y", "edges": [0.0, 5.0, 10.0]},  # 2 bins
            {"name": "z", "min": -1.0, "max": 1.0, "nbins": 4},
        ]
        axes = BinnedAxes(axes_data)

        assert len(axes) == 3
        assert axes.get_total_bins() == 16  # 2 * 2 * 4

        # Check that discriminator worked correctly
        assert isinstance(axes[0], RegularAxis)
        assert isinstance(axes[1], IrregularAxis)
        assert isinstance(axes[2], RegularAxis)


class TestBinnedAxisDiscriminator:
    """Test binned_axis_discriminator function."""

    def test_discriminator_with_dict_inputs(self):
        """Test discriminator function with dictionary inputs."""
        # Test with nbins present - should select 'range'
        dict_with_nbins = {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5}
        assert _binned_axis_discriminator(dict_with_nbins) == "regular"

        # Test with edges present - should select 'edges'
        dict_with_edges = {"name": "x", "edges": [0.0, 5.0, 10.0]}
        assert _binned_axis_discriminator(dict_with_edges) == "irregular"

        # Test with both present - nbins takes precedence, should select 'range'
        dict_with_both = {
            "name": "x",
            "min": 0.0,
            "max": 10.0,
            "nbins": 5,
            "edges": [0.0, 5.0, 10.0],
        }
        assert _binned_axis_discriminator(dict_with_both) is None

        # Test with neither present - should return None
        dict_with_neither = {"name": "x", "min": 0.0, "max": 10.0}
        assert _binned_axis_discriminator(dict_with_neither) is None

    def test_discriminator_with_object_instances(self):
        """Test discriminator function with actual object instances."""
        # Test with RegularAxis instance
        regular_instance = RegularAxis(name="x", min=0.0, max=10.0, nbins=5)
        assert _binned_axis_discriminator(regular_instance) == "regular"

        # Test with IrregularAxis instance
        irregular_instance = IrregularAxis(name="x", edges=[0.0, 5.0, 10.0])
        assert _binned_axis_discriminator(irregular_instance) == "irregular"

    def test_discriminator_serialization_roundtrip(self):
        """Test that discriminator works correctly during serialization round-trips."""
        # Test RegularAxis round-trip
        range_data = {"name": "x", "min": 0.0, "max": 10.0, "nbins": 5}
        range_axis = binned_axis_adapter.validate_python(range_data)

        # Serialize and deserialize
        serialized = range_axis.model_dump()
        reconstructed = binned_axis_adapter.validate_python(serialized)

        # Verify the discriminator works during both validation and serialization
        assert isinstance(range_axis, RegularAxis)
        assert isinstance(reconstructed, RegularAxis)
        assert range_axis.nbins == reconstructed.nbins == 5

        # Test IrregularAxis round-trip
        edges_data = {"name": "y", "edges": [0.0, 2.5, 5.0, 10.0]}
        edges_axis = binned_axis_adapter.validate_python(edges_data)

        # Serialize and deserialize
        serialized = edges_axis.model_dump()
        reconstructed = binned_axis_adapter.validate_python(serialized)

        # Verify the discriminator works during both validation and serialization
        assert isinstance(edges_axis, IrregularAxis)
        assert isinstance(reconstructed, IrregularAxis)
        assert edges_axis.edges == reconstructed.edges == [0.0, 2.5, 5.0, 10.0]

    def test_discriminator_handles_serialization_input(self):
        """Test that discriminator specifically handles model instances during serialization."""
        # Create instances
        regular_instance = make_binned_axis(name="x", min=0.0, max=10.0, nbins=5)
        irregular_instance = make_binned_axis(name="y", edges=[0.0, 5.0, 10.0])

        # Test that discriminator correctly identifies them as model instances
        # (This simulates what happens during serialization)
        assert _binned_axis_discriminator(regular_instance) == "regular"
        assert _binned_axis_discriminator(irregular_instance) == "irregular"

        # Test serialization works correctly
        range_serialized = regular_instance.model_dump()
        edges_serialized = irregular_instance.model_dump()

        # Verify serialized data has correct structure
        assert "nbins" in range_serialized
        assert range_serialized["nbins"] == 5
        assert "edges" in edges_serialized
        assert edges_serialized["edges"] == [0.0, 5.0, 10.0]


class TestDomainCoordinateAxis:
    """Tests for the DomainCoordinateAxis class."""

    def test_domain_axis_default_bounds(self):
        """Test default domain axis has infinite bounds."""
        axis = DomainCoordinateAxis(name="x")

        assert axis.name == "x"
        assert axis.min == float("-inf")
        assert axis.max == float("inf")

        # Internal storage should be None
        assert axis.v_min is None
        assert axis.v_max is None

    def test_domain_axis_min_only(self):
        """Test domain axis with only min specified."""
        axis = DomainCoordinateAxis(name="x", min=-100)

        assert axis.min == -100.0
        assert axis.max == float("inf")

        dumped = axis.model_dump()
        assert dumped == {"name": "x", "min": -100.0}

    def test_domain_axis_max_only(self):
        """Test domain axis with only max specified."""
        axis = DomainCoordinateAxis(name="x", max=-100)

        assert axis.min == float("-inf")
        assert axis.max == -100.0

        dumped = axis.model_dump()
        assert dumped == {"name": "x", "max": -100.0}

    def test_domain_axis_finite_bounds(self):
        """Test domain axis with both finite bounds."""
        axis = DomainCoordinateAxis(name="x", min=-5, max=10)

        assert axis.min == -5.0
        assert axis.max == 10.0

        dumped = axis.model_dump()
        assert dumped == {"name": "x", "min": -5.0, "max": 10.0}

    def test_domain_axis_validation_max_less_than_min(self):
        """Test validation fails when max < min."""
        with pytest.raises(
            ValueError,
            match=r"DomainCoordinateAxis 'x': max \(5\.0\) must be >= min \(10\.0\)",
        ):
            DomainCoordinateAxis(name="x", min=10, max=5)

    def test_domain_axis_round_trip_unbounded(self):
        """Test serialization round-trip for unbounded axis."""
        axis = DomainCoordinateAxis(name="x")
        dumped = axis.model_dump()
        reconstructed = DomainCoordinateAxis(**dumped)

        assert reconstructed.min == float("-inf")
        assert reconstructed.max == float("inf")

    def test_domain_axis_round_trip_partial(self):
        """Test serialization round-trip for partially bounded axis."""
        axis = DomainCoordinateAxis(name="x", min=-10)
        dumped = axis.model_dump()
        reconstructed = DomainCoordinateAxis(**dumped)

        assert reconstructed.min == -10.0
        assert reconstructed.max == float("inf")

    def test_domain_axis_round_trip_full(self):
        """Test serialization round-trip for fully bounded axis."""
        axis = DomainCoordinateAxis(name="x", min=-5, max=5)
        dumped = axis.model_dump()
        reconstructed = DomainCoordinateAxis(**dumped)

        assert reconstructed.min == -5.0
        assert reconstructed.max == 5.0


class TestDomainAxisStructuralTyping:
    """Domain axes are typed by their fields (HS3 v0.3 section 2.5)."""

    @pytest.mark.parametrize(
        ("axis", "expected"),
        [
            ({"name": "p"}, DomainCoordinateAxis),
            ({"name": "p", "min": 0.0}, DomainCoordinateAxis),
            ({"name": "p", "min": 0.0, "max": 1.0, "nbins": 4}, DomainCoordinateAxis),
            ({"name": "p", "edges": [0.0, 1.0, 5.0]}, DomainCoordinateAxis),
            ({"name": "p", "value": 0.0}, FixedAxis),
            ({"name": "c", "categories": ["SR", "CR"]}, CategoricalAxis),
        ],
        ids=["unbounded", "lower", "nbins", "edges", "fixed", "categorical"],
    )
    def test_dispatch(self, axis, expected):
        assert type(domain_axis_adapter.validate_python(axis)) is expected

    @pytest.mark.parametrize(
        "axis",
        [
            DomainCoordinateAxis(name="p", min=0.0),
            FixedAxis(name="p", value=1.0),
            CategoricalAxis(name="c", categories=["SR"]),
        ],
        ids=["continuous", "fixed", "categorical"],
    )
    def test_dispatch_instances(self, axis):
        assert domain_axis_adapter.validate_python(axis) is axis

    def test_fixed_axis_with_bounds_rejected(self):
        """A fixed axis must not contain min or max."""
        with pytest.raises(
            ValidationError, match="min\n  Extra inputs are not permitted"
        ):
            domain_axis_adapter.validate_python({"name": "p", "value": 0.0, "min": 0.0})

    def test_const_rejected(self):
        """A constant parameter is a fixed axis with ``value``; ``const`` is not an axis field."""
        with pytest.raises(
            ValidationError, match="const\n  Extra inputs are not permitted"
        ):
            domain_axis_adapter.validate_python({"name": "p", "const": True})


class TestDomainCoordinateAxisDefaultBinning:
    """A continuous domain axis may carry a default binning (HS3 v0.3 section 2.5)."""

    def test_nbins(self):
        axis = DomainCoordinateAxis(name="x", min=0.0, max=10.0, nbins=20)
        assert axis.nbins == 20
        assert (axis.min, axis.max) == (0.0, 10.0)
        assert axis.model_dump() == {"name": "x", "min": 0.0, "max": 10.0, "nbins": 20}

    def test_edges_give_bounds(self):
        axis = DomainCoordinateAxis(name="x", edges=[0.0, 1.0, 2.0, 5.0, 10.0])
        assert (axis.min, axis.max) == (0.0, 10.0)
        assert axis.model_dump() == {"name": "x", "edges": [0.0, 1.0, 2.0, 5.0, 10.0]}

    def test_nbins_and_edges_rejected(self):
        with pytest.raises(ValidationError, match="must not contain both"):
            DomainCoordinateAxis(name="x", min=0.0, max=1.0, nbins=2, edges=[0.0, 1.0])

    @pytest.mark.parametrize(
        "bounds", [{}, {"min": 0.0}, {"max": 1.0}], ids=["none", "min", "max"]
    )
    def test_nbins_requires_both_bounds(self, bounds):
        with pytest.raises(ValidationError, match="nbins requires both min and max"):
            DomainCoordinateAxis(name="x", nbins=2, **bounds)

    @pytest.mark.parametrize("field", ["min", "max"])
    def test_edges_reject_bounds(self, field):
        with pytest.raises(ValidationError, match=f"must not contain '{field}'"):
            DomainCoordinateAxis.model_validate(
                {"name": "x", "edges": [0.0, 1.0], field: 0.0}
            )

    def test_edges_ascending(self):
        with pytest.raises(ValidationError, match="ascending order"):
            DomainCoordinateAxis(name="x", edges=[0.0, 2.0, 1.0])

    def test_nbins_positive(self):
        with pytest.raises(ValidationError, match="positive number of bins"):
            DomainCoordinateAxis(name="x", min=0.0, max=1.0, nbins=0)

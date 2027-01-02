"""
Unit tests for domain implementations.

Tests for Axis, ProductDomain, and related domain functionality,
including validation of range constraints and parameter bounds.
"""

from __future__ import annotations

import math

import pytest

from pyhs3.axes import CategoricalAxis, DomainCoordinateAxis, FixedAxis
from pyhs3.domains import Domain, Domains, ProductDomain


class TestDomain:
    """Tests for the Domain base class."""

    def test_domain_dimension_not_implemented(self):
        """Test that Domain.dimension raises NotImplementedError."""
        domain = Domain(name="test_domain", type="test_type")
        with pytest.raises(NotImplementedError):
            _ = domain.dimension

    def test_domain_axis_names_not_implemented(self):
        """Test that Domain.axis_names raises NotImplementedError."""
        domain = Domain(name="test_domain", type="test_type")
        with pytest.raises(NotImplementedError):
            _ = domain.axis_names

    def test_domain_len_returns_zero(self):
        """Test that Domain.__len__ returns 0."""
        domain = Domain(name="test_domain", type="test_type")
        assert len(domain) == 0

    def test_domain_contains_returns_false(self):
        """Test that Domain.__contains__ always returns False."""
        domain = Domain(name="test_domain", type="test_type")
        assert "any_axis" not in domain
        assert "test_param" not in domain

    def test_domain_get_returns_default(self):
        """Test that Domain.get always returns the default value."""
        domain = Domain(name="test_domain", type="test_type")
        assert domain.get("any_axis") is None
        assert domain.get("any_axis", "default_value") == "default_value"
        assert domain.get("test_param", (0.0, 1.0)) == (0.0, 1.0)

    def test_domain_getitem_raises_keyerror(self):
        """Test that Domain.__getitem__ always raises KeyError."""
        domain = Domain(name="test_domain", type="test_type")
        with pytest.raises(KeyError, match="any_axis"):
            _ = domain["any_axis"]
        with pytest.raises(KeyError, match="test_param"):
            _ = domain["test_param"]


class TestProductDomain:
    """Tests for the ProductDomain class."""

    def test_product_domain_creation(self):
        """Test basic ProductDomain creation."""
        axes = [
            DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
            DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
        ]
        domain = ProductDomain(name="test_domain", axes=axes)
        assert domain.name == "test_domain"
        assert len(domain.axes) == 2
        assert domain.axes[0].name == "param1"
        assert domain.axes[1].name == "param2"

    def test_product_domain_empty_axes(self):
        """Test ProductDomain creation with empty axes list."""
        domain = ProductDomain(name="empty_domain", axes=[])
        assert domain.name == "empty_domain"
        assert len(domain.axes) == 0

    def test_product_domain_from_dict(self):
        """Test ProductDomain creation from dictionary."""
        config = {
            "name": "test_domain",
            "type": "product_domain",
            "axes": [
                {"name": "param1", "min": 0.0, "max": 1.0},
                {"name": "param2", "min": -5.0, "max": 5.0},
            ],
        }
        domain = ProductDomain(**config)
        assert domain.name == "test_domain"
        assert len(domain.axes) == 2
        assert domain.axes[0].name == "param1"
        assert domain.axes[1].name == "param2"

    def test_product_domain_validation_propagates_axis_errors(self):
        """Test that ProductDomain propagates axis validation errors."""
        config = {
            "name": "test_domain",
            "type": "product_domain",
            "axes": [
                {"name": "param1", "min": 0.0, "max": 1.0},
                {"name": "param2", "min": 10.0, "max": 5.0},  # Invalid: max < min
            ],
        }
        with pytest.raises(
            ValueError, match=r"Axis 'param2': max \(5\.0\) must be >= min \(10\.0\)"
        ):
            ProductDomain(**config)

    def test_product_domain_duplicate_axis_names_raises_error(self):
        """Test that ProductDomain raises ValueError for duplicate axis names."""
        axes = [
            DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
            DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
            DomainCoordinateAxis(name="param1", min=2.0, max=3.0),  # Duplicate name
        ]
        with pytest.raises(
            ValueError,
            match=r"contains duplicate axis names: \{'param1'\}",
        ):
            ProductDomain(name="test_domain", axes=axes)

    def test_product_domain_multiple_duplicate_axis_names_raises_error(self):
        """Test that ProductDomain raises ValueError for multiple duplicate axis names."""
        axes = [
            DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
            DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
            DomainCoordinateAxis(name="param1", min=2.0, max=3.0),  # Duplicate param1
            DomainCoordinateAxis(name="param3", min=0.0, max=10.0),
            DomainCoordinateAxis(name="param2", min=0.0, max=1.0),  # Duplicate param2
        ]
        with pytest.raises(
            ValueError,
            match=r"contains duplicate axis names:",
        ):
            ProductDomain(name="test_domain", axes=axes)

    def test_product_domain_dimension_property(self):
        """Test ProductDomain.dimension property."""
        # Empty domain
        empty_domain = ProductDomain(name="empty", axes=[])
        assert empty_domain.dimension == 0

        # Single axis domain
        single_axis_domain = ProductDomain(
            name="single", axes=[DomainCoordinateAxis(name="param1", min=0.0, max=1.0)]
        )
        assert single_axis_domain.dimension == 1

        # Multi-axis domain
        multi_axis_domain = ProductDomain(
            name="multi",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
                DomainCoordinateAxis(name="param3", min=0.0, max=10.0),
            ],
        )
        assert multi_axis_domain.dimension == 3

    def test_product_domain_axis_names_property(self):
        """Test ProductDomain.axis_names property."""
        # Empty domain
        empty_domain = ProductDomain(name="empty", axes=[])
        assert empty_domain.axis_names == []

        # Single axis domain
        single_axis_domain = ProductDomain(
            name="single", axes=[DomainCoordinateAxis(name="param1", min=0.0, max=1.0)]
        )
        assert single_axis_domain.axis_names == ["param1"]

        # Multi-axis domain
        multi_axis_domain = ProductDomain(
            name="multi",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
                DomainCoordinateAxis(name="param3", min=0.0, max=10.0),
            ],
        )
        assert multi_axis_domain.axis_names == ["param1", "param2", "param3"]

    def test_product_domain_len(self):
        """Test ProductDomain.__len__ method."""
        # Empty domain
        empty_domain = ProductDomain(name="empty", axes=[])
        assert len(empty_domain) == 0

        # Non-empty domain
        domain = ProductDomain(
            name="test",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
            ],
        )
        assert len(domain) == 2

    def test_product_domain_contains(self):
        """Test ProductDomain.__contains__ method."""
        domain = ProductDomain(
            name="test",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
            ],
        )

        # Existing axes
        assert "param1" in domain
        assert "param2" in domain

        # Non-existing axes
        assert "param3" not in domain
        assert "nonexistent" not in domain

    def test_product_domain_get_method(self):
        """Test ProductDomain.get method."""
        domain = ProductDomain(
            name="test",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
                DomainCoordinateAxis(name="param3", min=-10.0, max=10.0),
            ],
        )

        # Existing axes with bounds
        assert domain.get("param1") == (0.0, 1.0)
        assert domain.get("param2") == (-5.0, 5.0)
        assert domain.get("param3") == (-10.0, 10.0)

        # Non-existing axis with default
        assert domain.get("nonexistent") == (None, None)
        assert domain.get("nonexistent", (0.0, 10.0)) == (0.0, 10.0)

    def test_product_domain_get_does_not_build_bounds(self, monkeypatch):
        """get() looks up one axis instead of building bounds for every axis.

        Model building calls get() once per parameter, so building the whole
        bounds dict on each call makes the build quadratic in the number of
        axes.
        """
        domain = ProductDomain(
            name="test",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                FixedAxis(name="param2", value=1.0),
            ],
        )

        def fail(_self):
            msg = "get() built the bounds of every axis"
            raise AssertionError(msg)

        monkeypatch.setattr(ProductDomain, "bounds", property(fail))
        assert domain.get("param1") == (0.0, 1.0)
        assert domain.get("param2") == (None, None)
        assert domain.get("nonexistent", (0.0, 10.0)) == (0.0, 10.0)

    def test_product_domain_getitem_method(self):
        """Test ProductDomain.__getitem__ method."""
        domain = ProductDomain(
            name="test",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                DomainCoordinateAxis(name="param2", min=-5.0, max=5.0),
                DomainCoordinateAxis(name="param3", min=-10.0, max=10.0),
                FixedAxis(name="param4", value=1.0),
                CategoricalAxis(name="param5", categories=["SR", "CR"]),
            ],
        )

        # Existing axes with bounds
        assert domain["param1"] == (0.0, 1.0)
        assert domain["param2"] == (-5.0, 5.0)
        assert domain.get("param3") == (-10.0, 10.0)

        # Non-existing axis should raise KeyError
        with pytest.raises(
            KeyError, match=r"No axis named 'nonexistent' found in domain 'test'"
        ):
            _ = domain["nonexistent"]

        with pytest.raises(ValueError, match="is a FixedAxis with no min or max"):
            domain["param4"]
        with pytest.raises(ValueError, match="is a CategoricalAxis with no min or max"):
            domain["param5"]
        # get() gives bounds of continuous axes only
        assert domain.get("param4") == (None, None)
        assert domain.get("param5") == (None, None)

    def test_product_domain_bounds(self):
        """bounds holds the continuous axes only, an open side as an infinity."""
        domain = ProductDomain(
            name="test",
            axes=[
                DomainCoordinateAxis(name="param1", min=0.0, max=1.0),
                DomainCoordinateAxis(name="param2", min=-5.0),
                FixedAxis(name="param3", value=1.0),
                CategoricalAxis(name="param4", categories=["SR", "CR"]),
            ],
        )

        assert domain.bounds == {"param1": (0.0, 1.0), "param2": (-5.0, math.inf)}

    def test_product_domain_spec_example(self):
        """The domain example of HS3 v0.3 section 2.5 parses with each axis typed by its fields."""
        domain = ProductDomain(
            name="domain1",
            type="product_domain",
            axes=[
                {"name": "par_1", "min": 1, "max": 8},
                {"name": "par_2", "min": 4.78, "max": 6},
                {"name": "par_3", "value": 0},
                {"name": "obs_x", "min": 0, "max": 10, "nbins": 20},
                {"name": "obs_y", "edges": [0, 1, 2, 5, 10]},
                {"name": "regions", "categories": ["SR", "CR", "VR"]},
                {"name": "observables", "categories": ["physics", "global"]},
                {"name": "mu_H"},
            ],
        )
        assert [type(axis).__name__ for axis in domain.axes] == [
            "DomainCoordinateAxis",
            "DomainCoordinateAxis",
            "FixedAxis",
            "RegularAxis",
            "IrregularAxis",
            "CategoricalAxis",
            "CategoricalAxis",
            "DomainCoordinateAxis",
        ]
        # A binned domain axis bounds its parameter like a continuous one.
        assert domain["obs_x"] == (0.0, 10.0)
        assert domain["obs_y"] == (0.0, 10.0)
        assert domain["mu_H"] == (float("-inf"), float("inf"))
        assert domain.axes["par_3"].value == 0.0


class TestDomains:
    """Tests for the Domains collection class."""

    def test_domains_creation_empty(self):
        """Test Domains creation with empty list."""
        domains = Domains([])
        assert len(domains.root) == 0

    def test_domains_creation_with_domains(self):
        """Test Domains creation with domain list."""
        domain1 = ProductDomain(
            name="domain1", axes=[DomainCoordinateAxis(name="param1", min=0.0, max=1.0)]
        )
        domain2 = ProductDomain(
            name="domain2",
            axes=[DomainCoordinateAxis(name="param2", min=-1.0, max=1.0)],
        )

        domains = Domains([domain1, domain2])
        assert len(domains.root) == 2
        assert domains.root[0].name == "domain1"
        assert domains.root[1].name == "domain2"

    def test_domains_iteration(self):
        """Test that Domains can be iterated."""
        domain1 = ProductDomain(name="domain1", axes=[])
        domain2 = ProductDomain(name="domain2", axes=[])

        domains = Domains([domain1, domain2])
        domain_names = [domain.name for domain in domains]
        assert domain_names == ["domain1", "domain2"]

    def test_domains_length(self):
        """Test that len() works on Domains."""
        domain1 = ProductDomain(name="domain1", axes=[])
        domains = Domains([domain1])
        assert len(domains) == 1

    def test_domains_validation_propagates_domain_errors(self):
        """Test that Domains propagates domain validation errors."""
        # This should fail when creating the ProductDomain due to invalid axis
        with pytest.raises(
            ValueError, match=r"Axis 'param1': max \(5\.0\) must be >= min \(10\.0\)"
        ):
            ProductDomain(
                name="invalid_domain",
                axes=[DomainCoordinateAxis(name="param1", min=10.0, max=5.0)],
            )


class TestDomainsRepr:
    """Tests for Domains.__repr__() method."""

    def test_domains_repr(self):
        """Test Domains.__repr__() returns expected format."""
        domain1 = ProductDomain(name="domain1", axes=[])
        domain2 = ProductDomain(name="domain2", axes=[])
        domains = Domains([domain1, domain2])

        repr_str = repr(domains)
        assert repr_str == "Domains(['domain1', 'domain2'])"

    def test_domains_repr_empty(self):
        """Test Domains.__repr__() with empty collection."""
        domains = Domains([])
        repr_str = repr(domains)
        assert repr_str == "Domains([])"

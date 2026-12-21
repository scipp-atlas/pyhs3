"""
Unit tests for likelihood implementations.

Tests for Likelihood, Likelihoods classes including validation
of likelihood specifications and collection management.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyhs3 import Workspace
from pyhs3.data import BinnedData, Data, Datum, PointData, UnbinnedData
from pyhs3.distributions import Distributions, GaussianDist
from pyhs3.distributions.core import Distribution
from pyhs3.exceptions import WorkspaceValidationError
from pyhs3.likelihoods import Likelihood, Likelihoods
from pyhs3.metadata import Metadata


class TestLikelihood:
    """Tests for the Likelihood class."""

    def test_likelihood_creation_basic(self):
        """Test basic Likelihood creation with required fields."""
        likelihood = Likelihood(
            name="test_likelihood",
            distributions=["dist1", "dist2"],
            data=["data1", "data2"],
        )
        assert likelihood.name == "test_likelihood"
        assert likelihood.distributions == ["dist1", "dist2"]
        assert likelihood.data == ["data1", "data2"]
        assert likelihood.aux_distributions is None

    def test_likelihood_creation_with_aux_distributions(self):
        """Test Likelihood creation with auxiliary distributions."""
        likelihood = Likelihood(
            name="test_likelihood",
            distributions=["dist1", "dist2"],
            data=["data1", "data2"],
            aux_distributions=["aux_dist1", "aux_dist2"],
        )
        assert likelihood.name == "test_likelihood"
        assert likelihood.distributions == ["dist1", "dist2"]
        assert likelihood.data == ["data1", "data2"]
        assert likelihood.aux_distributions == ["aux_dist1", "aux_dist2"]

    def test_likelihood_validation_requires_name(self):
        """Test that Likelihood validation requires name field."""
        with pytest.raises(ValueError, match="Field required"):
            Likelihood(distributions=["dist1"], data=["data1"])

    def test_likelihood_validation_requires_distributions(self):
        """Test that Likelihood validation requires distributions field."""
        with pytest.raises(ValueError, match="Field required"):
            Likelihood(name="test_likelihood", data=["data1"])

    def test_likelihood_validation_requires_data(self):
        """Test that Likelihood validation requires data field."""
        with pytest.raises(ValueError, match="Field required"):
            Likelihood(name="test_likelihood", distributions=["dist1"])

    def test_likelihood_requires_matching_lengths(self):
        """Test that Likelihood validation requires matching distributions/data lengths."""
        with pytest.raises(ValueError, match="must have the same length"):
            Likelihood(
                name="test_likelihood",
                distributions=["dist1", "dist2"],
                data=["data1"],
            )

    def test_likelihood_requires_nonempty_distributions_data(self):
        """Test that Likelihood validation requires non-empty distributions/data."""
        with pytest.raises(ValueError, match="must have at least one"):
            Likelihood(
                name="test_likelihood",
                distributions=[],
                data=[],
            )

    def test_likelihood_allows_empty_with_aux_distributions(self):
        """Test that Likelihood allows empty distributions/data when aux_distributions is provided."""
        likelihood = Likelihood(
            name="test_likelihood",
            distributions=[],
            data=[],
            aux_distributions=["aux1"],
        )
        assert likelihood.name == "test_likelihood"
        assert likelihood.distributions == []
        assert likelihood.data == []
        assert likelihood.aux_distributions == ["aux1"]

    def test_distribution_names_include_aux_distributions(self):
        """distribution_names lists the paired distributions, then the auxiliary ones."""
        likelihood = Likelihood(
            name="L",
            distributions=["dist1", "dist2"],
            data=["data1", "data2"],
            aux_distributions=["aux1"],
        )
        assert likelihood.distribution_names() == ["dist1", "dist2", "aux1"]

    def test_binned_observed_inputs_only_for_binned_data(self):
        """Only distributions paired with BinnedData supply a '{name}_observed' input."""
        binned = BinnedData(
            name="SR_data",
            axes=[{"name": "x_SR", "min": 0.0, "max": 10.0, "nbins": 2}],
            contents=[10.0, 20.0],
        )
        unbinned = UnbinnedData(
            name="CR_data",
            entries=[[1.0]],
            axes=[{"name": "y", "min": 0.0, "max": 5.0}],
        )
        likelihood = Likelihood(
            name="L", distributions=["CR", "SR"], data=[unbinned, binned]
        )
        assert likelihood.binned_observed_inputs() == {"SR_observed": binned}


class TestLikelihoods:
    """Tests for the Likelihoods collection class."""

    def test_likelihoods_creation_empty(self):
        """Test empty Likelihoods creation."""
        likelihoods = Likelihoods([])
        assert len(likelihoods) == 0
        assert list(likelihoods) == []

    def test_likelihoods_creation_with_data(self):
        """Test Likelihoods creation with likelihood data."""
        likelihood1 = Likelihood(
            name="likelihood1", distributions=["dist1"], data=["data1"]
        )
        likelihood2 = Likelihood(
            name="likelihood2", distributions=["dist2"], data=["data2"]
        )
        likelihoods = Likelihoods([likelihood1, likelihood2])

        assert len(likelihoods) == 2
        assert "likelihood1" in likelihoods
        assert "likelihood2" in likelihoods
        assert likelihoods["likelihood1"] == likelihood1
        assert likelihoods["likelihood2"] == likelihood2

    def test_likelihoods_get_by_name(self):
        """Test getting likelihood by name."""
        likelihood = Likelihood(
            name="test_likelihood", distributions=["dist1"], data=["data1"]
        )
        likelihoods = Likelihoods([likelihood])

        assert likelihoods.get("test_likelihood") == likelihood
        assert likelihoods.get("nonexistent") is None

        default_likelihood = Likelihood(
            name="default", distributions=["default_dist"], data=["default_data"]
        )
        assert likelihoods.get("nonexistent", default_likelihood) == default_likelihood

    def test_likelihoods_get_by_index(self):
        """Test getting likelihood by index."""
        likelihood1 = Likelihood(
            name="likelihood1", distributions=["dist1"], data=["data1"]
        )
        likelihood2 = Likelihood(
            name="likelihood2", distributions=["dist2"], data=["data2"]
        )
        likelihoods = Likelihoods([likelihood1, likelihood2])

        assert likelihoods[0] == likelihood1
        assert likelihoods[1] == likelihood2

    def test_likelihoods_iteration(self):
        """Test iteration over likelihoods."""
        likelihood1 = Likelihood(
            name="likelihood1", distributions=["dist1"], data=["data1"]
        )
        likelihood2 = Likelihood(
            name="likelihood2", distributions=["dist2"], data=["data2"]
        )
        likelihoods = Likelihoods([likelihood1, likelihood2])

        result = list(likelihoods)
        assert result == [likelihood1, likelihood2]

    def test_likelihoods_contains_operator(self):
        """Test 'in' operator for likelihoods."""
        likelihood = Likelihood(
            name="test_likelihood", distributions=["dist1"], data=["data1"]
        )
        likelihoods = Likelihoods([likelihood])

        assert "test_likelihood" in likelihoods
        assert "nonexistent_likelihood" not in likelihoods

    def test_likelihoods_keyerror_on_missing_name(self):
        """Test KeyError when accessing non-existent likelihood by name."""
        likelihoods = Likelihoods([])

        with pytest.raises(KeyError):
            _ = likelihoods["nonexistent"]

    def test_likelihoods_indexerror_on_missing_index(self):
        """Test IndexError when accessing non-existent likelihood by index."""
        likelihoods = Likelihoods([])

        with pytest.raises(IndexError):
            _ = likelihoods[0]


class TestForeignKeyResolution:
    """Tests for FK validation and serialization in Likelihood."""

    def test_likelihood_accepts_strings_from_json(self):
        """Test Likelihood accepts string references from JSON."""
        likelihood = Likelihood.model_validate(
            {
                "name": "test_likelihood",
                "distributions": ["dist1", "dist2"],
                "data": ["obs1", "obs2"],
            }
        )
        assert likelihood.name == "test_likelihood"
        assert likelihood.distributions == ["dist1", "dist2"]
        assert likelihood.data == ["obs1", "obs2"]

    def test_likelihood_accepts_objects_from_python(self):
        """Test Likelihood accepts model instances from Python."""
        dist1 = GaussianDist(name="dist1", x="x", mean=0.0, sigma=1.0)
        datum1 = PointData(name="obs1", value=1.5)

        likelihood = Likelihood(
            name="test_likelihood", distributions=[dist1], data=[datum1]
        )
        assert likelihood.name == "test_likelihood"
        assert likelihood.distributions == [dist1]
        assert likelihood.data == [datum1]

    def test_likelihood_rejects_dict_in_distributions(self):
        """Test Likelihood rejects dict in distributions list."""
        with pytest.raises(TypeError, match="Embedded objects not allowed"):
            Likelihood(
                name="test_likelihood",
                distributions=[{"name": "bad"}],
                data=["obs1"],
            )

    def test_likelihood_rejects_dict_in_data(self):
        """Test Likelihood rejects dict in data list."""
        with pytest.raises(TypeError, match="Embedded objects not allowed"):
            Likelihood(
                name="test_likelihood",
                distributions=["dist1"],
                data=[{"name": "bad"}],
            )

    def test_likelihood_serialization_to_strings(self):
        """Test Likelihood serialization converts FK fields to strings."""
        dist1 = GaussianDist(name="dist1", x="x", mean=0.0, sigma=1.0)
        datum1 = PointData(name="obs1", value=1.5)

        likelihood = Likelihood(
            name="test_likelihood", distributions=[dist1], data=[datum1]
        )

        dumped = likelihood.model_dump()
        assert dumped["distributions"] == ["dist1"]
        assert dumped["data"] == ["obs1"]

    def test_likelihood_serialization_with_string_references(self):
        """Test Likelihood serialization with string refs (branch #4)."""
        likelihood = Likelihood(
            name="test_likelihood",
            distributions=["dist1", "dist2"],
            data=["obs1", "obs2"],
        )

        dumped = likelihood.model_dump()
        assert dumped["distributions"] == ["dist1", "dist2"]
        assert dumped["data"] == ["obs1", "obs2"]

    def test_likelihood_json_schema_correct(self):
        """Test Likelihood JSON schema shows FK fields as array of strings."""
        schema = Likelihood.model_json_schema()
        properties = schema["properties"]

        # distributions should be array of strings
        assert properties["distributions"]["type"] == "array"
        assert properties["distributions"]["items"]["type"] == "string"

        # data is an array of data set names or in-line numbers, or null
        assert properties["data"]["anyOf"] == [
            {"type": "array", "items": {"type": ["string", "number"]}},
            {"type": "null"},
        ]

    def test_likelihood_accepts_inline_numbers(self):
        """An entry of data may be a number given in-line (HS3 v0.3, 2.4)."""
        likelihood = Likelihood(
            name="L", distributions=["d1", "d2", "d3"], data=["obs1", 0, 1.5]
        )
        assert likelihood.data == ["obs1", 0, 1.5]
        assert likelihood.model_dump()["data"] == ["obs1", 0, 1.5]

    @pytest.mark.parametrize("entry", [None, True, float("nan"), float("inf")], ids=str)
    def test_likelihood_rejects_data_entry(self, entry):
        """An entry is a name or a finite number; null applies to data as a whole."""
        with pytest.raises(
            TypeError, match="Expected string reference, number or Datum"
        ):
            Likelihood(name="L", distributions=["d1"], data=[entry])

    def test_likelihood_pure_model(self):
        """data null is a pure model: distributions paired with nothing."""
        likelihood = Likelihood(name="L", distributions=["d1", "d2"], data=None)
        assert likelihood.data is None
        assert likelihood.model_dump()["data"] is None
        # null is the value of the required component, not an absent one.
        assert likelihood.model_dump(exclude_none=True)["data"] is None
        assert likelihood.data_arrays() == {}
        assert likelihood.binned_observed_inputs() == {}


class TestWorkspaceFKResolution:
    """Integration tests for FK resolution in Workspace context."""

    def test_likelihood_distributions_resolved(self, datadir):
        """Test likelihood distributions are resolved to Distribution objects."""
        workspace_path = datadir / "simplemodel_uncorrelated-background_hs3.json"
        workspace = Workspace.load(workspace_path)

        assert workspace.likelihoods is not None
        for likelihood in workspace.likelihoods:
            for dist in likelihood.distributions:
                assert isinstance(dist, Distribution)
                # Verify it's the actual distribution from workspace
                assert dist is workspace.distributions[dist.name]

    def test_likelihood_data_resolved(self, datadir):
        """Test likelihood data are resolved to Datum objects."""
        workspace_path = datadir / "simplemodel_uncorrelated-background_hs3.json"
        workspace = Workspace.load(workspace_path)

        assert workspace.likelihoods is not None
        for likelihood in workspace.likelihoods:
            for datum in likelihood.data:
                assert isinstance(datum, Datum)
                # Verify it's the actual datum from workspace
                assert datum is workspace.data[datum.name]

    def test_workspace_roundtrip_preserves_strings(self, datadir):
        """Test workspace roundtrip preserves string references in JSON."""
        workspace_path = datadir / "simplemodel_uncorrelated-background_hs3.json"
        workspace = Workspace.load(workspace_path)

        # Dump back to dict
        dumped = workspace.model_dump()

        # Reload from dict
        workspace2 = Workspace.model_validate(dumped)

        # Verify likelihoods are resolved again
        assert workspace2.likelihoods is not None
        for likelihood in workspace2.likelihoods:
            for dist in likelihood.distributions:
                assert isinstance(dist, Distribution)
            for datum in likelihood.data:
                assert isinstance(datum, Datum)

    def test_likelihood_with_preresolved_objects(self):
        """Test Likelihood with preresolved Distribution and Datum instances (branch #1)."""
        # Create Distribution and Datum instances
        dist1 = GaussianDist(name="dist1", x="x", mean=0.0, sigma=1.0)
        datum1 = PointData(name="obs1", value=1.5)

        # Build workspace programmatically with preresolved objects
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.1.0"),
            distributions=Distributions([dist1]),
            data=Data([datum1]),
            likelihoods=Likelihoods(
                [
                    Likelihood(
                        name="test_likelihood",
                        distributions=[dist1],  # Already-resolved ref
                        data=[datum1],  # Already-resolved ref
                    )
                ]
            ),
        )

        # Verify references remain resolved
        assert workspace.likelihoods is not None
        likelihood = workspace.likelihoods[0]
        assert isinstance(likelihood.distributions[0], Distribution)
        assert isinstance(likelihood.data[0], Datum)
        assert likelihood.distributions[0] is dist1
        assert likelihood.data[0] is datum1


class TestWorkspaceReferentialIntegrity:
    """Tests for workspace referential integrity validation."""

    def test_workspace_unknown_distribution_raises(self):
        """Test workspace raises error for unknown distribution reference."""
        with pytest.raises(WorkspaceValidationError, match="unknown distribution"):
            Workspace.model_validate(
                {
                    "metadata": {"hs3_version": "0.1.0"},
                    "likelihoods": [
                        {
                            "name": "likelihood1",
                            "distributions": ["unknown_dist"],
                            "data": ["obs1"],
                        }
                    ],
                    "distributions": [],
                    "data": [],
                }
            )

    def test_workspace_unknown_data_raises(self):
        """Test workspace raises error for unknown data reference."""
        with pytest.raises(WorkspaceValidationError, match="unknown data"):
            Workspace.model_validate(
                {
                    "metadata": {"hs3_version": "0.1.0"},
                    "likelihoods": [
                        {
                            "name": "likelihood1",
                            "distributions": ["dist1"],
                            "data": ["unknown_data"],
                        }
                    ],
                    "distributions": [],
                    "data": [],
                }
            )

    def test_workspace_unknown_likelihood_raises(self):
        """Test workspace raises error for unknown likelihood reference."""
        with pytest.raises(WorkspaceValidationError, match="unknown likelihood"):
            Workspace.model_validate(
                {
                    "metadata": {"hs3_version": "0.1.0"},
                    "analyses": [
                        {
                            "name": "analysis1",
                            "likelihood": "unknown_likelihood",
                            "domains": ["domain1"],
                        }
                    ],
                    "likelihoods": [],
                }
            )

    def test_workspace_unknown_domain_raises(self):
        """Test workspace raises error for unknown domain reference."""
        with pytest.raises(WorkspaceValidationError, match="unknown domain"):
            Workspace.model_validate(
                {
                    "metadata": {"hs3_version": "0.1.0"},
                    "analyses": [
                        {
                            "name": "analysis1",
                            "likelihood": "likelihood1",
                            "domains": ["unknown_domain"],
                        }
                    ],
                    "likelihoods": [
                        {
                            "name": "likelihood1",
                            "distributions": ["dist1"],
                            "data": ["obs1"],
                        }
                    ],
                    "distributions": [
                        {
                            "name": "dist1",
                            "type": "gaussian_dist",
                            "x": "x",
                            "mean": 0.0,
                            "sigma": 1.0,
                        }
                    ],
                    "data": [{"name": "obs1", "type": "point", "value": 1.0}],
                    "domains": [],
                }
            )

    def test_workspace_collects_all_errors(self):
        """Test workspace collects multiple FK resolution errors."""
        with pytest.raises(
            WorkspaceValidationError, match="unresolved references"
        ) as exc_info:
            Workspace.model_validate(
                {
                    "metadata": {"hs3_version": "0.1.0"},
                    "analyses": [
                        {
                            "name": "analysis1",
                            "likelihood": "unknown_likelihood",
                            "domains": ["unknown_domain"],
                        }
                    ],
                    "likelihoods": [
                        {
                            "name": "likelihood1",
                            "distributions": ["unknown_dist"],
                            "data": ["unknown_data"],
                        }
                    ],
                    "distributions": [],
                    "data": [],
                    "domains": [
                        {
                            "name": "domain1",
                            "type": "product_domain",
                            "axes": [],
                        }
                    ],
                }
            )

        # Verify multiple errors are reported
        error_msg = str(exc_info.value)
        assert "unknown_likelihood" in error_msg or "unknown_domain" in error_msg
        assert "unknown_dist" in error_msg or "unknown_data" in error_msg

    def test_validate_unique_axis_names_resolves_string_refs(self):
        """validate_unique_axis_names(workspace) catches duplicates via FK lookup."""
        # Workspace where d1 and d2 each have axis "x_obs" but only d1 is in the
        # likelihood, so workspace construction succeeds.
        ws = Workspace(
            metadata={"hs3_version": "0.2"},
            distributions=[
                {
                    "name": "g1",
                    "type": "gaussian_dist",
                    "x": "x_obs",
                    "mean": "mu",
                    "sigma": 1.0,
                },
            ],
            domains=[
                {
                    "name": "main",
                    "type": "product_domain",
                    "axes": [{"name": "mu", "min": -5.0, "max": 5.0}],
                }
            ],
            data=[
                {
                    "name": "d1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0]],
                },
                {
                    "name": "d2",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[2.0]],
                },
            ],
            likelihoods=[{"name": "L", "distributions": ["g1"], "data": ["d1"]}],
            analyses=[{"name": "A", "likelihood": "L", "domains": ["main"]}],
        )
        # Likelihood with unresolved string refs to both d1 and d2
        lk = Likelihood(name="test", distributions=["g1", "g1"], data=["d1", "d2"])
        with pytest.raises(ValueError, match="duplicate observable axis names"):
            lk.validate_unique_axis_names(ws)

    def test_validate_unique_axis_names_skips_unresolvable_string_ref(self):
        """String datum ref not found in workspace.data is silently skipped."""
        ws = Workspace(
            metadata={"hs3_version": "0.2"},
            distributions=[
                {
                    "name": "g1",
                    "type": "gaussian_dist",
                    "x": "x_obs",
                    "mean": "mu",
                    "sigma": 1.0,
                },
            ],
            domains=[
                {
                    "name": "main",
                    "type": "product_domain",
                    "axes": [{"name": "mu", "min": -5.0, "max": 5.0}],
                }
            ],
            data=[
                {
                    "name": "d1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0]],
                },
            ],
            likelihoods=[{"name": "L", "distributions": ["g1"], "data": ["d1"]}],
            analyses=[{"name": "A", "likelihood": "L", "domains": ["main"]}],
        )
        # "nonexistent" is not in workspace.data → datum is None → silently skipped
        lk = Likelihood(name="test", distributions=["g1"], data=["nonexistent"])
        lk.validate_unique_axis_names(ws)  # must not raise

    def test_likelihood_duplicate_axis_names_raises(self):
        """Workspace raises when two data entries share an observable axis name."""
        ws_dict = {
            "metadata": {"hs3_version": "0.2"},
            "distributions": [
                {
                    "name": "g1",
                    "type": "gaussian_dist",
                    "x": "x_obs",
                    "mean": "mu",
                    "sigma": 1.0,
                },
                {
                    "name": "g2",
                    "type": "gaussian_dist",
                    "x": "x_obs",
                    "mean": "mu",
                    "sigma": 2.0,
                },
            ],
            "domains": [
                {
                    "name": "main",
                    "type": "product_domain",
                    "axes": [{"name": "mu", "min": -5.0, "max": 5.0}],
                }
            ],
            "data": [
                {
                    "name": "d1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0]],
                },
                {
                    "name": "d2",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[2.0]],
                },
            ],
            "likelihoods": [
                {"name": "L", "distributions": ["g1", "g2"], "data": ["d1", "d2"]}
            ],
            "analyses": [{"name": "A", "likelihood": "L", "domains": ["main"]}],
        }
        with pytest.raises(
            WorkspaceValidationError, match="duplicate observable axis names"
        ):
            Workspace(**ws_dict)

    def test_likelihood_data_set_paired_twice_is_accepted(self):
        """Data sets that agree on an axis and its values give the model one input.

        A term listed twice enters twice (HS3 v0.3, section 2.4), and a data set
        may be paired with two distributions.
        """
        lk = Likelihood(
            name="L",
            distributions=["g1", "g2"],
            data=[
                UnbinnedData(
                    name="d1",
                    axes=[{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    entries=[[1.0]],
                ),
                UnbinnedData(
                    name="d1_copy",
                    axes=[{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    entries=[[1.0]],
                ),
            ],
        )
        lk.validate_unique_axis_names()

    def test_likelihood_data_reference_without_workspace_is_skipped(self):
        """Without a workspace to resolve it, a data set named by reference has no axes to check."""
        lk = Likelihood(
            name="L",
            distributions=["g1", "g2"],
            data=[
                "d_ref",
                UnbinnedData(
                    name="d1",
                    axes=[{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    entries=[[1.0]],
                ),
            ],
        )
        lk.validate_unique_axis_names()

    def test_likelihood_axis_with_different_bounds_raises(self):
        """The same values on an axis of other bounds are another observable."""
        lk = Likelihood(
            name="L",
            distributions=["g1", "g2"],
            data=[
                UnbinnedData(
                    name="d1",
                    axes=[{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    entries=[[1.0]],
                ),
                UnbinnedData(
                    name="d2",
                    axes=[{"name": "x_obs", "min": -5.0, "max": 5.0}],
                    entries=[[1.0]],
                ),
            ],
        )
        with pytest.raises(ValueError, match="duplicate observable axis names"):
            lk.validate_unique_axis_names()


class TestDataArraysEmptyEntries:
    """Regression tests for data_arrays() crashing on empty UnbinnedData (bug: IndexError)."""

    def test_data_arrays_empty_1d(self):
        """data_arrays() on UnbinnedData with entries=[] returns a length-0 array per axis."""
        datum = UnbinnedData(
            name="empty_data",
            entries=[],
            axes=[{"name": "x", "min": -5.0, "max": 5.0}],
        )
        dist = GaussianDist(name="gauss", x="x", mean=0.0, sigma=1.0)
        likelihood = Likelihood(name="L", distributions=[dist], data=[datum])

        arrays = likelihood.data_arrays()

        assert "x" in arrays
        assert arrays["x"].shape == (0,)
        assert arrays["x"].dtype == np.float64

    def test_data_arrays_empty_2d(self):
        """data_arrays() on 2-axis UnbinnedData with entries=[] returns one empty array per axis."""
        datum = UnbinnedData(
            name="empty_2d",
            entries=[],
            axes=[
                {"name": "x", "min": -5.0, "max": 5.0},
                {"name": "y", "min": 0.0, "max": 10.0},
            ],
        )
        dist = GaussianDist(name="gauss", x="x", mean=0.0, sigma=1.0)
        likelihood = Likelihood(name="L", distributions=[dist], data=[datum])

        arrays = likelihood.data_arrays()

        assert "x" in arrays
        assert "y" in arrays
        assert arrays["x"].shape == (0,)
        assert arrays["y"].shape == (0,)

    def test_data_arrays_nonempty_still_works(self):
        """data_arrays() still extracts correct columns from non-empty entries."""
        datum = UnbinnedData(
            name="data",
            entries=[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
            axes=[
                {"name": "x", "min": -5.0, "max": 5.0},
                {"name": "y", "min": 0.0, "max": 50.0},
            ],
        )
        dist = GaussianDist(name="gauss", x="x", mean=0.0, sigma=1.0)
        likelihood = Likelihood(name="L", distributions=[dist], data=[datum])

        arrays = likelihood.data_arrays()

        np.testing.assert_array_equal(arrays["x"], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(arrays["y"], [10.0, 20.0, 30.0])

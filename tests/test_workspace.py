"""
Unit tests for Workspace with None collections.

Tests FK resolution behavior when optional collection fields are explicitly None,
covering branches in core.py model_post_init.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyhs3 import Model, Workspace
from pyhs3.analyses import Analyses, Analysis
from pyhs3.data import BinnedData, CombinedData, Data, UnbinnedData
from pyhs3.distributions import CombinedDist, Distributions, GaussianDist
from pyhs3.distributions.mathematical import GenericDist
from pyhs3.exceptions import WorkspaceValidationError
from pyhs3.likelihoods import Likelihood, Likelihoods
from pyhs3.metadata import Metadata


class TestWorkspaceNoneCollections:
    """Tests for Workspace FK resolution with None collections."""

    def test_workspace_with_likelihoods_none(self):
        """Test Workspace with likelihoods=None (branch coverage for line 103)."""
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.3"),
            likelihoods=None,
        )
        assert workspace.likelihoods is None

    def test_workspace_with_analyses_none(self):
        """Test Workspace with analyses=None (branch coverage for line 108)."""
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.3"),
            analyses=None,
        )
        assert workspace.analyses is None

    def test_workspace_with_distributions_none(self):
        """Test Workspace with distributions=None (branch coverage for line 146)."""
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.3"),
            distributions=None,
        )
        assert workspace.distributions is None

    def test_workspace_with_data_none(self):
        """Test Workspace with data=None (branch coverage for line 159)."""
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.3"),
            data=None,
        )
        assert workspace.data is None

    def test_workspace_with_domains_none(self):
        """Test Workspace with domains=None (branch coverage for line 182)."""
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.3"),
            domains=None,
        )
        assert workspace.domains is None


class TestWorkspaceFKResolutionWithNoneCollections:
    """Tests for FK resolution error branches when collections are None."""

    def test_likelihood_references_distributions_when_none(self):
        """Test error when likelihood references distributions but distributions=None."""
        with pytest.raises(
            WorkspaceValidationError, match="references unknown distributions"
        ):
            Workspace(
                metadata=Metadata(hs3_version="0.3"),
                likelihoods=Likelihoods(
                    [
                        Likelihood(
                            name="lk1",
                            distributions=["dist1"],
                            data=["obs1"],
                        )
                    ]
                ),
                distributions=None,  # Missing distributions collection
                data=None,
            )

    def test_likelihood_references_aux_distribution_nonexistent(self):
        """aux_distributions names not in model.distributions raise error."""
        with pytest.raises(
            WorkspaceValidationError, match="references unknown aux_distribution"
        ):
            Workspace.model_validate(
                {
                    "metadata": {"hs3_version": "0.3"},
                    "distributions": [
                        {
                            "name": "gauss1",
                            "type": "gaussian_dist",
                            "x": "x_obs",
                            "mean": "mean",
                            "sigma": 1.0,
                        },
                        {
                            "name": "constraint",
                            "type": "gaussian_dist",
                            "x": "alpha",
                            "mean": 0.0,
                            "sigma": 1.0,
                        },
                    ],
                    "domains": [
                        {
                            "name": "main",
                            "type": "product_domain",
                            "axes": [
                                {"name": "mean", "min": -10.0, "max": 10.0},
                                {"name": "alpha", "min": -5.0, "max": 5.0},
                            ],
                        }
                    ],
                    "data": [
                        {
                            "name": "data1",
                            "type": "unbinned",
                            "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                            "entries": [[1.0], [2.0], [3.0]],
                        }
                    ],
                    "likelihoods": [
                        {
                            "name": "L",
                            "distributions": ["gauss1"],
                            "data": ["data1"],
                            # "nonexistent" is not a distribution in the workspace.
                            "aux_distributions": ["constraint", "nonexistent"],
                        }
                    ],
                    "analyses": [
                        {
                            "name": "A",
                            "likelihood": "L",
                            "domains": ["main"],
                            "init": "params",
                        }
                    ],
                    "parameter_points": [
                        {
                            "name": "params",
                            "parameters": [
                                {"name": "mean", "value": 0.0},
                                {"name": "alpha", "value": 0.0},
                            ],
                        }
                    ],
                }
            )

    def test_likelihood_references_data_when_none(self):
        """Test error when likelihood references data but data=None."""
        with pytest.raises(WorkspaceValidationError, match="references unknown data"):
            Workspace(
                metadata=Metadata(hs3_version="0.3"),
                likelihoods=Likelihoods(
                    [
                        Likelihood(
                            name="lk1",
                            distributions=["dist1"],
                            data=["obs1"],
                        )
                    ]
                ),
                distributions=None,
                data=None,  # Missing data collection
            )

    def test_analysis_references_likelihood_when_none(self):
        """Test error when analysis references likelihood but likelihoods=None."""
        with pytest.raises(
            WorkspaceValidationError, match="references unknown likelihood"
        ):
            Workspace(
                metadata=Metadata(hs3_version="0.3"),
                analyses=Analyses(
                    [
                        Analysis(
                            name="ana1",
                            likelihood="lk1",
                            domains=["domain1"],
                        )
                    ]
                ),
                likelihoods=None,  # Missing likelihoods collection
            )

    def test_analysis_references_domains_when_none(self):
        """Test error when analysis references domains but domains=None."""
        with pytest.raises(WorkspaceValidationError, match="references unknown domain"):
            Workspace(
                metadata=Metadata(hs3_version="0.3"),
                likelihoods=Likelihoods(
                    [
                        Likelihood(
                            name="lk1",
                            distributions=[],
                            data=[],
                            aux_distributions=["aux"],
                        )
                    ]
                ),
                analyses=Analyses(
                    [
                        Analysis(
                            name="ana1",
                            likelihood="lk1",
                            domains=["domain1"],
                        )
                    ]
                ),
                domains=None,  # Missing domains collection
                distributions=None,
                data=None,
            )


class TestPerLikelihoodObservables:
    """Observables are resolved per likelihood, never merged across likelihoods."""

    @staticmethod
    def _make_workspace(
        likelihood_bounds: dict[str, tuple[float, float]],
    ) -> Workspace:
        """Build a workspace with one likelihood per entry, each with an 'x' axis."""
        return Workspace(
            metadata=Metadata(hs3_version="0.3"),
            distributions=Distributions(
                [
                    GenericDist(name=f"dist_{name}", expression="exp(-x)")
                    for name in likelihood_bounds
                ]
            ),
            data=Data(
                [
                    BinnedData(
                        name=f"data_{name}",
                        axes=[{"name": "x", "min": lo, "max": hi, "nbins": 10}],
                        contents=[1.0] * 10,
                    )
                    for name, (lo, hi) in likelihood_bounds.items()
                ]
            ),
            likelihoods=Likelihoods(
                [
                    Likelihood(
                        name=name,
                        distributions=[f"dist_{name}"],
                        data=[f"data_{name}"],
                    )
                    for name in likelihood_bounds
                ]
            ),
        )

    @staticmethod
    def _bounds(model: Model, name: str) -> tuple[float, float]:
        """Evaluate a model observable's (min, max) tensor constants to floats."""
        lower, upper = model._observables[name]
        return (float(lower.data), float(upper.data))

    def test_different_bounds_across_likelihoods_are_valid(self):
        """Same axis name with different bounds across likelihoods is legitimate:
        the workspace loads and each likelihood's model gets its own bounds."""
        ws = self._make_workspace({"lk_a": (0.0, 10.0), "lk_b": (0.0, 20.0)})
        model_a = ws.model(ws.likelihoods["lk_a"], progress=False)
        model_b = ws.model(ws.likelihoods["lk_b"], progress=False)
        assert self._bounds(model_a, "x") == pytest.approx((0.0, 10.0))
        assert self._bounds(model_b, "x") == pytest.approx((0.0, 20.0))

    def test_legacy_model_single_likelihood_uses_its_observables(self):
        """Legacy ws.model(0) on a single-likelihood workspace resolves that
        likelihood's observables."""
        ws = self._make_workspace({"lk_a": (0.0, 10.0)})
        assert ws._compute_observables() == {"x": (0.0, 10.0)}
        model = ws.model(0, progress=False)
        assert self._bounds(model, "x") == pytest.approx((0.0, 10.0))

    def test_legacy_model_agreeing_likelihoods_share_observables(self):
        """Legacy ws.model(0) still works when every likelihood implies the same
        observables (e.g. asimov and observed data over identical axes)."""
        ws = self._make_workspace({"lk_a": (0.0, 10.0), "lk_b": (0.0, 10.0)})
        assert ws._compute_observables() == {"x": (0.0, 10.0)}
        model = ws.model(0, progress=False)
        assert self._bounds(model, "x") == pytest.approx((0.0, 10.0))

    def test_legacy_model_disagreeing_likelihoods_raises(self):
        """Legacy ws.model(0) has no principled observable choice when the
        likelihoods disagree — the user must select a likelihood explicitly."""
        ws = self._make_workspace({"lk_a": (0.0, 10.0), "lk_b": (0.0, 20.0)})
        with pytest.raises(ValueError, match="Cannot determine observables"):
            ws.model(0, progress=False)


class TestWorkspaceRepr:
    """Tests for Workspace.__repr__() method."""

    def test_workspace_repr(self):
        """Test Workspace.__repr__() returns expected format."""
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.3"),
        )
        repr_str = repr(workspace)
        # Verify the repr contains key information
        assert "Workspace" in repr_str
        # The repr should be a useful string representation
        assert isinstance(repr_str, str)
        assert len(repr_str) > 0


@pytest.mark.parametrize(
    "datum",
    [
        {
            "name": "obs",
            "type": "unbinned",
            "axes": [
                {"name": "channel", "categories": ["SR", "CR"]},
                {"name": "x", "min": -5.0, "max": 5.0},
            ],
            "entries": [["SR", 0.5], ["CR", 1.0]],
        },
        {
            "name": "obs",
            "type": "binned",
            "axes": [
                {"name": "channel", "categories": ["SR", "CR"]},
                {"name": "x", "min": -5.0, "max": 5.0, "nbins": 1},
            ],
            "contents": [1.0, 2.0],
        },
    ],
    ids=["unbinned", "binned"],
)
def test_categorical_data_axis_not_implemented_in_model(datum):
    """Categorical data axes parse (HS3 v0.3 section 2.3), but a model cannot use them yet."""
    ws = Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            {"name": "g", "type": "gaussian_dist", "x": "x", "mean": "mu", "sigma": 1.0}
        ],
        parameter_points=[
            {"name": "init", "parameters": [{"name": "mu", "value": 0.0}]}
        ],
        data=[datum],
        likelihoods=[{"name": "L", "distributions": ["g"], "data": ["obs"]}],
    )
    with pytest.raises(NotImplementedError, match="categorical axis 'channel'"):
        ws.model(ws.likelihoods["L"], progress=False)


def test_observables_skip_unresolved_data_references():
    """A likelihood built on its own keeps names in ``data``; a name carries no axes."""
    likelihood = Likelihood(name="L", distributions=["g"], data=["obs"])

    assert Workspace._extract_observables(likelihood) == {}


class TestDataDomainRange:
    """A data axis and a domain axis of an analysis for the same variate give one range.

    HS3 v0.3, Normalization range
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1_distributions.md):
    the same lower and upper bound, where an absent bound equals only an
    absent bound.
    """

    @staticmethod
    def _spec(data_axis: dict, *domain_axes: dict) -> dict:
        """A Gaussian in ``x_obs`` paired with one data set, and one analysis per domain axis."""
        return {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "g",
                    "type": "gaussian_dist",
                    "x": "x_obs",
                    "mean": "mean",
                    "sigma": 1.0,
                }
            ],
            "domains": [
                {
                    "name": f"dom{i}",
                    "type": "product_domain",
                    "axes": [{"name": "mean", "min": -10.0, "max": 10.0}, axis],
                }
                for i, axis in enumerate(domain_axes)
            ],
            "data": [
                {
                    "name": "d",
                    "type": "unbinned",
                    "axes": [data_axis],
                    "entries": [[1.0], [2.0]],
                }
            ],
            "likelihoods": [{"name": "L", "distributions": ["g"], "data": ["d"]}],
            "analyses": [
                {"name": f"A{i}", "likelihood": "L", "domains": [f"dom{i}"]}
                for i in range(len(domain_axes))
            ],
        }

    def test_equal_ranges_load(self):
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        ws = Workspace(**self._spec(axis, axis))
        assert ws.analyses["A0"].domains["dom0"]["x_obs"] == (-10.0, 10.0)

    def test_absent_bounds_load(self):
        ws = Workspace(**self._spec({"name": "x_obs"}, {"name": "x_obs"}))
        assert ws.analyses is not None

    @pytest.mark.parametrize(
        ("data_axis", "domain_axis", "ranges"),
        [
            (
                {"name": "x_obs", "min": -10.0, "max": 10.0},
                {"name": "x_obs", "min": 0.0, "max": 10.0},
                r"\(-10\.0, 10\.0\).*\(0\.0, 10\.0\)",
            ),
            (
                {"name": "x_obs", "min": -10.0, "max": 10.0},
                {"name": "x_obs", "min": -10.0, "max": 5.0},
                r"\(-10\.0, 10\.0\).*\(-10\.0, 5\.0\)",
            ),
            (
                {"name": "x_obs", "max": 10.0},
                {"name": "x_obs", "min": -10.0, "max": 10.0},
                r"\(-inf, 10\.0\).*\(-10\.0, 10\.0\)",
            ),
            (
                {"name": "x_obs", "min": -10.0, "max": 10.0},
                {"name": "x_obs", "min": -10.0},
                r"\(-10\.0, 10\.0\).*\(-10\.0, inf\)",
            ),
        ],
        ids=["min", "max", "absent-data-min", "absent-domain-max"],
    )
    def test_different_range_rejected(self, data_axis, domain_axis, ranges):
        with pytest.raises(
            WorkspaceValidationError,
            match=rf"Analysis 'A0': data set 'd' gives axis 'x_obs' the range {ranges}",
        ):
            Workspace(**self._spec(data_axis, domain_axis))

    @pytest.mark.parametrize(
        ("binned_axis", "loads"),
        [
            ({"name": "x_obs", "edges": [-10.0, 0.0, 10.0]}, True),
            ({"name": "x_obs", "edges": [-10.0, 0.0, 5.0]}, False),
            ({"name": "x_obs", "min": -10.0, "max": 10.0, "nbins": 2}, True),
            ({"name": "x_obs", "min": 0.0, "max": 10.0, "nbins": 2}, False),
        ],
        ids=["edges-equal", "edges-differ", "regular-equal", "regular-differ"],
    )
    def test_binned_axis_compared_by_outer_edges(self, binned_axis, loads):
        spec = self._spec(
            {"name": "x_obs"}, {"name": "x_obs", "min": -10.0, "max": 10.0}
        )
        spec["data"] = [
            {"name": "d", "type": "binned", "axes": [binned_axis], "contents": [1, 2]}
        ]
        if loads:
            assert Workspace(**spec).analyses is not None
        else:
            with pytest.raises(
                WorkspaceValidationError, match="data set 'd' gives axis 'x_obs'"
            ):
                Workspace(**spec)

    def test_mismatch_through_combined_data(self):
        spec = self._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "min": 0.0, "max": 5.0},
        )
        spec["distributions"].append(
            {
                "name": "model",
                "type": "combined_dist",
                "columns": ["channel"],
                "components": [{"key": ["SR"], "dist": "g"}],
            }
        )
        spec["data"].append(
            {
                "name": "obs",
                "type": "combined",
                "columns": ["channel"],
                "components": [{"key": ["SR"], "dataset": "d"}],
            }
        )
        spec["domains"].append(
            {
                "name": "labels",
                "type": "product_domain",
                "axes": [{"name": "channel", "categories": ["SR"]}],
            }
        )
        spec["likelihoods"] = [
            {"name": "L", "distributions": ["model"], "data": ["obs"]}
        ]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Analysis 'A0': data set 'd' gives axis 'x_obs' the range",
        ):
            Workspace(**spec)

    def test_analyses_sharing_a_likelihood_each_checked(self):
        spec = self._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "min": 0.0, "max": 5.0},
            {"name": "x_obs", "min": -20.0, "max": 10.0},
        )
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        message = str(excinfo.value)
        assert "Analysis 'A0'" not in message
        assert "Analysis 'A1': data set 'd' gives axis 'x_obs'" in message
        assert "but domain 'dom1' gives it (0.0, 5.0)" in message
        assert "Analysis 'A2': data set 'd' gives axis 'x_obs'" in message
        assert "but domain 'dom2' gives it (-20.0, 10.0)" in message

    def test_fixed_domain_axis_rejected(self):
        """A fixed domain axis for a variate with a data axis is invalid.

        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/175
        """
        spec = self._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "value": 1.0},
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Analysis 'A0': data set 'd' has axis 'x_obs', but domain 'dom0' fixes it",
        ):
            Workspace(**spec)

    @staticmethod
    def _categorical_spec(data_categories: list, domain_axis: dict) -> dict:
        """The Gaussian's data set with a ``channel`` axis, against one domain axis."""
        spec = TestDataDomainRange._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0}, domain_axis
        )
        spec["data"][0]["axes"].insert(
            0, {"name": "channel", "categories": data_categories}
        )
        spec["data"][0]["entries"] = [["SR", 1.0], ["CR", 2.0]]
        return spec

    def test_same_categories_in_any_order_load(self):
        """Categories are a set (HS3 v0.3 section 2.5), so order does not matter.

        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/176
        """
        spec = self._categorical_spec(
            ["SR", "CR"], {"name": "channel", "categories": ["CR", "SR"]}
        )
        assert Workspace(**spec).analyses is not None

    def test_different_categories_rejected(self):
        """Categorical axes give the same set of categories.

        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/176
        """
        spec = self._categorical_spec(
            ["SR", "CR"], {"name": "channel", "categories": ["VR", "SR", "CR"]}
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=(
                r"Analysis 'A0': data set 'd' gives axis 'channel' the range "
                r"\['CR', 'SR'\], but domain 'dom0' gives it \['CR', 'SR', 'VR'\]"
            ),
        ):
            Workspace(**spec)

    def test_categorical_data_axis_against_continuous_domain_axis_rejected(self):
        spec = self._categorical_spec(
            ["SR", "CR"], {"name": "channel", "min": 0.0, "max": 1.0}
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=(
                r"Analysis 'A0': data set 'd' gives axis 'channel' the range "
                r"\['CR', 'SR'\], but domain 'dom0' gives it \(0\.0, 1\.0\)"
            ),
        ):
            Workspace(**spec)

    def test_continuous_data_axis_against_categorical_domain_axis_rejected(self):
        spec = self._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "categories": ["SR", "CR"]},
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=(
                r"Analysis 'A0': data set 'd' gives axis 'x_obs' the range "
                r"\(-10\.0, 10\.0\), but domain 'dom0' gives it \['CR', 'SR'\]"
            ),
        ):
            Workspace(**spec)

    @pytest.mark.parametrize("name", ["L", "L_inline"], ids=["shadows", "unlisted"])
    def test_inline_likelihood_checked(self, name):
        """An analysis's inline likelihood is checked, not a listed one of its name."""
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec = self._spec(axis, axis)
        inline = Likelihood(
            name=name,
            distributions=[GaussianDist(name="g", x="x_obs", mean="mean", sigma=1.0)],
            data=[
                UnbinnedData(
                    name="d_inline",
                    axes=[{"name": "x_obs", "min": 0.0, "max": 10.0}],
                    entries=[[1.0], [2.0]],
                )
            ],
        )
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Analysis 'A0': data set 'd_inline' gives axis 'x_obs' the range "
            r"\(0\.0, 10\.0\), but domain 'dom0' gives it \(-10\.0, 10\.0\)",
        ):
            Workspace(**spec)

    def test_inline_likelihood_that_does_not_factor_reported(self):
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec = self._spec(axis, axis)
        inline = Likelihood(
            name="L_inline",
            distributions=["g"],
            data=["d"],
            aux_distributions=[
                CombinedDist(
                    name="model",
                    columns=["channel"],
                    components=[{"key": ["SR"], "dist": "g"}],
                )
            ],
        )
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"combined_dist 'model' is listed in aux_distributions",
        ):
            Workspace(**spec)

    def test_inline_data_sharing_a_name_each_checked(self):
        """Two inline data sets of one name are two data sets, each checked."""
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec = self._spec(axis, axis)
        spec["domains"][0]["axes"].append({"name": "y_obs", "min": -10.0, "max": 10.0})
        inline = Likelihood(
            name="L_inline",
            distributions=[
                GaussianDist(name="g_x", x="x_obs", mean="mean", sigma=1.0),
                GaussianDist(name="g_y", x="y_obs", mean="mean", sigma=1.0),
            ],
            data=[
                UnbinnedData(name="d_inline", axes=[axis], entries=[[1.0]]),
                UnbinnedData(
                    name="d_inline",
                    axes=[{"name": "y_obs", "min": 0.0, "max": 10.0}],
                    entries=[[2.0]],
                ),
            ],
        )
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Analysis 'A0': data set 'd_inline' gives axis 'y_obs' the range "
            r"\(0\.0, 10\.0\), but domain 'dom0' gives it \(-10\.0, 10\.0\)",
        ):
            Workspace(**spec)

    def test_inline_likelihood_checked_as_a_listed_one(self):
        """An inline likelihood gets the checks of a listed one after factoring."""
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec = self._spec(axis, axis)
        gauss = GaussianDist(name="g", x="x_obs", mean="mean", sigma=1.0)
        inline = Likelihood(
            name="L_inline",
            distributions=[gauss, gauss],
            data=[
                UnbinnedData(name="d_one", axes=[axis], entries=[[1.0]]),
                UnbinnedData(name="d_two", axes=[axis], entries=[[2.0]]),
            ],
        )
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Likelihood 'L_inline' has duplicate observable axis names",
        ):
            Workspace(**spec)

    def test_inline_likelihood_not_factored_after_component_errors(self):
        """An inline likelihood is not factored when combined components fail to resolve."""
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec = self._spec(axis, axis)
        model = CombinedDist(
            name="model",
            columns=["channel"],
            components=[{"key": ["SR"], "dist": "g"}],
        )
        obs = CombinedData(
            name="obs",
            columns=["channel"],
            components=[{"key": ["SR"], "dataset": "missing"}],
        )
        spec["distributions"].append(model)
        spec["data"].append(obs)
        spec["domains"].append(
            {
                "name": "labels",
                "type": "product_domain",
                "axes": [{"name": "channel", "categories": ["SR"]}],
            }
        )
        inline = Likelihood(name="L_inline", distributions=[model], data=[obs])
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        assert str(excinfo.value) == (
            "Workspace has unresolved references:\n"
            "  - combined data 'obs' references unknown data 'missing'"
        )

    @staticmethod
    def _inline_combined(spec: dict, dataset: str) -> Likelihood:
        """An inline likelihood of a combined distribution and data set the workspace does not list."""
        spec["domains"].append(
            {
                "name": "labels",
                "type": "product_domain",
                "axes": [{"name": "channel", "categories": ["SR"]}],
            }
        )
        return Likelihood(
            name="L_inline",
            distributions=[
                CombinedDist(
                    name="model",
                    columns=["channel"],
                    components=[{"key": ["SR"], "dist": "g"}],
                )
            ],
            data=[
                CombinedData(
                    name="obs",
                    columns=["channel"],
                    components=[{"key": ["SR"], "dataset": dataset}],
                )
            ],
        )

    def test_inline_combined_objects_resolved(self):
        """The components of an inline likelihood's own combined objects are resolved."""
        spec = self._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "min": 0.0, "max": 10.0},
        )
        inline = self._inline_combined(spec, "d")
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Analysis 'A0': data set 'd' gives axis 'x_obs' the range",
        ):
            Workspace(**spec)

    def test_inline_combined_unknown_component_reported(self):
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec = self._spec(axis, axis)
        inline = self._inline_combined(spec, "missing")
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        assert str(excinfo.value) == (
            "Workspace has unresolved references:\n"
            "  - combined data 'obs' references unknown data 'missing'"
        )

    def test_sub_data_of_identical_factors_each_checked(self):
        """A sub-data set whose identical factor is dropped is still checked.

        The two keys pair the one Gaussian in ``x_obs`` with data sets that
        agree on ``x_obs``, so the pairs are identical factors and the
        likelihood keeps the first; the second gives ``y`` another range.
        """
        spec = self._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "min": -10.0, "max": 10.0},
        )
        spec["domains"][0]["axes"].append({"name": "y", "min": -10.0, "max": 10.0})
        spec["domains"].append(
            {
                "name": "labels",
                "type": "product_domain",
                "axes": [{"name": "channel", "categories": ["SR", "CR"]}],
            }
        )
        x_axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec["data"] = [
            {
                "name": "d_SR",
                "type": "unbinned",
                "axes": [x_axis, {"name": "y", "min": -10.0, "max": 10.0}],
                "entries": [[1.0, 1.0], [2.0, 2.0]],
            },
            {
                "name": "d_CR",
                "type": "unbinned",
                "axes": [x_axis, {"name": "y", "min": 0.0, "max": 5.0}],
                "entries": [[1.0, 1.0], [2.0, 2.0]],
            },
            {
                "name": "obs",
                "type": "combined",
                "columns": ["channel"],
                "components": [
                    {"key": ["SR"], "dataset": "d_SR"},
                    {"key": ["CR"], "dataset": "d_CR"},
                ],
            },
        ]
        spec["distributions"].append(
            {
                "name": "model",
                "type": "combined_dist",
                "columns": ["channel"],
                "components": [
                    {"key": ["SR"], "dist": "g"},
                    {"key": ["CR"], "dist": "g"},
                ],
            }
        )
        spec["likelihoods"] = [
            {"name": "L", "distributions": ["model"], "data": ["obs"]}
        ]
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        assert str(excinfo.value) == (
            "Workspace has unresolved references:\n"
            "  - Analysis 'A0': data set 'd_CR' gives axis 'y' the range "
            "(0.0, 5.0), but domain 'dom0' gives it (-10.0, 10.0)"
        )

    def test_inline_likelihood_references_resolved(self):
        """An inline likelihood naming its terms is checked as a listed one is."""
        spec = self._spec(
            {"name": "x_obs", "min": -10.0, "max": 10.0},
            {"name": "x_obs", "min": 0.0, "max": 10.0},
        )
        inline = Likelihood(name="L_inline", distributions=["g"], data=["d"])
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Analysis 'A0': data set 'd' gives axis 'x_obs' the range",
        ):
            Workspace(**spec)

    def test_inline_likelihood_unknown_reference_reported(self):
        axis = {"name": "x_obs", "min": -10.0, "max": 10.0}
        spec = self._spec(axis, axis)
        inline = Likelihood(name="L_inline", distributions=["g"], data=["missing"])
        spec["analyses"] = [Analysis(name="A0", likelihood=inline, domains=["dom0"])]
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        assert str(excinfo.value) == (
            "Workspace has unresolved references:\n"
            "  - Likelihood 'L_inline' references unknown data 'missing'"
        )


class TestWorkspaceOwnsResolvedObjectsIssue512:
    """A workspace resolves its own copies, never the objects the caller passed in.

    https://github.com/scipp-atlas/pyhs3/issues/512
    """

    @staticmethod
    def _doc(entry: float) -> dict:
        """A Gaussian in ``x`` with one data entry, listed plain and through a combined pair."""
        return {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "g",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": 1.0,
                },
                {
                    "name": "model",
                    "type": "combined_dist",
                    "columns": ["channel"],
                    "components": [{"key": ["SR"], "dist": "g"}],
                },
            ],
            "data": [
                {
                    "name": "obs",
                    "type": "unbinned",
                    "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                    "entries": [[entry]],
                },
                {
                    "name": "obs_combined",
                    "type": "combined",
                    "columns": ["channel"],
                    "components": [{"key": ["SR"], "dataset": "obs"}],
                },
            ],
            "domains": [
                {
                    "name": "labels",
                    "type": "product_domain",
                    "axes": [{"name": "channel", "categories": ["SR"]}],
                },
                {
                    "name": "dom",
                    "type": "product_domain",
                    "axes": [{"name": "mu", "min": -5.0, "max": 5.0}],
                },
            ],
            "parameter_points": [
                {"name": "default_values", "parameters": [{"name": "mu", "value": 0.0}]}
            ],
            "likelihoods": [
                {"name": "L", "distributions": ["g"], "data": ["obs"]},
                {
                    "name": "L_combined",
                    "distributions": ["model"],
                    "data": ["obs_combined"],
                },
            ],
            "analyses": [
                {
                    "name": "A",
                    "likelihood": "L",
                    "domains": ["dom"],
                    "init": "default_values",
                }
            ],
        }

    @staticmethod
    def _nll(ws: Workspace, target: str) -> float:
        compiled = ws.model(target, progress=False).compile_nll(gradient=False)
        return float(compiled.value(np.array([0.0])))

    @pytest.mark.parametrize("target", ["L", "A"])
    def test_reused_likelihood_reads_this_workspace_data(self, target):
        ws1 = Workspace(**self._doc(0.5))
        ws2 = Workspace(
            **{
                **self._doc(2.0),
                "likelihoods": ws1.likelihoods,
                "analyses": ws1.analyses,
            }
        )
        expected = self._nll(Workspace(**self._doc(2.0)), target)
        assert self._nll(ws2, target) == pytest.approx(expected)
        assert self._nll(ws1, target) != pytest.approx(expected)

    def test_reused_analysis_uses_this_workspace_likelihood(self):
        ws1 = Workspace(**self._doc(0.5))
        ws2 = Workspace(
            **{
                **self._doc(2.0),
                "likelihoods": ws1.likelihoods,
                "analyses": ws1.analyses,
            }
        )
        assert ws2.analyses["A"].likelihood is ws2.likelihoods["L"]
        assert ws1.analyses["A"].likelihood is ws1.likelihoods["L"]

    def test_reused_combined_data_keeps_first_workspace_data(self):
        ws1 = Workspace(**self._doc(0.5))
        before = self._nll(ws1, "L_combined")
        spec = self._doc(2.0)
        spec["data"][1] = ws1.data["obs_combined"]
        Workspace(**spec)
        assert self._nll(ws1, "L_combined") == pytest.approx(before)

    def test_reused_combined_dist_keeps_first_workspace_target(self):
        ws1 = Workspace(**self._doc(0.5))
        spec = self._doc(2.0)
        spec["distributions"][1] = ws1.distributions["model"]
        ws2 = Workspace(**spec)
        assert ws1.distributions["model"].components[0].target is ws1.distributions["g"]
        assert ws2.distributions["model"].components[0].target is ws2.distributions["g"]

    def test_caller_likelihood_unchanged(self):
        likelihood = Likelihood(name="L", distributions=["g"], data=["obs"])
        ws = Workspace(
            **{**self._doc(0.5), "likelihoods": [likelihood], "analyses": []}
        )
        assert likelihood.distributions == ["g"]
        assert likelihood.data == ["obs"]
        assert ws.likelihoods["L"].distributions == [ws.distributions["g"]]

    def test_failed_load_leaves_caller_likelihood_unchanged(self):
        likelihood = Likelihood(name="L", distributions=["g"], data=["missing"])
        with pytest.raises(
            WorkspaceValidationError,
            match="Likelihood 'L' references unknown data 'missing'",
        ):
            Workspace(**{**self._doc(0.5), "likelihoods": [likelihood], "analyses": []})
        assert likelihood.distributions == ["g"]
        assert likelihood.data == ["missing"]

    def test_unlisted_object_reference_reported(self):
        """A listed likelihood refers to the workspace's objects, by name."""
        other = GaussianDist(name="g_other", x="x", mean="mu", sigma=1.0)
        likelihood = Likelihood(name="L", distributions=[other], data=["obs"])
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**{**self._doc(0.5), "likelihoods": [likelihood], "analyses": []})
        assert str(excinfo.value) == (
            "Workspace has unresolved references:\n"
            "  - Likelihood 'L' references unknown distribution 'g_other'"
        )

    def test_caller_inline_likelihood_unchanged(self):
        """An analysis's inline likelihood and its own combined objects are copied too."""
        model = CombinedDist(
            name="model_inline",
            columns=["channel"],
            components=[{"key": ["SR"], "dist": "g"}],
        )
        obs = CombinedData(
            name="obs_inline",
            columns=["channel"],
            components=[{"key": ["SR"], "dataset": "obs"}],
        )
        inline = Likelihood(name="L_inline", distributions=[model], data=[obs])
        analysis = Analysis(
            name="A", likelihood=inline, domains=["dom"], init="default_values"
        )
        ws = Workspace(**{**self._doc(0.5), "analyses": [analysis]})
        assert analysis.likelihood is inline
        assert list(analysis.domains) == ["dom"]
        assert inline.distributions == [model]
        assert inline.data == [obs]
        with pytest.raises(RuntimeError, match="is not resolved"):
            _ = model.components[0].target
        with pytest.raises(RuntimeError, match="is not resolved"):
            _ = obs.components[0].target
        owned = ws.analyses["A"].likelihood
        assert owned is not inline
        assert owned.data[0].components[0].target is ws.data["obs"]


class TestUnknownKeysIssue483:
    """Distributions and functions reject keys they do not define (#483)."""

    @staticmethod
    def workspace(distributions=(), functions=()):
        return {
            "metadata": {"hs3_version": "0.3"},
            "distributions": list(distributions),
            "functions": list(functions),
        }

    def test_distribution_with_unknown_key_rejected(self):
        gauss = {
            "name": "gauss",
            "type": "gaussian_dist",
            "x": "x",
            "mean": 0.0,
            "sigma": 1.0,
            "width": 2.0,
        }
        with pytest.raises(
            ValueError,
            match=r"distributions\.0\.width\n\s+Extra inputs are not permitted",
        ):
            Workspace(**self.workspace(distributions=[gauss]))

    def test_function_with_unknown_key_rejected(self):
        total = {"name": "total", "type": "sum", "summands": ["a", "b"], "bogus": 1}
        with pytest.raises(
            ValueError,
            match=r"functions\.0\.bogus\n\s+Extra inputs are not permitted",
        ):
            Workspace(**self.workspace(functions=[total]))

    def test_generic_dist_with_axes_rejected(self):
        generic = {
            "name": "pdf",
            "type": "generic_dist",
            "expression": "x",
            "axes": [{"name": "x", "min": 0.0, "max": 1.0}],
        }
        with pytest.raises(
            ValueError,
            match=r"distributions\.0\.axes\n\s+Extra inputs are not permitted",
        ):
            Workspace(**self.workspace(distributions=[generic]))

    def test_unknown_key_on_direct_construction_names_class_and_key(self):
        with pytest.raises(ValueError, match=r"GaussianDist\nwidth\n"):
            GaussianDist(name="gauss", x="x", mean=0.0, sigma=1.0, width=2.0)

    def test_process_normalization_accepts_expression(self):
        # ROOT writes ``expression`` (the function's own name) on CMS::process_normalization.
        norm = {
            "name": "n_exp",
            "type": "CMS::process_normalization",
            "expression": "n_exp",
            "nominalValue": 0.7,
            "otherFactorList": ["r"],
        }
        ws = Workspace(**self.workspace(functions=[norm]))
        assert ws.functions["n_exp"].nominalValue == 0.7
        assert ws.functions["n_exp"].model_dump()["expression"] == "n_exp"

    def test_process_normalization_rejects_other_unknown_key(self):
        norm = {
            "name": "n_exp",
            "type": "CMS::process_normalization",
            "expression": "n_exp",
            "kappa": 1.1,
        }
        with pytest.raises(
            ValueError,
            match=r"functions\.0\.kappa\n\s+Extra inputs are not permitted",
        ):
            Workspace(**self.workspace(functions=[norm]))

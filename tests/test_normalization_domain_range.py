"""Normalization range of a variate without a data axis, from the analysis domains.

HS3 v0.3 section 2.1 (Normalization range) takes the range of a variate from
the axis of the paired data set, without one from the axis of that name in the
domains of the analysis, and otherwise from the natural support of the
distribution (https://github.com/scipp-atlas/pyhs3/issues/495).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor
import pytest
from pytensor.graph.traversal import explicit_graph_inputs
from scipy import stats

from pyhs3 import Workspace


def _workspace(
    nom_a_axis: dict[str, Any],
    *,
    aux: dict[str, Any] | None = None,
    nom_a_const: bool = False,
) -> Workspace:
    """A Gaussian channel in ``x_obs`` with the auxiliary distribution ``aux`` for ``nom_a``.

    ``nom_a`` has no data axis; its axis in the analysis domain is ``nom_a_axis``.
    """
    aux = aux or {
        "name": "aux",
        "type": "gaussian_dist",
        "x": "nom_a",
        "mean": "a",
        "sigma": 1.0,
    }
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            {
                "name": "gauss1",
                "type": "gaussian_dist",
                "x": "x_obs",
                "mean": "mean",
                "sigma": 1.0,
            },
            aux,
        ],
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                "axes": [
                    {"name": "mean", "min": -10.0, "max": 10.0},
                    {"name": "a", "min": -5.0, "max": 5.0},
                    {"name": "nom_a", **nom_a_axis},
                ],
            }
        ],
        data=[
            {
                "name": "data1",
                "type": "unbinned",
                "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                "entries": [[1.0], [2.0]],
            }
        ],
        likelihoods=[
            {
                "name": "L",
                "distributions": ["gauss1"],
                "data": ["data1"],
                "aux_distributions": ["aux"],
            }
        ],
        analyses=[{"name": "A", "likelihood": "L", "domains": ["main"], "init": "p"}],
        parameter_points=[
            {
                "name": "p",
                "parameters": [
                    {"name": "mean", "value": 2.0},
                    {"name": "a", "value": 0.0},
                    {"name": "nom_a", "value": 0.0, "const": nom_a_const},
                ],
            }
        ],
    )


def _truncnorm_logpdf(x: float, mean: float, lower: float, upper: float) -> float:
    """Log-density of a unit-width Gaussian at ``x``, truncated to ``[lower, upper]``."""
    return float(
        stats.truncnorm.logpdf(x, lower - mean, upper - mean, loc=mean, scale=1.0)
    )


class TestNormalizationRangeFromAnalysisDomainsIssue495:
    """A variate without a data axis is normalized over its analysis domain axis."""

    @pytest.mark.parametrize("a", [0.0, 0.3, -1.2])
    def test_free_variate_truncated_to_domain_range(self, a):
        """The auxiliary Gaussian of a free nom_a is truncated to [-0.5, 0.5].

        Only the variate's range normalizes: the mean ``a`` has the domain
        axis [-5, 5] too, and were it a range of the Gaussian the
        normalization would be two-dimensional, which pyhs3 refuses.
        """
        model = _workspace({"min": -0.5, "max": 0.5}).model("A", progress=False)
        got = model.logpdf_unsafe("aux", nom_a=0.1, a=a)
        np.testing.assert_allclose(
            got, _truncnorm_logpdf(0.1, a, -0.5, 0.5), rtol=1e-10
        )

    @pytest.mark.parametrize("a", [0.0, 0.3, -1.2])
    def test_const_variate_truncated_to_domain_range(self, a):
        """A const nom_a (a global observable) is truncated to its domain range too."""
        model = _workspace({"min": -0.5, "max": 0.5}, nom_a_const=True).model(
            "A", progress=False
        )
        got = model.logpdf_unsafe("aux", a=a)
        np.testing.assert_allclose(
            got, _truncnorm_logpdf(0.0, a, -0.5, 0.5), rtol=1e-10
        )

    def test_log_prob_includes_truncated_aux_term(self):
        """log_prob adds the truncated auxiliary log-density to the channel term."""
        model = _workspace({"min": -0.5, "max": 0.5}, nom_a_const=True).model(
            "A", progress=False
        )
        inputs = list(explicit_graph_inputs([model.log_prob]))
        values = {"mean": 2.0, "a": 0.3, "x_obs": np.array([1.0, 2.0])}
        got = pytensor.function(inputs, model.log_prob)(
            *(values[var.name] for var in inputs)
        )
        expected = (
            stats.norm.logpdf([1.0, 2.0], loc=2.0).sum()
            - np.log(stats.norm.cdf(10.0, loc=2.0) - stats.norm.cdf(-10.0, loc=2.0)) * 2
            + _truncnorm_logpdf(0.0, 0.3, -0.5, 0.5)
        )
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    def test_fixed_domain_axis_keeps_natural_support(self):
        """A fixed axis gives a value but no range, so the natural support applies."""
        model = _workspace({"value": 0.0}).model("A", progress=False)
        got = model.logpdf_unsafe("aux", a=0.3)
        np.testing.assert_allclose(got, stats.norm.logpdf(0.0, loc=0.3), rtol=1e-10)

    def test_unbounded_domain_axis_keeps_natural_support(self):
        """An axis with neither bound places no range on the variate."""
        model = _workspace({}).model("A", progress=False)
        got = model.logpdf_unsafe("aux", nom_a=0.1, a=0.3)
        np.testing.assert_allclose(got, stats.norm.logpdf(0.1, loc=0.3), rtol=1e-10)

    @pytest.mark.parametrize("axis", [{"min": -0.5}, {"max": 0.5}])
    def test_half_open_domain_axis_is_not_implemented(self, axis):
        """A half-open range is refused, as for a half-open data axis."""
        workspace = _workspace(axis)
        with pytest.raises(NotImplementedError, match="unbounded"):
            workspace.model("A", progress=False)

    def test_distribution_without_known_variates_is_unchanged(self):
        """A distribution whose variates pyhs3 does not know keeps its natural support."""
        aux = {
            "name": "aux",
            "type": "generic_dist",
            "expression": "exp(-0.5*(nom_a - a)*(nom_a - a))",
        }
        model = _workspace({"min": -0.5, "max": 0.5}, aux=aux).model(
            "A", progress=False
        )
        got = model.logpdf_unsafe("aux", nom_a=0.1, a=0.3)
        np.testing.assert_allclose(got, -0.5 * 0.2**2, rtol=1e-10)

    def test_data_axis_range_takes_precedence(self):
        """A variate with a data axis keeps its data range, not a domain range."""
        model = _workspace({"min": -0.5, "max": 0.5}).model("A", progress=False)
        assert "x_obs" not in model.normalization_ranges
        assert model.normalization_ranges["nom_a"] == (-0.5, 0.5)

    def test_likelihood_target_uses_no_domain_ranges(self):
        """The spec ties the range to the domains of an analysis, so model(likelihood=) adds none."""
        model = _workspace({"min": -0.5, "max": 0.5}).model(
            likelihood="L", domain="main", progress=False
        )
        assert model.normalization_ranges == {}
        got = model.logpdf_unsafe("aux", nom_a=0.1, a=0.3)
        np.testing.assert_allclose(got, stats.norm.logpdf(0.1, loc=0.3), rtol=1e-10)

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
import pytensor.tensor as pt
import pytest
from pytensor.graph.traversal import applys_between, explicit_graph_inputs
from pytensor.scalar.math import Erfc
from pytensor.tensor.elemwise import Elemwise
from scipy import stats

from pyhs3 import Workspace
from pyhs3.context import Context
from pyhs3.distributions import GaussianDist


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


def _truncnorm_logpdf(
    x: float, mean: float, lower: float, upper: float, sigma: float = 1.0
) -> float:
    """Log-density of a Gaussian of width ``sigma`` at ``x``, truncated to ``[lower, upper]``."""
    return float(
        stats.truncnorm.logpdf(
            x, (lower - mean) / sigma, (upper - mean) / sigma, loc=mean, scale=sigma
        )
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


def _workspace_with_constraints(n: int) -> Workspace:
    """A Gaussian channel in ``x_obs`` with ``n`` Gaussian constraints.

    Constraint ``i`` is on ``alpha_i`` with the const global observable
    ``nom_i``, whose analysis domain axis is [-5, 5], as for the Gaussian
    constraints of a HistFactory workspace exported by ROOT.
    """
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
            *(
                {
                    "name": f"constraint_{i}",
                    "type": "gaussian_dist",
                    "x": f"nom_{i}",
                    "mean": f"alpha_{i}",
                    "sigma": 1.0,
                }
                for i in range(n)
            ),
        ],
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                "axes": [
                    {"name": "mean", "min": -10.0, "max": 10.0},
                    *(
                        {"name": f"{prefix}_{i}", "min": -5.0, "max": 5.0}
                        for i in range(n)
                        for prefix in ("alpha", "nom")
                    ),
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
                "aux_distributions": [f"constraint_{i}" for i in range(n)],
            }
        ],
        analyses=[{"name": "A", "likelihood": "L", "domains": ["main"], "init": "p"}],
        parameter_points=[
            {
                "name": "p",
                "parameters": [
                    {"name": "mean", "value": 2.0},
                    *(
                        param
                        for i in range(n)
                        for param in (
                            {"name": f"alpha_{i}", "value": 0.0},
                            {"name": f"nom_{i}", "value": 0.0, "const": True},
                        )
                    ),
                ],
            }
        ],
    )


def _erfc_nodes(output: Any) -> int:
    """Number of elementwise ``erfc`` operations in ``output``'s graph."""
    return sum(
        isinstance(node.op, Elemwise) and isinstance(node.op.scalar_op, Erfc)
        for node in applys_between(list(explicit_graph_inputs([output])), [output])
    )


class TestRangedConstraintsStackIssue495:
    """Gaussian constraints truncated to their domain ranges sum from one evaluation."""

    def test_constraint_graph_does_not_grow_with_the_number_of_constraints(self):
        """2 or 148 ranged constraints hold the same number of erfc operations:
        those of the channel's normalization and of one stacked normalization."""
        small = _workspace_with_constraints(2).model("A", progress=False)
        large = _workspace_with_constraints(148).model("A", progress=False)
        assert _erfc_nodes(small.log_prob) == _erfc_nodes(large.log_prob)

    def test_log_prob_includes_every_truncated_constraint(self):
        n = 148
        model = _workspace_with_constraints(n).model("A", progress=False)
        rng = np.random.default_rng(495)
        alphas = rng.uniform(-1.0, 1.0, size=n)
        inputs = list(explicit_graph_inputs([model.log_prob]))
        values = {
            "mean": 2.0,
            "x_obs": np.array([1.0, 2.0]),
            **{f"alpha_{i}": alpha for i, alpha in enumerate(alphas)},
        }
        got = pytensor.function(inputs, model.log_prob)(
            *(values[var.name] for var in inputs)
        )
        expected = (
            stats.norm.logpdf([1.0, 2.0], loc=2.0).sum()
            - np.log(stats.norm.cdf(10.0, loc=2.0) - stats.norm.cdf(-10.0, loc=2.0)) * 2
            + sum(_truncnorm_logpdf(0.0, alpha, -5.0, 5.0) for alpha in alphas)
        )
        np.testing.assert_allclose(got, expected, rtol=1e-10)


class TestScalarVariateRangeNormalization:
    """A scalar variate normalized over its range gives a scalar log-density.

    The bounds of a scalar leaf are substituted as scalars, so the
    normalization has no length-1 event axis and the log-density keeps the
    shape of the variate.
    """

    @staticmethod
    def _member_and_context() -> tuple[GaussianDist, Context]:
        member = GaussianDist(name="c", x="x", mean="mean", sigma="sigma")
        context = Context(
            parameters={n: pt.dscalar(n) for n in ("x", "mean", "sigma")},
            normalization_ranges={
                "x": (
                    pt.constant(-0.5, dtype="float64"),
                    pt.constant(1.5, dtype="float64"),
                )
            },
        )
        return member, context

    def test_log_expression_is_a_scalar(self):
        member, context = self._member_and_context()
        assert member.log_expression(context).ndim == 0

    def test_log_expression_is_the_truncated_normal(self):
        member, context = self._member_and_context()
        inputs = [context[n] for n in ("x", "mean", "sigma")]
        fn = pytensor.function(inputs, member.log_expression(context))
        np.testing.assert_allclose(
            fn(0.3, 0.1, 0.8),
            _truncnorm_logpdf(0.3, 0.1, -0.5, 1.5, sigma=0.8),
            rtol=1e-12,
        )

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
from scipy import integrate, stats

from pyhs3 import Workspace
from pyhs3.context import Context
from pyhs3.distributions import (
    ArgusDist,
    AsymmetricCrystalBallDist,
    BernsteinPolyDist,
    BukinDist,
    ChebychevDist,
    CrystalBallDist,
    DecayDist,
    ExponentialDist,
    GaussianDist,
    GenNormalDist,
    GGZZBackgroundDist,
    LandauDist,
    LogNormalDist,
    PoissonContinuousDist,
    PoissonDist,
    PolynomialDist,
    QQZZBackgroundDist,
    RelativisticBreitWignerDist,
    UniformDist,
)
from pyhs3.functions import GaussModelFunction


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


def _domain_bounds_workspace(aux: dict[str, Any], x_axis: dict[str, Any]) -> Workspace:
    """A Gaussian channel in ``x_obs`` with the auxiliary distribution ``aux`` of ``x``.

    ``x`` has no data axis; its axis in the analysis domain is ``x_axis``.
    """
    axes = [{"name": "mean", "min": -10.0, "max": 10.0}, {"name": "x", **x_axis}]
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
        domains=[{"name": "main", "type": "product_domain", "axes": axes}],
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
                "aux_distributions": [aux["name"]],
            }
        ],
        analyses=[{"name": "A", "likelihood": "L", "domains": ["main"], "init": "p"}],
        parameter_points=[
            {
                "name": "p",
                "parameters": [
                    {"name": "mean", "value": 2.0},
                    {"name": "x", "value": 3.0},
                ],
            }
        ],
    )


_CHEBYCHEV_AUX = {
    "name": "aux",
    "type": "chebychev_dist",
    "x": "x",
    "coefficients": [0.3],
}
_UNIFORM_AUX = {"name": "aux", "type": "uniform_dist", "x": "x"}


def _chebychev_pdf(x: float, lower: float, upper: float, a1: float) -> float:
    r"""Normalized :math:`1 + a_1 T_1(z)` on ``[lower, upper]``.

    :math:`T_1(z) = z` is odd on :math:`[-1, 1]`, so the integral is the
    width of the range.
    """
    z = 2.0 * (x - lower) / (upper - lower) - 1.0
    return (1.0 + a1 * z) / (upper - lower)


class TestDomainBoundsChebychevUniformIssue562:
    """chebychev_dist and uniform_dist take x's bounds from the analysis domain.

    An auxiliary distribution's variate has no data axis, so its range
    comes from the analysis domain (HS3 v0.3 section 2.1, "Normalization
    range"). A data axis keeps precedence.
    """

    @pytest.mark.parametrize("x", [2.5, 3.0, 6.9])
    def test_chebychev_bounds_from_domain(self, x):
        """z maps [2, 7] onto [-1, 1] and the series is normalized over [2, 7]."""
        model = _domain_bounds_workspace(
            _CHEBYCHEV_AUX, {"min": 2.0, "max": 7.0}
        ).model("A", progress=False)
        got = model.pdf_unsafe("aux", x=x)
        np.testing.assert_allclose(got, _chebychev_pdf(x, 2.0, 7.0, 0.3), rtol=1e-10)

    @pytest.mark.parametrize("x", [2.5, 3.0, 6.9])
    def test_uniform_bounds_from_domain(self, x):
        """The uniform density over [2, 7] is 1/5."""
        model = _domain_bounds_workspace(_UNIFORM_AUX, {"min": 2.0, "max": 7.0}).model(
            "A", progress=False
        )
        got = model.pdf_unsafe("aux", x=x)
        np.testing.assert_allclose(got, 1.0 / 5.0, rtol=1e-10)

    def test_chebychev_log_prob_includes_aux_term(self):
        """log_prob adds the Chebychev log-density of x over [2, 7] to the channel term."""
        model = _domain_bounds_workspace(
            _CHEBYCHEV_AUX, {"min": 2.0, "max": 7.0}
        ).model("A", progress=False)
        inputs = list(explicit_graph_inputs([model.log_prob]))
        values = {"mean": 2.0, "x": 3.0, "x_obs": np.array([1.0, 2.0])}
        got = pytensor.function(inputs, model.log_prob)(
            *(values[var.name] for var in inputs)
        )
        expected = (
            stats.norm.logpdf([1.0, 2.0], loc=2.0).sum()
            - np.log(stats.norm.cdf(10.0, loc=2.0) - stats.norm.cdf(-10.0, loc=2.0)) * 2
            + np.log(_chebychev_pdf(3.0, 2.0, 7.0, 0.3))
        )
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    @pytest.mark.parametrize(
        ("dist", "expected"),
        [
            (
                ChebychevDist(name="c", x="x", coefficients=["a1"]),
                _chebychev_pdf(1.0, -10.0, 10.0, 0.3),
            ),
            (UniformDist(name="u", x="x"), 1.0 / 20.0),
        ],
        ids=["chebychev_dist", "uniform_dist"],
    )
    def test_data_axis_takes_precedence(self, dist, expected):
        """With a data axis [-10, 10] and a range [2, 7] for x, x uses the data axis.

        A workspace never gives both (its domain ranges leave out the data
        axes, and an analysis refuses a domain axis that disagrees with a
        data axis), so the context is built by hand.
        """
        leaf = pt.dvector("x")
        context = Context(
            parameters={"x": leaf, "a1": pt.constant(0.3, dtype="float64")},
            observables={
                "x": (
                    pt.constant(-10.0, dtype="float64"),
                    pt.constant(10.0, dtype="float64"),
                )
            },
            normalization_ranges={
                "x": (
                    pt.constant(2.0, dtype="float64"),
                    pt.constant(7.0, dtype="float64"),
                )
            },
        )
        fn = pytensor.function([leaf], dist.expression(context))
        np.testing.assert_allclose(fn(np.array([1.0])), [expected], rtol=1e-10)

    @pytest.mark.parametrize("aux", [_CHEBYCHEV_AUX, _UNIFORM_AUX])
    @pytest.mark.parametrize("x_axis", [{}, {"value": 3.0}])
    def test_no_range_raises(self, aux, x_axis):
        """Neither a data axis nor a domain range for x leaves no bounds."""
        workspace = _domain_bounds_workspace(aux, x_axis)
        with pytest.raises(ValueError, match="requires domain/observable bounds"):
            workspace.model("A", progress=False)


def _variate_log_density(
    dist: Any,
    variate: str,
    value: float,
    bounds: tuple[float, float] | None = None,
    *,
    normalized: bool = True,
) -> float:
    """Log-density of ``dist`` at a scalar ``variate`` = ``value``.

    Every other field of ``dist`` is a number, so the context holds the
    variate's scalar leaf and the constants of ``dist``. ``bounds`` is the
    variate's range from the analysis domains, or None for no range.
    ``normalized=False`` evaluates :meth:`log_likelihood`, the density
    before any normalization.
    """
    leaf = pt.dscalar(variate)
    ranges = (
        {}
        if bounds is None
        else {
            variate: (
                pt.constant(bounds[0], dtype="float64"),
                pt.constant(bounds[1], dtype="float64"),
            )
        }
    )
    context = Context(
        parameters={variate: leaf, **dist.constants}, normalization_ranges=ranges
    )
    output = (
        dist.log_expression(context) if normalized else dist.log_likelihood(context)
    )
    assert output.ndim == 0
    return float(pytensor.function([leaf], output)(value))


#: (distribution, variate, value of the variate, range) for every built-in
#: one-dimensional distribution that declares its variate.
_RANGED_CASES = {
    "exponential_dist": (
        ExponentialDist(name="d", x="x", c=0.7),
        "x",
        1.3,
        (0.5, 4.0),
    ),
    "lognormal_dist": (
        LogNormalDist(name="d", x="x", mu=0.2, sigma=0.5),
        "x",
        1.1,
        (0.5, 3.0),
    ),
    "landau_dist": (
        LandauDist(name="d", x="x", mu=1.0, sigma=0.5),
        "x",
        1.2,
        (0.0, 4.0),
    ),
    "generalized_normal_dist": (
        GenNormalDist(name="d", x="x", mean=0.3, alpha=1.2, beta=3.0),
        "x",
        0.1,
        (-1.0, 2.5),
    ),
    "polynomial_dist": (
        PolynomialDist(name="d", x="x", coefficients=[1.0, 0.5, 0.2]),
        "x",
        0.4,
        (-1.0, 2.0),
    ),
    "bernstein_poly_dist": (
        BernsteinPolyDist(name="d", x="x", coefficients=[1.0, 2.0, 0.5]),
        "x",
        0.3,
        (0.1, 0.8),
    ),
    "crystalball_dist": (
        CrystalBallDist(name="d", m="m", m0=0.0, sigma=1.0, alpha=1.5, n=3.0),
        "m",
        -2.0,
        (-4.0, 3.0),
    ),
    "crystalball_doublesided_dist": (
        AsymmetricCrystalBallDist(
            name="d",
            m="m",
            m0=0.2,
            sigma_L=1.0,
            sigma_R=1.4,
            alpha_L=1.2,
            alpha_R=1.8,
            n_L=3.0,
            n_R=2.5,
        ),
        "m",
        2.5,
        (-4.0, 5.0),
    ),
    "argus_dist": (
        ArgusDist(name="d", mass="m", resonance=5.29, slope=-20.0, power=0.5),
        "m",
        5.2,
        (5.0, 5.28),
    ),
    "bukin_dist": (
        BukinDist(name="d", x="x", Xp=1.0, sigp=0.3, xi=0.2, rho1=-0.1, rho2=0.05),
        "x",
        1.2,
        (0.0, 2.0),
    ),
    "relativistic_breit_wigner_dist": (
        RelativisticBreitWignerDist(
            name="d", mass="m", resonance=1.0, channels=[{"Gamma": 0.1}]
        ),
        "m",
        0.95,
        (0.5, 1.5),
    ),
    "ggZZ_background_dist": (
        GGZZBackgroundDist(name="d", m4l="m4l", a1=1.0, a2=1.5, a3=0.02),
        "m4l",
        150.0,
        (110.0, 200.0),
    ),
    "qqZZ_background_dist": (
        QQZZBackgroundDist(name="d", m4l="m4l", a1=1.0, a2=-50.0, a3=1.2, a4=0.03),
        "m4l",
        150.0,
        (110.0, 200.0),
    ),
}

#: Relative tolerance of the log-density for cases whose Gauss-Legendre
#: normalization integrand has a kink (the core/tail junctions of the
#: Crystal Ball and Bukin shapes) or a narrow peak (the Breit-Wigner).
_QUADRATURE_RTOL = {
    "crystalball_dist": 1e-5,
    "bukin_dist": 1e-3,
    "relativistic_breit_wigner_dist": 1e-5,
}


class TestVariateRangesOfOneDimensionalDistributions:
    """Every built-in one-dimensional distribution is normalized over its variate's domain range.

    The variate is a scalar without a data axis, such as the ``x`` of a
    constraint term, and its range comes from
    :attr:`~pyhs3.context.Context.normalization_ranges` (HS3 v0.3 section
    2.1, "Normalization range").
    """

    @pytest.mark.parametrize("case", list(_RANGED_CASES))
    def test_declares_its_variate(self, case):
        dist, variate, _, _ = _RANGED_CASES[case]
        assert tuple(dist.variates) == (
            next(f for f, name in dist._parameters.items() if name == variate),
        )

    @pytest.mark.parametrize("case", list(_RANGED_CASES))
    def test_normalized_over_the_range(self, case):
        """The density over the range is its raw form over the SciPy ``quad`` integral.

        Distributions without an analytic integral are integrated by 64-point
        Gauss-Legendre quadrature, which is less accurate for a kink at a
        core/tail junction or a narrow peak (``_QUADRATURE_RTOL``).
        """
        dist, variate, value, bounds = _RANGED_CASES[case]

        def raw(v: float) -> float:
            return float(
                np.exp(_variate_log_density(dist, variate, v, normalized=False))
            )

        integral, _ = integrate.quad(raw, *bounds, epsabs=0.0, epsrel=1e-12, limit=200)
        got = _variate_log_density(dist, variate, value, bounds)
        np.testing.assert_allclose(
            got,
            np.log(raw(value) / integral),
            rtol=_QUADRATURE_RTOL.get(case, 1e-8),
        )

    @pytest.mark.parametrize("case", list(_RANGED_CASES))
    def test_no_range_keeps_the_raw_density(self, case):
        """Without a range the variate keeps the natural support: nothing is subtracted."""
        dist, variate, value, _ = _RANGED_CASES[case]
        np.testing.assert_allclose(
            _variate_log_density(dist, variate, value),
            _variate_log_density(dist, variate, value, normalized=False),
            rtol=1e-12,
        )


class TestVariateRangesClosedFormsSciPy:
    """Domain-range normalization of representative distributions against SciPy or a closed form."""

    @pytest.mark.parametrize("cls", [PoissonDist, PoissonContinuousDist])
    @pytest.mark.parametrize(
        ("value", "bounds", "k_range"),
        [
            (2.0, (1.0, 6.0), (1, 6)),
            (3.0, (0.5, 6.7), (1, 6)),
            (8.0, (2.0, 20.0), (2, 20)),
        ],
    )
    def test_poisson_sums_the_mass_over_the_integers_of_the_range(
        self, cls, value, bounds, k_range
    ):
        """HS3 normalizes a Poisson by the sum of its mass over the integers of the range."""
        dist = cls(name="d", x="k", mean=3.2)
        k = np.arange(k_range[0], k_range[1] + 1)
        expected = stats.poisson.logpmf(value, 3.2) - np.log(
            stats.poisson.pmf(k, 3.2).sum()
        )
        np.testing.assert_allclose(
            _variate_log_density(dist, "k", value, bounds), expected, rtol=1e-12
        )

    def test_exponential_truncated(self):
        c, (a, b), x = 0.7, (0.5, 4.0), 1.3
        expected = np.log(c * np.exp(-c * x) / (np.exp(-c * a) - np.exp(-c * b)))
        dist = ExponentialDist(name="d", x="x", c=c)
        np.testing.assert_allclose(
            _variate_log_density(dist, "x", x, (a, b)), expected, rtol=1e-10
        )

    def test_lognormal_truncated(self):
        mu, sigma, (a, b), x = 0.2, 0.5, (0.5, 3.0), 1.1
        ref = stats.lognorm(s=sigma, scale=np.exp(mu))
        expected = ref.logpdf(x) - np.log(ref.cdf(b) - ref.cdf(a))
        dist = LogNormalDist(name="d", x="x", mu=mu, sigma=sigma)
        np.testing.assert_allclose(
            _variate_log_density(dist, "x", x, (a, b)), expected, rtol=1e-10
        )

    @pytest.mark.parametrize("m", [-3.5, -2.0, 0.5])
    def test_crystalball_truncated(self, m):
        """SciPy's ``crystalball`` has the tail on the low side, as for alpha > 0.

        The normalization is Gauss-Legendre quadrature over an integrand
        with a kink at the core/tail junction, hence the tolerance.
        """
        (a, b) = (-4.0, 3.0)
        ref = stats.crystalball(beta=1.5, m=3.0, loc=0.0, scale=1.0)
        expected = ref.logpdf(m) - np.log(ref.cdf(b) - ref.cdf(a))
        dist = CrystalBallDist(name="d", m="m", m0=0.0, sigma=1.0, alpha=1.5, n=3.0)
        np.testing.assert_allclose(
            _variate_log_density(dist, "m", m, (a, b)), expected, rtol=1e-5
        )

    def test_polynomial_truncated(self):
        coefficients, (a, b), x = [1.0, 0.5, 0.2], (-1.0, 2.0), 0.4
        poly = np.polynomial.Polynomial(coefficients)
        antiderivative = poly.integ()
        expected = np.log(poly(x) / (antiderivative(b) - antiderivative(a)))
        dist = PolynomialDist(name="d", x="x", coefficients=coefficients)
        np.testing.assert_allclose(
            _variate_log_density(dist, "x", x, (a, b)), expected, rtol=1e-10
        )

    def test_bernstein_truncated(self):
        r"""c_0 (1-x)^2 + 2 c_1 x (1-x) + c_2 x^2 over [0.1, 0.8]."""
        (c0, c1, c2), (a, b), x = (1.0, 2.0, 0.5), (0.1, 0.8), 0.3
        one_minus = np.polynomial.Polynomial([1.0, -1.0])
        identity = np.polynomial.Polynomial([0.0, 1.0])
        poly = c0 * one_minus**2 + 2.0 * c1 * identity * one_minus + c2 * identity**2
        antiderivative = poly.integ()
        expected = np.log(poly(x) / (antiderivative(b) - antiderivative(a)))
        dist = BernsteinPolyDist(name="d", x="x", coefficients=[c0, c1, c2])
        np.testing.assert_allclose(
            _variate_log_density(dist, "x", x, (a, b)), expected, rtol=1e-10
        )


_POISSON_AUX = {"name": "aux", "type": "poisson_dist", "x": "nom_a", "mean": "a"}


class TestPoissonConstraintRangeFromDomain:
    """A ``poisson_dist`` constraint sums its mass over the integers of its domain range."""

    @pytest.mark.parametrize("a", [1.5, 3.0, 4.2])
    def test_poisson_constraint_truncated_to_domain_range(self, a):
        model = _workspace({"min": 0.0, "max": 5.0}, aux=_POISSON_AUX).model(
            "A", progress=False
        )
        got = model.logpdf_unsafe("aux", nom_a=2.0, a=a)
        expected = stats.poisson.logpmf(2, a) - np.log(stats.poisson.cdf(5, a))
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    def test_poisson_constraint_without_range_keeps_natural_support(self):
        model = _workspace({}, aux=_POISSON_AUX).model("A", progress=False)
        got = model.logpdf_unsafe("aux", nom_a=2.0, a=3.0)
        np.testing.assert_allclose(got, stats.poisson.logpmf(2, 3.0), rtol=1e-10)


def _scalar_range_context(dist: Any, variate: str, *others: Any) -> Context:
    """Context with a scalar ``variate`` ranged on [-2, 6] and the constants of ``dist`` and ``others``."""
    constants = {k: v for obj in (dist, *others) for k, v in obj.constants.items()}
    return Context(
        parameters={variate: pt.dscalar(variate), **constants},
        normalization_ranges={
            variate: (
                pt.constant(-2.0, dtype="float64"),
                pt.constant(6.0, dtype="float64"),
            )
        },
    )


class TestVariateRangeIntegralKind:
    """A ranged variate uses the analytic integral where the class has one, quadrature otherwise."""

    @pytest.mark.parametrize(
        ("case", "analytic"),
        [
            ("exponential_dist", False),
            ("lognormal_dist", False),
            ("landau_dist", False),
            ("generalized_normal_dist", True),
            ("polynomial_dist", False),
            ("bernstein_poly_dist", False),
            ("crystalball_dist", False),
            ("crystalball_doublesided_dist", True),
            ("argus_dist", False),
            ("bukin_dist", False),
            ("relativistic_breit_wigner_dist", False),
            ("ggZZ_background_dist", False),
            ("qqZZ_background_dist", False),
        ],
    )
    def test_integral_kind(self, case, analytic):
        dist, variate, _, _ = _RANGED_CASES[case]
        context = _scalar_range_context(dist, variate)
        lower, upper = context.normalization_ranges[variate]
        # pylint: disable-next=protected-access
        integral = dist._normalization_integral(context, variate, lower, upper)
        assert (integral is not None) == analytic

    def test_poisson_sums_analytically(self):
        dist = PoissonDist(name="d", x="k", mean=3.2)
        context = _scalar_range_context(dist, "k")
        lower, upper = context.normalization_ranges["k"]
        # pylint: disable-next=protected-access
        integral = dist._normalization_integral(context, "k", lower, upper)
        assert integral is not None
        assert integral.ndim == 0


class TestDecayDistVariateRange:
    """``decay_dist`` normalizes over the range of its ``t`` with the resolution model's antiderivative."""

    @staticmethod
    def _dist() -> tuple[DecayDist, GaussModelFunction]:
        model = GaussModelFunction(name="gm", x="t", mean=0.0, sigma=0.5)
        dist = DecayDist(name="d", t="t", tau=1.5, resolutionModel="gm", decayType=0)
        dist.resolve(model)
        return dist, model

    def test_declares_t(self):
        assert DecayDist.variates == ("t",)

    @pytest.mark.parametrize("t", [-1.0, 0.7, 4.0])
    def test_normalized_over_the_range(self, t):
        dist, model = self._dist()
        ranged = _scalar_range_context(dist, "t", model)
        leaf = ranged["t"]
        lower, upper = ranged.normalization_ranges["t"]
        # pylint: disable-next=protected-access
        assert dist._normalization_integral(ranged, "t", lower, upper) is not None
        unranged = Context(parameters={"t": leaf, **dist.constants, **model.constants})
        raw = pytensor.function([leaf], dist.log_likelihood(unranged))
        integral, _ = integrate.quad(
            lambda v: float(np.exp(raw(v))), -2.0, 6.0, epsabs=0.0, epsrel=1e-12
        )
        got = pytensor.function([leaf], dist.log_expression(ranged))(t)
        np.testing.assert_allclose(got, raw(t) - np.log(integral), rtol=1e-10)

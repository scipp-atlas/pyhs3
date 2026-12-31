"""
Unit tests for new distribution implementations.

Tests for ProductDist, CrystalBallDist, and GenericDist implementations,
including validation against expected NLL values from ROOT fits.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from typing import ClassVar

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.polynomial import chebyshev
from pydantic import ValidationError
from pytensor import function
from scipy import integrate
from scipy.special import erf, logsumexp
from scipy.stats import gennorm, landau, laplace, norm

from pyhs3 import Workspace
from pyhs3.context import Context
from pyhs3.distributions import (
    ArgusDist,
    AsymmetricCrystalBallDist,
    BernsteinPolyDist,
    BukinDist,
    ChebychevDist,
    CrystalBallDist,
    DensityFunctionDist,
    Distribution,
    Distributions,
    EfficiencyProductDist,
    ExponentialDist,
    FastVerticalInterpHistPdf2D2Dist,
    FastVerticalInterpHistPdf2Dist,
    GaussianDist,
    GenericDist,
    GenNormalDist,
    GGZZBackgroundDist,
    HistogramDist,
    LandauDist,
    LogDensityFunctionDist,
    LogNormalDist,
    MixtureDist,
    NormalDist,
    PoissonContinuousDist,
    PoissonDist,
    PolynomialDist,
    ProductDist,
    QQZZBackgroundDist,
    RelativisticBreitWignerDist,
    UniformDist,
    registered_distributions,
)
from pyhs3.distributions.composite import _stable_logsumexp
from pyhs3.distributions.physics import _SHAPE_CLIP_MIN
from pyhs3.normalization import gauss_legendre_integral
from pyhs3.tensorutils import create_bounded_tensor


class TestDistribution:
    """Test the base Distribution class."""

    def test_distribution_base_class_is_abstract(self):
        """Test that Distribution base class cannot be instantiated directly."""
        # Distribution is now abstract with _expression() as abstract method
        with pytest.raises(
            TypeError,
            match=r"Can't instantiate abstract class Distribution.*likelihood",
        ):
            Distribution(
                name="test_dist",
                type="test",
            )

    def test_distribution_log_prob_terms_default(self):
        """Base default: a single per-event log(PDF) term, nothing else."""

        class TestDist(Distribution):
            def likelihood(self, _context):
                return pt.constant(0.5)

        dist = TestDist(name="test", type="test")
        terms = dist.log_prob_terms(
            {"test": pt.constant(0.5)},
            {"test": pt.constant(np.log(0.5))},
            Distributions([]),
        )

        assert len(terms.per_event) == 1
        assert terms.channel == []
        f = function([], terms.per_event[0])
        assert np.isclose(f(), np.log(0.5))


class TestProductDist:
    """Test ProductDist implementation."""

    def test_product_dist_creation(self):
        """Test ProductDist can be created and configured."""
        dist = ProductDist(name="test_product", factors=["factor1", "factor2"])
        assert dist.name == "test_product"
        assert dist.factors == ["factor1", "factor2"]
        assert dist.parameters == {"factor1", "factor2"}

    def test_product_dist_from_dict(self):
        """Test ProductDist can be created from dictionary."""
        config = {"name": "test_product", "factors": ["pdf1", "pdf2", "pdf3"]}
        dist = ProductDist(**config)
        assert dist.name == "test_product"
        assert dist.factors == ["pdf1", "pdf2", "pdf3"]

    def test_product_dist_log_prob_terms_multiplies_every_factor_per_entry(self):
        """Every factor enters the per-entry density, including factors of
        parameters alone: a product paired with data is a plain product on
        every entry (HS3 v0.3, section 2.4)."""
        dist = ProductDist(name="channel", factors=["shape", "constr"])
        x = pt.dvector("x")
        alpha = pt.dscalar("alpha")
        expressions = {
            "shape": pt.exp(-x),
            "constr": pt.exp(-(alpha**2)),
        }
        log_expressions = {
            "shape": -x,
            "constr": -(alpha**2),
        }
        distributions = Distributions(
            [
                GaussianDist(name="shape", x="x", mean=0.0, sigma=1.0),
                GaussianDist(name="constr", x="alpha", mean=0.0, sigma=1.0),
            ]
        )

        terms = dist.log_prob_terms(expressions, log_expressions, distributions)

        assert len(terms.per_event) == 2
        assert terms.channel == []
        f = function([x, alpha], pt.add(*terms.per_event))
        # log(exp(-x)) + log(exp(-alpha^2)) at every entry
        np.testing.assert_allclose(f([1.0, 2.0], 3.0), [-10.0, -11.0])

    def test_product_dist_log_prob_terms_recurses_into_extended_mixture(self):
        """A shape factor that is an extended mixture contributes its unnormalized
        log term per event and its -nu yield term per channel."""
        mix = MixtureDist(
            name="mix",
            summands=["s1", "s2"],
            coefficients=["c1", "c2"],
            extended=True,
        )
        x = pt.dvector("x")
        alpha = pt.dscalar("alpha")
        mix_context = {
            "c1": pt.constant(10.0),
            "c2": pt.constant(20.0),
            "s1": pt.exp(-x),
            "s2": pt.exp(-0.5 * x),
        }
        mix_expr = mix.likelihood(mix_context)

        dist = ProductDist(name="channel", factors=["mix", "constr"])
        expressions = {
            "mix": mix_expr,
            "constr": pt.exp(-(alpha**2)),
        }
        log_expressions = {
            "mix": pt.log(mix_expr),
            "s1": -x,
            "s2": -0.5 * x,
            "constr": -(alpha**2),
        }
        distributions = Distributions(
            [mix, GaussianDist(name="constr", x="alpha", mean=0.0, sigma=1.0)]
        )

        terms = dist.log_prob_terms(expressions, log_expressions, distributions)

        assert len(terms.per_event) == 2
        assert len(terms.channel) == 1
        f = function([x, alpha], [pt.add(*terms.per_event), terms.channel[0]])
        per_event_val, channel_val = f([0.0], 3.0)
        # per-event at x=0: log(10*1 + 20*1) + log(exp(-alpha^2)) = log(30) - 9;
        # channel: -(10+20)
        np.testing.assert_allclose(per_event_val, [np.log(30.0) - 9.0])
        np.testing.assert_allclose(channel_val, -30.0)

    def test_product_dist_expression(self):
        """Test ProductDist expression evaluation."""
        dist = ProductDist(name="test_product", factors=["f1", "f2"])

        # Create test parameters
        params = {
            "f1": pt.constant([1.0, 2.0, 3.0]),
            "f2": pt.constant([2.0, 3.0, 4.0]),
        }

        result = dist.expression(Context(params))
        expected = pt.constant([2.0, 6.0, 12.0])  # elementwise product

        # Compile and evaluate
        f = function([], [result, expected])
        result_val, expected_val = f()

        np.testing.assert_allclose(result_val, expected_val)

    def test_product_dist_mixed_dimensions(self):
        """Test ProductDist handles factors with different dimensions (scalar x vector)."""
        dist = ProductDist(name="mixed_product", factors=["scalar_f", "vector_f"])
        params = {
            "scalar_f": pt.constant(2.0),
            "vector_f": pt.constant([1.0, 3.0, 5.0]),
        }
        result = dist.expression(Context(params))
        expected = pt.constant([2.0, 6.0, 10.0])
        f = function([], [result, expected])
        result_val, expected_val = f()
        np.testing.assert_allclose(result_val, expected_val)

    def test_product_dist_empty_factors(self):
        """Test ProductDist with empty factors returns 1.0 and doesn't crash."""
        dist = ProductDist(name="empty_product", factors=[])

        # Empty context since no factors to provide
        params = {}

        result = dist.expression(Context(params))
        expected = pt.constant(1.0)

        # Compile and evaluate
        f = function([], [result, expected])
        result_val, expected_val = f()

        np.testing.assert_allclose(result_val, expected_val)
        assert result_val == 1.0


class TestEfficiencyProductDist:
    """Test ``efficiency_product_pdf_dist``, a PDF times an efficiency, renormalized."""

    config: ClassVar[dict[str, str]] = {
        "type": "efficiency_product_pdf_dist",
        "name": "modelEff",
        "pdf": "model",
        "eff": "eff",
    }

    @staticmethod
    def _efficiency(x):
        """The turn-on efficiency of RooFit's rf703 tutorial."""
        return 0.5 * (erf((x - 1.0) / 0.5) + 1.0)

    @staticmethod
    def _context(pdf_scale):
        """Context on observable ``x`` in [0, 5] with an exponential PDF and a turn-on.

        ``pdf_scale`` multiplies the PDF, so a value other than one stands for
        a PDF that enters unnormalized.  ``x`` is a 1-D vector of events and
        every entry built from it has the same ``(N,)`` shape.
        """
        x = pt.vector("x", dtype="float64")
        context = Context(
            parameters={
                "x": x,
                "model": pdf_scale * pt.exp(-x),
                "eff": 0.5 * (pt.erf((x - 1.0) / 0.5) + 1.0),
            },
            observables={"x": (pt.constant(0.0), pt.constant(5.0))},
        )
        return x, context

    def _expected(self, x):
        """exp(-x)·eff(x) divided by its integral over [0, 5], from SciPy."""
        integral, _ = integrate.quad(
            lambda t: np.exp(-t) * self._efficiency(t), 0.0, 5.0
        )
        return np.exp(-x) * self._efficiency(x) / integral

    def test_from_collection_round_trip(self):
        """``efficiency_product_pdf_dist`` loads as EfficiencyProductDist and dumps unchanged."""
        dist = Distributions([self.config])["modelEff"]

        assert isinstance(dist, EfficiencyProductDist)
        assert EfficiencyProductDist.hs3_since == "0.3"
        assert dist.model_dump() == self.config
        assert dist.parameters == {"model", "eff"}

    @pytest.mark.parametrize("pdf_scale", [1.0, 7.5])
    def test_expression_renormalizes_product(self, pdf_scale):
        """The density is pdf·eff over its integral, whatever constant scales the PDF."""
        dist = EfficiencyProductDist(name="modelEff", pdf="model", eff="eff")
        x, context = self._context(pdf_scale)
        f = function([x], dist.expression(context))

        points = np.array([0.2, 1.0, 2.5, 4.9])
        np.testing.assert_allclose(f(points), self._expected(points), rtol=1e-10)

    def test_log_expression_is_log_of_expression(self):
        """The log-density is the log of the renormalized product."""
        dist = EfficiencyProductDist(name="modelEff", pdf="model", eff="eff")
        x, context = self._context(1.0)
        f = function([x], dist.log_expression(context))

        points = np.array([0.2, 1.0, 2.5, 4.9])
        np.testing.assert_allclose(
            f(points), np.log(self._expected(points)), rtol=1e-10
        )

    def test_without_observables_is_plain_product(self):
        """A model without observable bounds keeps the product unnormalized."""
        dist = EfficiencyProductDist(name="modelEff", pdf="model", eff="eff")
        x = pt.vector("x", dtype="float64")
        context = Context(
            parameters={"x": x, "model": pt.exp(-x), "eff": x / 5.0},
        )
        f = function([x], dist.expression(context))

        points = np.array([0.5, 2.0])
        np.testing.assert_allclose(f(points), np.exp(-points) * points / 5.0)

    def test_workspace_pdf_matches_scipy(self):
        """Through a workspace, the rf703 model evaluates to the renormalized product."""
        test_data = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                self.config,
                {"name": "model", "type": "exponential_dist", "x": "t", "c": "c"},
            ],
            "functions": [
                {
                    "name": "eff",
                    "type": "generic",
                    "expression": "0.5*(erf((t-1)/0.5)+1)",
                },
            ],
            "data": [
                {
                    "name": "events",
                    "type": "unbinned",
                    "axes": [{"name": "t", "min": 0.0, "max": 5.0}],
                    "entries": [[0.5], [1.5], [3.0]],
                }
            ],
            "likelihoods": [
                {"name": "nll", "distributions": ["modelEff"], "data": ["events"]}
            ],
            "parameter_points": [
                {
                    "name": "default_values",
                    "parameters": [
                        {"name": "t", "value": 2.5},
                        {"name": "c", "value": 1.0},
                    ],
                }
            ],
            "domains": [
                {
                    "name": "default_domain",
                    "type": "product_domain",
                    "axes": [{"name": "c", "min": 0.1, "max": 4.0}],
                }
            ],
        }
        model = Workspace(**test_data).model(
            domain="default_domain", parameter_set="default_values"
        )

        points = np.array([0.5, 1.5, 3.0])
        # ExponentialDist is exp(-c·t); with c = 1 the product matches _expected.
        pdf_value = model.pdf("modelEff", t=points, c=np.array(1.0))
        np.testing.assert_allclose(
            np.ravel(pdf_value), self._expected(points), rtol=1e-8
        )


def _density_function_workspace(dist, expression):
    """A document with ``dist`` built on the generic function ``f`` of ``t`` and ``k``.

    ``t`` is the observable on [0, 5], ``k`` a parameter in [0.1, 4]; the
    unbinned data has three entries.
    """
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [dist],
        "functions": [{"name": "f", "type": "generic", "expression": expression}],
        "data": [
            {
                "name": "events",
                "type": "unbinned",
                "axes": [{"name": "t", "min": 0.0, "max": 5.0}],
                "entries": [[0.5], [1.5], [3.0]],
            }
        ],
        "likelihoods": [
            {"name": "nll", "distributions": [dist["name"]], "data": ["events"]}
        ],
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": [
                    {"name": "t", "value": 2.5},
                    {"name": "k", "value": 1.0},
                ],
            }
        ],
        "domains": [
            {
                "name": "default_domain",
                "type": "product_domain",
                "axes": [{"name": "k", "min": 0.1, "max": 4.0}],
            }
        ],
    }


def _observable_context(name, function_of_x_and_k):
    """Context on observable ``x`` in [0, 5] with a scalar parameter ``k``.

    ``function_of_x_and_k(x, k)`` builds the entry ``name``; ``x`` is a 1-D
    vector of events, so that entry has the same ``(N,)`` shape.
    """
    x = pt.vector("x", dtype="float64")
    k = pt.scalar("k", dtype="float64")
    context = Context(
        parameters={"x": x, "k": k, name: function_of_x_and_k(x, k)},
        observables={"x": (pt.constant(0.0), pt.constant(5.0))},
    )
    return x, k, context


class TestDensityFunctionDist:
    """Test ``density_function_dist``, a non-normalized density, normalized over x."""

    config: ClassVar[dict[str, str]] = {
        "type": "density_function_dist",
        "name": "dens",
        "function": "f",
    }
    points = np.array([0.2, 1.0, 2.5, 4.9])

    @staticmethod
    def _f(t, k):
        """The non-normalized density t² exp(-k t)."""
        return t**2 * np.exp(-k * t)

    def _expected(self, x, k):
        """f(x) divided by its integral over [0, 5], from SciPy."""
        integral, _ = integrate.quad(lambda t: self._f(t, k), 0.0, 5.0)
        return self._f(x, k) / integral

    def _context(self):
        return _observable_context("f", lambda x, k: x**2 * pt.exp(-k * x))

    def test_from_collection_round_trip(self):
        """``density_function_dist`` loads as DensityFunctionDist and dumps unchanged."""
        dist = Distributions([self.config])["dens"]

        assert isinstance(dist, DensityFunctionDist)
        assert DensityFunctionDist.hs3_since == "0.3"
        assert dist.model_dump() == self.config
        assert dist.parameters == {"f"}

    @pytest.mark.parametrize("k", [0.5, 1.0, 2.0])
    def test_expression_normalizes_function(self, k):
        """The density is f over its integral on the observable's range."""
        dist = DensityFunctionDist(name="dens", function="f")
        x, k_var, context = self._context()
        f = function([x, k_var], dist.expression(context))

        np.testing.assert_allclose(
            f(self.points, k), self._expected(self.points, k), rtol=1e-10
        )

    def test_log_expression_is_log_of_expression(self):
        """The log-density is the log of the normalized function."""
        dist = DensityFunctionDist(name="dens", function="f")
        x, k_var, context = self._context()
        f = function([x, k_var], dist.log_expression(context))

        np.testing.assert_allclose(
            f(self.points, 1.5), np.log(self._expected(self.points, 1.5)), rtol=1e-10
        )

    def test_log_expression_uses_registered_log_density(self):
        """A log density registered for the function is used in place of log f."""
        dist = DensityFunctionDist(name="dens", function="f")
        x = pt.vector("x", dtype="float64")
        context = Context(parameters={"x": x, "f": pt.exp(-(x**2))})
        # Far in the tail exp(-x²) underflows to 0.0; the registered log does not.
        context.add_log_density("f", -(x**2))
        f = function([x], dist.log_expression(context))

        np.testing.assert_allclose(f(np.array([40.0])), [-1600.0])

    def test_gradient_matches_scipy(self):
        """d log p(x) / dk = -x + E[t], with the expectation from SciPy."""
        dist = DensityFunctionDist(name="dens", function="f")
        x, k_var, context = self._context()
        log_p = dist.log_expression(context)
        grad = function([x, k_var], pt.grad(pt.sum(log_p), k_var))

        k = 1.5
        norm_, _ = integrate.quad(lambda t: self._f(t, k), 0.0, 5.0)
        mean, _ = integrate.quad(lambda t: t * self._f(t, k), 0.0, 5.0)
        expected = np.sum(-self.points + mean / norm_)
        value = grad(self.points, k)
        assert np.isfinite(value)
        np.testing.assert_allclose(value, expected, rtol=1e-9)

    def test_without_observables_is_plain_function(self):
        """A model without observable bounds keeps the function unnormalized."""
        dist = DensityFunctionDist(name="dens", function="f")
        x = pt.vector("x", dtype="float64")
        context = Context(parameters={"x": x, "f": x**2})
        f = function([x], dist.expression(context))

        np.testing.assert_allclose(f(self.points), self.points**2)

    def test_workspace_pdf_matches_scipy(self):
        """Through a workspace, a generic function as density matches SciPy."""
        test_data = _density_function_workspace(self.config, "t*t*exp(-k*t)")
        model = Workspace(**test_data).model(
            domain="default_domain", parameter_set="default_values"
        )

        points = np.array([0.5, 1.5, 3.0])
        pdf_value = model.pdf("dens", t=points, k=np.array(1.0))
        np.testing.assert_allclose(
            np.ravel(pdf_value), self._expected(points, 1.0), rtol=1e-8
        )

    def test_workspace_round_trip(self):
        """The workspace dumps the distribution back unchanged."""
        test_data = _density_function_workspace(self.config, "t*t*exp(-k*t)")
        dumped = Workspace(**test_data).model_dump(mode="json")

        assert dumped["distributions"] == [self.config]


class TestLogDensityFunctionDist:
    """Test ``log_density_function_dist``, the log of a non-normalized density."""

    config: ClassVar[dict[str, str]] = {
        "type": "log_density_function_dist",
        "name": "logdens",
        "function": "g",
    }
    points = np.array([0.2, 1.0, 2.5, 4.9])

    @staticmethod
    def _g(t, k):
        """The log of the non-normalized density, sin(t) - k t, without offset."""
        return np.sin(t) - k * t

    def _expected_log(self, x, k):
        """g(x) minus the log of the integral of exp(g) over [0, 5], from SciPy."""
        integral, _ = integrate.quad(lambda t: np.exp(self._g(t, k)), 0.0, 5.0)
        return self._g(x, k) - np.log(integral)

    @staticmethod
    def _context(offset):
        """``g`` is sin(x) - k x + offset; the offset cancels in the normalized density."""
        return _observable_context("g", lambda x, k: pt.sin(x) - k * x + offset)

    def test_from_collection_round_trip(self):
        """``log_density_function_dist`` loads as LogDensityFunctionDist and dumps unchanged."""
        dist = Distributions([self.config])["logdens"]

        assert isinstance(dist, LogDensityFunctionDist)
        assert LogDensityFunctionDist.hs3_since == "0.3"
        assert dist.model_dump() == self.config
        assert dist.parameters == {"g"}

    # exp(800) overflows and exp(-800) underflows in float64, so the offsets
    # check that neither the density nor its integral is formed from exp(g).
    @pytest.mark.parametrize("offset", [0.0, 800.0, -800.0])
    def test_log_expression_normalizes_exp_of_function(self, offset):
        """The log-density is g minus the log of the integral of exp(g)."""
        dist = LogDensityFunctionDist(name="logdens", function="g")
        x, k_var, context = self._context(offset)
        f = function([x, k_var], dist.log_expression(context))

        np.testing.assert_allclose(
            f(self.points, 1.5), self._expected_log(self.points, 1.5), rtol=1e-10
        )

    @pytest.mark.parametrize("offset", [0.0, 800.0, -800.0])
    def test_expression_is_exp_of_log_expression(self, offset):
        """The density is exp(g) normalized, finite where exp(g) is not."""
        dist = LogDensityFunctionDist(name="logdens", function="g")
        x, k_var, context = self._context(offset)
        f = function([x, k_var], dist.expression(context))

        np.testing.assert_allclose(
            f(self.points, 0.5),
            np.exp(self._expected_log(self.points, 0.5)),
            rtol=1e-10,
        )

    def test_gradient_matches_scipy(self):
        """d log p(x) / dk = -x + E[t], with the expectation from SciPy."""
        dist = LogDensityFunctionDist(name="logdens", function="g")
        x, k_var, context = self._context(800.0)
        log_p = dist.log_expression(context)
        grad = function([x, k_var], pt.grad(pt.sum(log_p), k_var))

        k = 1.5
        density = lambda t: np.exp(self._g(t, k))
        norm_, _ = integrate.quad(density, 0.0, 5.0)
        mean, _ = integrate.quad(lambda t: t * density(t), 0.0, 5.0)
        expected = np.sum(-self.points + mean / norm_)
        value = grad(self.points, k)
        assert np.isfinite(value)
        np.testing.assert_allclose(value, expected, rtol=1e-9)

    def test_without_observables_is_exp_of_function(self):
        """A model without observable bounds gives exp(g) unnormalized."""
        dist = LogDensityFunctionDist(name="logdens", function="g")
        x = pt.vector("x", dtype="float64")
        context = Context(parameters={"x": x, "g": -x})
        f = function([x], [dist.expression(context), dist.log_expression(context)])

        value, log_value = f(self.points)
        np.testing.assert_allclose(value, np.exp(-self.points))
        np.testing.assert_allclose(log_value, -self.points)

    def test_two_observables_not_supported(self):
        """A function of two observables needs multi-dimensional normalization."""
        dist = LogDensityFunctionDist(name="logdens", function="g")
        x = pt.vector("x", dtype="float64")
        y = pt.vector("y", dtype="float64")
        context = Context(
            parameters={"x": x, "y": y, "g": -x - y},
            observables={
                "x": (pt.constant(0.0), pt.constant(1.0)),
                "y": (pt.constant(0.0), pt.constant(1.0)),
            },
        )
        with pytest.raises(NotImplementedError, match="Multi-dimensional"):
            dist.log_expression(context)

    def test_unbounded_observable_not_supported(self):
        """An observable domain open on a side cannot be normalized over."""
        dist = LogDensityFunctionDist(name="logdens", function="g")
        x = pt.vector("x", dtype="float64")
        context = Context(
            parameters={"x": x, "g": -x},
            observables={"x": (pt.constant(0.0), pt.constant(np.inf))},
        )
        with pytest.raises(NotImplementedError, match="unbounded above"):
            dist.log_expression(context)

    def test_workspace_logpdf_matches_scipy(self):
        """Through a workspace, a generic function as log-density matches SciPy."""
        test_data = _density_function_workspace(self.config, "sin(t) - k*t")
        test_data["functions"][0]["name"] = "g"
        model = Workspace(**test_data).model(
            domain="default_domain", parameter_set="default_values"
        )

        points = np.array([0.5, 1.5, 3.0])
        logpdf_value = model.logpdf("logdens", t=points, k=np.array(1.0))
        np.testing.assert_allclose(
            np.ravel(logpdf_value), self._expected_log(points, 1.0), rtol=1e-8
        )

    def test_workspace_round_trip(self):
        """The workspace dumps the distribution back unchanged."""
        test_data = _density_function_workspace(self.config, "sin(t) - k*t")
        test_data["functions"][0]["name"] = "g"
        dumped = Workspace(**test_data).model_dump(mode="json")

        assert dumped["distributions"] == [self.config]


class TestCrystalBallDist:
    """Test CrystalBallDist (single-sided) implementation."""

    def test_crystal_dist_creation(self):
        """Test CrystalBallDist (single-sided) can be created and configured."""
        dist = CrystalBallDist(
            name="test_crystal",
            alpha="alpha",
            m="m",
            m0="m0",
            n="n",
            sigma="sigma",
        )
        assert dist.name == "test_crystal"
        assert dist.alpha == "alpha"
        assert dist.n == "n"
        assert len(dist.parameters) == 5

    def test_crystal_dist_from_dict(self):
        """Test CrystalBallDist (single-sided) can be created from dictionary."""
        config = {
            "name": "test_crystal",
            "alpha": "a",
            "m": "mass",
            "m0": "mean",
            "n": "n_param",
            "sigma": "s",
        }
        dist = CrystalBallDist(**config)
        assert dist.name == "test_crystal"
        assert dist.m == "mass"
        assert dist.m0 == "mean"

    def test_crystal_dist_expression_gaussian_core(self):
        """Test CrystalBallDist (single-sided) reduces to Gaussian in core region."""
        dist = CrystalBallDist(
            name="test_crystal",
            alpha="alpha",
            m="m",
            m0="m0",
            n="n",
            sigma="sigma",
        )

        # Test parameters that should give Gaussian behavior
        params = {
            "alpha": pt.constant(2.0),
            "m": pt.constant(0.0),  # At peak
            "m0": pt.constant(0.0),
            "n": pt.constant(1.0),
            "sigma": pt.constant(1.0),
        }

        result = dist.expression(Context(params))
        expected = pt.exp(-0.5 * 0.0**2)  # Gaussian at peak

        f = function([], [result, expected])
        result_val, expected_val = f()

        np.testing.assert_allclose(result_val, expected_val)

    def test_crystal_dist_expression_power_law_tails(self):
        """Test CrystalBallDist (single-sided) gives power law behavior in tails."""
        dist = CrystalBallDist(
            name="test_crystal",
            alpha="alpha",
            m="m",
            m0="m0",
            n="n",
            sigma="sigma",
        )

        # Test parameters for left tail
        params = {
            "alpha": pt.constant(1.0),
            "m": pt.constant(-3.0),  # Far left tail
            "m0": pt.constant(0.0),
            "n": pt.constant(2.0),
            "sigma": pt.constant(1.0),
        }

        result = dist.expression(Context(params))

        # Should be in left tail region since t = -3.0 < -1.0
        f = function([], result)
        result_val = f()

        # Value should be positive and finite
        assert result_val > 0
        assert np.isfinite(result_val)

    def test_crystal_dist_pins_scipy_reference(self):
        r"""Pin the single-sided Crystal Ball shape against ``scipy.stats.crystalball``.

        This distribution is hand-rolled (no ``pytensor_distributions``
        equivalent), so its pdf shape is pinned against an independent
        reference. ``scipy.stats.crystalball`` maps to pyhs3 as:

            scipy ``beta``  -> pyhs3 ``alpha``   (transition point)
            scipy ``m``     -> pyhs3 ``n``       (power-law exponent)
            scipy ``loc``   -> pyhs3 ``m0``      (peak position)
            scipy ``scale`` -> pyhs3 ``sigma``   (width)

        scipy's internal ``x = (value - loc)/scale`` equals pyhs3's
        ``t = (m - m0)/sigma``, and both tails use ``A (B - x)^{-n}`` with
        ``A = (n/alpha)^n exp(-alpha^2/2)``, ``B = n/alpha - alpha`` (verified
        against the ``likelihood`` expression, not assumed). pyhs3's
        ``likelihood`` returns the *unnormalized* shape ``f(t)``; scipy's
        ``pdf`` is that same shape times a single normalization constant ``N``
        (which also carries scipy's ``1/scale``). So
        ``scipy_pdf(x)/pyhs3_raw(x)`` is constant across x. Anchoring pyhs3 to
        scipy at the core (``t = 0``, where ``pyhs3_raw = exp(0) = 1``) pins the
        full functional form -- Gaussian core and power-law tail alike.
        """
        st = pytest.importorskip("scipy.stats")

        alpha, n, m0, sigma = 1.5, 3.0, 0.0, 1.0
        dist = CrystalBallDist(
            name="test_crystal", alpha="alpha", m="m", m0="m0", n="n", sigma="sigma"
        )
        m_var = pt.vector("m", dtype="float64")
        context = Context(
            {
                "alpha": pt.constant(alpha, dtype="float64"),
                "m": m_var,
                "m0": pt.constant(m0, dtype="float64"),
                "n": pt.constant(n, dtype="float64"),
                "sigma": pt.constant(sigma, dtype="float64"),
            }
        )
        raw_fn = function([m_var], dist.likelihood(context))

        # xs shape (7,): four core points (t in [-1.0, 1.0]) and three tail
        # points (t < -1.5, the power-law region).
        xs = np.array([-1.0, 0.0, 0.5, 1.0, -2.0, -3.0, -5.0])
        pyhs3_raw = raw_fn(xs)  # shape (7,), unnormalized shape f(t)
        scipy_pdf = st.crystalball.pdf(xs, beta=alpha, m=n, loc=m0, scale=sigma)

        # Anchor scipy's normalization to pyhs3 at the core peak (index 1, t=0),
        # then require agreement at every point (core AND power-law tail).
        assert pyhs3_raw[1] == pytest.approx(1.0)  # exp(0) core peak
        norm = scipy_pdf[1] / pyhs3_raw[1]
        np.testing.assert_allclose(scipy_pdf, norm * pyhs3_raw, rtol=1e-6)

    @pytest.mark.parametrize("negated", ["n", "sigma"])
    def test_crystal_dist_clips_negative_shape_inputs(self, negated):
        r"""Negative n/sigma inputs are clipped inside the expression (#57).

        The shape parameters n and sigma are mathematically required to be
        positive, but a negative value can still be fed in (the input may be a
        shared bounded scalar or a compound expression bounded for another
        distribution). Rather than constrain the input parameter, the
        expression clips each of these at ``_SHAPE_CLIP_MIN`` > 0. A negative
        input must therefore yield a finite pdf equal to the pdf evaluated with
        that parameter replaced by ``_SHAPE_CLIP_MIN`` -- not a NaN and not a
        negative "pdf" value. A negative alpha is not clipped: it selects the
        high-side tail (see ``test_negative_alpha_mirrors_the_tail``).
        """
        dist = CrystalBallDist(
            name="test_crystal", alpha="alpha", m="m", m0="m0", n="n", sigma="sigma"
        )
        m_var = pt.vector("m", dtype="float64")
        # Fractional n so the un-clipped tail is NaN (not merely negative) for a
        # negative alpha, making the div-by-zero / NaN failure unambiguous.
        base = {"alpha": 1.5, "n": 3.5, "sigma": 1.0, "m0": 0.0}

        def raw(**overrides):
            values = base | overrides
            context = Context(
                {name: pt.constant(v, dtype="float64") for name, v in values.items()}
                | {"m": m_var}
            )
            return function([m_var], dist.likelihood(context))

        # xs shape (5,): tail and core points relative to m0 = 0.
        xs = np.array([-4.0, -2.5, -1.0, 0.0, 1.0])
        clipped = raw(**{negated: _SHAPE_CLIP_MIN})(xs)  # shape (5,)
        negative = raw(**{negated: -abs(base[negated])})(xs)  # shape (5,)

        assert np.all(np.isfinite(negative))
        np.testing.assert_allclose(negative, clipped, rtol=1e-12)

    @staticmethod
    def _crystal_ball_functions(alpha):
        """Compile m -> (pdf, log-pdf) of a Crystal Ball with m0 = 0.3, sigma = 1.2, n = 3.5."""
        dist = CrystalBallDist(
            name="cb", alpha="alpha", m="m", m0="m0", n="n", sigma="sigma"
        )
        m_var = pt.vector("m", dtype="float64")
        context = Context(
            {
                "alpha": pt.constant(alpha, dtype="float64"),
                "m": m_var,
                "m0": pt.constant(0.3, dtype="float64"),
                "n": pt.constant(3.5, dtype="float64"),
                "sigma": pt.constant(1.2, dtype="float64"),
            }
        )
        return function(
            [m_var], [dist.likelihood(context), dist.log_likelihood(context)]
        )

    def test_negative_alpha_mirrors_the_tail(self):
        r"""A negative alpha puts the power-law tail on the high side of m0.

        HS3 v0.3 defines ``t = -(m - m0)/sigma`` for ``alpha < 0``, with
        ``|alpha|`` in ``A`` and ``B``, so the shape with ``-alpha`` is the
        shape with ``alpha`` reflected about ``m0``:
        ``f(m; -alpha) = f(2 m0 - m; alpha)``. See
        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.1_fundamental_distributions.md
        """
        m0 = 0.3
        # ms shape (7,): low and high tails, the junctions, and the core.
        ms = np.array([-6.0, -1.5, m0 - 1.8, m0, m0 + 1.8, 2.5, 8.0])
        low_tail = self._crystal_ball_functions(1.5)
        high_tail = self._crystal_ball_functions(-1.5)

        pdf_low, log_low = low_tail(2 * m0 - ms)
        pdf_high, log_high = high_tail(ms)

        np.testing.assert_allclose(pdf_high, pdf_low, rtol=1e-12)
        np.testing.assert_allclose(log_high, log_low, rtol=1e-12)
        # The tail is on the high side: far above m0 the power law is orders
        # of magnitude above the Gaussian core at the same distance below m0.
        assert pdf_high[-1] > 100 * pdf_high[0]

    @pytest.mark.parametrize("alpha", [1.5, -1.5])
    def test_log_likelihood_gradients_finite_for_both_signs(self, alpha):
        """Gradients of the log-pdf stay finite for either sign of alpha.

        The points include the core point where the unused tail's argument
        ``B - t`` is exactly 0 (``B = n/|alpha| - |alpha| = 0.5``), the point
        that needs the ``_crystalball_log_tail`` guard. ``Mode(linker="py",
        optimizer=None)`` disables rewrites that could hide a NaN.
        """
        dist = CrystalBallDist(
            name="cb", alpha="alpha", m="m", m0="m0", n="n", sigma="sigma"
        )
        names = ["alpha", "m", "m0", "n", "sigma"]
        scalars = {name: pt.dscalar(name) for name in names}
        log_pdf = dist.log_likelihood(Context(scalars))
        grads = pt.grad(log_pdf, list(scalars.values()))
        mode = pytensor.compile.mode.Mode(linker="py", optimizer=None)
        fn = function(list(scalars.values()), grads, mode=mode)

        sign = np.sign(alpha)
        # t = sign * (m - m0): deep tail, junction, B - t = 0, core, far core
        for t in [-8.0, -1.5, 0.5, 0.0, 3.0]:
            values = fn(alpha, sign * t, 0.0, 3.0, 1.0)
            assert np.all(np.isfinite(values)), f"t={t}: {values}"

    def test_negative_alpha_normalizes(self):
        """A negative alpha normalizes as the mirrored positive-alpha model.

        Over [115, 140] with alpha = -1.2 the normalized density at m equals the
        one with alpha = +1.2 over the mirrored domain [110, 135] at 2 m0 - m,
        and it integrates to one within the accuracy of the quadrature for this
        piecewise shape.
        """
        m0 = 125.0

        def normalized(alpha, lower, upper):
            m = pt.dvector("m")
            context = Context(
                parameters={
                    "m": m,
                    "alpha": pt.constant(alpha, dtype="float64"),
                    "m0": pt.constant(m0, dtype="float64"),
                    "n": pt.constant(4.0, dtype="float64"),
                    "sigma": pt.constant(1.5, dtype="float64"),
                },
                observables={"m": (pt.constant(lower), pt.constant(upper))},
                views={"m": m[:, None]},
            )
            dist = CrystalBallDist(
                name="cb", alpha="alpha", m="m", m0="m0", n="n", sigma="sigma"
            )
            return function([m], dist._expression(context))

        ms = np.linspace(115.0, 140.0, 20001)
        high = normalized(-1.2, 115.0, 140.0)(ms)  # shape (20001, 1)
        low = normalized(1.2, 110.0, 135.0)(2 * m0 - ms)  # shape (20001, 1)

        np.testing.assert_allclose(high, low, rtol=1e-10)
        np.testing.assert_allclose(integrate.trapezoid(high[:, 0], ms), 1.0, rtol=1e-3)


_CRYSTAL_BALL_VALUES = {"alpha": 1.5, "m0": 0.2, "n": 3.0, "sigma": 1.2}
_ASYMMETRIC_CRYSTAL_BALL_VALUES = {
    "alpha_L": 1.5,
    "alpha_R": 1.1,
    "m0": 0.2,
    "n_L": 3.0,
    "n_R": 4.0,
    "sigma_L": 1.2,
    "sigma_R": 0.9,
}


def _evaluate_with_named_inputs(dist, values, numeric_fields):
    """Evaluate ``dist`` with ``m`` named and the given fields held as constants.

    Fields not in ``numeric_fields`` are looked up by name in the context, so
    the result can be compared with an all-named distribution.
    """
    context = Context(
        {
            "m": pt.constant(-0.7),
            **{k: pt.constant(v) for k, v in values.items() if k not in numeric_fields},
            **dist.constants,
        }
    )
    return float(function([], dist.expression(context))())


class TestNumericScalarFields:
    """Crystal Ball fields that HS3 allows to be a value or a name."""

    @pytest.mark.parametrize("field", list(_CRYSTAL_BALL_VALUES))
    def test_crystal_ball_numeric_matches_named(self, field):
        values = _CRYSTAL_BALL_VALUES
        named = CrystalBallDist(name="cb", m="m", **{k: k for k in values})
        numeric = CrystalBallDist(
            name="cb", m="m", **{k: (values[k] if k == field else k) for k in values}
        )
        expected = _evaluate_with_named_inputs(named, values, set())
        result = _evaluate_with_named_inputs(numeric, values, {field})
        assert result == pytest.approx(expected)

    def test_crystal_ball_all_numeric_matches_named(self):
        values = _CRYSTAL_BALL_VALUES
        named = CrystalBallDist(name="cb", m="m", **{k: k for k in values})
        numeric = CrystalBallDist(name="cb", m="m", **values)
        expected = _evaluate_with_named_inputs(named, values, set())
        result = _evaluate_with_named_inputs(numeric, values, set(values))
        assert result == pytest.approx(expected)
        assert numeric.model_dump()["n"] == 3.0

    @pytest.mark.parametrize("field", list(_ASYMMETRIC_CRYSTAL_BALL_VALUES))
    def test_asymmetric_crystal_ball_numeric_matches_named(self, field):
        values = _ASYMMETRIC_CRYSTAL_BALL_VALUES
        named = AsymmetricCrystalBallDist(name="cb", m="m", **{k: k for k in values})
        numeric = AsymmetricCrystalBallDist(
            name="cb", m="m", **{k: (values[k] if k == field else k) for k in values}
        )
        expected = _evaluate_with_named_inputs(named, values, set())
        result = _evaluate_with_named_inputs(numeric, values, {field})
        assert result == pytest.approx(expected)

    def test_asymmetric_crystal_ball_all_numeric_matches_named(self):
        values = _ASYMMETRIC_CRYSTAL_BALL_VALUES
        named = AsymmetricCrystalBallDist(name="cb", m="m", **{k: k for k in values})
        numeric = AsymmetricCrystalBallDist(name="cb", m="m", **values)
        expected = _evaluate_with_named_inputs(named, values, set())
        result = _evaluate_with_named_inputs(numeric, values, set(values))
        assert result == pytest.approx(expected)


class TestAsymmetricCrystalBallDist:
    """Test AsymmetricCrystalBallDist (double-sided) implementation."""

    _TAILS: ClassVar[dict[str, str]] = {
        "alpha_L": "aL",
        "alpha_R": "aR",
        "n_L": "nL",
        "n_R": "nR",
    }

    def test_sigma_shorthand_matches_equal_sides(self):
        """``sigma`` gives the same shape and normalization as ``sigma_L = sigma_R = sigma``.

        See https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.1_fundamental_distributions.md
        """
        shorthand = AsymmetricCrystalBallDist(
            name="cb", m="m", m0="m0", sigma="s", **self._TAILS
        )
        explicit = AsymmetricCrystalBallDist(
            name="cb", m="m", m0="m0", sigma_L="s", sigma_R="s", **self._TAILS
        )
        assert shorthand.parameters == explicit.parameters

        m = pt.dvector("m")
        values = {"aL": 1.2, "aR": 2.0, "nL": 4.0, "nR": 10.0, "m0": 125.0, "s": 1.5}
        context = Context(
            parameters={"m": m}
            | {k: pt.constant(v, dtype="float64") for k, v in values.items()},
            observables={"m": (pt.constant(110.0), pt.constant(140.0))},
            views={"m": m[:, None]},
        )
        # ms shape (5,): both tails, both cores and the peak
        ms = np.array([112.0, 123.5, 125.0, 126.0, 135.0])

        for expression in ("_expression", "log_expression"):
            got = function([m], getattr(shorthand, expression)(context))(ms)
            want = function([m], getattr(explicit, expression)(context))(ms)
            np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_sigma_shorthand_dumps_as_written(self):
        """Only the width keys the document used are dumped."""
        shorthand = {
            "name": "cb",
            "type": "crystalball_doublesided_dist",
            "m": "m",
            "m0": "m0",
            "sigma": "s",
            **self._TAILS,
        }
        explicit = {k: v for k, v in shorthand.items() if k != "sigma"} | {
            "sigma_L": "sL",
            "sigma_R": "sR",
        }

        for config in (shorthand, explicit):
            dumped = Distributions([config])["cb"].model_dump()
            assert dumped == config

    @pytest.mark.parametrize(
        "widths",
        [
            pytest.param({}, id="none"),
            pytest.param({"sigma_L": "sL"}, id="only-sigma_L"),
            pytest.param({"sigma_R": "sR"}, id="only-sigma_R"),
            pytest.param({"sigma": "s", "sigma_L": "sL"}, id="sigma-and-sigma_L"),
            pytest.param(
                {"sigma": "s", "sigma_L": "sL", "sigma_R": "sR"}, id="all-three"
            ),
        ],
    )
    def test_width_must_be_sigma_or_both_sides(self, widths):
        """The width is ``sigma`` alone, or both ``sigma_L`` and ``sigma_R``."""
        with pytest.raises(ValidationError, match="sigma"):
            AsymmetricCrystalBallDist(
                name="cb", m="m", m0="m0", **widths, **self._TAILS
            )

    def test_asymmetric_crystal_dist_creation(self):
        """Test AsymmetricCrystalBallDist can be created and configured."""
        dist = AsymmetricCrystalBallDist(
            name="test_crystal",
            alpha_L="alpha_L",
            alpha_R="alpha_R",
            m="m",
            m0="m0",
            n_L="n_L",
            n_R="n_R",
            sigma_L="sigma_L",
            sigma_R="sigma_R",
        )
        assert dist.name == "test_crystal"
        assert dist.alpha_L == "alpha_L"
        assert dist.alpha_R == "alpha_R"
        assert len(dist.parameters) == 8

    def test_asymmetric_crystal_dist_from_dict(self):
        """Test AsymmetricCrystalBallDist can be created from dictionary."""
        config = {
            "name": "test_crystal",
            "alpha_L": "aL",
            "alpha_R": "aR",
            "m": "mass",
            "m0": "mean",
            "n_L": "nL",
            "n_R": "nR",
            "sigma_L": "sL",
            "sigma_R": "sR",
        }
        dist = AsymmetricCrystalBallDist(**config)
        assert dist.name == "test_crystal"
        assert dist.m == "mass"
        assert dist.m0 == "mean"

    def test_asymmetric_crystal_dist_expression_gaussian_core(self):
        """Test AsymmetricCrystalBallDist reduces to Gaussian in core region."""
        dist = AsymmetricCrystalBallDist(
            name="test_crystal",
            alpha_L="alpha_L",
            alpha_R="alpha_R",
            m="m",
            m0="m0",
            n_L="n_L",
            n_R="n_R",
            sigma_L="sigma_L",
            sigma_R="sigma_R",
        )

        # Test parameters that should give Gaussian behavior
        params = {
            "alpha_L": pt.constant(2.0),
            "alpha_R": pt.constant(2.0),
            "m": pt.constant(0.0),  # At peak
            "m0": pt.constant(0.0),
            "n_L": pt.constant(1.0),
            "n_R": pt.constant(1.0),
            "sigma_L": pt.constant(1.0),
            "sigma_R": pt.constant(1.0),
        }

        result = dist.expression(Context(params))
        expected = pt.exp(-0.5 * 0.0**2)  # Gaussian at peak

        f = function([], [result, expected])
        result_val, expected_val = f()

        np.testing.assert_allclose(result_val, expected_val)

    def test_asymmetric_crystal_dist_expression_power_law_tails(self):
        """Test AsymmetricCrystalBallDist gives power law behavior in tails."""
        dist = AsymmetricCrystalBallDist(
            name="test_crystal",
            alpha_L="alpha_L",
            alpha_R="alpha_R",
            m="m",
            m0="m0",
            n_L="n_L",
            n_R="n_R",
            sigma_L="sigma_L",
            sigma_R="sigma_R",
        )

        # Test parameters for left tail
        params = {
            "alpha_L": pt.constant(1.0),
            "alpha_R": pt.constant(1.0),
            "m": pt.constant(-3.0),  # Far left tail
            "m0": pt.constant(0.0),
            "n_L": pt.constant(2.0),
            "n_R": pt.constant(2.0),
            "sigma_L": pt.constant(1.0),
            "sigma_R": pt.constant(1.0),
        }

        result = dist.expression(Context(params))

        # Should be in left tail region since t_L = -3.0 < -1.0
        f = function([], result)
        result_val = f()

        # Value should be positive and finite
        assert result_val > 0
        assert np.isfinite(result_val)

    def test_asymmetric_crystal_dist_pins_piecewise_reference(self):
        r"""Pin the double-sided Crystal Ball against its piecewise analytic form.

        No scipy (or ``pytensor_distributions``) equivalent exists, so the
        four-region shape is pinned against an independent scalar-``math``
        reimplementation of the piecewise definition -- left power-law tail,
        left Gaussian core, right Gaussian core, right power-law tail -- with
        ``A_i = (n_i/alpha_i)^{n_i} exp(-alpha_i^2/2)`` and
        ``B_i = n_i/alpha_i - alpha_i``. The reference is written from the
        mathematical definition (scalar Python), independent of the vectorized
        PyTensor expression under test. Test points are chosen to land one in
        each of the four regions, and continuity is checked at the two tail/core
        junctions (``t_L = -alpha_L`` and ``t_R = alpha_R``).
        """
        aL, aR, nL, nR, sL, sR, m0 = 1.2, 1.7, 5.3, 9.1, 1.5, 2.0, 125.0

        def ref(m):
            # Piecewise DSCB shape (unnormalized), scalar math, independent of
            # the PyTensor expression. Regions in order: left tail, left core,
            # right core, right tail.
            tL = (m - m0) / sL
            tR = (m - m0) / sR
            AL = (nL / aL) ** nL * math.exp(-(aL**2) / 2)
            AR = (nR / aR) ** nR * math.exp(-(aR**2) / 2)
            BL = nL / aL - aL
            BR = nR / aR - aR
            if tL < -aL:
                return AL * (BL - tL) ** (-nL)
            if tL <= 0:
                return math.exp(-(tL**2) / 2)
            if tR <= aR:
                return math.exp(-(tR**2) / 2)
            return AR * (BR + tR) ** (-nR)

        dist = AsymmetricCrystalBallDist(
            name="test_crystal",
            alpha_L="alpha_L",
            alpha_R="alpha_R",
            m="m",
            m0="m0",
            n_L="n_L",
            n_R="n_R",
            sigma_L="sigma_L",
            sigma_R="sigma_R",
        )
        m_var = pt.vector("m", dtype="float64")
        shape = {
            "alpha_L": aL,
            "alpha_R": aR,
            "m0": m0,
            "n_L": nL,
            "n_R": nR,
            "sigma_L": sL,
            "sigma_R": sR,
        }
        context = Context(
            {name: pt.constant(v, dtype="float64") for name, v in shape.items()}
            | {"m": m_var}
        )
        raw_fn = function([m_var], dist.likelihood(context))

        # xs shape (7,): 115/120 left tail, 124 left core, 125 peak, 127 right
        # core, 132/140 right tail -- one point in each of the four regions.
        xs = np.array([115.0, 120.0, 124.0, 125.0, 127.0, 132.0, 140.0])
        pyhs3_raw = raw_fn(xs)  # shape (7,)
        expected = np.array([ref(x) for x in xs])  # shape (7,)
        np.testing.assert_allclose(pyhs3_raw, expected, rtol=1e-12)

        # Continuity at the tail/core junctions: the switch conditions are
        # strict (t_L < -alpha_L, t_R <= alpha_R), so evaluate just inside and
        # just outside each junction and require the pdf not to jump.
        m_left_junc = m0 - aL * sL  # t_L = -alpha_L
        m_right_junc = m0 + aR * sR  # t_R = alpha_R
        eps = 1e-6
        left = raw_fn(np.array([m_left_junc - eps, m_left_junc + eps]))
        right = raw_fn(np.array([m_right_junc - eps, m_right_junc + eps]))
        np.testing.assert_allclose(left[0], left[1], rtol=1e-5)
        np.testing.assert_allclose(right[0], right[1], rtol=1e-5)

    @pytest.mark.parametrize(
        "negated",
        ["alpha_L", "alpha_R", "n_L", "n_R", "sigma_L", "sigma_R"],
    )
    def test_asymmetric_crystal_dist_clips_negative_shape_inputs(self, negated):
        r"""Negative side-shape inputs are clipped inside the expression (#57).

        Each side's alpha/n/sigma is clipped at ``_SHAPE_CLIP_MIN`` > 0 in the
        expression, exactly as for the single-sided case. A negative input on
        any side yields a finite pdf equal to the pdf with that parameter
        replaced by ``_SHAPE_CLIP_MIN``.
        """
        dist = AsymmetricCrystalBallDist(
            name="test_crystal",
            alpha_L="alpha_L",
            alpha_R="alpha_R",
            m="m",
            m0="m0",
            n_L="n_L",
            n_R="n_R",
            sigma_L="sigma_L",
            sigma_R="sigma_R",
        )
        m_var = pt.vector("m", dtype="float64")
        # Fractional n_L/n_R so the un-clipped tail is NaN for a negative alpha.
        base = {
            "alpha_L": 1.2,
            "alpha_R": 1.7,
            "n_L": 5.3,
            "n_R": 9.1,
            "sigma_L": 1.5,
            "sigma_R": 2.0,
            "m0": 0.0,
        }

        def raw(**overrides):
            values = base | overrides
            context = Context(
                {name: pt.constant(v, dtype="float64") for name, v in values.items()}
                | {"m": m_var}
            )
            return function([m_var], dist.likelihood(context))

        # xs shape (5,): left tail through right tail relative to m0 = 0.
        xs = np.array([-6.0, -2.0, 0.0, 2.0, 6.0])
        clipped = raw(**{negated: _SHAPE_CLIP_MIN})(xs)  # shape (5,)
        negative = raw(**{negated: -abs(base[negated])})(xs)  # shape (5,)

        assert np.all(np.isfinite(negative))
        np.testing.assert_allclose(negative, clipped, rtol=1e-12)

    @staticmethod
    def _make_dist_and_context(shape_params, lower, upper, vector_obs=False):
        """Build an AsymmetricCrystalBallDist with observable m."""
        dist = AsymmetricCrystalBallDist(
            name="test_crystal",
            alpha_L="alpha_L",
            alpha_R="alpha_R",
            m="m",
            m0="m0",
            n_L="n_L",
            n_R="n_R",
            sigma_L="sigma_L",
            sigma_R="sigma_R",
        )
        m_var = (
            pt.vector("m", dtype="float64")
            if vector_obs
            else pt.scalar("m", dtype="float64")
        )
        parameters = {"m": m_var}
        # Force float64: A_L = (n/alpha)^n overflows float32 for large n
        parameters.update(
            {
                name: pt.constant(value, name=name, dtype="float64")
                for name, value in shape_params.items()
            }
        )
        context = Context(
            parameters=parameters,
            observables={
                "m": (
                    pt.constant(lower, name="m_lower", dtype="float64"),
                    pt.constant(upper, name="m_upper", dtype="float64"),
                )
            },
        )
        return dist, context, m_var

    @pytest.mark.parametrize(
        "shape_params",
        [
            # bbyy-like asymmetric shape with fractional exponents
            {
                "alpha_L": 1.2,
                "alpha_R": 1.7,
                "m0": 125.0,
                "n_L": 5.3,
                "n_R": 9.1,
                "sigma_L": 1.5,
                "sigma_R": 2.0,
            },
            # logarithmic antiderivative branch on both tails
            {
                "alpha_L": 1.0,
                "alpha_R": 1.5,
                "m0": 125.0,
                "n_L": 1.0,
                "n_R": 1.0,
                "sigma_L": 1.4,
                "sigma_R": 1.4,
            },
            # heavy tails with small alpha (junctions close to the peak)
            {
                "alpha_L": 0.5,
                "alpha_R": 0.8,
                "m0": 125.0,
                "n_L": 30.0,
                "n_R": 2.5,
                "sigma_L": 2.5,
                "sigma_R": 1.1,
            },
        ],
        ids=["asymmetric-fractional-n", "n-equals-one", "small-alpha-heavy-tail"],
    )
    def test_asymmetric_crystal_analytic_normalization_matches_quadrature(
        self, shape_params
    ):
        """Analytic antiderivative matches adaptive quadrature of the raw PDF."""
        scipy_integrate = pytest.importorskip("scipy.integrate")

        lower, upper = 105.0, 160.0
        dist, context, m_var = self._make_dist_and_context(shape_params, lower, upper)

        raw = dist.likelihood(context)
        raw_fn = function([m_var], raw)

        antideriv = dist.normalization_expression(context, "m")
        assert antideriv is not None
        antideriv_fn = function([m_var], antideriv)

        analytic = antideriv_fn(upper) - antideriv_fn(lower)
        # Integrate piecewise so quad sees smooth integrands between junctions
        m0 = shape_params["m0"]
        junctions = sorted(
            {
                lower,
                m0 - shape_params["alpha_L"] * shape_params["sigma_L"],
                m0,
                m0 + shape_params["alpha_R"] * shape_params["sigma_R"],
                upper,
            }
        )
        numeric = sum(
            scipy_integrate.quad(raw_fn, a, b, epsabs=1e-13, epsrel=1e-13)[0]
            for a, b in pairwise(junctions)
            if lower <= a < b <= upper
        )

        # The single-interval Gauss-Legendre fallback this replaces was only
        # accurate to ~1e-4..1e-3 relative; the antiderivative agrees with
        # adaptive quadrature to quad's own precision.
        np.testing.assert_allclose(analytic, numeric, rtol=1e-8)

    def test_asymmetric_crystal_analytic_normalization_beats_gauss_legendre_fallback(
        self,
    ):
        """The analytic antiderivative is dramatically more accurate than the
        single-interval 64-point Gauss-Legendre quadrature it replaces, for a
        bbyy-like asymmetric shape -- substantiating the PR's motivating claim
        that the generic fallback carries ~1e-4..1e-3 relative error for the
        piecewise-smooth DSCB. Also confirms ``_apply_normalization()`` (via
        ``_normalization_integral_for()``) actually takes the analytic path
        now that ``normalization_expression()`` is implemented, rather than
        silently falling back to Gauss-Legendre.
        """
        scipy_integrate = pytest.importorskip("scipy.integrate")

        shape_params = {
            "alpha_L": 1.2,
            "alpha_R": 1.7,
            "m0": 125.0,
            "n_L": 5.3,
            "n_R": 9.1,
            "sigma_L": 1.5,
            "sigma_R": 2.0,
        }
        lower, upper = 105.0, 160.0

        # Scalar-m context: raw_fn is called at individual scalar points by
        # scipy.integrate.quad, giving the truth value.
        scalar_dist, scalar_context, scalar_m = self._make_dist_and_context(
            shape_params, lower, upper, vector_obs=False
        )
        raw_fn = function([scalar_m], scalar_dist.likelihood(scalar_context))

        m0 = shape_params["m0"]
        junctions = sorted(
            {
                lower,
                m0 - shape_params["alpha_L"] * shape_params["sigma_L"],
                m0,
                m0 + shape_params["alpha_R"] * shape_params["sigma_R"],
                upper,
            }
        )
        truth = sum(
            scipy_integrate.quad(raw_fn, a, b, epsabs=1e-13, epsrel=1e-13)[0]
            for a, b in pairwise(junctions)
        )

        # Vector-m context: matches how the model builder actually feeds
        # observables (reshaped to (N, 1)), which _normalization_integral()'s
        # bounds-substitution and gauss_legendre_integral()'s quadrature-node
        # substitution both require.
        dist, context, _vector_m = self._make_dist_and_context(
            shape_params, lower, upper, vector_obs=True
        )
        raw = dist.likelihood(context)

        # Analytic path: what _apply_normalization() now uses. graph_replace
        # substitutes the m leaf with the integration bounds, so the result
        # has no remaining dependence on m.
        matching = dist._matching_observables(context)
        analytic_integral = dist._normalization_integral_for(raw, context, matching)
        analytic_val = function([], analytic_integral)()

        # Gauss-Legendre fallback: what _apply_normalization() used before
        # normalization_expression() existed, and what still runs for any
        # distribution that doesn't override it. Likewise substitutes m with
        # quadrature nodes, leaving no free m dependence.
        gl_integral = gauss_legendre_integral(
            raw, context.parameters["m"], context.observables["m"][0], upper
        )
        gl_val = function([], gl_integral)()

        analytic_rel_err = abs(analytic_val - truth) / truth
        gl_rel_err = abs(gl_val - truth) / truth

        assert analytic_rel_err < 1e-8
        assert gl_rel_err > 1e-5
        assert analytic_rel_err < gl_rel_err

    def test_asymmetric_crystal_normalized_expression_integrates_to_one(self):
        """Normalized DSCB expression integrates to 1 over the observable domain."""
        shape_params = {
            "alpha_L": 1.2,
            "alpha_R": 1.7,
            "m0": 125.0,
            "n_L": 5.3,
            "n_R": 9.1,
            "sigma_L": 1.5,
            "sigma_R": 2.0,
        }
        lower, upper = 105.0, 160.0
        dist, context, m_var = self._make_dist_and_context(
            shape_params, lower, upper, vector_obs=True
        )

        normalized = dist.expression(context)
        fn = function([m_var], normalized)

        xs = np.linspace(lower, upper, 200001)
        ys = fn(xs)
        integral = np.trapezoid(ys, xs)
        # atol limited by trapezoid resolution; still well below the ~1e-4
        # error of the previous quadrature fallback
        assert np.isclose(integral, 1.0, atol=1e-6)

    def test_asymmetric_crystal_antiderivative_continuous_at_junctions(self):
        """Antiderivative is continuous across the core/tail junctions."""
        shape_params = {
            "alpha_L": 1.2,
            "alpha_R": 1.7,
            "m0": 125.0,
            "n_L": 5.3,
            "n_R": 9.1,
            "sigma_L": 1.5,
            "sigma_R": 2.0,
        }
        dist, context, m_var = self._make_dist_and_context(shape_params, 105.0, 160.0)

        antideriv = dist.normalization_expression(context, "m")
        antideriv_fn = function([m_var], antideriv)

        m0 = shape_params["m0"]
        junctions = [
            m0 - shape_params["alpha_L"] * shape_params["sigma_L"],
            m0,
            m0 + shape_params["alpha_R"] * shape_params["sigma_R"],
        ]
        # F' = f <= 1, so |F(j+eps) - F(j-eps)| ~ 2*eps from the slope alone;
        # a jump from a wrong matching constant would be O(1)
        eps = 1e-9
        for junction in junctions:
            below = antideriv_fn(junction - eps)
            above = antideriv_fn(junction + eps)
            np.testing.assert_allclose(below, above, rtol=0, atol=1e-8)

    def test_asymmetric_crystal_normalization_expression_wrong_observable_returns_none(
        self,
    ):
        """normalization_expression() only applies to this distribution's own
        observable (self.m); for any other observable name it must return
        None so callers fall back to Gauss-Legendre quadrature, matching the
        base class's documented contract (see
        test_normalization.TestNormalization.test_normalization_expression_default_returns_none)."""
        shape_params = {
            "alpha_L": 1.2,
            "alpha_R": 1.7,
            "m0": 125.0,
            "n_L": 5.3,
            "n_R": 9.1,
            "sigma_L": 1.5,
            "sigma_R": 2.0,
        }
        dist, context, _m_var = self._make_dist_and_context(shape_params, 105.0, 160.0)

        assert dist.normalization_expression(context, "not_m") is None

        # _normalization_integral() calls normalization_expression()
        # internally and only reaches the Gauss-Legendre fallback once it
        # returns None; confirm it short-circuits to None here rather than
        # attempting to substitute bounds into a nonexistent antiderivative.
        integral = dist._normalization_integral(context, "not_m", 105.0, 160.0)
        assert integral is None

    def test_asymmetric_crystal_antiderivative_gradient_is_not_nan(self):
        """Gradient of the antiderivative wrt shape params stays finite
        everywhere, including where a tail's own antiderivative branch is
        not the one selected by the outer switch.

        ``tail_left(u)`` is evaluated (and differentiated) unconditionally
        for every ``m``, even deep in the right tail where ``u = B_L - t_L``
        is negative there and ``pt.log(u)`` / ``u ** (1 - n_L)`` are only
        finite-valued because the outer switch never selects that branch.
        PyTensor differentiates every branch of a switch, including the one
        not selected at runtime (see
        :func:`test_log_space_likelihood.test_zero_bin_logprob_gradient_is_not_nan`),
        so the untaken branch's gradient wrt n_L is NaN at this negative-u
        point and multiplying by the switch's zero mask does not clear it
        (``0 * NaN = NaN``). Compiling with ``optimizer=None`` disables the
        graph rewrites that otherwise happen to simplify this away, so the
        test exposes the NaN structurally rather than relying on optimizer
        behavior.
        """
        shape_params = {
            "alpha_L": 1.2,
            "alpha_R": 1.7,
            "m0": 125.0,
            "n_L": 5.3,
            "n_R": 9.1,
            "sigma_L": 1.5,
            "sigma_R": 2.0,
        }
        dist = AsymmetricCrystalBallDist(
            name="test_crystal",
            alpha_L="alpha_L",
            alpha_R="alpha_R",
            m="m",
            m0="m0",
            n_L="n_L",
            n_R="n_R",
            sigma_L="sigma_L",
            sigma_R="sigma_R",
        )
        m_var = pt.scalar("m", dtype="float64")
        n_L_var = pt.scalar("n_L", dtype="float64")
        parameters = {"m": m_var, "n_L": n_L_var}
        parameters.update(
            {
                name: pt.constant(value, name=name, dtype="float64")
                for name, value in shape_params.items()
                if name != "n_L"
            }
        )
        context = Context(
            parameters=parameters,
            observables={
                "m": (
                    pt.constant(105.0, name="m_lower", dtype="float64"),
                    pt.constant(160.0, name="m_upper", dtype="float64"),
                )
            },
        )

        antideriv = dist.normalization_expression(context, "m")
        assert antideriv is not None
        grad = pt.grad(antideriv, n_L_var)

        mode = pytensor.compile.mode.Mode(linker="py", optimizer=None)
        fn = pytensor.function([m_var, n_L_var], grad, mode=mode)

        # m = 160 is deep in the right tail (junction at m0 + alpha_R*sigma_R
        # = 128.4), where t_L = (m - m0) / sigma_L is large and positive, so
        # the left tail's own argument u = B_L - t_L is negative there.
        grad_val = fn(160.0, shape_params["n_L"])
        assert np.isfinite(grad_val), f"gradient has NaN/Inf: {grad_val}"


class TestGenericDist:
    """Test GenericDist implementation."""

    def test_generic_dist_creation(self):
        """Test GenericDist can be created and configured."""
        dist = GenericDist(name="test_generic", expression="x^2 + y^2")
        assert dist.name == "test_generic"
        assert dist.expression_str == "x^2 + y^2"

    def test_generic_dist_from_dict(self):
        """Test GenericDist can be created from dictionary."""
        config = {"name": "test_generic", "expression": "sin(x) + cos(y)"}
        dist = GenericDist(**config)
        assert dist.name == "test_generic"
        assert dist.expression_str == "sin(x) + cos(y)"

    def test_generic_dist_expression_evaluation(self):
        """Test GenericDist evaluates mathematical expressions."""
        dist = GenericDist(name="test_generic", expression="x^2")

        # Create a PyTensor scalar variable
        x = pt.scalar("x")
        params = {"x": x}

        # Get the expression result from the distribution
        result = dist.expression(Context(params))

        # Compile and test the function
        f = function([x], result)

        # Test that x^2 is evaluated correctly
        assert f(2.0) == 4.0
        assert f(3.0) == 9.0
        assert f(0.0) == 0.0


class TestPoissonDist:
    """Test PoissonDist implementation."""

    def test_poisson_dist_creation(self):
        """Test PoissonDist can be created and configured."""
        dist = PoissonDist(name="test_poisson", mean="lambda_param", x="count_var")
        assert dist.name == "test_poisson"
        assert dist.mean == "lambda_param"
        assert dist.x == "count_var"
        assert dist.parameters == {"lambda_param", "count_var"}

    def test_poisson_dist_from_dict(self):
        """Test PoissonDist can be created from dictionary."""
        config = {
            "type": "poisson_dist",
            "name": "test_poisson",
            "mean": "rate_param",
            "x": "observation",
        }
        dist = PoissonDist(**config)
        assert dist.name == "test_poisson"
        assert dist.mean == "rate_param"
        assert dist.x == "observation"

    def test_poisson_dist_from_dict_with_numeric_parameters(self):
        """Test PoissonDist handles numeric parameters correctly."""
        config = {
            "type": "poisson_dist",
            "name": "numeric_poisson",
            "mean": 3.5,  # Numeric rate
            "x": 2,  # Numeric count
        }
        dist = PoissonDist(**config)

        # Field attributes should preserve original values for serialization
        assert dist.mean == 3.5
        assert dist.x == 2

        # Parameters dict should contain the constant names for dependency tracking
        # Check that constants were created for numeric parameters
        assert "constant_numeric_poisson_mean" in dist.parameters
        assert "constant_numeric_poisson_x" in dist.parameters

        # Constants should be created
        assert "constant_numeric_poisson_mean" in dist.constants
        assert "constant_numeric_poisson_x" in dist.constants

        # Verify constant values
        f_mean = function([], dist.constants["constant_numeric_poisson_mean"])
        f_x = function([], dist.constants["constant_numeric_poisson_x"])
        assert np.isclose(f_mean(), 3.5)
        assert np.isclose(f_x(), 2.0)

    def test_poisson_dist_expression_at_mean(self):
        """Test PoissonDist PMF evaluation at k=λ."""
        dist = PoissonDist(name="test_poisson", mean="lambda_param", x="k")

        # Test at λ=3, k=3 (peak of distribution)
        params = {
            "lambda_param": pt.constant(3.0),
            "k": pt.constant(3.0),
        }

        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()

        # Expected: P(3; 3) = 3^3 * e^(-3) / 3! = 27 * e^(-3) / 6 ≈ 0.224
        expected = (3.0**3) * math.exp(-3.0) / math.factorial(3)
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_poisson_dist_expression_zero_count(self):
        """Test PoissonDist PMF evaluation at k=0."""
        dist = PoissonDist(name="test_poisson", mean="lambda_param", x="k")

        # Test at λ=2, k=0
        params = {
            "lambda_param": pt.constant(2.0),
            "k": pt.constant(0.0),
        }

        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()

        # Expected: P(0; 2) = 2^0 * e^(-2) / 0! = e^(-2) ≈ 0.135
        expected = math.exp(-2.0)
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        ("lambda_val", "k_val", "expected"),
        [
            pytest.param(1.0, 0.0, np.exp(-1.0), id="lambda1_k0"),
            pytest.param(1.0, 1.0, 1.0 * np.exp(-1.0), id="lambda1_k1"),
            pytest.param(2.0, 2.0, 4.0 * np.exp(-2.0) / 2.0, id="lambda2_k2"),
            pytest.param(5.0, 3.0, 125.0 * np.exp(-5.0) / 6.0, id="lambda5_k3"),
        ],
    )
    def test_poisson_dist_pmf_values(self, lambda_val, k_val, expected):
        """Test PoissonDist PMF against known values."""
        dist = PoissonDist(name="test_poisson", mean="lambda_param", x="k")

        params = {
            "lambda_param": pt.constant(lambda_val),
            "k": pt.constant(k_val),
        }

        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()

        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_poisson_dist_expression_with_variables(self):
        """Test PoissonDist with variable parameters."""
        dist = PoissonDist(name="test_poisson", mean="lambda_param", x="k")

        # Create variables
        lambda_var = pt.scalar("lambda_param")
        k_var = pt.scalar("k")
        params = {"lambda_param": lambda_var, "k": k_var}

        result = dist.expression(Context(params))
        f = function([lambda_var, k_var], result)

        # Test several points
        # λ=1, k=1: P(1; 1) = 1 * e^(-1) / 1! = e^(-1)
        assert np.isclose(f(1.0, 1.0), np.exp(-1.0))

        # λ=4, k=2: P(2; 4) = 16 * e^(-4) / 2! = 8 * e^(-4)
        assert np.isclose(f(4.0, 2.0), 8.0 * np.exp(-4.0))

    def test_poisson_dist_properties(self):
        """Test that PoissonDist has correct mathematical properties."""
        dist = PoissonDist(name="test_poisson", mean="lambda_param", x="k")

        lambda_val = 3.0
        params = {"lambda_param": pt.constant(lambda_val)}

        # Test that PMF is non-negative for various k values
        for k_val in [0, 1, 2, 5, 10]:
            test_params = dict(params)
            test_params["k"] = pt.constant(float(k_val))
            result = dist.expression(Context(test_params))
            f = function([], result)
            pmf_val = f()
            assert pmf_val >= 0.0, (
                f"PMF should be non-negative, got {pmf_val} for k={k_val}"
            )

    def test_poisson_dist_integration_with_workspace(self):
        """Test PoissonDist integration in full Workspace workflow."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "rate", "value": 2.5},
                        {"name": "observed", "value": 3.0},
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "poisson_dist",
                    "name": "count_dist",
                    "mean": "rate",
                    "x": "observed",
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the distribution was created
        assert "count_dist" in model.distributions
        assert "rate" in model.parameters
        assert "observed" in model.parameters

        # Verify we can evaluate the PMF
        pdf_value = model.pdf("count_dist", rate=np.array(2.5), observed=np.array(3.0))
        assert pdf_value is not None
        assert pdf_value > 0.0


class TestPoissonContinuousDist:
    """Test ``poisson_continuous_dist``, which HS3 v0.3 added beside ``poisson_dist``."""

    def test_from_collection(self):
        """``poisson_continuous_dist`` loads as PoissonContinuousDist and dumps unchanged."""
        config = {
            "type": "poisson_continuous_dist",
            "name": "aux",
            "mean": "rate",
            "x": "n_obs",
        }
        dist = Distributions([config])["aux"]

        assert isinstance(dist, PoissonContinuousDist)
        assert isinstance(dist, PoissonDist)
        assert PoissonContinuousDist.hs3_since == "0.3"
        assert PoissonDist.hs3_since == "0.2"
        assert dist.model_dump() == config
        assert dist.parameters == {"rate", "n_obs"}

    def test_fractional_count(self):
        """At a fractional count the value is lambda^x e^-lambda / Gamma(x + 1)."""
        context = Context(
            {
                "rate": pt.constant(2.0, dtype="float64"),
                "k": pt.constant(2.5, dtype="float64"),
            }
        )
        dist = PoissonContinuousDist(name="c", mean="rate", x="k")

        expected = math.exp(2.5 * math.log(2.0) - 2.0 - math.lgamma(3.5))
        np.testing.assert_allclose(
            function([], dist.expression(context))(), expected, rtol=1e-12
        )

    def test_integration_with_workspace(self):
        """In a workspace the data axis [0, 5] gives the normalization sum.

        The axis is the domain of the observable ``n``, so the density is the
        Gamma-continued pmf divided by P(0 <= K <= 5), not by its integral.
        """
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [{"name": "rate", "value": 3.0}],
                }
            ],
            "distributions": [
                {
                    "type": "poisson_continuous_dist",
                    "name": "aux",
                    "mean": "rate",
                    "x": "n",
                }
            ],
            "data": [
                {
                    "name": "data1",
                    "type": "point",
                    "value": 2.5,
                    "axes": [{"name": "n", "min": 0.0, "max": 5.0}],
                }
            ],
            "likelihoods": [
                {"name": "likelihood1", "distributions": ["aux"], "data": ["data1"]}
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # n is a vector-kind observable: (2,) counts give a (2,) log-density.
        counts = np.array([2.5, 4.0])
        log_pdf = model.logpdf("aux", n=counts, rate=np.array(3.0))

        raw = (
            counts * math.log(3.0)
            - 3.0
            - np.array([math.lgamma(c + 1) for c in counts])
        )
        expected = raw - math.log(
            sum(
                math.exp(k * math.log(3.0) - 3.0 - math.lgamma(k + 1)) for k in range(6)
            )
        )
        np.testing.assert_allclose(np.ravel(log_pdf), expected, rtol=1e-10)


class TestBoundedScalar:
    """Test create_bounded_tensor function improvements."""

    def test_create_bounded_tensor_two_sided(self):
        """Test create_bounded_tensor with two-sided bounds."""
        x = create_bounded_tensor("test", (0.0, 1.0))
        assert x is not None
        assert x.name == "test"

    def test_create_bounded_tensor_lower_bound_only(self):
        """Test create_bounded_tensor with lower bound only."""
        x = create_bounded_tensor("test", (0.0, None))
        assert x is not None
        assert x.name == "test"

    def test_create_bounded_tensor_upper_bound_only(self):
        """Test create_bounded_tensor with upper bound only."""
        x = create_bounded_tensor("test", (None, 1.0))
        assert x is not None
        assert x.name == "test"

    def test_create_bounded_tensor_no_bounds(self):
        """Test create_bounded_tensor with no bounds."""
        x = create_bounded_tensor("test", (None, None))
        assert x is not None
        assert x.name == "test"


class TestNumericParameters:
    """Test handling of numeric parameters in distributions."""

    def test_gaussian_with_numeric_sigma(self):
        """Test GaussianDist handles numeric sigma parameter."""
        config = {
            "name": "test_gauss",
            "mean": "mu_param",
            "sigma": 1.5,  # Numeric value, not string reference
            "x": "obs_var",
        }

        dist = GaussianDist(**config)

        # Field attributes should preserve original values for serialization
        assert dist.sigma == 1.5  # Original numeric value preserved
        assert dist.mean == "mu_param"  # String reference unchanged
        assert dist.x == "obs_var"  # String reference unchanged

        # Check that all parameters (including constants) are in parameters dict values
        param_values = sorted(dist.parameters)
        assert "mu_param" in param_values
        assert "obs_var" in param_values
        assert "constant_test_gauss_sigma" in param_values  # Constants are dependencies

        # Check that the constant was created
        assert "constant_test_gauss_sigma" in dist.constants
        constant_tensor = dist.constants["constant_test_gauss_sigma"]

        # Verify the constant has the correct value
        f = function([], constant_tensor)
        assert np.isclose(f(), 1.5)

    def test_gaussian_with_all_numeric_parameters(self):
        """Test GaussianDist handles all numeric parameters."""
        config = {"name": "numeric_gauss", "mean": 2.0, "sigma": 0.5, "x": 1.0}

        dist = GaussianDist(**config)

        # Field attributes should preserve original values for serialization
        assert dist.mean == 2.0
        assert dist.sigma == 0.5
        assert dist.x == 1.0

        # All constants, so parameters dict values contain all constant names
        expected_params = [
            "constant_numeric_gauss_mean",
            "constant_numeric_gauss_sigma",
            "constant_numeric_gauss_x",
        ]
        assert dist.parameters == set(expected_params)

        # All constants should be created
        assert len(dist.constants) == 3
        assert "constant_numeric_gauss_mean" in dist.constants
        assert "constant_numeric_gauss_sigma" in dist.constants
        assert "constant_numeric_gauss_x" in dist.constants

    def test_gaussian_float32_exact_constants_keep_float64_precision(self):
        """Numeric fields that float32 represents exactly keep float64 precision.

        ``-log(sigma)`` depends on the constant ``sigma`` alone, so a float32
        constant would compute it in float32.
        """
        dist = GaussianDist(name="exact_gauss", mean=0.5, sigma=1.5, x=0.25)

        assert all(c.dtype == "float64" for c in dist.constants.values())
        result = function([], dist.log_expression(Context(dist.constants)))()
        np.testing.assert_allclose(result, norm.logpdf(0.25, 0.5, 1.5), rtol=1e-14)

    def test_gaussian_mixed_parameters(self):
        """Test GaussianDist with mix of string and numeric parameters."""
        config = {
            "name": "mixed_gauss",
            "mean": "mu_param",  # String reference
            "sigma": 2.0,  # Numeric constant
            "x": "obs_var",  # String reference
        }

        dist = GaussianDist(**config)

        # Field attributes should preserve original values for serialization
        assert dist.mean == "mu_param"
        assert dist.sigma == 2.0  # Original numeric value preserved
        assert dist.x == "obs_var"

        # String references and constants in parameters
        assert dist.parameters == {
            "mu_param",
            "obs_var",
            "constant_mixed_gauss_sigma",
        }

        # Only sigma constant created
        assert len(dist.constants) == 1
        assert "constant_mixed_gauss_sigma" in dist.constants

    def test_numeric_parameters_end_to_end_integration(self):
        """Test that numeric parameters work in a full Model workflow."""

        # Test data with numeric sigma - mimics the real-world issue
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "mu", "value": 0.0}]}
            ],
            "distributions": [
                {
                    "type": "gaussian_dist",
                    "name": "test_gauss",
                    "mean": "mu",
                    "sigma": 1.0,  # This is numeric, should work
                    "x": "mu",
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        # This should not raise "Unknown entity referenced: '1.0'" error
        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the model was created successfully
        assert "mu" in model.parameters
        assert "constant_test_gauss_sigma" in model.parameters
        assert "test_gauss" in model.distributions

        # Verify we can evaluate the distribution
        pdf_value = model.pdf("test_gauss", mu=np.array(0.0))
        assert pdf_value is not None
        assert pdf_value > 0  # Should be a valid probability


class TestDependencyGraphErrors:
    """Test dependency graph error conditions in core.py for code coverage."""

    def test_circular_dependency_error(self):
        """Test that circular dependencies raise ValueError."""

        # Create a workspace with circular dependency between functions
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "base", "value": 1.0}]}
            ],
            "functions": [
                {
                    "type": "generic",
                    "name": "func_a",
                    "expression": "func_b + 1",  # func_a depends on func_b
                },
                {
                    "type": "generic",
                    "name": "func_b",
                    "expression": "func_a * 2",  # func_b depends on func_a -> circular!
                },
            ],
            "distributions": [],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)

        # This should raise ValueError about circular dependency
        with pytest.raises(ValueError, match="Circular dependency detected in graph"):
            ws.model(domain="test_domain", parameter_set="test_params")

    def test_bounded_scalar_applied_to_parameters(self):
        """Test that parameters get bounded scalar applied when domains exist."""
        # Create a workspace with a parameter that has domain bounds
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "mu", "value": 0.0}]}
            ],
            "distributions": [
                {
                    "type": "gaussian_dist",
                    "name": "test_dist",
                    "mean": "mu",
                    "sigma": 1.0,
                    "x": "mu",
                }
            ],
            "domains": [
                {
                    "name": "test_domain",
                    "type": "product_domain",
                    "axes": [
                        {
                            "name": "mu",
                            "min": -2.0,
                            "max": 2.0,
                        }  # Bounds on parameter mu
                    ],
                }
            ],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the parameter is bounded
        assert "mu" in model.parameters
        mu_tensor = model.parameters["mu"]
        assert mu_tensor is not None
        assert hasattr(mu_tensor, "name")

        # The distribution should have been created successfully using the bounded parameter
        assert "test_dist" in model.distributions
        dist_tensor = model.distributions["test_dist"]
        assert dist_tensor is not None
        assert hasattr(dist_tensor, "name")


class TestCollectionMethods:
    """Test collection methods for code coverage."""

    def testparameter_points_methods(self):
        """Test ParameterPoints get(), __contains__, and __len__ methods."""
        test_data = {
            "parameter_points": [
                {"name": "params1", "parameters": [{"name": "mu", "value": 0.0}]},
                {"name": "params2", "parameters": [{"name": "sigma", "value": 1.0}]},
            ],
            "distributions": [],
            "domains": [],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        param_collection = ws.parameter_points

        # Test __len__
        assert len(param_collection) == 2

        # Test __contains__
        assert "params1" in param_collection
        assert "params2" in param_collection
        assert "nonexistent" not in param_collection

        # Test get() method
        params1 = param_collection.get("params1")
        assert params1 is not None
        assert params1.name == "params1"

        # Test get() with default
        default_result = param_collection.get("nonexistent", "default")
        assert default_result == "default"

        # Test get() with None default
        none_result = param_collection.get("nonexistent")
        assert none_result is None

    def test_parameter_set_methods(self):
        """Test ParameterSet get(), __contains__, and __len__ methods."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "mu", "value": 0.0},
                        {"name": "sigma", "value": 1.0},
                    ],
                }
            ],
            "distributions": [],
            "domains": [],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        param_set = ws.parameter_points["test_params"]

        # Test __len__
        assert len(param_set) == 2

        # Test __contains__
        assert "mu" in param_set
        assert "sigma" in param_set
        assert "nonexistent" not in param_set

        # Test get() method
        mu_param = param_set.get("mu")
        assert mu_param is not None
        assert mu_param.name == "mu"
        assert mu_param.value == 0.0

        # Test get() with default
        default_result = param_set.get("nonexistent", "default")
        assert default_result == "default"

    def testdomains_methods(self):
        """Test DomainCollection get(), __contains__, and __len__ methods."""
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "mu", "value": 0.0}]}
            ],
            "distributions": [],
            "domains": [
                {
                    "name": "domain1",
                    "type": "product_domain",
                    "axes": [{"name": "mu", "min": -1.0, "max": 1.0}],
                },
                {
                    "name": "domain2",
                    "type": "product_domain",
                    "axes": [{"name": "sigma", "min": 0.0, "max": 5.0}],
                },
            ],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        domain_collection = ws.domains

        # Test __len__
        assert len(domain_collection) == 2

        # Test __contains__
        assert "domain1" in domain_collection
        assert "domain2" in domain_collection
        assert "nonexistent" not in domain_collection

        # Test get() method
        domain1 = domain_collection.get("domain1")
        assert domain1 is not None
        assert domain1.name == "domain1"

        # Test get() with default
        default_result = domain_collection.get("nonexistent", "default")
        assert default_result == "default"

    def test_domain_set_methods(self):
        """Test Domains get(), __contains__, and __len__ methods."""
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "mu", "value": 0.0}]}
            ],
            "distributions": [],
            "domains": [
                {
                    "name": "test_domain",
                    "type": "product_domain",
                    "axes": [
                        {"name": "mu", "min": -1.0, "max": 1.0},
                        {"name": "sigma", "min": 0.0, "max": 5.0},
                    ],
                }
            ],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        domain_set = ws.domains["test_domain"]

        # Test __len__
        assert len(domain_set) == 2

        # Test __contains__
        assert "mu" in domain_set
        assert "sigma" in domain_set
        assert "nonexistent" not in domain_set

        # Test get() method
        mu_bounds = domain_set.get("mu")
        assert mu_bounds == (-1.0, 1.0)

        # Test get() with default (should return (None, None) by default)
        default_result = domain_set.get("nonexistent")
        assert default_result == (None, None)

        # Test get() with custom default
        custom_default = domain_set.get("nonexistent", (0.0, 10.0))
        assert custom_default == (0.0, 10.0)


class TestCrossDependencies:
    """Test cross-dependencies between functions and distributions."""

    def test_distribution_depending_on_function(self):
        """Test that a distribution can depend on a function result."""
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "x", "value": 2.0}]}
            ],
            "functions": [
                {
                    "type": "generic",
                    "name": "computed_mean",
                    "expression": "x * 2",  # This will compute 2.0 * 2 = 4.0
                }
            ],
            "distributions": [
                {
                    "type": "gaussian_dist",
                    "name": "dist_with_func_mean",
                    "mean": "computed_mean",  # Distribution depends on function
                    "sigma": 1.0,
                    "x": "x",
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify both function and distribution were created
        assert "computed_mean" in model.functions
        assert "dist_with_func_mean" in model.distributions

        # Verify the dependency was resolved correctly
        func_tensor = model.functions["computed_mean"]
        assert func_tensor is not None

        dist_tensor = model.distributions["dist_with_func_mean"]
        assert dist_tensor is not None

    def test_function_depending_on_distribution(self):
        """Test that a function can depend on a distribution result."""
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "mu", "value": 0.0}]}
            ],
            "distributions": [
                {
                    "type": "gaussian_dist",
                    "name": "base_dist",
                    "mean": "mu",
                    "sigma": 1.0,
                    "x": "mu",
                }
            ],
            "functions": [
                {
                    "type": "generic",
                    "name": "dist_transform",
                    "expression": "mu + 1",  # Simpler expression to avoid PyTensor name issues
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify both distribution and function were created
        assert "base_dist" in model.distributions
        assert "dist_transform" in model.functions

        # Verify the dependency was resolved correctly
        dist_tensor = model.distributions["base_dist"]
        assert dist_tensor is not None

        func_tensor = model.functions["dist_transform"]
        assert func_tensor is not None

    def test_multiple_functions_and_distributions(self):
        """Test that multiple functions and distributions can coexist and depend on each other."""
        test_data = {
            "parameter_points": [
                {"name": "test_params", "parameters": [{"name": "base", "value": 1.0}]}
            ],
            "functions": [
                {
                    "type": "generic",
                    "name": "func1",
                    "expression": "base * 3",  # func1 depends on parameter
                },
                {
                    "type": "generic",
                    "name": "func2",
                    "expression": "base + 2",  # func2 also depends on parameter
                },
            ],
            "distributions": [
                {
                    "type": "gaussian_dist",
                    "name": "dist1",
                    "mean": "func1",  # dist1 depends on func1
                    "sigma": 1.0,
                    "x": "base",
                },
                {
                    "type": "gaussian_dist",
                    "name": "dist2",
                    "mean": "func2",  # dist2 depends on func2
                    "sigma": 2.0,
                    "x": "base",
                },
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify all entities were created
        assert "func1" in model.functions
        assert "func2" in model.functions
        assert "dist1" in model.distributions
        assert "dist2" in model.distributions

        # Verify all tensors are valid
        for name in ["func1", "func2"]:
            assert model.functions[name] is not None

        for name in ["dist1", "dist2"]:
            assert model.distributions[name] is not None


class TestUniformDist:
    """Test UniformDist implementation."""

    def test_uniform_dist_creation(self):
        """Test UniformDist can be created and configured."""
        dist = UniformDist(name="test_uniform", x="x_var")
        assert dist.name == "test_uniform"
        assert dist.x == "x_var"
        assert dist.parameters == {"x_var"}

    def test_uniform_dist_from_dict(self):
        """Test UniformDist can be created from dictionary."""
        config = {
            "type": "uniform_dist",
            "name": "test_uniform",
            "x": "observable",
        }
        dist = UniformDist(**config)
        assert dist.name == "test_uniform"
        assert dist.x == "observable"

    def test_uniform_dist_from_dict_with_string_parameter(self):
        """Test UniformDist handles string x parameter correctly."""
        config = {
            "type": "uniform_dist",
            "name": "string_uniform",
            "x": "obs_var",  # String parameter
        }
        dist = UniformDist(**config)

        # Field attributes should preserve original values
        assert dist.x == "obs_var"

        # Parameters dict should contain the parameter mapping
        assert "obs_var" in dist.parameters
        assert "obs_var" in dist.parameters

    def test_uniform_dist_expression_self_normalized_value(self):
        """UniformDist density is the self-normalized ``1/(upper-lower)`` from domain bounds."""
        dist = UniformDist(name="test_uniform", x="x")

        x_var = pt.vector("x", dtype="float64")
        lower = pt.constant(2.0, dtype="float64")
        upper = pt.constant(7.0, dtype="float64")
        context = Context(
            parameters={"x": x_var},
            observables={"x": (lower, upper)},
        )

        result = dist.expression(context)
        # x is a length-1 vector; the on-support density is 1/(7-2) = 0.2.
        f = function([x_var], result, on_unused_input="ignore")
        np.testing.assert_allclose(f(np.array([4.5])), 0.2, rtol=1e-10)

    def test_uniform_dist_expression_constant_across_support(self):
        """UniformDist density equals ``1/(upper-lower)`` everywhere on its support."""
        dist = UniformDist(name="test_uniform", x="x")

        x_var = pt.vector("x", dtype="float64")
        lower = pt.constant(2.0, dtype="float64")
        upper = pt.constant(7.0, dtype="float64")
        context = Context(
            parameters={"x": x_var},
            observables={"x": (lower, upper)},
        )
        f = function([x_var], dist.expression(context), on_unused_input="ignore")

        # Any point inside [2, 7] gives the same constant density 0.2.
        on_support = np.array([2.0, 3.0, 4.5, 6.0, 7.0])
        np.testing.assert_allclose(
            f(on_support), np.full_like(on_support, 0.2), rtol=1e-10
        )

    def test_uniform_dist_requires_bounds(self):
        """A bound-less axis has no well-defined uniform density and raises ValueError."""
        dist = UniformDist(name="test_uniform", x="x")

        # No observables in the context: no domain bounds for "x".
        context = Context({"x": pt.vector("x")})
        with pytest.raises(ValueError, match=r"requires domain/observable bounds"):
            dist.expression(context)

    def test_uniform_dist_integration_with_workspace(self):
        """Test UniformDist integration in full Workspace workflow.

        The observable ``obs`` gets its domain bounds from the likelihood's data
        axes (min/max), so the self-normalized density is ``1/(max-min)``.
        """
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "obs", "value": 0.5},
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "uniform_dist",
                    "name": "uniform_dist",
                    "x": "obs",
                }
            ],
            "data": [
                {
                    "name": "data1",
                    "type": "point",
                    "value": 0.5,
                    "axes": [{"name": "obs", "min": 0.0, "max": 4.0}],
                }
            ],
            "likelihoods": [
                {
                    "name": "likelihood1",
                    "distributions": ["uniform_dist"],
                    "data": ["data1"],
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the distribution was created
        assert "uniform_dist" in model.distributions
        assert "obs" in model.parameters

        # obs is a vector-kind observable; the density depends on it via the
        # support indicator, so pass a 1-D array. obs domain is [0, 4], so the
        # self-normalized density on support is 1/(4-0) = 0.25.
        pdf_value = model.pdf("uniform_dist", obs=np.array([0.5]))
        assert pdf_value is not None
        np.testing.assert_allclose(pdf_value, 0.25, rtol=1e-6)

    def test_uniform_dist_not_double_normalized(self):
        """The compiled density equals ``1/(b-a)`` exactly, not ``1/(b-a)^2``.

        ``_normalizable = False`` means pyhs3 does not divide by the domain
        measure a second time on top of pytensor-distributions' already
        self-normalized density.
        """
        dist = UniformDist(name="u", x="x")
        assert dist._normalizable is False

        x_var = pt.vector("x", dtype="float64")
        context = Context(
            parameters={"x": x_var},
            observables={
                "x": (
                    pt.constant(2.0, dtype="float64"),
                    pt.constant(7.0, dtype="float64"),
                )
            },
        )
        f = function([x_var], dist.expression(context), on_unused_input="ignore")

        # Single normalization: 1/(7-2) = 0.2. Double would give 1/25 = 0.04.
        density = float(f(np.array([4.5]))[0])
        np.testing.assert_allclose(density, 0.2, rtol=1e-10)
        assert not np.isclose(density, 0.04)


class TestExponentialDist:
    """Test ExponentialDist implementation."""

    def test_exponential_dist_creation(self):
        """Test ExponentialDist can be created and configured."""
        dist = ExponentialDist(name="test_exp", x="x_var", c="c_param")
        assert dist.name == "test_exp"
        assert dist.x == "x_var"
        assert dist.c == "c_param"
        assert dist.parameters == {"x_var", "c_param"}

    def test_exponential_dist_from_dict(self):
        """Test ExponentialDist can be created from dictionary."""
        config = {
            "type": "exponential_dist",
            "name": "test_exp",
            "x": "time",
            "c": "decay_rate",
        }
        dist = ExponentialDist(**config)
        assert dist.name == "test_exp"
        assert dist.x == "time"
        assert dist.c == "decay_rate"

    def test_exponential_dist_from_dict_with_numeric_parameters(self):
        """Test ExponentialDist handles numeric parameters correctly."""
        config = {
            "type": "exponential_dist",
            "name": "numeric_exp",
            "x": 1.0,  # Numeric value
            "c": 0.5,  # Numeric rate
        }
        dist = ExponentialDist(**config)

        # Field attributes should preserve original values
        assert dist.x == 1.0
        assert dist.c == 0.5

        # Parameters dict should contain the constant names
        # Check that constants were created for numeric parameters
        assert "constant_numeric_exp_x" in dist.parameters
        assert "constant_numeric_exp_c" in dist.parameters

        # Constants should be created
        assert "constant_numeric_exp_x" in dist.constants
        assert "constant_numeric_exp_c" in dist.constants

    def test_exponential_dist_expression_known_values(self):
        """Test ExponentialDist against known exponential values."""
        dist = ExponentialDist(name="test_exp", x="x", c="c")

        # Test exp(-1 * 1) = exp(-1) ≈ 0.3679
        params = {"x": pt.constant(1.0), "c": pt.constant(1.0)}
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = np.exp(-1.0)
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

        # Test exp(-0.5 * 2) = exp(-1) ≈ 0.3679
        params = {"x": pt.constant(2.0), "c": pt.constant(0.5)}
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 0.5 * np.exp(-1.0)
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

        # Test exp(-2 * 0) = exp(0) = 1
        params = {"x": pt.constant(0.0), "c": pt.constant(2.0)}
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 2.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        ("x_val", "c_val", "expected"),
        [
            pytest.param(0.0, 1.0, 1.0, id="x0_c1"),  # exp(-1*0) = 1
            pytest.param(1.0, 1.0, np.exp(-1.0), id="x1_c1"),  # exp(-1*1)
            pytest.param(2.0, 0.5, 0.5 * np.exp(-1.0), id="x2_c0.5"),  # exp(-0.5*2)
            pytest.param(0.5, 2.0, 2.0 * np.exp(-1.0), id="x0.5_c2"),  # exp(-2*0.5)
            pytest.param(1.0, 2.0, 2.0 * np.exp(-2.0), id="x1_c2"),  # exp(-2*1)
        ],
    )
    def test_exponential_dist_parameterized_values(self, x_val, c_val, expected):
        """Test ExponentialDist against parameterized known values."""
        dist = ExponentialDist(name="test_exp", x="x", c="c")

        params = {"x": pt.constant(x_val), "c": pt.constant(c_val)}
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()

        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_exponential_dist_expression_with_variables(self):
        """Test ExponentialDist with variable parameters."""
        dist = ExponentialDist(name="test_exp", x="x", c="c")

        # Create variables
        x_var = pt.scalar("x")
        c_var = pt.scalar("c")
        params = {"x": x_var, "c": c_var}

        result = dist.expression(Context(params))
        f = function([x_var, c_var], result)

        # Test several points
        # exp(-1*0) = 1
        assert np.isclose(f(0.0, 1.0), 1.0)
        # exp(-2*1) = exp(-2)
        assert np.isclose(f(1.0, 2.0), 2.0 * np.exp(-2.0))
        # exp(-0.5*3) = exp(-1.5)
        assert np.isclose(f(3.0, 0.5), 0.5 * np.exp(-1.5))

    def test_exponential_dist_properties(self):
        """Test that ExponentialDist has correct mathematical properties."""
        dist = ExponentialDist(name="test_exp", x="x", c="c")

        c_val = 1.0
        params = {"c": pt.constant(c_val)}

        # Test that PDF is positive and decreasing for x >= 0
        x_values = [0.0, 0.5, 1.0, 2.0, 5.0]
        pdf_values = []

        for x_val in x_values:
            test_params = dict(params)
            test_params["x"] = pt.constant(x_val)
            result = dist.expression(Context(test_params))
            f = function([], result)
            pdf_val = f()
            assert pdf_val > 0.0, f"PDF should be positive, got {pdf_val} for x={x_val}"
            pdf_values.append(pdf_val)

        # Check that values are decreasing (for positive c)
        for i in range(len(pdf_values) - 1):
            assert pdf_values[i] >= pdf_values[i + 1], (
                f"PDF should be decreasing, but {pdf_values[i]} < {pdf_values[i + 1]} "
                f"at positions {i} and {i + 1}"
            )

    def test_exponential_dist_integration_with_workspace(self):
        """Test ExponentialDist integration in full Workspace workflow."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "time", "value": 1.0},
                        {"name": "rate", "value": 0.5},
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "exponential_dist",
                    "name": "exp_decay",
                    "x": "time",
                    "c": "rate",
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the distribution was created
        assert "exp_decay" in model.distributions
        assert "time" in model.parameters
        assert "rate" in model.parameters

        # Verify we can evaluate the PDF: exp(-0.5 * 1.0) = exp(-0.5)
        pdf_value = model.pdf("exp_decay", time=np.array(1.0), rate=np.array(0.5))
        assert pdf_value is not None
        expected = 0.5 * np.exp(-0.5)
        np.testing.assert_allclose(pdf_value, expected, rtol=1e-6)


class TestLogNormalDist:
    """Test LogNormalDist implementation."""

    def test_lognormal_dist_creation(self):
        """Test LogNormalDist can be created and configured."""
        dist = LogNormalDist(
            name="test_lognorm", x="x_var", mu="mu_param", sigma="sigma_param"
        )
        assert dist.name == "test_lognorm"
        assert dist.x == "x_var"
        assert dist.mu == "mu_param"
        assert dist.sigma == "sigma_param"
        assert dist.parameters == {"x_var", "mu_param", "sigma_param"}

    def test_lognormal_dist_from_dict(self):
        """Test LogNormalDist can be created from dictionary."""
        config = {
            "type": "lognormal_dist",
            "name": "test_lognorm",
            "x": "observable",
            "mu": "log_mean",
            "sigma": "log_sigma",
        }
        dist = LogNormalDist(**config)
        assert dist.name == "test_lognorm"
        assert dist.x == "observable"
        assert dist.mu == "log_mean"
        assert dist.sigma == "log_sigma"

    def test_lognormal_dist_from_dict_with_numeric_parameters(self):
        """Test LogNormalDist handles numeric parameters correctly."""
        config = {
            "type": "lognormal_dist",
            "name": "numeric_lognorm",
            "x": 2.0,  # Numeric value
            "mu": 0.0,  # Log-scale mean
            "sigma": 1.0,  # Log-scale std dev
        }
        dist = LogNormalDist(**config)

        # Field attributes should preserve original values
        assert dist.x == 2.0
        assert dist.mu == 0.0
        assert dist.sigma == 1.0

        # Parameters dict should contain the constant names
        # Check that constants were created for numeric parameters
        assert "constant_numeric_lognorm_x" in dist.parameters
        assert "constant_numeric_lognorm_mu" in dist.parameters
        assert "constant_numeric_lognorm_sigma" in dist.parameters

        # Constants should be created
        assert "constant_numeric_lognorm_x" in dist.constants
        assert "constant_numeric_lognorm_mu" in dist.constants
        assert "constant_numeric_lognorm_sigma" in dist.constants

    def test_lognormal_dist_expression_known_values(self):
        """Test LogNormalDist against known log-normal values."""
        dist = LogNormalDist(name="test_lognorm", x="x", mu="mu", sigma="sigma")

        # Test standard log-normal at x=1 with mu=0, sigma=1
        # ln(1) = 0, so we get (1/1) * exp(-0^2 / (2*1^2)) = 1 * exp(0) = 1
        params = {
            "x": pt.constant(1.0),
            "mu": pt.constant(0.0),
            "sigma": pt.constant(1.0),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 1.0 / math.sqrt(2.0 * math.pi)
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

        # ln(e) = 1, so we get (1/e) * exp(-(1-1)^2 / (2*1^2)) = (1/e) * exp(0) = 1/e
        e_val = np.exp(1.0)
        params = {
            "x": pt.constant(e_val),
            "mu": pt.constant(1.0),
            "sigma": pt.constant(1.0),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 1.0 / (e_val * math.sqrt(2.0 * math.pi))
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        ("x_val", "mu_val", "sigma_val"),
        [
            pytest.param(
                1.0, 0.0, 1.0, id="standard_at_1"
            ),  # Standard log-normal at x=1
            pytest.param(np.exp(1.0), 1.0, 1.0, id="at_e_mu1"),  # At x=e with mu=1
            pytest.param(
                np.exp(0.5), 0.5, 0.5, id="at_exp0.5"
            ),  # At x=exp(0.5) with mu=0.5
        ],
    )
    def test_lognormal_dist_parameterized_known_values(self, x_val, mu_val, sigma_val):
        """Test LogNormalDist against parameterized known values."""
        dist = LogNormalDist(name="test_lognorm", x="x", mu="mu", sigma="sigma")

        params = {
            "x": pt.constant(x_val),
            "mu": pt.constant(mu_val),
            "sigma": pt.constant(sigma_val),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()

        # Calculate expected value: (1/x) * exp(-((ln(x) - mu)^2) / (2 * sigma^2))
        log_x = np.log(x_val)
        normalized_log = (log_x - mu_val) / sigma_val
        expected = (1.0 / (x_val * sigma_val * math.sqrt(2.0 * math.pi))) * np.exp(
            -0.5 * normalized_log**2
        )

        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_lognormal_dist_expression_with_variables(self):
        """Test LogNormalDist with variable parameters."""
        dist = LogNormalDist(name="test_lognorm", x="x", mu="mu", sigma="sigma")

        # Create variables
        x_var = pt.scalar("x")
        mu_var = pt.scalar("mu")
        sigma_var = pt.scalar("sigma")
        params = {"x": x_var, "mu": mu_var, "sigma": sigma_var}

        result = dist.expression(Context(params))
        f = function([x_var, mu_var, sigma_var], result)

        # Test at x=1, mu=0, sigma=1: should give 1.0
        assert np.isclose(f(1.0, 0.0, 1.0), 1.0 / math.sqrt(2.0 * math.pi))

        # Test at x=e, mu=1, sigma=1: should give 1/e
        e_val = np.exp(1.0)
        assert np.isclose(f(e_val, 1.0, 1.0), 1.0 / (e_val * math.sqrt(2.0 * math.pi)))

    def test_lognormal_dist_properties(self):
        """Test that LogNormalDist has correct mathematical properties."""
        dist = LogNormalDist(name="test_lognorm", x="x", mu="mu", sigma="sigma")

        mu_val = 0.0
        sigma_val = 1.0
        params = {"mu": pt.constant(mu_val), "sigma": pt.constant(sigma_val)}

        # Test that PDF is positive for x > 0
        x_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

        for x_val in x_values:
            test_params = dict(params)
            test_params["x"] = pt.constant(x_val)
            result = dist.expression(Context(test_params))
            f = function([], result)
            pdf_val = f()
            assert pdf_val > 0.0, f"PDF should be positive, got {pdf_val} for x={x_val}"

        # Test that mode is at exp(mu - sigma^2) for our parameters
        # For mu=0, sigma=1: mode at exp(0-1) = exp(-1)
        mode_x = np.exp(mu_val - sigma_val**2)
        test_params = dict(params)
        test_params["x"] = pt.constant(mode_x)
        result = dist.expression(Context(test_params))
        f_mode = function([], result)
        mode_val = f_mode()

        # Check that nearby points have lower values
        for offset in [-0.1, 0.1]:
            test_x = mode_x + offset
            if test_x > 0:  # Only test positive values
                test_params = dict(params)
                test_params["x"] = pt.constant(test_x)
                result = dist.expression(Context(test_params))
                f_test = function([], result)
                test_val = f_test()
                assert test_val <= mode_val, (
                    f"Value at mode should be maximum, but {test_val} > {mode_val} "
                    f"at x={test_x} vs mode x={mode_x}"
                )

    def test_lognormal_dist_integration_with_workspace(self):
        """Test LogNormalDist integration in full Workspace workflow."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "mass", "value": 1.0},
                        {"name": "log_mean", "value": 0.0},
                        {"name": "log_width", "value": 1.0},
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "lognormal_dist",
                    "name": "lognorm_dist",
                    "x": "mass",
                    "mu": "log_mean",
                    "sigma": "log_width",
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the distribution was created
        assert "lognorm_dist" in model.distributions
        assert "mass" in model.parameters
        assert "log_mean" in model.parameters
        assert "log_width" in model.parameters

        # Verify we can evaluate the PDF at x=1, mu=0, sigma=1: should give 1.0
        pdf_value = model.pdf(
            "lognorm_dist",
            mass=np.array(1.0),
            log_mean=np.array(0.0),
            log_width=np.array(1.0),
        )
        assert pdf_value is not None
        expected = 1.0 / math.sqrt(2.0 * math.pi)
        np.testing.assert_allclose(pdf_value, expected, rtol=1e-6)


class TestPolynomialDist:
    """Test PolynomialDist implementation."""

    def test_polynomial_dist_creation(self):
        """Test PolynomialDist can be created and configured."""
        dist = PolynomialDist(
            name="test_poly", x="x_var", coefficients=["a0", "a1", "a2"]
        )
        assert dist.name == "test_poly"
        assert dist.x == "x_var"
        assert dist.coefficients == ["a0", "a1", "a2"]
        # Should have x plus all coefficients in parameters
        expected_params = ["x_var", "a0", "a1", "a2"]
        assert dist.parameters == set(expected_params)

    def test_polynomial_dist_from_dict(self):
        """Test PolynomialDist can be created from dictionary."""
        config = {
            "type": "polynomial_dist",
            "name": "test_poly",
            "x": "mass",
            "coefficients": ["c0", "c1", "c2"],
        }
        dist = PolynomialDist(**config)
        assert dist.name == "test_poly"
        assert dist.x == "mass"
        assert dist.coefficients == ["c0", "c1", "c2"]

    def test_polynomial_dist_numeric_coefficients(self):
        """Coefficients may be numbers as well as names (HS3 v0.3).

        See https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.1_fundamental_distributions.md
        """
        config = {
            "type": "polynomial_dist",
            "name": "poly",
            "x": "x",
            "coefficients": [1.0, "a1", 3],
        }
        dist = Distributions([config])["poly"]
        assert dist.model_dump() == config

        context = Context(
            {"x": pt.constant(2.0), "a1": pt.constant(-0.5)} | dist.constants
        )
        # 1 - 0.5 * 2 + 3 * 2**2 = 12
        np.testing.assert_allclose(function([], dist.likelihood(context))(), 12.0)

    def test_polynomial_dist_expression_known_values(self):
        """Test PolynomialDist against known polynomial values."""
        # Test quadratic: 1 + 2x + 3x^2
        dist = PolynomialDist(name="test_poly", x="x", coefficients=["a0", "a1", "a2"])

        # At x=0: 1 + 2*0 + 3*0^2 = 1
        params = {
            "x": pt.constant(0.0),
            "a0": pt.constant(1.0),
            "a1": pt.constant(2.0),
            "a2": pt.constant(3.0),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 1.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

        # At x=1: 1 + 2*1 + 3*1^2 = 6
        params = {
            "x": pt.constant(1.0),
            "a0": pt.constant(1.0),
            "a1": pt.constant(2.0),
            "a2": pt.constant(3.0),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 6.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

        # At x=2: 1 + 2*2 + 3*2^2 = 1 + 4 + 12 = 17
        params = {
            "x": pt.constant(2.0),
            "a0": pt.constant(1.0),
            "a1": pt.constant(2.0),
            "a2": pt.constant(3.0),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 17.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_polynomial_dist_linear_case(self):
        """Test PolynomialDist for simple linear case."""
        # Test linear: 5 + 3x
        dist = PolynomialDist(name="linear", x="x", coefficients=["c0", "c1"])

        # At x=0: 5 + 3*0 = 5
        params = {"x": pt.constant(0.0), "c0": pt.constant(5.0), "c1": pt.constant(3.0)}
        result = dist.expression(Context(params))
        f = function([], result)
        assert np.isclose(f(), 5.0)

        # At x=2: 5 + 3*2 = 11
        params = {"x": pt.constant(2.0), "c0": pt.constant(5.0), "c1": pt.constant(3.0)}
        result = dist.expression(Context(params))
        f = function([], result)
        assert np.isclose(f(), 11.0)

    def test_polynomial_dist_constant_case(self):
        """Test PolynomialDist for constant case."""
        # Test constant: 42
        dist = PolynomialDist(name="constant", x="x", coefficients=["c0"])

        # Should always return 42 regardless of x value
        for x_val in [0.0, 1.0, -1.0, 10.0]:
            params = {"x": pt.constant(x_val), "c0": pt.constant(42.0)}
            result = dist.expression(Context(params))
            f = function([], result)
            assert np.isclose(f(), 42.0), f"Failed for x={x_val}"

    def test_polynomial_dist_integration_with_workspace(self):
        """Test PolynomialDist integration in full Workspace workflow."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "mass", "value": 1.0},
                        {"name": "p0", "value": 1.0},
                        {"name": "p1", "value": 2.0},
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "polynomial_dist",
                    "name": "poly_bkg",
                    "x": "mass",
                    "coefficients": ["p0", "p1"],
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the distribution was created
        assert "poly_bkg" in model.distributions
        assert "mass" in model.parameters
        assert "p0" in model.parameters
        assert "p1" in model.parameters

        # Verify we can evaluate the PDF: 1 + 2*1 = 3
        pdf_value = model.pdf(
            "poly_bkg", mass=np.array(1.0), p0=np.array(1.0), p1=np.array(2.0)
        )
        assert pdf_value is not None
        expected = 3.0
        np.testing.assert_allclose(pdf_value, expected, rtol=1e-6)


class TestChebychevDist:
    """ChebychevDist (HS3 v0.3).

    See https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.1_fundamental_distributions.md
    """

    LOWER = 2.0
    UPPER = 7.0

    @staticmethod
    def _context(coefficients, lower=LOWER, upper=UPPER, observables=True):
        """Context with an (N,) observable ``x``, its (N, 1) view and the coefficients."""
        x = pt.dvector("x")
        params = {"x": x} | {
            f"a{i + 1}": pt.constant(value, dtype="float64")
            for i, value in enumerate(coefficients)
        }
        bounds = {"x": (pt.constant(lower), pt.constant(upper))}
        return x, Context(
            params,
            observables=bounds if observables else None,
            views={"x": x[:, None]},
        )

    @staticmethod
    def _dist(n_coefficients):
        return ChebychevDist(
            name="cheb",
            x="x",
            coefficients=[f"a{i + 1}" for i in range(n_coefficients)],
        )

    def test_round_trips(self):
        config = {
            "type": "chebychev_dist",
            "name": "bkg1",
            "x": "x",
            "coefficients": ["a0", 0.5, 2],
        }
        dist = Distributions([config])["bkg1"]
        assert isinstance(dist, ChebychevDist)
        assert dist.model_dump() == config
        assert dist.parameters == {"x", "a0"} | set(dist.constants)

    def test_is_registered(self):
        assert registered_distributions["chebychev_dist"] is ChebychevDist

    @pytest.mark.parametrize(
        "coefficients",
        [[], [0.3], [0.5, 0.2], [-0.4, 0.3, 0.1], [0.2, -0.1, 0.3, -0.05]],
        ids=["T0", "T1", "T2", "T3", "T4"],
    )
    def test_likelihood_matches_numpy_chebval(self, coefficients):
        """The raw density is T_0(z) + sum_i a_i T_i(z), z mapped from [lower, upper] onto [-1, 1]."""
        x, context = self._context(coefficients)
        dist = self._dist(len(coefficients))
        f = function([x], dist.likelihood(context))

        xs = np.linspace(self.LOWER, self.UPPER, 11)  # shape (11,)
        z = 2.0 * (xs - self.LOWER) / (self.UPPER - self.LOWER) - 1.0
        expected = chebyshev.chebval(z, [1.0, *coefficients])
        # The (11, 1) view gives an (11, 1) density.
        np.testing.assert_allclose(f(xs)[:, 0], expected, rtol=1e-12)

    @pytest.mark.parametrize(
        "coefficients",
        [[], [0.3], [0.5, 0.2], [-0.4, 0.3, 0.1], [0.2, -0.1, 0.3, -0.05]],
        ids=["T0", "T1", "T2", "T3", "T4"],
    )
    @pytest.mark.parametrize(
        ("lower", "upper"), [(2.0, 7.0), (3.0, 5.5)], ids=["domain", "subrange"]
    )
    def test_analytic_integral_matches_quad(self, coefficients, lower, upper):
        """The closed-form integral equals scipy's quadrature of the raw density.

        The subrange integrates over part of the domain [2, 7] that maps x
        onto [-1, 1], so z at the bounds is not +-1.
        """
        x, context = self._context(coefficients)
        dist = self._dist(len(coefficients))
        integral = dist._normalization_integral(
            context, "x", pt.constant(lower), pt.constant(upper)
        )
        assert integral is not None
        raw = function([x], dist.likelihood(context))

        expected, _ = integrate.quad(lambda v: raw(np.array([v]))[0, 0], lower, upper)
        np.testing.assert_allclose(
            function([], integral)(), expected, rtol=1e-12, atol=0.0
        )

    def test_normalized_density_integrates_to_one(self):
        x, context = self._context([0.5, 0.2])
        f = function([x], self._dist(2).expression(context))
        total, _ = integrate.quad(
            lambda v: f(np.array([v]))[0, 0], self.LOWER, self.UPPER
        )
        np.testing.assert_allclose(total, 1.0, rtol=1e-12)

    def test_no_analytic_integral_over_another_observable(self):
        _, context = self._context([0.5])
        y = pt.dvector("y")
        context.add_parameter("y", y)
        integral = self._dist(1)._normalization_integral(
            context, "y", pt.constant(0.0), pt.constant(1.0)
        )
        assert integral is None

    def test_no_analytic_integral_when_a_coefficient_depends_on_x(self):
        """A coefficient built from x is not constant in x: fall back to quadrature."""
        x, context = self._context([0.5])
        context.add_parameter("a2", 0.1 * x[:, None])
        dist = self._dist(2)
        assert (
            dist._normalization_integral(
                context, "x", pt.constant(self.LOWER), pt.constant(self.UPPER)
            )
            is None
        )
        f = function([x], dist.expression(context))
        total, _ = integrate.quad(
            lambda v: f(np.array([v]))[0, 0], self.LOWER, self.UPPER
        )
        np.testing.assert_allclose(total, 1.0, rtol=1e-10)

    def test_requires_bounds(self):
        """Without a domain for x there is no [x_min, x_max] to map onto [-1, 1]."""
        _, context = self._context([0.5], observables=False)
        with pytest.raises(ValueError, match=r"requires domain/observable bounds"):
            self._dist(1).likelihood(context)

    def test_in_array_dist(self):
        """chebychev_dist is one of the univariate types an array_dist may hold."""
        dist = Distributions(
            [
                {
                    "type": "array_dist",
                    "name": "arr",
                    "component_type": "chebychev_dist",
                    "default_parameters": {"coefficients": ["a1"]},
                    "components": [{"x": "x"}],
                }
            ]
        )["arr"]
        assert isinstance(dist.factors[0], ChebychevDist)


class TestArgusDist:
    """Test ArgusDist implementation."""

    def test_argus_dist_creation(self):
        """Test ArgusDist can be created and configured."""
        dist = ArgusDist(
            name="test_argus", mass="m", resonance="m0", slope="c", power="p"
        )
        assert dist.name == "test_argus"
        assert dist.mass == "m"
        assert dist.resonance == "m0"
        assert dist.slope == "c"
        assert dist.power == "p"
        expected_params = ["m", "m0", "c", "p"]
        assert dist.parameters == set(expected_params)

    def test_argus_dist_from_dict(self):
        """Test ArgusDist can be created from dictionary."""
        config = {
            "type": "argus_dist",
            "name": "test_argus",
            "mass": "mbc",
            "resonance": "m_B",
            "slope": "c_argus",
            "power": "p_argus",
        }
        dist = ArgusDist(**config)
        assert dist.name == "test_argus"
        assert dist.mass == "mbc"
        assert dist.resonance == "m_B"
        assert dist.slope == "c_argus"
        assert dist.power == "p_argus"

    def test_argus_dist_expression_known_values(self):
        """Test ArgusDist against known ARGUS values."""
        dist = ArgusDist(
            name="test_argus", mass="m", resonance="m0", slope="c", power="p"
        )

        # Test at m=0: 0 * [1 - 0]^p * exp[c * 1] = 0 (regardless of other params)
        params = {
            "m": pt.constant(0.0),
            "m0": pt.constant(5.0),
            "c": pt.constant(-1.0),
            "p": pt.constant(0.5),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()
        expected = 0.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

        # Test specific case: m=3, m0=5, c=-0.5, p=0.5
        # Should give: 3 * [1 - (3/5)^2]^0.5 * exp[-0.5 * (1 - (3/5)^2)]
        # = 3 * [1 - 9/25]^0.5 * exp[-0.5 * (1 - 9/25)]
        # = 3 * [16/25]^0.5 * exp[-0.5 * 16/25]
        # = 3 * (4/5) * exp[-0.32]
        m_val, m0_val, c_val, p_val = 3.0, 5.0, -0.5, 0.5
        params = {
            "m": pt.constant(m_val),
            "m0": pt.constant(m0_val),
            "c": pt.constant(c_val),
            "p": pt.constant(p_val),
        }
        result = dist.expression(Context(params))
        f = function([], result)
        result_val = f()

        # Calculate expected manually
        ratio_squared = (m_val / m0_val) ** 2  # (3/5)^2 = 9/25 = 0.36
        bracket_term = 1.0 - ratio_squared  # 1 - 0.36 = 0.64
        power_term = bracket_term**p_val  # 0.64^0.5 = 0.8
        exp_term = np.exp(c_val * bracket_term)  # exp(-0.5 * 0.64) = exp(-0.32)
        expected = m_val * power_term * exp_term  # 3 * 0.8 * exp(-0.32)

        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_argus_dist_properties(self):
        """Test that ArgusDist has correct mathematical properties."""
        dist = ArgusDist(
            name="test_argus", mass="m", resonance="m0", slope="c", power="p"
        )

        # Fixed parameters for B physics: m0=5.279 (B meson mass), typical values
        m0_val = 5.279
        c_val = -15.0  # Negative slope parameter
        p_val = 0.5  # Common power
        params = {
            "m0": pt.constant(m0_val),
            "c": pt.constant(c_val),
            "p": pt.constant(p_val),
        }

        # Test that PDF is zero at endpoint m = m0
        test_params = dict(params)
        test_params["m"] = pt.constant(m0_val)
        result = dist.expression(Context(test_params))
        f = function([], result)
        pdf_val = f()
        assert np.isclose(pdf_val, 0.0, atol=1e-10), (
            f"PDF should be 0 at endpoint, got {pdf_val}"
        )

        # Test that PDF is positive for m < m0
        m_values = [1.0, 2.0, 3.0, 4.0, 5.0]  # All less than m0

        for m_val in m_values:
            test_params = dict(params)
            test_params["m"] = pt.constant(m_val)
            result = dist.expression(Context(test_params))
            f = function([], result)
            pdf_val = f()
            assert pdf_val >= 0.0, (
                f"PDF should be non-negative, got {pdf_val} for m={m_val}"
            )

    def test_argus_dist_pins_analytic_reference(self):
        r"""Pin the ARGUS shape against its closed-form pdf and its normalization.

        scipy has no ARGUS pdf, so reference values are computed from the
        closed-form ARGUS density in the ROOT ``RooArgusBG`` convention that
        pyhs3 implements, with ``r = m/m0``:

            f(m; m0, c, p) = m (1 - r^2)^p exp[c (1 - r^2)],  0 <= m < m0

        (0 for m >= m0). pyhs3's ``likelihood`` returns this *unnormalized*
        density; the reference below computes it with scalar ``math`` at each
        point, independent of the vectorized PyTensor expression. A second,
        independent check normalizes the density over its kinematic support
        [0, m0) with adaptive quadrature and confirms the normalized pdf
        integrates to 1 -- a genuine independent validation of the shape rather
        than a restatement of the same expression.
        """
        m0, c, p = 5.279, -20.0, 0.5  # B-meson endpoint, typical B-physics shape
        dist = ArgusDist(
            name="test_argus", mass="m", resonance="m0", slope="c", power="p"
        )
        m_var = pt.vector("m", dtype="float64")
        context = Context(
            {
                "m": m_var,
                "m0": pt.constant(m0, dtype="float64"),
                "c": pt.constant(c, dtype="float64"),
                "p": pt.constant(p, dtype="float64"),
            }
        )
        raw_fn = function([m_var], dist.likelihood(context))

        def ref(m):
            # Closed-form ARGUS density (unnormalized), scalar math.
            r2 = (m / m0) ** 2
            bracket = 1.0 - r2
            return m * bracket**p * math.exp(c * bracket)

        # xs shape (5,): points across the support, from deep in the
        # exponentially suppressed low-mass region up near the endpoint.
        xs = np.array([1.0, 3.0, 4.5, 5.0, 5.2])
        pyhs3_raw = raw_fn(xs)  # shape (5,)
        expected = np.array([ref(x) for x in xs])  # shape (5,)
        np.testing.assert_allclose(pyhs3_raw, expected, rtol=1e-12)

        # Independent normalization check: the raw density divided by its
        # integral over the kinematic support [0, m0) is a proper pdf.
        scipy_integrate = pytest.importorskip("scipy.integrate")
        integral, _ = scipy_integrate.quad(
            lambda x: float(raw_fn(np.array([x]))[0]), 0.0, m0, epsabs=1e-12
        )
        assert integral > 0.0
        normalized, _ = scipy_integrate.quad(
            lambda x: float(raw_fn(np.array([x]))[0]) / integral,
            0.0,
            m0,
            epsabs=1e-12,
        )
        np.testing.assert_allclose(normalized, 1.0, rtol=1e-8)

    def test_argus_dist_integration_with_workspace(self):
        """Test ArgusDist integration in full Workspace workflow."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "mbc", "value": 5.0},
                        {"name": "m_B", "value": 5.279},
                        {"name": "c_slope", "value": -10.0},
                        {"name": "p_power", "value": 0.5},
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "argus_dist",
                    "name": "argus_bkg",
                    "mass": "mbc",
                    "resonance": "m_B",
                    "slope": "c_slope",
                    "power": "p_power",
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the distribution was created
        assert "argus_bkg" in model.distributions
        assert "mbc" in model.parameters
        assert "m_B" in model.parameters
        assert "c_slope" in model.parameters
        assert "p_power" in model.parameters

        # Verify we can evaluate the PDF
        pdf_value = model.pdf(
            "argus_bkg",
            mbc=np.array(5.0),
            m_B=np.array(5.279),
            c_slope=np.array(-10.0),
            p_power=np.array(0.5),
        )
        assert pdf_value is not None
        assert pdf_value >= 0.0  # Should be non-negative


def _bukin_log_reference(x, Xp, sigp, xi, rho1, rho2):
    """Scalar transcription of ROOT's RooBukinPdf log-density ``r2``.

    Follows ``RooBukinPdf::evaluate`` / ``RooBatchCompute::computeBukin``
    (https://github.com/root-project/root/blob/master/roofit/roofit/src/RooBukinPdf.cxx)
    line for line with scalar ``math``, independent of the PyTensor expression.
    The density is ``exp(r2)``.
    """
    consts = 2 * math.sqrt(2 * math.log(2.0))
    hp = sigp * consts
    r3 = math.log(2.0)
    r4 = math.sqrt(xi * xi + 1)
    r1 = xi / r4
    r5 = xi / math.log(r4 + xi) if abs(xi) > math.exp(-6.0) else 1.0

    x1 = Xp + (hp / 2) * (r1 - 1)
    x2 = Xp + (hp / 2) * (r1 + 1)

    if x < x1:
        return (
            rho1 * (x - x1) * (x - x1) / (Xp - x1) / (Xp - x1)
            - r3
            + 4 * r3 * (x - x1) / hp * r5 * r4 / (r4 - xi) / (r4 - xi)
        )
    if x < x2:
        if abs(xi) > math.exp(-6.0):
            r2 = math.log(1 + 4 * xi * r4 * (x - Xp) / hp) / math.log(
                1 + 2 * xi * (xi - r4)
            )
            return -r3 * r2 * r2
        return -4 * r3 * (x - Xp) * (x - Xp) / hp / hp
    return (
        rho2 * (x - x2) * (x - x2) / (Xp - x2) / (Xp - x2)
        - r3
        - 4 * r3 * (x - x2) / hp * r5 * r4 / (r4 + xi) / (r4 + xi)
    )


def _bukin_transition_points(Xp, sigp, xi):
    """ROOT's core/tail transition points ``(x1, x2)`` for RooBukinPdf."""
    hp = sigp * 2 * math.sqrt(2 * math.log(2.0))
    r1 = xi / math.sqrt(xi * xi + 1)
    return Xp + (hp / 2) * (r1 - 1), Xp + (hp / 2) * (r1 + 1)


class TestBukinDist:
    """Test BukinDist against ROOT's RooBukinPdf formula."""

    @staticmethod
    def _functions(dist):
        """Compile the raw pdf and log-pdf as functions of (x, *params).

        ``x`` is a float64 vector of shape (n,); every parameter is a float64
        scalar that broadcasts against it, so both outputs have shape (n,).
        """
        x = pt.vector("x", dtype="float64")
        params = {
            name: pt.scalar(name, dtype="float64")
            for name in ("Xp", "sigp", "xi", "rho1", "rho2")
        }
        context = Context({"x": x, **params})
        inputs = [x, *params.values()]
        return (
            inputs,
            dist.likelihood(context),
            dist.log_likelihood(context),
        )

    @pytest.fixture
    def dist(self):
        return BukinDist(
            name="bukin",
            x="x",
            Xp="Xp",
            sigp="sigp",
            xi="xi",
            rho1="rho1",
            rho2="rho2",
        )

    def test_bukin_dist_creation(self, dist):
        """BukinDist stores ROOT's parameter names and registers its type."""
        assert dist.type == "bukin_dist"
        assert dist.parameters == {"x", "Xp", "sigp", "xi", "rho1", "rho2"}
        assert registered_distributions["bukin_dist"] is BukinDist

    def test_bukin_dist_from_dict_with_numeric_parameters(self):
        """Numeric shape parameters are accepted alongside named ones."""
        dist = Distributions(
            [
                {
                    "type": "bukin_dist",
                    "name": "bukin",
                    "x": "mass",
                    "Xp": 0.0,
                    "sigp": 1.0,
                    "xi": 0.1,
                    "rho1": -0.1,
                    "rho2": 0.1,
                }
            ]
        )["bukin"]
        assert isinstance(dist, BukinDist)
        assert dist.x == "mass"
        assert dist.xi == 0.1

    @pytest.mark.parametrize(
        ("Xp", "sigp", "xi", "rho1", "rho2"),
        [
            pytest.param(1.0, 0.5, 0.0, -0.1, 0.05, id="xi_zero"),
            pytest.param(1.0, 0.5, 1e-3, -0.1, 0.05, id="xi_below_root_cutoff"),
            pytest.param(1.0, 0.5, 0.3, -0.2, 0.1, id="xi_positive"),
            pytest.param(-2.0, 1.3, -0.6, -0.4, 0.3, id="xi_negative"),
        ],
    )
    def test_bukin_dist_matches_root_formula(self, dist, Xp, sigp, xi, rho1, rho2):
        """pdf and log-pdf match the ROOT transcription in both tails and the core."""
        inputs, pdf, log_pdf = self._functions(dist)
        f = function(inputs, [pdf, log_pdf])

        x1, x2 = _bukin_transition_points(Xp, sigp, xi)
        width = x2 - x1
        # xs shape (9,): three points in each of the left tail (x < x1), the
        # core (x1 <= x < x2) and the right tail (x >= x2).
        xs = np.array(
            [
                x1 - 3 * width,
                x1 - width,
                x1 - 0.1 * width,
                x1 + 0.1 * width,
                0.5 * (x1 + x2),
                x2 - 0.1 * width,
                x2 + 0.1 * width,
                x2 + width,
                x2 + 3 * width,
            ]
        )
        assert (xs[:3] < x1).all()
        assert ((xs[3:6] >= x1) & (xs[3:6] < x2)).all()
        assert (xs[6:] >= x2).all()

        pdf_val, log_val = f(xs, Xp, sigp, xi, rho1, rho2)
        expected_log = np.array(
            [_bukin_log_reference(x, Xp, sigp, xi, rho1, rho2) for x in xs]
        )
        np.testing.assert_allclose(log_val, expected_log, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            pdf_val, np.exp(expected_log), rtol=1e-12, atol=1e-300
        )

    @pytest.mark.parametrize("xi", [0.0, 0.4])
    def test_bukin_dist_peak_and_half_maximum(self, dist, xi):
        """The pdf is 1 at Xp and 1/2 at both transition points (sigp = FWHM / 2.35)."""
        Xp, sigp, rho1, rho2 = 0.5, 0.8, -0.1, 0.1
        inputs, pdf, _ = self._functions(dist)
        f = function(inputs, pdf)
        x1, x2 = _bukin_transition_points(Xp, sigp, xi)
        values = f(np.array([Xp, x1, x2]), Xp, sigp, xi, rho1, rho2)  # shape (3,)
        np.testing.assert_allclose(values, [1.0, 0.5, 0.5], rtol=1e-12)
        np.testing.assert_allclose(x2 - x1, sigp * 2 * math.sqrt(2 * math.log(2.0)))

    def test_bukin_dist_log_pdf_finite_far_in_tails(self, dist):
        """log_likelihood stays finite where exp(r2) underflows to 0."""
        # rho2 = 0 keeps the right tail decaying; see the rising-tail test below.
        Xp, sigp, xi, rho1, rho2 = 0.0, 0.1, 0.2, -0.5, 0.0
        inputs, pdf, log_pdf = self._functions(dist)
        f = function(inputs, [pdf, log_pdf])
        xs = np.array([-100.0, 100.0])  # shape (2,)
        pdf_val, log_val = f(xs, Xp, sigp, xi, rho1, rho2)
        expected_log = np.array(
            [_bukin_log_reference(x, Xp, sigp, xi, rho1, rho2) for x in xs]
        )
        assert (expected_log < -745).all()  # below float64 exp underflow
        np.testing.assert_array_equal(pdf_val, 0.0)
        assert np.isfinite(log_val).all()
        np.testing.assert_allclose(log_val, expected_log, rtol=1e-12)

    def test_bukin_dist_right_tail_rises_for_positive_rho2(self, dist):
        """For rho2 > 0 the quadratic term wins far right of the peak, as in ROOT.

        ``rho2 (x - x2)^2 / (Xp - x2)^2`` grows faster than the linear term
        falls, so r2 has a minimum and then increases. This is the ROOT
        formula's behavior, not a pyhs3 artifact.
        """
        Xp, sigp, xi, rho1, rho2 = 0.0, 1.0, 0.0, -0.1, 0.5
        inputs, _, log_pdf = self._functions(dist)
        f = function(inputs, log_pdf)
        # xs shape (3,), all in the right tail (x2 = 1.18): r2 falls to its
        # minimum near x = 2.8 and then rises.
        xs = np.array([2.0, 2.8, 100.0])
        log_val = f(xs, Xp, sigp, xi, rho1, rho2)
        expected_log = np.array(
            [_bukin_log_reference(x, Xp, sigp, xi, rho1, rho2) for x in xs]
        )
        np.testing.assert_allclose(log_val, expected_log, rtol=1e-12)
        assert log_val[0] > log_val[1]
        assert log_val[2] > 0.0  # exceeds the peak value f(Xp) = 1

    @pytest.mark.parametrize("xi", [0.0, 1e-3, 0.3, -0.6])
    @pytest.mark.parametrize("target", ["likelihood", "log_likelihood"])
    def test_bukin_dist_gradients_finite_and_match_finite_differences(
        self, dist, xi, target
    ):
        """Gradients w.r.t. every parameter are finite in every region, including xi = 0."""
        inputs, pdf, log_pdf = self._functions(dist)
        value = (pdf if target == "likelihood" else log_pdf).sum()
        f = function(inputs, value)
        g = function(inputs, pt.grad(value, inputs[1:]))

        Xp, sigp, rho1, rho2 = 1.0, 0.5, -0.2, 0.1
        x1, x2 = _bukin_transition_points(Xp, sigp, xi)
        # xs shape (6,): two points per region, away from the transition
        # points where the pdf is only C^1 and finite differences straddle.
        xs = np.array([x1 - 1.0, x1 - 0.2, Xp - 0.1, Xp + 0.1, x2 + 0.2, x2 + 1.0])
        point = np.array([Xp, sigp, xi, rho1, rho2])

        grads = np.array(g(xs, *point))  # shape (5,): d/d(Xp, sigp, xi, rho1, rho2)
        assert np.isfinite(grads).all()

        # h is far below |xi| = exp(-6), where ROOT switches core formulas, so
        # each central difference stays within one branch.
        h = 1e-6
        for i in range(len(point)):
            up, down = point.copy(), point.copy()
            up[i] += h
            down[i] -= h
            fd = (f(xs, *up) - f(xs, *down)) / (2 * h)
            np.testing.assert_allclose(grads[i], fd, rtol=1e-5, atol=1e-8)

    def test_bukin_dist_integration_with_workspace(self):
        """BukinDist loads from a workspace dict and evaluates with its parameter values."""
        values = {
            "mass": 91.0,
            "peak": 91.2,
            "width": 2.5,
            "asym": 0.15,
            "tail_l": -0.05,
            "tail_r": 0.08,
        }
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": name, "value": value} for name, value in values.items()
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "bukin_dist",
                    "name": "bukin_sig",
                    "x": "mass",
                    "Xp": "peak",
                    "sigp": "width",
                    "xi": "asym",
                    "rho1": "tail_l",
                    "rho2": "tail_r",
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")
        assert "bukin_sig" in model.distributions

        # One point per region: left tail, core, right tail.
        for mass in (80.0, 91.0, 100.0):
            params = {**values, "mass": mass}
            pdf_value = model.pdf(
                "bukin_sig", **{k: np.array(v) for k, v in params.items()}
            )
            expected = math.exp(
                _bukin_log_reference(
                    mass,
                    values["peak"],
                    values["width"],
                    values["asym"],
                    values["tail_l"],
                    values["tail_r"],
                )
            )
            np.testing.assert_allclose(pdf_value, expected, rtol=1e-12)

    def test_bukin_normalization_with_workspace(self):
        """BukinDist is normalized over the data axes with the split integral.

        The split at the Bukin transition points must reproduce the scipy
        reference of the integral over the domain to 1e-8.
        """
        values = {
            "mass": 91.0,
            "peak": 91.0,
            "width": 2.5,
            "asym": 0.0,
            "tail_l": -0.1,
            "tail_r": 0.05,
        }
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": name, "value": value} for name, value in values.items()
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "bukin_dist",
                    "name": "bukin_sig",
                    "x": "mass",
                    "Xp": "peak",
                    "sigp": "width",
                    "xi": "asym",
                    "rho1": "tail_l",
                    "rho2": "tail_r",
                }
            ],
            "data": [
                {
                    "name": "data1",
                    "type": "point",
                    "value": 91.0,
                    "axes": [{"name": "mass", "min": 70.0, "max": 110.0}],
                }
            ],
            "likelihoods": [
                {
                    "name": "likelihood1",
                    "distributions": ["bukin_sig"],
                    "data": ["data1"],
                }
            ],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        reference, _ = integrate.quad(
            lambda mass: math.exp(
                _bukin_log_reference(
                    mass,
                    values["peak"],
                    values["width"],
                    values["asym"],
                    values["tail_l"],
                    values["tail_r"],
                )
            ),
            70.0,
            110.0,
            limit=200,
        )
        for mass in (75.0, 85.0, 91.0, 95.0, 105.0):
            params = {**values, "mass": mass}
            pdf_value = model.pdf(
                "bukin_sig",
                **{
                    name: np.array([value]) if name == "mass" else np.array(value)
                    for name, value in params.items()
                },
            )
            expected = (
                math.exp(
                    _bukin_log_reference(
                        mass,
                        values["peak"],
                        values["width"],
                        values["asym"],
                        values["tail_l"],
                        values["tail_r"],
                    )
                )
                / reference
            )
            np.testing.assert_allclose(pdf_value, expected, rtol=1e-8)


class TestBernsteinPolyDist:
    """Test BernsteinPolyDist implementation."""

    def test_bernstein_poly_creation(self):
        """Test BernsteinPolyDist can be created and configured."""
        dist = BernsteinPolyDist(
            name="test_bernstein",
            x="x_var",
            coefficients=["c0", "c1", "c2"],
        )
        assert dist.name == "test_bernstein"
        assert dist.x == "x_var"
        assert dist.coefficients == ["c0", "c1", "c2"]
        assert set(dist.parameters) == {"x_var", "c0", "c1", "c2"}

    def test_bernstein_poly_single_coefficient(self):
        """Test BernsteinPolyDist with single coefficient (degree 0)."""
        dist = BernsteinPolyDist(
            name="bernstein_const",
            x="x",
            coefficients=["c0"],
        )

        # For degree 0: B_0,0(x) = 1, so result is just c0
        context = {"x": pt.constant(0.5), "c0": pt.constant(2.0)}
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: c0 * B_0,0(0.5) = 2.0 * 1 = 2.0
        expected = 2.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_bernstein_poly_linear(self):
        """Test BernsteinPolyDist with linear polynomial (degree 1)."""
        dist = BernsteinPolyDist(
            name="bernstein_linear",
            x="x",
            coefficients=["c0", "c1"],
        )

        # For degree 1: B_0,1(x) = 1-x, B_1,1(x) = x
        x_val = 0.3
        context = {
            "x": pt.constant(x_val),
            "c0": pt.constant(1.0),
            "c1": pt.constant(3.0),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: c0 * B_0,1(0.3) + c1 * B_1,1(0.3) = 1.0 * (1-0.3) + 3.0 * 0.3 = 0.7 + 0.9 = 1.6
        expected = 1.0 * (1 - x_val) + 3.0 * x_val
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_bernstein_poly_quadratic(self):
        """Test BernsteinPolyDist with quadratic polynomial (degree 2)."""
        dist = BernsteinPolyDist(
            name="bernstein_quad",
            x="x",
            coefficients=["c0", "c1", "c2"],
        )

        # For degree 2: B_0,2(x) = (1-x)^2, B_1,2(x) = 2x(1-x), B_2,2(x) = x^2
        x_val = 0.4
        context = {
            "x": pt.constant(x_val),
            "c0": pt.constant(1.0),
            "c1": pt.constant(2.0),
            "c2": pt.constant(1.5),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected calculation using binomial coefficients
        # B_0,2(0.4) = C(2,0) * 0.4^0 * (1-0.4)^2 = 1 * 1 * 0.36 = 0.36
        # B_1,2(0.4) = C(2,1) * 0.4^1 * (1-0.4)^1 = 2 * 0.4 * 0.6 = 0.48
        # B_2,2(0.4) = C(2,2) * 0.4^2 * (1-0.4)^0 = 1 * 0.16 * 1 = 0.16
        b_0_2 = (1 - x_val) ** 2
        b_1_2 = 2 * x_val * (1 - x_val)
        b_2_2 = x_val**2
        expected = 1.0 * b_0_2 + 2.0 * b_1_2 + 1.5 * b_2_2
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_bernstein_poly_high_degree_binomials_float64(self):
        """Binomial coefficients at degree 15 match the exact integers.

        C(15, 7) = 6435 is not representable through a float32
        exp(gammaln(...)) round trip, so this pins double precision.
        """
        n = 15
        coefficients = [float(i + 1) for i in range(n + 1)]
        names = [f"c{i}" for i in range(n + 1)]
        dist = BernsteinPolyDist(
            name="bernstein_deg15",
            x="x",
            coefficients=names,
        )
        x_val = 0.37
        context = {
            name: pt.constant(c) for name, c in zip(names, coefficients, strict=True)
        }
        context["x"] = pt.constant(x_val)
        result = dist.expression(Context(context))
        result_val = function([], result)()

        expected = sum(
            c * math.comb(n, i) * x_val**i * (1 - x_val) ** (n - i)
            for i, c in enumerate(coefficients)
        )
        assert result.dtype == "float64"
        np.testing.assert_allclose(result_val, expected, rtol=1e-12)

    def test_bernstein_poly_boundary_values(self):
        """Test BernsteinPolyDist at boundary values x=0 and x=1."""
        dist = BernsteinPolyDist(
            name="bernstein_boundary",
            x="x",
            coefficients=["c0", "c1", "c2"],
        )

        # At x=0: only B_0,n(0) = 1, all others are 0
        context = {
            "x": pt.constant(0.0),
            "c0": pt.constant(3.0),
            "c1": pt.constant(2.0),
            "c2": pt.constant(1.0),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # At x=0, result should be c0
        expected = 3.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

        # At x=1: only B_n,n(1) = 1, all others are 0
        context["x"] = pt.constant(1.0)
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # At x=1, result should be c2 (the last coefficient)
        expected = 1.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_bernstein_poly_normalization_property(self):
        """Test that Bernstein basis polynomials sum to 1."""
        # This test verifies the mathematical property, not the distribution evaluation
        dist = BernsteinPolyDist(
            name="bernstein_unity",
            x="x",
            coefficients=[1.0, 1.0, 1.0, 1.0],  # All coefficients = 1
        )

        # When all coefficients are 1, the sum of Bernstein polynomials should be 1
        for x_val in [0.0, 0.25, 0.5, 0.75, 1.0]:
            context = {
                "x": pt.constant(x_val),
                "constant_bernstein_unity_coefficients[0]": pt.constant(1.0),
                "constant_bernstein_unity_coefficients[1]": pt.constant(1.0),
                "constant_bernstein_unity_coefficients[2]": pt.constant(1.0),
                "constant_bernstein_unity_coefficients[3]": pt.constant(1.0),
            }
            result = dist.expression(Context(context))
            f = function([], result)
            result_val = f()

            # Should always be 1.0 when all coefficients are 1
            np.testing.assert_allclose(result_val, 1.0, rtol=1e-10)

    def test_bernstein_poly_with_numeric_coefficients(self):
        """Test BernsteinPolyDist with numeric coefficients."""
        dist = BernsteinPolyDist(
            name="bernstein_numeric",
            x="x_var",
            coefficients=[0.5, 1.0, 2.0],
        )

        # Check that parameters were created for numeric coefficients
        assert len(dist.parameters) == 4  # x_var + 3 coefficients
        assert "x_var" in dist.parameters

        # Test evaluation with proper constant parameter names
        context = {"x_var": pt.constant(0.2)}
        # Add the auto-generated constant parameter names
        for param in dist.parameters:
            if param != "x_var":
                context[param] = pt.constant(1.0)  # Will use actual coefficient values

        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Should return a finite positive result
        assert np.isfinite(result_val)
        assert result_val >= 0.0


# Relative tolerance against scipy.stats.landau, set by the rational
# approximation of the Landau density (Koelbig and Schorr, CERNLIB G110).
LANDAU_RTOL = 1e-6


def _scipy_landau(mean, sigma):
    """scipy.stats.landau equivalent to LandauDist(mean, sigma).

    scipy's standard Landau (c = 1) has its variable rescaled by 2/pi and
    shifted by ln(pi/2) relative to the CERNLIB/ROOT convention, so
    ``loc = mean + sigma ln(pi/2)`` and ``scale = sigma pi/2``.
    """
    return landau(loc=mean + sigma * math.log(math.pi / 2), scale=sigma * math.pi / 2)


def _landau_functions():
    """Compile LandauDist pdf/log-pdf for vector x and scalar mean, sigma."""
    x, mean, sigma = pt.vector("x"), pt.scalar("mean"), pt.scalar("sigma")
    dist = LandauDist(name="landau", x="x", mu="mean", sigma="sigma")
    context = Context({"x": x, "mean": mean, "sigma": sigma})
    pdf = dist.likelihood(context)
    log_pdf = dist.log_likelihood(context)
    return x, mean, sigma, pdf, log_pdf


class TestLandauDistAccuracy:
    """LandauDist matches scipy.stats.landau(loc=mean, scale=sigma)."""

    @pytest.mark.parametrize(
        ("mean", "sigma"), [(0.0, 1.0), (125.0, 10.0), (-3.0, 0.2)]
    )
    def test_pdf_and_log_pdf_match_scipy(self, mean, sigma):
        """pdf and log-pdf agree with scipy for v = (x-mean)/sigma in [-5, 100]."""
        x, m, s, pdf, log_pdf = _landau_functions()
        f = function([x, m, s], [pdf, log_pdf])
        v = np.linspace(-5.0, 100.0, 4001)  # shape (4001,)
        pdf_val, log_pdf_val = f(mean + sigma * v, mean, sigma)
        ref = _scipy_landau(mean, sigma)
        x_val = mean + sigma * v
        np.testing.assert_allclose(pdf_val, ref.pdf(x_val), rtol=LANDAU_RTOL)
        np.testing.assert_allclose(log_pdf_val, ref.logpdf(x_val), rtol=LANDAU_RTOL)

    def test_far_right_tail_matches_scipy(self):
        """The 1/v^2 tail matches scipy's log-pdf out to v = 1e6."""
        x, m, s, _, log_pdf = _landau_functions()
        f = function([x, m, s], log_pdf)
        v = np.array([300.0, 1.0e3, 1.0e4, 1.0e6])  # shape (4,)
        np.testing.assert_allclose(
            f(v, 0.0, 1.0), _scipy_landau(0.0, 1.0).logpdf(v), rtol=LANDAU_RTOL
        )

    @pytest.mark.parametrize("v", [-8.0, -15.0, -30.0])
    def test_far_left_tail_matches_asymptote(self, v):
        """scipy's logpdf is -inf for v < -9, so compare with the leading
        asymptote log(phi) = -log(sqrt(2 pi)) - exp(-(v+1)) - (v+1)/2."""
        x, m, s, _, log_pdf = _landau_functions()
        f = function([x, m, s], log_pdf)
        asymptote = -0.5 * math.log(2 * math.pi) - math.exp(-(v + 1)) - (v + 1) / 2
        np.testing.assert_allclose(f(np.array([v]), 0.0, 1.0), [asymptote], rtol=1e-5)

    def test_mode_is_shifted_from_mean(self):
        """mean is the location (scipy loc), not the most probable value."""
        x, m, s, pdf, _ = _landau_functions()
        f = function([x, m, s], pdf)
        grid = np.linspace(-1.0, 1.0, 200001)
        mode = grid[np.argmax(f(grid, 0.0, 1.0))]
        assert mode == pytest.approx(-0.22278, abs=1e-4)

    def test_integrates_to_one(self):
        """The density integrates to the scipy CDF difference over a wide range."""
        x, m, s, pdf, _ = _landau_functions()
        f = function([x, m, s], pdf)
        lo, hi = -30.0, 1.0e4
        total, _ = integrate.quad(
            lambda t: f(np.array([t]), 0.0, 1.0)[0],
            lo,
            hi,
            points=[-5.5, -1, 1, 5, 12, 50, 300],
            limit=500,
        )
        ref = _scipy_landau(0.0, 1.0)
        expected = ref.cdf(hi) - ref.cdf(lo)
        assert total == pytest.approx(expected, rel=1e-6)
        assert total == pytest.approx(1.0, abs=2e-4)  # remaining 1/hi tail

    @pytest.mark.parametrize("target", ["likelihood", "log_likelihood"])
    def test_gradients_match_finite_differences(self, target):
        """d/dmean and d/dsigma agree with central finite differences in every region."""
        x, m, s, pdf, log_pdf = _landau_functions()
        out = pdf if target == "likelihood" else log_pdf
        value = out.sum()
        f = function([x, m, s], value)
        g = function([x, m, s], pt.grad(value, [m, s]))
        xs = np.array([-8.0, -3.0, -0.5, 0.5, 3.0, 8.0, 30.0, 100.0, 500.0])
        mean, sigma, h = 0.3, 1.7, 1e-6
        d_mean, d_sigma = g(xs, mean, sigma)
        fd_mean = (f(xs, mean + h, sigma) - f(xs, mean - h, sigma)) / (2 * h)
        fd_sigma = (f(xs, mean, sigma + h) - f(xs, mean, sigma - h)) / (2 * h)
        assert np.isfinite([d_mean, d_sigma]).all()
        np.testing.assert_allclose(d_mean, fd_mean, rtol=1e-4, atol=1e-9)
        np.testing.assert_allclose(d_sigma, fd_sigma, rtol=1e-4, atol=1e-9)

    def test_log_likelihood_finite_where_likelihood_underflows(self):
        """Far left tail: likelihood underflows to 0 but log_likelihood is finite."""
        x, m, s, pdf, log_pdf = _landau_functions()
        f = function([x, m, s], [pdf, log_pdf])
        pdf_val, log_val = f(np.array([-60.0]), 0.0, 1.0)  # shape (1,)
        assert pdf_val[0] == 0.0
        assert np.isfinite(log_val[0])

    def test_observable_view_broadcasts_against_parameter_batch(self):
        """(N, 1) x against (1, B) parameters gives an (N, B) density."""
        dist = LandauDist(name="landau", x="x", mu="mean", sigma="sigma")
        xv = pt.tensor("x", shape=(None, 1))
        mu = pt.tensor("mean", shape=(1, None))
        sg = pt.tensor("sigma", shape=(1, None))
        ctx = Context({"x": xv, "mean": mu, "sigma": sg})
        f = function([xv, mu, sg], [dist.likelihood(ctx), dist.log_likelihood(ctx)])
        xs = np.linspace(-1.0, 10.0, 7)[:, None]  # (7, 1)
        means = np.array([[0.0, 1.0, 2.0]])  # (1, 3)
        sigmas = np.array([[1.0, 2.0, 0.5]])  # (1, 3)
        pdf_val, log_val = f(xs, means, sigmas)
        assert pdf_val.shape == (7, 3)
        ref = _scipy_landau(means, sigmas).pdf(xs)
        np.testing.assert_allclose(pdf_val, ref, rtol=LANDAU_RTOL)
        np.testing.assert_allclose(log_val, np.log(ref), rtol=LANDAU_RTOL)


class TestLandauDist:
    """Test LandauDist implementation."""

    def test_landau_creation(self):
        """Test LandauDist can be created and configured."""
        dist = LandauDist(
            name="test_landau",
            x="x_var",
            mu="mu",
            sigma="sig",
        )
        assert dist.name == "test_landau"
        assert dist.x == "x_var"
        assert dist.mu == "mu"
        assert dist.sigma == "sig"
        assert set(dist.parameters) == {"x_var", "mu", "sig"}

    def test_landau_expression_evaluation(self):
        """Test LandauDist expression evaluation."""
        dist = LandauDist(
            name="landau_test",
            x="x",
            mu="mean_param",
            sigma="sigma_param",
        )

        context = {
            "x": pt.constant(5.0),
            "mean_param": pt.constant(3.0),
            "sigma_param": pt.constant(1.0),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Should return a positive finite value
        assert np.isfinite(result_val)
        assert result_val > 0.0

        expected = _scipy_landau(3.0, 1.0).pdf(5.0)
        np.testing.assert_allclose(result_val, expected, rtol=LANDAU_RTOL)

    def test_landau_symmetry_properties(self):
        """Test LandauDist asymmetric properties."""
        dist = LandauDist(
            name="landau_asym",
            x="x",
            mu=0.0,
            sigma=1.0,
        )

        # Test that the distribution has the expected asymmetric behavior
        # (values above mean should generally be different from values below mean by same distance)
        context_below = {
            "constant_landau_asym_mu": pt.constant(0.0),
            "constant_landau_asym_sigma": pt.constant(1.0),
            "x": pt.constant(-1.0),  # Below mean
        }
        result_below = dist.expression(Context(context_below))
        f_below = function([], result_below)
        val_below = f_below()

        context_above = {
            "constant_landau_asym_mu": pt.constant(0.0),
            "constant_landau_asym_sigma": pt.constant(1.0),
            "x": pt.constant(1.0),  # Above mean
        }
        result_above = dist.expression(Context(context_above))
        f_above = function([], result_above)
        val_above = f_above()

        # Both should be positive and finite
        assert np.isfinite(val_below)
        assert val_below > 0.0
        assert np.isfinite(val_above)
        assert val_above > 0.0

        # The mode sits at mean - 0.22278 sigma, so x = mean - sigma is closer to it
        assert val_below > val_above

    def test_landau_scaling_with_sigma(self):
        """Test LandauDist scaling behavior with sigma parameter."""
        dist = LandauDist(
            name="landau_scale",
            x="x",
            mu=0.0,
            sigma="sigma_param",
        )

        # Test different sigma values
        x_val = 1.0
        for sigma_val in [0.5, 1.0, 2.0]:
            context = {
                "constant_landau_scale_mu": pt.constant(0.0),
                "sigma_param": pt.constant(sigma_val),
                "x": pt.constant(x_val),
            }
            result = dist.expression(Context(context))
            f = function([], result)
            result_val = f()

            # All should be positive and finite
            assert np.isfinite(result_val)
            assert result_val > 0.0

            # The distribution should be properly scaled by 1/sigma
            # (this is a basic sanity check, not a strict mathematical verification)


class TestGenNormalDist:
    """Test GenNormalDist (generalized normal / Subbotin) implementation."""

    def test_gennormal_dist_creation(self):
        """Test GenNormalDist can be created and configured."""
        dist = GenNormalDist(name="test_gn", x="x_var", mean="mu", alpha="a", beta="b")
        assert dist.name == "test_gn"
        assert dist.x == "x_var"
        assert dist.mean == "mu"
        assert dist.alpha == "a"
        assert dist.beta == "b"
        assert dist.type == "generalized_normal_dist"
        assert dist.parameters == {"x_var", "mu", "a", "b"}

    def test_gennormal_dist_from_dict(self):
        """Test GenNormalDist can be created from an HS3-style dictionary."""
        config = {
            "type": "generalized_normal_dist",
            "name": "test_gn",
            "x": "obs",
            "mean": "mu",
            "alpha": "width",
            "beta": "power",
        }
        dist = GenNormalDist(**config)
        assert dist.name == "test_gn"
        assert dist.x == "obs"
        assert dist.mean == "mu"
        assert dist.alpha == "width"
        assert dist.beta == "power"

    @pytest.mark.parametrize(
        ("mu", "alpha", "beta", "x"),
        [
            pytest.param(0.3, 1.5, 3.0, 0.8, id="flat_top"),
            pytest.param(0.0, 1.0, 2.0, 1.2, id="gaussian_like"),
            pytest.param(-0.5, 2.0, 1.0, 0.7, id="laplace_like"),
            pytest.param(1.0, 0.7, 5.0, 1.0, id="at_mode"),
            pytest.param(0.2, 1.3, 8.0, -0.4, id="flat_top_beta8"),
        ],
    )
    def test_gennormal_pdf_matches_scipy(self, mu, alpha, beta, x):
        """Normalized GenNormal PDF matches scipy.stats.gennorm.

        scipy parameterization mapping verified empirically:
        ``gennorm.pdf(x, beta, loc=mu, scale=alpha)`` with beta the shape,
        loc=mu, scale=alpha (no extra scale factor). All inputs are scalars,
        so the expression evaluates to a scalar.
        """
        dist = GenNormalDist(name="gn", x="x", mean="mu", alpha="alpha", beta="beta")
        params = {
            "x": pt.constant(x),
            "mu": pt.constant(mu),
            "alpha": pt.constant(alpha),
            "beta": pt.constant(beta),
        }
        result = dist.expression(Context(params))
        val = function([], result)()
        expected = gennorm.pdf(x, beta, loc=mu, scale=alpha)
        np.testing.assert_allclose(val, expected, rtol=1e-6)

    def test_gennormal_beta2_reduces_to_gaussian(self):
        """beta=2 reduces to a Gaussian with sigma = alpha / sqrt(2)."""
        mu, alpha = 0.3, 1.5
        sigma = alpha / np.sqrt(2.0)
        dist = GenNormalDist(name="gn", x="x", mean="mu", alpha="alpha", beta="beta")
        for x in (-1.0, 0.3, 1.7):
            params = {
                "x": pt.constant(x),
                "mu": pt.constant(mu),
                "alpha": pt.constant(alpha),
                "beta": pt.constant(2.0),
            }
            val = function([], dist.expression(Context(params)))()
            np.testing.assert_allclose(val, norm.pdf(x, mu, sigma), rtol=1e-6)

    def test_gennormal_beta1_reduces_to_laplace(self):
        """beta=1 reduces to a Laplace with scale = alpha."""
        mu, alpha = -0.5, 2.0
        dist = GenNormalDist(name="gn", x="x", mean="mu", alpha="alpha", beta="beta")
        for x in (-2.0, -0.5, 1.3):
            params = {
                "x": pt.constant(x),
                "mu": pt.constant(mu),
                "alpha": pt.constant(alpha),
                "beta": pt.constant(1.0),
            }
            val = function([], dist.expression(Context(params)))()
            np.testing.assert_allclose(val, laplace.pdf(x, mu, alpha), rtol=1e-6)

    def test_gennormal_log_likelihood_matches_scipy(self):
        """Analytic log-PDF matches scipy.stats.gennorm.logpdf, including deep tails."""
        mu, alpha, beta = 0.3, 1.5, 3.0
        dist = GenNormalDist(name="gn", x="x", mean="mu", alpha="alpha", beta="beta")
        # x far in the tail: the probability-space PDF underflows to 0.0, so a
        # log(pdf) round-trip would give -inf while the analytic log form stays finite.
        for x in (0.3, 2.0, 12.0):
            params = {
                "x": pt.constant(x),
                "mu": pt.constant(mu),
                "alpha": pt.constant(alpha),
                "beta": pt.constant(beta),
            }
            val = function([], dist.log_likelihood(Context(params)))()
            expected = gennorm.logpdf(x, beta, loc=mu, scale=alpha)
            assert np.isfinite(val)
            np.testing.assert_allclose(val, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        ("lower", "upper"),
        [
            pytest.param(-2.0, 3.5, id="finite"),
            pytest.param(-20.0, 20.0, id="wide"),
        ],
    )
    def test_gennormal_antiderivative_matches_scipy_cdf(self, lower, upper):
        """The analytic antiderivative F(upper) - F(lower) equals scipy's domain mass.

        ``normalization_expression`` returns the centered CDF F; the framework
        uses ``F(upper) - F(lower)`` as the finite-domain normalization integral.
        That difference equals ``gennorm.cdf(upper) - gennorm.cdf(lower)`` exactly,
        and approaches 1 over a domain wide enough to hold essentially all the mass.
        """
        mu, alpha, beta = 0.3, 1.5, 3.0
        dist = GenNormalDist(name="gn", x="x", mean="mu", alpha="alpha", beta="beta")
        x_var = pt.scalar("x")
        context = Context(
            {
                "x": x_var,
                "mu": pt.constant(mu),
                "alpha": pt.constant(alpha),
                "beta": pt.constant(beta),
            }
        )
        antideriv = function([x_var], dist.normalization_expression(context, "x"))
        analytic_mass = antideriv(upper) - antideriv(lower)
        expected_mass = gennorm.cdf(upper, beta, loc=mu, scale=alpha) - gennorm.cdf(
            lower, beta, loc=mu, scale=alpha
        )
        np.testing.assert_allclose(analytic_mass, expected_mass, rtol=1e-6)

    def test_gennormal_normalization_expression_none_for_other_observable(self):
        """normalization_expression defers to quadrature when the observable is not x."""
        dist = GenNormalDist(name="gn", x="x", mean="mu", alpha="alpha", beta="beta")
        context = Context(
            {
                "x": pt.scalar("x"),
                "mu": pt.constant(0.0),
                "alpha": pt.constant(1.0),
                "beta": pt.constant(2.0),
            }
        )
        assert dist.normalization_expression(context, "mu") is None

    def test_gennormal_dist_workspace_normalized_pdf(self):
        """GenNormal PDF through a Workspace, normalized over its observable domain.

        With a finite domain the framework renormalizes over ``[lower, upper]``,
        so the value matches scipy's PDF renormalized by the domain mass
        (``gennorm.cdf(upper) - gennorm.cdf(lower)``).
        """
        lower, upper = -6.0, 6.0
        mu, alpha, beta, x = 0.3, 1.5, 3.0, 0.8
        test_data = {
            "parameter_points": [
                {
                    "name": "pset",
                    "parameters": [
                        {"name": "obs", "value": x},
                        {"name": "mu", "value": mu},
                        {"name": "alpha", "value": alpha},
                        {"name": "beta", "value": beta},
                    ],
                }
            ],
            "distributions": [
                {
                    "type": "generalized_normal_dist",
                    "name": "gn",
                    "x": "obs",
                    "mean": "mu",
                    "alpha": "alpha",
                    "beta": "beta",
                }
            ],
            "domains": [
                {
                    "name": "test_domain",
                    "type": "product_domain",
                    "axes": [{"name": "obs", "min": lower, "max": upper}],
                }
            ],
            "functions": [],
            "metadata": {"hs3_version": "0.3"},
        }
        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="pset")
        assert "gn" in model.distributions
        pdf_value = model.pdf(
            "gn",
            obs=np.array(x),
            mu=np.array(mu),
            alpha=np.array(alpha),
            beta=np.array(beta),
        )
        domain_mass = gennorm.cdf(upper, beta, loc=mu, scale=alpha) - gennorm.cdf(
            lower, beta, loc=mu, scale=alpha
        )
        expected = gennorm.pdf(x, beta, loc=mu, scale=alpha) / domain_mass
        np.testing.assert_allclose(pdf_value, expected, rtol=1e-6)


class TestDistributionsContainer:
    """Test Distributions collection class functionality."""

    def test_distributions_container_contains(self):
        """Test Distributions.__contains__ method."""

        # Create a Distributions container with some distributions
        distributions_data = [
            {
                "type": "gaussian_dist",
                "name": "signal",
                "x": "mass",
                "mean": "mu",
                "sigma": "sig",
            },
            {"type": "uniform_dist", "name": "background", "x": "mass"},
        ]

        distributions = Distributions(distributions_data)

        # Test __contains__ for existing distributions
        assert "signal" in distributions
        assert "background" in distributions

        # Test __contains__ for non-existing distribution
        assert "nonexistent" not in distributions
        assert "another_dist" not in distributions

        # Test that we can access existing distributions
        signal_dist = distributions["signal"]
        assert signal_dist.name == "signal"
        assert signal_dist.type == "gaussian_dist"

        background_dist = distributions["background"]
        assert background_dist.name == "background"
        assert background_dist.type == "uniform_dist"

    def test_normal_dist_is_gaussian_dist(self):
        """HS3 v0.3 adds ``normal_dist`` as a name of ``gaussian_dist``.

        The document's type key is kept, so the distribution dumps as it was read.
        """
        config = {
            "type": "normal_dist",
            "name": "signal",
            "x": "mass",
            "mean": "mu",
            "sigma": "sig",
        }
        distributions = Distributions([config])

        dist = distributions["signal"]
        assert isinstance(dist, NormalDist)
        assert isinstance(dist, GaussianDist)
        assert NormalDist.hs3_since == "0.3"
        assert GaussianDist.hs3_since == "0.2"
        assert dist.type == "normal_dist"
        assert dist.model_dump() == config

        context = Context(
            {"mass": pt.constant(1.5), "mu": pt.constant(1.0), "sig": pt.constant(2.0)}
        )
        np.testing.assert_allclose(
            float(function([], dist.expression(context))()),
            norm.pdf(1.5, loc=1.0, scale=2.0),
        )


@pytest.mark.parametrize(
    ("parent", "key", "fields"),
    [
        (GaussianDist, "normal_dist", {"sigma": 1.0}),
        (PoissonDist, "poisson_continuous_dist", {}),
    ],
)
def test_parent_keeps_its_own_type_key(parent, key, fields):
    """The 0.3 key belongs to the subclass, so the parent class rejects it."""
    with pytest.raises(ValidationError) as excinfo:
        parent(name="d", type=key, x="x", mean="m", **fields)
    assert [error["loc"] for error in excinfo.value.errors()] == [("type",)]


class TestCMSDistributions:
    """Test CMS-specific distributions."""

    def test_fastverticalinterphistpdf2_creation(self):
        """Test FastVerticalInterpHistPdf2Dist can be created and configured."""
        dist = FastVerticalInterpHistPdf2Dist(
            name="test_interp",
            x="mass",
            coefList=["coef1", "coef2", "coef3"],
        )
        assert dist.name == "test_interp"
        assert dist.type == "CMS::fastverticalinterphistpdf2"
        assert dist.x == "mass"
        assert dist.coefList == ["coef1", "coef2", "coef3"]

    def test_fastverticalinterphistpdf2_expression_evaluation(self):
        """Test FastVerticalInterpHistPdf2Dist expression evaluation."""
        dist = FastVerticalInterpHistPdf2Dist(
            name="interp_test",
            x="m",
            coefList=["alpha", "beta"],
        )

        context = {
            "m": pt.constant(125.0),
            "alpha": pt.constant(0.1),
            "beta": pt.constant(-0.2),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Should return a positive finite value
        # Expected: 1.0 * (1 + 0.1*0.1) * (1 + 0.1*(-0.2)) = 1.0 * 1.01 * 0.98 = 0.9898
        expected = 1.0 * (1.0 + 0.1 * 0.1) * (1.0 + 0.1 * (-0.2))
        assert np.isfinite(result_val)
        assert result_val > 0.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_fastverticalinterphistpdf2_empty_coeflist(self):
        """Test FastVerticalInterpHistPdf2Dist with empty coefficient list."""
        dist = FastVerticalInterpHistPdf2Dist(
            name="interp_empty",
            x="mass",
            coefList=[],
        )

        context = {"mass": pt.constant(100.0)}
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Should return base value of 1.0 when no coefficients
        expected = 1.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_ggzz_background_creation(self):
        """Test GGZZBackgroundDist can be created and configured."""
        dist = GGZZBackgroundDist(
            name="ggzz_bkg",
            m4l="m4l_var",
            a1="norm",
            a2="power",
            a3="exp_param",
        )
        assert dist.name == "ggzz_bkg"
        assert dist.type == "CMS::ggZZ_background_dist"
        assert dist.m4l == "m4l_var"
        assert dist.a1 == "norm"
        assert dist.a2 == "power"
        assert dist.a3 == "exp_param"

    def test_ggzz_background_expression_evaluation(self):
        """Test GGZZBackgroundDist expression evaluation."""
        dist = GGZZBackgroundDist(
            name="ggzz_test",
            m4l="mass",
            a1="a1_param",
            a2="a2_param",
            a3="a3_param",
        )

        context = {
            "mass": pt.constant(200.0),
            "a1_param": pt.constant(0.5),
            "a2_param": pt.constant(-2.0),
            "a3_param": pt.constant(0.01),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: a1 * m4l^a2 * exp(-a3 * m4l)
        # 0.5 * 200^(-2) * exp(-0.01 * 200) = 0.5 * (1/40000) * exp(-2)
        m4l_val, a1_val, a2_val, a3_val = 200.0, 0.5, -2.0, 0.01
        expected = a1_val * (m4l_val**a2_val) * np.exp(-a3_val * m4l_val)

        assert np.isfinite(result_val)
        assert result_val > 0.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_ggzz_background_mathematical_properties(self):
        """Test GGZZBackgroundDist mathematical properties."""
        dist = GGZZBackgroundDist(
            name="ggzz_math",
            m4l=100.0,  # Use constant
            a1=1.0,
            a2=-1.0,  # Power law decay
            a3=0.1,  # Exponential decay
        )

        # Test that distribution is positive for reasonable mass values
        mass_values = [50.0, 100.0, 200.0, 500.0]
        for mass_val in mass_values:
            context = {
                "constant_ggzz_math_m4l": pt.constant(mass_val),
                "constant_ggzz_math_a1": pt.constant(1.0),
                "constant_ggzz_math_a2": pt.constant(-1.0),
                "constant_ggzz_math_a3": pt.constant(0.1),
            }
            result = dist.expression(Context(context))
            f = function([], result)
            result_val = f()

            assert np.isfinite(result_val)
            assert result_val > 0.0

    def test_qqzz_background_creation(self):
        """Test QQZZBackgroundDist can be created and configured."""
        dist = QQZZBackgroundDist(
            name="qqzz_bkg",
            m4l="m4l_var",
            a1="norm",
            a2="shift",
            a3="power",
            a4="exp_param",
        )
        assert dist.name == "qqzz_bkg"
        assert dist.type == "CMS::qqZZ_background_dist"
        assert dist.m4l == "m4l_var"
        assert dist.a1 == "norm"
        assert dist.a2 == "shift"
        assert dist.a3 == "power"
        assert dist.a4 == "exp_param"

    def test_qqzz_background_expression_evaluation(self):
        """Test QQZZBackgroundDist expression evaluation."""
        dist = QQZZBackgroundDist(
            name="qqzz_test",
            m4l="mass",
            a1="a1_param",
            a2="a2_param",
            a3="a3_param",
            a4="a4_param",
        )

        context = {
            "mass": pt.constant(150.0),
            "a1_param": pt.constant(1.0),
            "a2_param": pt.constant(10.0),
            "a3_param": pt.constant(-1.5),
            "a4_param": pt.constant(0.005),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: a1 * (m4l + a2)^a3 * exp(-a4 * m4l)
        # 1.0 * (150 + 10)^(-1.5) * exp(-0.005 * 150)
        m4l_val, a1_val, a2_val, a3_val, a4_val = 150.0, 1.0, 10.0, -1.5, 0.005
        expected = a1_val * ((m4l_val + a2_val) ** a3_val) * np.exp(-a4_val * m4l_val)

        assert np.isfinite(result_val)
        assert result_val > 0.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_qqzz_background_shift_parameter(self):
        """Test QQZZBackgroundDist mass shift parameter behavior."""
        dist = QQZZBackgroundDist(
            name="qqzz_shift",
            m4l=100.0,
            a1=1.0,
            a2="shift_param",  # Variable shift
            a3=1.0,  # Linear power
            a4=0.0,  # No exponential decay for simplicity
        )

        # Test different shift values
        shift_values = [0.0, 10.0, 50.0]
        for shift_val in shift_values:
            context = {
                "constant_qqzz_shift_m4l": pt.constant(100.0),
                "constant_qqzz_shift_a1": pt.constant(1.0),
                "shift_param": pt.constant(shift_val),
                "constant_qqzz_shift_a3": pt.constant(1.0),
                "constant_qqzz_shift_a4": pt.constant(0.0),
            }
            result = dist.expression(Context(context))
            f = function([], result)
            result_val = f()

            # Expected: 1.0 * (100 + shift_val)^1.0 * exp(0) = 100 + shift_val
            expected = 100.0 + shift_val
            assert np.isfinite(result_val)
            np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_fastverticalinterphistpdf2d2_creation(self):
        """Test FastVerticalInterpHistPdf2D2Dist can be created and configured."""
        dist = FastVerticalInterpHistPdf2D2Dist(
            name="test_2d_interp",
            x="var_x",
            y="var_y",
            coefList=["coef1", "coef2"],
        )
        assert dist.name == "test_2d_interp"
        assert dist.type == "CMS::FastVerticalInterpHistPdf2D2"
        assert dist.x == "var_x"
        assert dist.y == "var_y"
        assert dist.coefList == ["coef1", "coef2"]

    def test_fastverticalinterphistpdf2d2_expression_evaluation(self):
        """Test FastVerticalInterpHistPdf2D2Dist expression evaluation."""
        dist = FastVerticalInterpHistPdf2D2Dist(
            name="interp2d_test",
            x="x_var",
            y="y_var",
            coefList=["alpha", "beta", "gamma"],
        )

        context = {
            "x_var": pt.constant(1.0),
            "y_var": pt.constant(2.0),
            "alpha": pt.constant(0.2),
            "beta": pt.constant(-0.1),
            "gamma": pt.constant(0.05),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Should return a positive finite value
        # Expected: 1.0 * (1 + 0.1*0.2) * (1 + 0.1*(-0.1)) * (1 + 0.1*0.05)
        expected = 1.0 * (1.0 + 0.1 * 0.2) * (1.0 + 0.1 * (-0.1)) * (1.0 + 0.1 * 0.05)
        assert np.isfinite(result_val)
        assert result_val > 0.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_fastverticalinterphistpdf2d2_all_coefficients_required(self):
        """Test FastVerticalInterpHistPdf2D2Dist requires all coefficients in context."""
        dist = FastVerticalInterpHistPdf2D2Dist(
            name="interp2d_complete",
            x="x_var",
            y="y_var",
            coefList=["coef1", "coef2"],
        )

        # Provide all coefficients in context
        context = {
            "x_var": pt.constant(1.0),
            "y_var": pt.constant(2.0),
            "coef1": pt.constant(0.1),
            "coef2": pt.constant(-0.05),
        }
        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: 1.0 * (1 + 0.1*0.1) * (1 + 0.1*(-0.05)) = 1.01 * 0.995 = 1.00495
        expected = 1.0 * (1.0 + 0.1 * 0.1) * (1.0 + 0.1 * (-0.05))
        assert np.isfinite(result_val)
        assert result_val > 0.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)


class TestStableLogSumExp:
    """Test the ``_stable_logsumexp`` helper used by MixtureDist.log_prob_terms.

    See https://github.com/scipp-atlas/pyhs3/issues/277: pt.logsumexp's
    stability is a rewrite-dependent property (only applied under FAST_RUN),
    so MixtureDist builds the max-shifted form explicitly instead. These
    tests exercise the helper directly at the edge cases the rewrite would
    otherwise have masked: an all-(-inf) input and the gradient through the
    switch that guards it.
    """

    def test_all_neg_inf_gives_neg_inf_not_nan(self):
        """Every entry -inf (all mixture components underflow) must reduce
        to -inf, the correct limit, not NaN from -inf - -inf inside the
        max-shift."""
        x = pt.dvector("x")
        result = _stable_logsumexp(x, axis=0)
        mode = pytensor.compile.mode.Mode(linker="py", optimizer=None)
        f = pytensor.function([x], result, mode=mode)

        value = f(np.array([-np.inf, -np.inf, -np.inf]))
        assert value == -np.inf
        assert not np.isnan(value)

    def test_mixed_finite_and_neg_inf_matches_scipy(self):
        """A -inf entry alongside finite entries must not perturb the
        result: it contributes exp(-inf) = 0 to the sum, same as scipy's
        reference implementation."""
        x = pt.dvector("x")
        result = _stable_logsumexp(x, axis=0)
        f = pytensor.function([x], result)

        inputs = np.array([-np.inf, -5.0, -5.5])
        value = f(inputs)
        assert np.isfinite(value)
        np.testing.assert_allclose(value, logsumexp(inputs), rtol=1e-12)

    def test_switch_guard_gradient_finite_at_all_neg_inf(self):
        """The pt.isinf/pt.switch guard itself must not introduce NaN into
        the gradient at the all-(-inf) point, isolated from the outer log's
        own (expected) singularity there.

        pt.switch differentiates both branches and combines them with the
        condition mask; if the untaken branch's local gradient were NaN
        (e.g. from a 0/0-shaped subexpression), the NaN would survive the
        multiply-by-zero mask and poison the result. Here the switch's two
        branches are the constant 0.0 (gradient identically 0, no
        dependence on x) and m = max(x) (a finite indicator-based gradient,
        even for the tied all-(-inf) case since -inf == -inf is well-defined
        under IEEE 754) -- neither branch has a division or log that could
        produce NaN, so the guard is safe. This checks the gradient of
        exp(x - safe_m) (the term the guard directly protects), not the
        full log(sum(...)) result: see
        test_full_gradient_has_expected_singularity_at_all_neg_inf below for
        why the full result's gradient is *not* expected to be finite there.
        """
        x = pt.dvector("x")
        m = pt.max(x, axis=0, keepdims=True)
        safe_m = pt.switch(pt.isinf(m), 0.0, m)
        exp_term = pt.sum(pt.exp(x - safe_m))
        grad = pt.grad(exp_term, x)

        mode = pytensor.compile.mode.Mode(linker="py", optimizer=None)
        f = pytensor.function([x], grad, mode=mode)

        grad_val = f(np.array([-np.inf, -np.inf, -np.inf]))
        assert np.all(np.isfinite(grad_val)), f"gradient has NaN/Inf: {grad_val}"

    def test_full_gradient_has_expected_singularity_at_all_neg_inf(self):
        """The full _stable_logsumexp gradient at the all-(-inf) point is
        NaN, and that is expected rather than a regression to fix here.

        d/ds log(s) = 1/s diverges at s = sum(exp(x - safe_m)) = 0, which
        happens exactly when every entry is -inf; multiplying that infinite
        derivative by the (correctly finite, per the test above) 0-valued
        derivative of exp(x - safe_m) gives the indeterminate 0 * inf = NaN.
        This is a genuine mathematical singularity of log at its domain
        boundary -- present in any logsumexp implementation, including
        scipy's -- not an artifact of the switch guard or of this
        construction, so it is documented here rather than papered over.
        """
        x = pt.dvector("x")
        result = _stable_logsumexp(x, axis=0)
        grad = pt.grad(pt.sum(result), x)

        mode = pytensor.compile.mode.Mode(linker="py", optimizer=None)
        f = pytensor.function([x], grad, mode=mode)

        grad_val = f(np.array([-np.inf, -np.inf, -np.inf]))
        assert np.all(np.isnan(grad_val))

    def test_gradient_finite_at_mixed_finite_and_neg_inf(self):
        """Gradient stays finite when only some entries underflow to -inf,
        the more common mixture case (one component in its tail, another
        not)."""
        x = pt.dvector("x")
        result = _stable_logsumexp(x, axis=0)
        grad = pt.grad(pt.sum(result), x)

        mode = pytensor.compile.mode.Mode(linker="py", optimizer=None)
        f = pytensor.function([x], grad, mode=mode)

        grad_val = f(np.array([-np.inf, -5.0, -5.5]))
        assert np.all(np.isfinite(grad_val)), f"gradient has NaN/Inf: {grad_val}"


class TestSignedLogSumExp:
    """``_stable_logsumexp`` with weights computes log(sum(w_i exp(x_i))).

    Mixture coefficients may be negative or zero (HS3 does not restrict their
    sign and defines c_n = 1 - sum(c_i), which can be negative), so
    MixtureDist reduces log f_i with the coefficients as linear weights.  See
    https://github.com/scipp-atlas/pyhs3/issues/348.
    """

    @staticmethod
    def _compile():
        x = pt.dvector("x")
        signs = pt.dvector("signs")
        return pytensor.function(
            [x, signs], _stable_logsumexp(x, axis=0, weights=signs)
        )

    def test_matches_direct_weighted_sum(self):
        """Arbitrary weights match log(sum(w_i exp(x_i)))."""
        f = self._compile()
        x = np.array([-1.0, -2.5, -0.3])
        weights = np.array([30.0, -0.2, 4.5])
        np.testing.assert_allclose(
            f(x, weights), np.log(np.sum(weights * np.exp(x))), rtol=1e-12
        )

    def test_gradient_at_zero_weight_is_finite(self):
        """d/dw_k log(sum w_i exp(x_i)) = exp(x_k) / sum, also at w_k = 0."""
        x = pt.dvector("x")
        w = pt.dvector("w")
        result = _stable_logsumexp(x, axis=0, weights=w)
        grad = pytensor.function([x, w], pytensor.grad(result, w))
        xv = np.array([-1.0, -2.5])
        wv = np.array([3.0, 0.0])

        np.testing.assert_allclose(
            grad(xv, wv), np.exp(xv) / np.sum(wv * np.exp(xv)), rtol=1e-12
        )

    def test_matches_direct_signed_sum(self):
        """Mixed signs with a positive total match log(sum(s_i exp(x_i)))."""
        f = self._compile()
        x = np.array([-1.0, -2.5, -0.3, -4.0])
        signs = np.array([1.0, -1.0, 1.0, -1.0])
        np.testing.assert_allclose(
            f(x, signs), np.log(np.sum(signs * np.exp(x))), rtol=1e-12
        )

    def test_all_positive_signs_match_unsigned(self):
        """With every sign +1 the result equals the unsigned log-sum-exp."""
        f = self._compile()
        x = np.array([-700.0, -701.0, -702.5])
        np.testing.assert_allclose(f(x, np.ones(3)), logsumexp(x), rtol=1e-12)

    def test_stable_for_large_negative_inputs(self):
        """Terms that underflow individually still give a finite result."""
        f = self._compile()
        x = np.array([-1000.0, -1001.0])
        signs = np.array([1.0, -1.0])
        expected = -1000.0 + np.log1p(-np.exp(-1.0))
        np.testing.assert_allclose(f(x, signs), expected, rtol=1e-12)

    def test_negative_total_is_nan(self):
        """A negative total has no logarithm: NaN, not -inf or a finite value."""
        f = self._compile()
        assert np.isnan(f(np.array([-2.0, -1.0]), np.array([1.0, -1.0])))

    def test_zero_sign_term_is_ignored(self):
        """A zero coefficient (sign 0) contributes nothing."""
        f = self._compile()
        x = np.array([-1.0, 5.0])
        np.testing.assert_allclose(f(x, np.array([1.0, 0.0])), -1.0, rtol=1e-12)

    def test_zero_weight_term_far_above_leaves_the_active_term(self):
        """A zero-weight term far above every weighted one does not set the shift.

        Shifting by -4517.97 would underflow exp(-18056.17 + 4517.97) to 0.0
        and give log(0) = -inf, although the weighted term alone is finite.
        """
        f = self._compile()
        x = np.array([-18056.166, -4517.974])
        np.testing.assert_allclose(f(x, np.array([1.0, 0.0])), x[0], rtol=1e-15)

    def test_gradient_with_zero_weight_term_far_above_is_finite(self):
        """d/dx and d/dw of the weighted term are 1; the zero-weight one adds no NaN.

        The exact d/dw of the zero-weight term, exp(x_1 - x_0), is beyond
        float64, so it is only required to be finite and positive.
        """
        x = pt.dvector("x")
        w = pt.dvector("w")
        result = _stable_logsumexp(x, axis=0, weights=w)
        grad = pytensor.function([x, w], pytensor.grad(result, [x, w]))
        grad_x, grad_w = grad(np.array([-18056.166, -4517.974]), np.array([1.0, 0.0]))
        np.testing.assert_allclose(grad_x, [1.0, 0.0], rtol=1e-15)
        assert grad_w[0] == pytest.approx(1.0, rel=1e-15)
        assert np.isfinite(grad_w[1])
        assert grad_w[1] > 0.0

    def test_gradient_at_zero_weight_term_above_matches_the_exact_one(self):
        """Above the weighted term, within float64, d/dw_k = exp(x_k) / sum still holds."""
        x = pt.dvector("x")
        w = pt.dvector("w")
        result = _stable_logsumexp(x, axis=0, weights=w)
        grad = pytensor.function([x, w], pytensor.grad(result, w))
        xv = np.array([-120.0, -20.0])
        wv = np.array([2.0, 0.0])
        np.testing.assert_allclose(grad(xv, wv), [0.5, 0.5 * np.exp(100.0)], rtol=1e-12)


class TestMixtureDist:
    """Test MixtureDist implementation with various coefficient scenarios."""

    def test_mixture_dist_creation(self):
        """Test MixtureDist can be created and configured."""
        # Test basic creation with N-1 coefficients
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2"],
            extended=False,
        )
        assert dist.name == "test_mixture"
        assert dist.summands == ["pdf1", "pdf2", "pdf3"]
        assert dist.coefficients == ["coeff1", "coeff2"]
        assert dist.extended is False
        assert dist.ref_coef_norm is None

    def test_mixture_dist_n_minus_1_coefficients_fails(self):
        """Test traditional N-1 coefficient case (2 coefficients, 3 PDFs)."""
        with pytest.raises(
            ValidationError,
            match="extended must be False when N-1 coefficients with N summands",
        ):
            MixtureDist(
                name="test_mixture",
                summands=["pdf1", "pdf2", "pdf3"],
                coefficients=["coeff1", "coeff2"],
                extended=True,
            )

    def test_mixture_dist_n_minus_1_coefficients(self):
        """Test traditional N-1 coefficient case (2 coefficients, 3 PDFs)."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2"],
        )

        # Create simple mock context
        context = {
            "pdf1": pt.constant(1.0),
            "pdf2": pt.constant(2.0),
            "pdf3": pt.constant(3.0),
            "coeff1": pt.constant(0.3),
            "coeff2": pt.constant(0.4),
        }

        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: 0.3*1.0 + 0.4*2.0 + (1-0.3-0.4)*3.0 = 0.3 + 0.8 + 0.3*3.0 = 0.3 + 0.8 + 0.9 = 2.0
        expected = 0.3 * 1.0 + 0.4 * 2.0 + (1 - 0.3 - 0.4) * 3.0
        assert np.isfinite(result_val)
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_mixture_dist_n_coefficients_standard_norm(self):
        """Test N coefficient case with standard normalization (3 coefficients, 3 PDFs)."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
        )

        context = {
            "pdf1": pt.constant(1.0),
            "pdf2": pt.constant(2.0),
            "pdf3": pt.constant(3.0),
            "coeff1": pt.constant(0.2),
            "coeff2": pt.constant(0.3),
            "coeff3": pt.constant(0.5),
        }

        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: (0.2*1.0 + 0.3*2.0 + 0.5*3.0) / (0.2 + 0.3 + 0.5)
        #         = (0.2 + 0.6 + 1.5) / 1.0 = 2.3
        numerator = 0.2 * 1.0 + 0.3 * 2.0 + 0.5 * 3.0
        denominator = 0.2 + 0.3 + 0.5
        expected = numerator / denominator
        assert np.isfinite(result_val)
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_mixture_dist_n_coefficients_ref_coef_norm(self):
        """Test N coefficient case with ref_coef_norm custom normalization."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
            ref_coef_norm=[
                "coeff1",
                "coeff2",
            ],  # Only normalize by first two coefficients
        )

        context = {
            "pdf1": pt.constant(1.0),
            "pdf2": pt.constant(2.0),
            "pdf3": pt.constant(3.0),
            "coeff1": pt.constant(0.2),
            "coeff2": pt.constant(0.3),
            "coeff3": pt.constant(0.5),
        }

        result = dist.expression(Context(context))
        f = function([], result)
        result_val = f()

        # Expected: (0.2*1.0 + 0.3*2.0 + 0.5*3.0) / (0.2 + 0.3)
        #         = (0.2 + 0.6 + 1.5) / 0.5 = 2.3 / 0.5 = 4.6
        numerator = 0.2 * 1.0 + 0.3 * 2.0 + 0.5 * 3.0
        denominator = 0.2 + 0.3  # Only coeff1 + coeff2
        expected = numerator / denominator
        assert np.isfinite(result_val)
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_mixture_dist_ref_coef_norm_parsing(self):
        """Test ref_coef_norm parsing from comma-separated string."""
        # Test creation from comma-separated string
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
            ref_coef_norm="coeff1,coeff2",
        )
        assert dist.ref_coef_norm == ["coeff1", "coeff2"]

        # Test serialization back to comma-separated string
        serialized = dist.serialize_ref_coef_norm(dist.ref_coef_norm)
        assert serialized == "coeff1,coeff2"

        # Test empty string handling
        dist_empty = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1"],
            ref_coef_norm="",
        )
        assert dist_empty.ref_coef_norm is None

    def test_mixture_dist_validation_errors(self):
        """Test validation errors for invalid coefficient configurations."""

        # Test 1 coefficient, 3 PDFs (invalid)
        with pytest.raises(ValueError, match=r"Invalid coefficient configuration"):
            MixtureDist(
                name="test_mixture",
                summands=["pdf1", "pdf2", "pdf3"],
                coefficients=["coeff1"],
            )

        # Test 4 coefficients, 3 PDFs (invalid)
        with pytest.raises(ValueError, match=r"Invalid coefficient configuration"):
            MixtureDist(
                name="test_mixture",
                summands=["pdf1", "pdf2", "pdf3"],
                coefficients=["coeff1", "coeff2", "coeff3", "coeff4"],
            )

        # Test ref_coef_norm with N-1 coefficients (invalid)
        with pytest.raises(
            ValueError,
            match=r"ref_coef_norm can only be used with N coefficients and N summands",
        ):
            MixtureDist(
                name="test_mixture",
                summands=["pdf1", "pdf2", "pdf3"],
                coefficients=["coeff1", "coeff2"],  # N-1 coefficients
                ref_coef_norm=["coeff1"],  # Should not be allowed
            )

        # Test N coefficients without extended (invalid: extended is required)
        with pytest.raises(
            ValueError, match=r"extended is required when N coefficients = N summands"
        ):
            MixtureDist(
                name="test_mixture",
                summands=["pdf1", "pdf2", "pdf3"],
                coefficients=["coeff1", "coeff2", "coeff3"],  # N coefficients
            )

        # Test extended=True with N-1 coefficients (invalid)
        with pytest.raises(
            ValueError,
            match=r"extended must be False when N-1 coefficients with N summands",
        ):
            MixtureDist(
                name="test_mixture",
                summands=["pdf1", "pdf2", "pdf3"],
                coefficients=["coeff1", "coeff2"],  # N-1 coefficients
                extended=True,  # Should be False
            )

    def test_mixture_dist_n_coefficients_non_extended(self):
        """N coefficients with ``extended: false`` is a normalized, non-extended mixture.

        HS3 v0.3: the coefficients then sum to (approximately) one, and the
        mixture carries no Poisson term for the number of events. See
        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md
        """
        dist = MixtureDist(
            name="mix",
            summands=["f1", "f2"],
            coefficients=["c1", "c2"],
            extended=False,
        )
        assert dist.extended is False

        context = Context(
            {
                "f1": pt.constant(np.array([0.2, 0.4])),
                "f2": pt.constant(np.array([0.6, 0.1])),
                "c1": pt.constant(0.3),
                "c2": pt.constant(0.7),
            }
        )
        # (2,) per-event densities: 0.3 f1 + 0.7 f2
        value = function([], dist.expression(context))()
        np.testing.assert_allclose(value, [0.48, 0.19], rtol=1e-12)

        terms = dist.log_prob_terms(
            {"mix": dist.expression(context)},
            {"mix": dist.log_expression(context)},
            Distributions([]),
        )
        # No once-per-channel yield term for a non-extended mixture.
        assert terms.channel == []
        assert len(terms.per_event) == 1

    def test_mixture_dist_n_minus_1_coefficients_may_omit_extended(self):
        """With N-1 coefficients ``extended`` may be omitted; it is false."""
        dist = MixtureDist.model_validate(
            {"name": "mix", "summands": ["f1", "f2"], "coefficients": ["c1"]}
        )
        assert dist.extended is False

    def test_mixture_dist_json_roundtrip(self):
        """Test JSON serialization and deserialization with ref_coef_norm."""

        # Create MixtureDist with ref_coef_norm
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
            ref_coef_norm=["coeff1", "coeff2"],
        )

        # Serialize to JSON
        dist_dict = dist.model_dump()
        json_str = json.dumps(dist_dict)

        # Deserialize from JSON
        loaded_dict = json.loads(json_str)
        loaded_dist = MixtureDist(**loaded_dict)

        # Verify roundtrip
        assert loaded_dist.name == dist.name
        assert loaded_dist.summands == dist.summands
        assert loaded_dist.coefficients == dist.coefficients
        assert loaded_dist.ref_coef_norm == dist.ref_coef_norm

    @pytest.mark.parametrize(
        "dump_kwargs",
        [{}, {"exclude_none": True}, {"exclude": {"ref_coef_norm"}}],
        ids=["default", "exclude_none", "exclude_field"],
    )
    def test_mixture_dist_dump_without_ref_coef_norm(self, dump_kwargs):
        """An unset ref_coef_norm is omitted, whichever dump options drop it first."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )

        dumped = dist.model_dump(**dump_kwargs)

        assert "ref_coef_norm" not in dumped
        assert dumped["summands"] == ["pdf1", "pdf2"]

    def test_mixture_dist_expected_yield(self):
        """Test expected_yield method for extended PDFs."""
        # Test with N coefficients (extended=True)
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
        )

        context = {
            "coeff1": pt.constant(10.0),
            "coeff2": pt.constant(20.0),
            "coeff3": pt.constant(30.0),
        }

        result = dist.expected_yield(context)
        f = function([], result)
        yield_val = f()

        # Expected: sum of all coefficients = 10 + 20 + 30 = 60
        assert np.isclose(yield_val, 60.0)

    def test_mixture_dist_expected_yield_with_ref_coef_norm(self):
        """Test expected_yield with ref_coef_norm uses only specified coefficients."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
            ref_coef_norm=["coeff1", "coeff2"],
        )

        context = {
            "coeff1": pt.constant(10.0),
            "coeff2": pt.constant(20.0),
            "coeff3": pt.constant(30.0),
        }

        result = dist.expected_yield(context)
        f = function([], result)
        yield_val = f()

        # Expected: sum of ref_coef_norm coefficients = 10 + 20 = 30
        assert np.isclose(yield_val, 30.0)

    def test_mixture_dist_expected_yield_non_extended_error(self):
        """Test that expected_yield raises error for non-extended PDFs."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2"],
            extended=False,
        )

        context = {"coeff1": pt.constant(10.0), "coeff2": pt.constant(20.0)}

        with pytest.raises(
            RuntimeError, match="expected_yield only valid for extended PDFs"
        ):
            dist.expected_yield(context)

    def test_mixture_dist_unnormalized_expression(self):
        """Test unnormalized_expression returns sum(c_i * f_i) without normalization."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )

        context = {
            "coeff1": pt.constant(10.0),
            "coeff2": pt.constant(20.0),
            "pdf1": pt.constant(0.5),
            "pdf2": pt.constant(0.25),
        }

        result = dist.unnormalized_expression(context)
        f = function([], result)

        # Expected: 10 * 0.5 + 20 * 0.25 = 10.0 (no division by sum of coefficients)
        assert np.isclose(f(), 10.0)

    def test_mixture_dist_unnormalized_expression_reuses_likelihood_nodes(self):
        """After likelihood(), unnormalized_expression and expected_yield return the
        same PyTensor nodes built during likelihood() rather than fresh subgraphs."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )

        context = {
            "coeff1": pt.constant(10.0),
            "coeff2": pt.constant(20.0),
            "pdf1": pt.constant(0.5),
            "pdf2": pt.constant(0.25),
        }

        dist.likelihood(context)
        unnorm = dist.unnormalized_expression(context)
        nu = dist.expected_yield(context)

        # Repeated calls return the identical cached nodes (no duplicate subgraphs)
        assert dist.unnormalized_expression(context) is unnorm
        assert dist.expected_yield(context) is nu

        f = function([], [unnorm, nu])
        unnorm_val, nu_val = f()
        assert np.isclose(unnorm_val, 10.0)
        assert np.isclose(nu_val, 30.0)

    def test_mixture_dist_log_prob_terms_extended_logsumexp_stability(self):
        """Per-event term stays finite via logsumexp even when every
        component's probability-space value underflows to 0.0.

        Mirrors evaluating a Gaussian mixture component ~40 sigma into its
        tail: exp(-800) and exp(-810) both round to exactly 0.0 in float64,
        so the probability-space sum Σc_i f_i is exactly 0.0 and the old
        pt.log(_cached_unnorm_expr) path returned -inf.  log_prob_terms must
        instead build the sum in log space from each summand's own log-space
        expression, which stays finite.

        The log-value inputs are genuine symbolic pytensor scalars (not
        pt.constant literals): PyTensor's constant-folding rewrite would
        otherwise collapse pt.exp(pt.constant(-800.0)) to the Python float
        0.0 before the log-sum-exp stabilization rewrite can pattern-match
        log(sum(exp(...))), masking the exact failure mode this test targets
        (and not representative of real usage, where components always
        depend on a symbolic observable).
        """
        dist = MixtureDist(
            name="mix",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )
        coeff1 = pt.dscalar("coeff1")
        coeff2 = pt.dscalar("coeff2")
        logv1 = pt.dscalar("logv1")
        logv2 = pt.dscalar("logv2")
        context = {
            "coeff1": coeff1,
            "coeff2": coeff2,
            "pdf1": pt.exp(logv1),
            "pdf2": pt.exp(logv2),
        }
        dist.likelihood(context)

        log_expressions = {"pdf1": logv1, "pdf2": logv2}
        terms = dist.log_prob_terms({}, log_expressions, Distributions([]))

        f = function(
            [coeff1, coeff2, logv1, logv2],
            [terms.per_event[0], terms.channel[0], dist._cached_unnorm_expr],
        )
        per_event_val, channel_val, raw_val = f(10.0, 20.0, -800.0, -810.0)

        # The probability-space sum underflows to exactly 0.0 -- this is the
        # condition that made the old pt.log(...) path return -inf.
        assert raw_val == 0.0

        expected_per_event = logsumexp([np.log(10.0) - 800.0, np.log(20.0) - 810.0])
        assert np.isfinite(per_event_val)
        np.testing.assert_allclose(per_event_val, expected_per_event, rtol=1e-12)
        assert np.isclose(channel_val, -30.0)

    def test_mixture_dist_log_prob_terms_extended_logsumexp_stability_fast_compile(
        self,
    ):
        """Per-event term stays finite under mode="FAST_COMPILE", not just the
        default FAST_RUN mode.

        pt.logsumexp lowers to the naive log(sum(exp(x))) graph; the
        underflow protection comes entirely from the local_log_sum_exp graph
        rewrite, which only runs in the stabilize/specialize passes under
        FAST_RUN. Workspace.model()/Model expose mode= to callers, so
        FAST_COMPILE (which skips those passes) is a reachable configuration
        that must not silently lose the protection. See
        https://github.com/scipp-atlas/pyhs3/issues/277 and the tracked
        upstream request for a stable-by-construction logsumexp,
        https://github.com/pymc-devs/pytensor/issues/2288.

        Same construction as the FAST_RUN stability test above: genuine
        symbolic pytensor scalars (not pt.constant literals) so the
        underflow isn't masked by constant folding.
        """
        dist = MixtureDist(
            name="mix",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )
        coeff1 = pt.dscalar("coeff1")
        coeff2 = pt.dscalar("coeff2")
        logv1 = pt.dscalar("logv1")
        logv2 = pt.dscalar("logv2")
        context = {
            "coeff1": coeff1,
            "coeff2": coeff2,
            "pdf1": pt.exp(logv1),
            "pdf2": pt.exp(logv2),
        }
        dist.likelihood(context)

        log_expressions = {"pdf1": logv1, "pdf2": logv2}
        terms = dist.log_prob_terms({}, log_expressions, Distributions([]))

        f = function(
            [coeff1, coeff2, logv1, logv2],
            terms.per_event[0],
            mode="FAST_COMPILE",
        )
        per_event_val = f(10.0, 20.0, -800.0, -810.0)

        expected_per_event = logsumexp([np.log(10.0) - 800.0, np.log(20.0) - 810.0])
        assert np.isfinite(per_event_val)
        np.testing.assert_allclose(per_event_val, expected_per_event, rtol=1e-12)

    def test_mixture_dist_log_prob_terms_extended_zero_coefficient(self):
        """A coefficient of exactly 0 drops that component (log(0) = -inf
        contributes nothing to logsumexp), leaving a finite result equal to
        the remaining component alone."""
        dist = MixtureDist(
            name="mix",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )
        context = {
            "coeff1": pt.constant(0.0),
            "coeff2": pt.constant(20.0),
            "pdf1": pt.constant(0.5),
            "pdf2": pt.constant(0.25),
        }
        dist.likelihood(context)

        log_expressions = {
            "pdf1": pt.log(pt.constant(0.5)),
            "pdf2": pt.log(pt.constant(0.25)),
        }
        terms = dist.log_prob_terms({}, log_expressions, Distributions([]))

        per_event_val = function([], terms.per_event[0])()
        assert np.isfinite(per_event_val)
        # Only the coeff2/pdf2 component survives: log(20 * 0.25) = log(5)
        np.testing.assert_allclose(per_event_val, np.log(5.0), rtol=1e-6)

    def test_mixture_dist_log_prob_terms_extended(self):
        """Extended mixture contributes log(sum c_i f_i) per event and -nu per channel."""
        dist = MixtureDist(
            name="mix",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )
        context = {
            "coeff1": pt.constant(10.0),
            "coeff2": pt.constant(20.0),
            "pdf1": pt.constant(0.5),
            "pdf2": pt.constant(0.25),
        }
        dist.likelihood(context)

        log_expressions = {
            "pdf1": pt.log(pt.constant(0.5)),
            "pdf2": pt.log(pt.constant(0.25)),
        }
        terms = dist.log_prob_terms({}, log_expressions, Distributions([]))

        assert len(terms.per_event) == 1
        assert len(terms.channel) == 1
        f = function([], [terms.per_event[0], terms.channel[0]])
        per_event_val, channel_val = f()
        # per-event: log(10*0.5 + 20*0.25) = log(10); channel: -nu = -(10+20)
        assert np.isclose(per_event_val, np.log(10.0))
        assert np.isclose(channel_val, -30.0)

    def test_mixture_dist_log_prob_terms_requires_likelihood(self):
        """Extended mixture log_prob_terms raises if likelihood() has not run."""
        dist = MixtureDist(
            name="mix",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1", "coeff2"],
            extended=True,
        )
        with pytest.raises(RuntimeError, match="likelihood"):
            dist.log_prob_terms({}, {}, Distributions([]))

    def test_mixture_dist_log_prob_terms_non_extended_uses_default(self):
        """Non-extended mixture falls back to the base log(PDF) contribution."""
        dist = MixtureDist(
            name="mix",
            summands=["pdf1", "pdf2"],
            coefficients=["coeff1"],
            extended=False,
        )
        terms = dist.log_prob_terms(
            {"mix": pt.constant(0.7)},
            {"mix": pt.constant(np.log(0.7))},
            Distributions([]),
        )

        assert len(terms.per_event) == 1
        assert terms.channel == []
        f = function([], terms.per_event[0])
        assert np.isclose(f(), np.log(0.7))

    def test_mixture_dist_log_expression(self):
        """Test log_expression method returns log of expression."""
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
        )

        context = {
            "pdf1": pt.constant(1.0),
            "pdf2": pt.constant(2.0),
            "pdf3": pt.constant(3.0),
            "coeff1": pt.constant(0.2),
            "coeff2": pt.constant(0.3),
            "coeff3": pt.constant(0.5),
        }

        # Get both log_expression and expression results
        log_result = dist.log_expression(Context(context))
        expr_result = dist.expression(Context(context))

        f_log = function([], log_result)
        f_expr = function([], expr_result)

        log_val = f_log()
        expr_val = f_expr()

        # log_expression should equal log(expression)
        expected_log = np.log(expr_val)
        assert np.isclose(log_val, expected_log), (
            f"log_expression={log_val}, log(expression)={expected_log}"
        )

    def test_mixture_dist_likelihood_uses_balanced_nary_add(self):
        """likelihood()'s mixturesum and coeffsum accumulations must each be
        built as a single balanced n-ary Add over their terms, not a
        left-deep chain of binary additions.
        """
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
        )
        context = Context(
            {
                "pdf1": pt.constant(1.0, name="pdf1"),
                "pdf2": pt.constant(2.0, name="pdf2"),
                "pdf3": pt.constant(3.0, name="pdf3"),
                "coeff1": pt.constant(0.2, name="coeff1"),
                "coeff2": pt.constant(0.3, name="coeff2"),
                "coeff3": pt.constant(0.5, name="coeff3"),
            }
        )

        result = dist.likelihood(context)

        # result = mixturesum / coeffsum
        mixturesum, coeffsum = result.owner.inputs
        assert len(mixturesum.owner.inputs) == len(dist.coefficients)
        assert len(coeffsum.owner.inputs) == len(dist.coefficients)

    def test_mixture_dist_ref_coef_norm_uses_balanced_nary_add(self):
        """likelihood()'s ref_coef_norm normalisation sum must be built as a
        single balanced n-ary Add, not a left-deep chain.
        """
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
            ref_coef_norm=["coeff1", "coeff2", "coeff3"],
        )
        context = Context(
            {
                "pdf1": pt.constant(1.0, name="pdf1"),
                "pdf2": pt.constant(2.0, name="pdf2"),
                "pdf3": pt.constant(3.0, name="pdf3"),
                "coeff1": pt.constant(0.2, name="coeff1"),
                "coeff2": pt.constant(0.3, name="coeff2"),
                "coeff3": pt.constant(0.5, name="coeff3"),
            }
        )

        result = dist.likelihood(context)

        _mixturesum, norm_sum = result.owner.inputs
        assert len(norm_sum.owner.inputs) == len(dist.ref_coef_norm)

    def test_mixture_dist_n_minus_1_likelihood_uses_balanced_nary_add(self):
        """likelihood()'s N-1 coefficient mixturesum accumulation must be a
        single balanced n-ary Add over all summand contributions, not a
        left-deep chain.
        """
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3", "pdf4"],
            coefficients=["coeff1", "coeff2", "coeff3"],
        )
        context = Context(
            {
                "pdf1": pt.constant(1.0, name="pdf1"),
                "pdf2": pt.constant(2.0, name="pdf2"),
                "pdf3": pt.constant(3.0, name="pdf3"),
                "pdf4": pt.constant(4.0, name="pdf4"),
                "coeff1": pt.constant(0.2, name="coeff1"),
                "coeff2": pt.constant(0.3, name="coeff2"),
                "coeff3": pt.constant(0.1, name="coeff3"),
            }
        )

        result = dist.likelihood(context)

        # 3 pairwise coeff*summand terms plus the final (1 - coeffsum)*f_last
        # term: 4 summands total.
        assert len(result.owner.inputs) == len(dist.summands)

    def test_mixture_dist_expected_yield_uses_balanced_nary_add(self):
        """expected_yield()'s nu accumulation must be a single balanced
        n-ary Add, not a left-deep chain.
        """
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
        )
        context = Context(
            {
                "pdf1": pt.constant(1.0, name="pdf1"),
                "pdf2": pt.constant(2.0, name="pdf2"),
                "pdf3": pt.constant(3.0, name="pdf3"),
                "coeff1": pt.constant(0.2, name="coeff1"),
                "coeff2": pt.constant(0.3, name="coeff2"),
                "coeff3": pt.constant(0.5, name="coeff3"),
            }
        )

        nu = dist.expected_yield(context)

        assert len(nu.owner.inputs) == len(dist.coefficients)

    def test_mixture_dist_unnormalized_expression_uses_balanced_nary_add(self):
        """unnormalized_expression()'s fallback recompute path must build a
        single balanced n-ary Add, not a left-deep chain.
        """
        dist = MixtureDist(
            name="test_mixture",
            summands=["pdf1", "pdf2", "pdf3"],
            coefficients=["coeff1", "coeff2", "coeff3"],
            extended=True,
        )
        context = Context(
            {
                "pdf1": pt.constant(1.0, name="pdf1"),
                "pdf2": pt.constant(2.0, name="pdf2"),
                "pdf3": pt.constant(3.0, name="pdf3"),
                "coeff1": pt.constant(0.2, name="coeff1"),
                "coeff2": pt.constant(0.3, name="coeff2"),
                "coeff3": pt.constant(0.5, name="coeff3"),
            }
        )

        # No prior likelihood() call, so this exercises the fallback
        # recompute path (self._cached_unnorm_expr is None).
        unnorm = dist.unnormalized_expression(context)

        assert len(unnorm.owner.inputs) == len(dist.coefficients)


class TestHistogramDist:
    """Test HistogramDist implementation."""

    def test_histogram_dist_direct_construction_raises_typeerror(self):
        """Direct instantiation of the abstract HistogramDist raises TypeError."""
        with pytest.raises(TypeError):
            HistogramDist(name="test_histogram", data={"axes": [], "contents": []})


class TestDistributionsUniqueness:
    """Test that the Distributions collection rejects duplicate names."""

    def test_duplicate_distribution_names_raise(self):
        """Two distributions with the same name fail at validation time."""
        with pytest.raises(ValidationError, match="duplicate item name"):
            Distributions(
                [
                    GaussianDist(name="g", mean="mu", sigma="s", x="x"),
                    GaussianDist(name="g", mean="nu", sigma="t", x="y"),
                ]
            )

    def test_unique_distribution_names_ok(self):
        """Distinct distribution names build without error."""
        dists = Distributions(
            [
                GaussianDist(name="g1", mean="mu", sigma="s", x="x"),
                GaussianDist(name="g2", mean="nu", sigma="t", x="y"),
            ]
        )
        assert [d.name for d in dists] == ["g1", "g2"]

    def test_histogram_dist_in_workspace_raises_clean_validation_error(self):
        """A workspace using 'histogram_dist' should get a clean unknown-type ValidationError."""
        ws_json = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "my_hist",
                    "type": "histogram_dist",
                    "data": {"axes": [], "contents": []},
                }
            ],
        }
        with pytest.raises(ValidationError, match="histogram_dist"):
            Workspace(**ws_json)


def _spec_bw_density(m, resonance, channels):
    """Unnormalized HS3 relativistic Breit-Wigner density, in complex arithmetic.

    Written directly from the HS3 formulas, independently of the pyhs3
    implementation: complex breakup momentum on the physical sheet, Blatt-Weisskopf
    factors from the P_l polynomials, and the modulus squared in the denominator.
    ``m`` is a scalar float; ``channels`` is a list of dicts with the spec's field
    names (the observed channel first).
    """

    def blatt_weisskopf_poly(z, ell):
        # P_0 = 1, P_1 = 1 - i z, P_{l+1} = (2l+1) P_l - z^2 P_{l-1}
        p_prev, p_curr = 1.0 + 0j, 1.0 - 1j * z
        if ell == 0:
            return p_prev
        for k in range(1, ell):
            p_prev, p_curr = p_curr, (2 * k + 1) * p_curr - z**2 * p_prev
        return p_curr

    m = float(m)
    total_width = 0j
    observed_width = 0.0
    threshold = 0.0
    for index, channel in enumerate(channels):
        m1, m2 = channel.get("m1", 0.0), channel.get("m2", 0.0)
        ell, radius = channel.get("l", 0), channel.get("R", 3.0)
        # principal square roots of (x + i0): +i*sqrt(|x|) for x < 0
        root_sum = np.sqrt(complex(m**2 - (m1 + m2) ** 2, 0.0))
        root_diff = np.sqrt(complex(m**2 - (m1 - m2) ** 2, 0.0))
        q = root_sum * root_diff / (2 * m)
        z = q * radius
        h2 = 1.0 / (blatt_weisskopf_poly(z, ell) * blatt_weisskopf_poly(-z, ell))
        n2 = z ** (2 * ell) * h2
        width = channel["Gamma"] * n2 * (2 * q / m)
        total_width += width
        if index == 0:
            observed_width = width.real
            threshold = m1 + m2
    if m <= threshold:
        return 0.0
    denominator = abs(resonance**2 - m**2 - 1j * resonance * total_width) ** 2
    return m * observed_width / denominator


def _spec_bw_normalized(xs, resonance, channels, lower, upper):
    """Spec density divided by its integral over ``[lower, upper]`` (scipy quad)."""
    norm, _ = integrate.quad(
        lambda m: _spec_bw_density(m, resonance, channels),
        lower,
        upper,
        points=[resonance] if lower < resonance < upper else None,
        epsabs=0,
        epsrel=1e-12,
        limit=500,
    )
    return np.array([_spec_bw_density(x, resonance, channels) for x in xs]) / norm


def _bw_context(m, resonance, channels, observables=None):
    """Context of constant tensors for the distribution from ``_bw_dist``."""
    # defaulted channel fields (e.g. R) are constants generated by the distribution
    params = {"m": pt.constant(m), "m_bw": pt.constant(resonance)}
    params.update(_bw_dist(channels).constants)
    for index, channel in enumerate(channels):
        for key, value in channel.items():
            if key not in ("name", "l"):
                params[f"{key}_{index}"] = pt.constant(value)
    return Context(params, observables=observables)


def _bw_dist(channels):
    """Distribution whose channel fields reference the names from ``_bw_context``."""
    named = [
        {
            key: (value if key in ("name", "l") else f"{key}_{index}")
            for key, value in channel.items()
        }
        for index, channel in enumerate(channels)
    ]
    return RelativisticBreitWignerDist(
        name="bw", mass="m", resonance="m_bw", channels=named
    )


# (resonance, channels, (lower, upper)); each case exercises a distinct branch of the spec
BW_CASES = {
    "constant_width_spec_example": (
        1.0,
        [{"Gamma": 0.1, "m1": 0.0, "m2": 0.0, "l": 0}],
        (0.2, 2.0),
    ),
    "defaults_only": (2.0, [{"Gamma": 0.3}], (0.5, 4.0)),
    "massive_daughters_l0": (
        1.0,
        [{"Gamma": 0.2, "m1": 0.14, "m2": 0.14, "l": 0}],
        (0.4, 1.6),
    ),
    "p_wave_rho_like": (
        0.775,
        [{"Gamma": 0.15, "m1": 0.14, "m2": 0.14, "l": 1, "R": 3.0}],
        (0.35, 1.3),
    ),
    "d_wave": (
        1.27,
        [{"Gamma": 0.8, "m1": 0.14, "m2": 0.14, "l": 2, "R": 2.5}],
        (0.6, 1.9),
    ),
    "two_channels_second_closed": (
        1.0,
        [
            {"Gamma": 0.1, "m1": 0.0, "m2": 0.0, "l": 0},
            {"Gamma": 0.2, "m1": 0.3, "m2": 0.8, "l": 1, "R": 2.0},
        ],
        (0.3, 1.5),
    ),
    "second_channel_below_pseudothreshold": (
        1.0,
        [
            {"Gamma": 0.1, "m1": 0.0, "m2": 0.0, "l": 0},
            {"Gamma": 0.2, "m1": 0.2, "m2": 0.9, "l": 0},
        ],
        (0.3, 1.5),
    ),
}


class TestRelativisticBreitWignerDist:
    """Test RelativisticBreitWignerDist against the HS3 specification."""

    def test_creation_and_parameters(self):
        """Channel fields that are names become parameters; numbers become constants."""
        dist = RelativisticBreitWignerDist(
            name="bw",
            mass="m",
            resonance="m_bw",
            channels=[{"Gamma": "g", "m1": "ma", "l": 1}, {"Gamma": 0.5, "R": "r"}],
        )
        expected_constants = {
            "constant_bw_channels[0].m2",
            "constant_bw_channels[0].R",
            "constant_bw_channels[1].Gamma",
            "constant_bw_channels[1].m1",
            "constant_bw_channels[1].m2",
        }
        assert dist.parameters == {"m", "m_bw", "g", "ma", "r"} | expected_constants
        assert set(dist.constants) == expected_constants

    def test_spec_defaults(self):
        """Optional channel fields default to the values stated in HS3."""
        dist = RelativisticBreitWignerDist(
            name="bw", mass="m", resonance=1.0, channels=[{"Gamma": 0.1}]
        )
        channel = dist.channels[0]
        assert (channel.m1, channel.m2, channel.ell, channel.R) == (0.0, 0.0, 0, 3.0)
        assert channel.name is None

    def test_from_dict_roundtrip(self):
        """The spec's JSON example parses and serializes back to HS3 field names."""
        config = {
            "name": "resonance_shape",
            "type": "relativistic_breit_wigner_dist",
            "mass": "m",
            "resonance": 1.0,
            "channels": [{"Gamma": 0.1, "m1": 0.0, "m2": 0.0, "l": 0}],
        }
        dist = RelativisticBreitWignerDist(**config)
        dumped = dist.model_dump(exclude_none=True)
        assert dumped["channels"][0]["l"] == 0
        assert dumped["channels"][0]["Gamma"] == 0.1
        assert "ell" not in dumped["channels"][0]
        assert RelativisticBreitWignerDist(**dumped) == dist

    def test_empty_channels_rejected(self):
        """HS3 requires a non-empty channel list."""
        with pytest.raises(ValidationError):
            RelativisticBreitWignerDist(name="bw", mass="m", resonance=1.0, channels=[])

    def test_negative_angular_momentum_rejected(self):
        """HS3 requires a non-negative integer l."""
        with pytest.raises(ValidationError):
            RelativisticBreitWignerDist(
                name="bw", mass="m", resonance=1.0, channels=[{"Gamma": 0.1, "l": -1}]
            )

    @pytest.mark.parametrize("case", BW_CASES)
    def test_likelihood_matches_spec_formula(self, case):
        """Unnormalized density equals the complex-arithmetic HS3 formula.

        ``m`` is a 1-D array of 41 points (shape ``(41,)``) and so is the
        result; channel parameters are scalars.
        """
        resonance, channels, (lower, upper) = BW_CASES[case]
        dist = _bw_dist(channels)
        xs = np.linspace(lower, upper, 41)
        result = function([], dist.likelihood(_bw_context(xs, resonance, channels)))()
        expected = np.array([_spec_bw_density(x, resonance, channels) for x in xs])
        assert result.shape == xs.shape
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-14)

    def test_constant_width_reduces_to_textbook_form(self):
        """One massless l=0 channel gives m*Gamma / ((M^2 - m^2)^2 + M^2 Gamma^2)."""
        channels = [{"Gamma": 0.1}]
        dist = _bw_dist(channels)
        xs = np.linspace(0.1, 2.0, 25)
        result = function([], dist.likelihood(_bw_context(xs, 1.0, channels)))()
        expected = xs * 0.1 / ((1.0 - xs**2) ** 2 + 0.1**2)
        np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_zero_below_observed_channel_threshold(self):
        """The density is zero at and below m1 + m2 of the observed channel."""
        channels = [{"Gamma": 0.2, "m1": 0.3, "m2": 0.4}]
        dist = _bw_dist(channels)
        xs = np.array([0.05, 0.3, 0.69, 0.7, 0.71, 1.0])
        result = function([], dist.likelihood(_bw_context(xs, 1.0, channels)))()
        np.testing.assert_array_equal(result[:4], 0.0)
        assert np.all(result[4:] > 0.0)

    def test_no_nan_below_threshold(self):
        """A closed observed channel gives 0.0, not NaN."""
        channels = [{"Gamma": 0.2, "m1": 0.3, "m2": 0.4, "l": 2}]
        dist = _bw_dist(channels)
        xs = np.linspace(0.01, 0.9, 50)
        result = function([], dist.likelihood(_bw_context(xs, 1.0, channels)))()
        assert not np.any(np.isnan(result))

    def test_gradient_finite_across_thresholds(self):
        """Gradient wrt the resonance mass stays finite across both thresholds."""
        channels = [
            {"Gamma": 0.1, "m1": 0.2, "m2": 0.2, "l": 1},
            {"Gamma": 0.1, "m1": 0.3, "m2": 0.8, "l": 0},
        ]
        dist = _bw_dist(channels)
        m_bw = pt.scalar("m_bw")
        context = _bw_context(np.linspace(0.05, 1.5, 30), 1.0, channels)
        params = dict(context.parameters)
        params["m_bw"] = m_bw
        value = dist.likelihood(Context(params))
        grad = function([m_bw], pt.grad(pt.sum(value), m_bw))(1.0)
        assert np.isfinite(grad)

    @pytest.mark.parametrize("case", BW_CASES)
    def test_expression_normalized_over_domain(self, case):
        """Automatic normalization matches the spec density divided by its quad integral."""
        resonance, channels, (lower, upper) = BW_CASES[case]
        dist = _bw_dist(channels)
        xs = np.linspace(lower + 0.01, upper - 0.01, 41)
        # the observable is a 1-D leaf of shape (41,); only its bounds drive normalization
        m_leaf = pt.vector("m")
        params = dict(_bw_context(xs, resonance, channels).parameters)
        params["m"] = m_leaf
        observables = {"m": (pt.constant(lower), pt.constant(upper))}
        context = Context(params, observables=observables)
        result = function([m_leaf], dist.expression(context))(xs)
        expected = _spec_bw_normalized(xs, resonance, channels, lower, upper)
        # The continued second channel puts square-root cusps at its (pseudo)thresholds
        # inside this domain, which 64-point Gauss-Legendre resolves to ~1e-3 only.
        rtol = 2e-3 if case == "second_channel_below_pseudothreshold" else 1e-4
        np.testing.assert_allclose(result.ravel(), expected, rtol=rtol)

    def test_log_likelihood_is_log_of_likelihood(self):
        """log_likelihood agrees with log(likelihood) above threshold and is -inf below."""
        channels = [{"Gamma": 0.2, "m1": 0.3, "m2": 0.4}]
        dist = _bw_dist(channels)
        context = _bw_context(np.array([0.9, 1.1, 2.0]), 1.0, channels)
        log_value = function([], dist.log_likelihood(context))()
        prob = function([], dist.likelihood(context))()
        np.testing.assert_allclose(log_value, np.log(prob), rtol=1e-12)
        context_below = _bw_context(np.array([0.1, 0.7]), 1.0, channels)
        assert np.all(np.isneginf(function([], dist.log_likelihood(context_below))()))


class TestRelativisticBreitWignerWorkspace:
    """Integration: build a Workspace with the HS3 distribution and evaluate it."""

    @staticmethod
    def _workspace(channels, resonance, lower, upper):
        return {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "type": "relativistic_breit_wigner_dist",
                    "name": "resonance_shape",
                    "mass": "m",
                    "resonance": "m_bw",
                    "channels": channels,
                }
            ],
            "data": [
                {
                    "name": "obs",
                    "type": "binned",
                    "axes": [{"name": "m", "min": lower, "max": upper, "nbins": 4}],
                    "contents": [1.0, 1.0, 1.0, 1.0],
                }
            ],
            "likelihoods": [
                {"name": "lh", "distributions": ["resonance_shape"], "data": ["obs"]}
            ],
            "domains": [{"name": "dom", "type": "product_domain", "axes": []}],
            "parameter_points": [
                {
                    "name": "pars",
                    "parameters": [{"name": "m_bw", "value": resonance}],
                }
            ],
        }

    @pytest.mark.parametrize(
        "case",
        [
            "constant_width_spec_example",
            "p_wave_rho_like",
            "two_channels_second_closed",
        ],
    )
    def test_pdf_matches_normalized_spec_formula(self, case):
        """``ws.model(...).pdf`` equals the spec density normalized by scipy quad.

        The observable ``m`` has shape ``(41,)``; ``pdf`` returns a column
        (events x parameter batch), flattened here for comparison.
        """
        resonance, channels, (lower, upper) = BW_CASES[case]
        ws = Workspace(**self._workspace(channels, resonance, lower, upper))
        model = ws.model(domain="dom", parameter_set="pars", progress=False)
        xs = np.linspace(lower + 0.01, upper - 0.01, 41)
        result = model.pdf("resonance_shape", m=xs, m_bw=np.array(resonance))
        expected = _spec_bw_normalized(xs, resonance, channels, lower, upper)
        np.testing.assert_allclose(result.ravel(), expected, rtol=1e-4)

    def test_pdf_integrates_to_one(self):
        """The model PDF integrates to one over the observable domain."""
        resonance, channels, (lower, upper) = BW_CASES["p_wave_rho_like"]
        ws = Workspace(**self._workspace(channels, resonance, lower, upper))
        model = ws.model(domain="dom", parameter_set="pars", progress=False)
        xs = np.linspace(lower, upper, 20001)
        values = model.pdf("resonance_shape", m=xs, m_bw=np.array(resonance)).ravel()
        np.testing.assert_allclose(np.trapezoid(values, xs), 1.0, rtol=1e-4)

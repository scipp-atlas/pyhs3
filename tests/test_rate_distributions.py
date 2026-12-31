"""
Unit tests for the Poisson point process distributions of HS3 v0.3.

Covers ``rate_extended_dist`` and ``rate_density_dist`` on hand-built
contexts: their per-entry densities and the terms they contribute to the
joint log-likelihood.  Their use in a workspace likelihood is tested in
``test_rate_likelihood.py``.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytensor.tensor as pt
import pytest
from pytensor import function
from scipy import integrate, stats

from pyhs3.context import Context
from pyhs3.distributions import (
    Distributions,
    RateDensityDist,
    RateExtendedDist,
    registered_distributions,
)

EVENTS = np.array([0.3, 1.1, 2.4, 3.9])


class TestRateExtendedDist:
    """``rate_extended_dist``: a global rate and a normalized underlying distribution."""

    config: ClassVar[dict] = {
        "type": "rate_extended_dist",
        "name": "ppp",
        "rate": "lam",
        "dist": "model",
    }

    @staticmethod
    def _context():
        """Context on observable ``x`` in [0, 4] with a Gaussian PDF normalized there.

        ``x`` is the 1-D leaf; the model hands distributions its ``(N, 1)``
        view, so the PDF has shape ``(N, 1)``.
        """
        x = pt.vector("x", dtype="float64")
        mu = pt.scalar("mu", dtype="float64")
        lam = pt.scalar("lam", dtype="float64")
        view = x[:, None]
        norm = 0.5 * (pt.erf((4.0 - mu) / np.sqrt(2.0)) - pt.erf(-mu / np.sqrt(2.0)))
        pdf = pt.exp(-0.5 * (view - mu) ** 2) / np.sqrt(2.0 * np.pi) / norm
        context = Context(
            parameters={"x": x, "mu": mu, "lam": lam, "model": pdf},
            observables={"x": (pt.constant(0.0), pt.constant(4.0))},
            views={"x": view},
        )
        return context, x, mu, lam

    @staticmethod
    def _log_pdf(mean):
        """log of the Gaussian normalized on [0, 4] at EVENTS."""
        norm = stats.norm.cdf(4.0, mean) - stats.norm.cdf(0.0, mean)
        return stats.norm.logpdf(EVENTS, mean) - np.log(norm)

    def test_registered(self):
        """The type is registered with its HS3 version and spec label."""
        assert registered_distributions["rate_extended_dist"] is RateExtendedDist
        assert RateExtendedDist.hs3_since == "0.3"
        assert RateExtendedDist.hs3_ref == "hs3.dist:poisson-point-process"

    def test_from_collection_round_trip(self):
        """A collection validates the type and dumps back to the input."""
        dists = Distributions([self.config])
        assert isinstance(dists["ppp"], RateExtendedDist)
        assert dists["ppp"].model_dump() == self.config

    def test_numeric_rate_round_trip(self):
        """A number given as the rate dumps back as that number."""
        config = {**self.config, "rate": 25.0}
        dist = RateExtendedDist(**config)
        assert dist.model_dump() == config
        assert dist.parameters == {"constant_ppp_rate", "model"}

    def test_parameters_are_rate_and_dist(self):
        """The distribution depends on its rate and its underlying distribution."""
        assert RateExtendedDist(**self.config).parameters == {"lam", "model"}

    def test_log_expression_is_the_underlying_log_density(self):
        """The per-entry density is the underlying distribution's, not renormalized."""
        context, x, mu, _ = self._context()
        dist = RateExtendedDist(**self.config)
        log_density = function([x, mu], dist.log_expression(context))(EVENTS, 1.5)

        # (N, 1): one value per event on the observable's view.
        assert log_density.shape == (len(EVENTS), 1)
        np.testing.assert_allclose(log_density[:, 0], self._log_pdf(1.5), rtol=1e-12)

    def test_expression_is_the_underlying_density(self):
        """The probability-space density is the underlying distribution's density."""
        context, x, mu, _ = self._context()
        dist = RateExtendedDist(**self.config)
        density = function([x, mu], dist.expression(context))(EVENTS, 1.5)

        np.testing.assert_allclose(
            density[:, 0], np.exp(self._log_pdf(1.5)), rtol=1e-12
        )

    def test_log_prob_terms(self):
        """Per entry log m(x) + log(lambda), once per data set -lambda."""
        context, x, mu, lam = self._context()
        dist = RateExtendedDist(**self.config)
        log_expressions = {
            "ppp": dist.log_expression(context),
            "model": pt.log(context["model"]),
        }
        terms = dist.log_prob_terms({}, log_expressions, Distributions([dist]))

        assert len(terms.channel) == 1
        per_event = pt.add(*terms.per_event)
        per_event_value, channel_value = function(
            [x, mu, lam], [per_event, terms.channel[0]]
        )(EVENTS, 1.5, 20.0)
        np.testing.assert_allclose(
            np.ravel(per_event_value), self._log_pdf(1.5) + np.log(20.0), rtol=1e-12
        )
        assert float(channel_value) == pytest.approx(-20.0)

    def test_log_prob_terms_requires_the_expression(self):
        """The terms read the rate the expression's build records."""
        dist = RateExtendedDist(**self.config)
        with pytest.raises(RuntimeError, match="log_expression"):
            dist.log_prob_terms({}, {}, Distributions([dist]))


class TestRateDensityDist:
    """``rate_density_dist``: rate lambda = integral of f, underlying m = f / lambda."""

    config: ClassVar[dict] = {
        "type": "rate_density_dist",
        "name": "ppp",
        "x": "x",
        "density": "f",
    }

    @staticmethod
    def _context(observables=True):
        """Context with the rate density ``a exp(-x / tau)`` on the ``(N, 1)`` view of ``x``."""
        x = pt.vector("x", dtype="float64")
        a = pt.scalar("a", dtype="float64")
        tau = pt.scalar("tau", dtype="float64")
        view = x[:, None]
        f = a * pt.exp(-view / tau)
        context = Context(
            parameters={"x": x, "a": a, "tau": tau, "f": f},
            observables=(
                {"x": (pt.constant(0.0), pt.constant(4.0))} if observables else {}
            ),
            views={"x": view},
        )
        return context, x, a, tau

    @staticmethod
    def _rate(a, tau):
        """The integral of a exp(-x / tau) over [0, 4], from SciPy."""
        return integrate.quad(lambda t: a * np.exp(-t / tau), 0.0, 4.0)[0]

    def test_registered(self):
        """The type is registered with its HS3 version and spec label."""
        assert registered_distributions["rate_density_dist"] is RateDensityDist
        assert RateDensityDist.hs3_since == "0.3"
        assert RateDensityDist.hs3_ref == "hs3.dist:poisson-point-process"

    def test_from_collection_round_trip(self):
        """A collection validates the type and dumps back to the input."""
        dists = Distributions([self.config])
        assert isinstance(dists["ppp"], RateDensityDist)
        assert dists["ppp"].model_dump() == self.config

    def test_variate_is_x(self):
        """``x`` is the variate, normalized over a range from the domains."""
        assert RateDensityDist.variates == ("x",)

    @pytest.mark.parametrize(("a", "tau"), [(3.0, 1.5), (40.0, 0.7)])
    def test_log_expression_is_the_normalized_density(self, a, tau):
        """The per-entry density is f / lambda."""
        context, x, a_t, tau_t = self._context()
        dist = RateDensityDist(**self.config)
        log_density = function([x, a_t, tau_t], dist.log_expression(context))(
            EVENTS, a, tau
        )

        expected = np.log(a) - EVENTS / tau - np.log(self._rate(a, tau))
        assert log_density.shape == (len(EVENTS), 1)
        np.testing.assert_allclose(log_density[:, 0], expected, rtol=1e-10)

    def test_log_prob_terms(self):
        """Per entry log f(x), once per data set -lambda."""
        context, x, a, tau = self._context()
        dist = RateDensityDist(**self.config)
        log_expressions = {"ppp": dist.log_expression(context)}
        terms = dist.log_prob_terms({}, log_expressions, Distributions([dist]))

        assert len(terms.per_event) == 1
        assert len(terms.channel) == 1
        per_event_value, channel_value = function(
            [x, a, tau], [terms.per_event[0], terms.channel[0]]
        )(EVENTS, 3.0, 1.5)
        np.testing.assert_allclose(
            np.ravel(per_event_value), np.log(3.0) - EVENTS / 1.5, rtol=1e-12
        )
        assert float(np.squeeze(channel_value)) == pytest.approx(
            -self._rate(3.0, 1.5), rel=1e-10
        )

    def test_log_prob_terms_requires_the_expression(self):
        """The terms read the rate and log density the expression's build records."""
        dist = RateDensityDist(**self.config)
        with pytest.raises(RuntimeError, match="log_expression"):
            dist.log_prob_terms({}, {}, Distributions([dist]))

    def test_without_range_the_rate_is_undefined(self):
        """Without a range for ``x``, the integral of f has no bounds to be taken over."""
        context, _, _, _ = self._context(observables=False)
        dist = RateDensityDist(**self.config)
        dist.log_expression(context)
        with pytest.raises(ValueError, match="range"):
            dist.log_prob_terms({}, {}, Distributions([dist]))

    def test_rebuild_without_range_forgets_the_rate(self):
        """A later build without a range does not reuse the rate of an earlier one."""
        dist = RateDensityDist(**self.config)
        dist.log_expression(self._context()[0])
        dist.log_expression(self._context(observables=False)[0])
        with pytest.raises(ValueError, match="range"):
            dist.log_prob_terms({}, {}, Distributions([dist]))

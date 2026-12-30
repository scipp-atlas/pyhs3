"""
Unit tests for the bin-count distributions of HS3 v0.3.

Covers :func:`pyhs3.normalization.gauss_legendre_bin_integrals`,
``bincounts_extended_dist`` and ``bincounts_density_dist`` on hand-built
contexts.  Their use in a workspace likelihood is tested in
``test_bincounts_likelihood.py``.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import ClassVar

import numpy as np
import pytensor.tensor as pt
import pytest
from pydantic import ValidationError
from pytensor import function
from scipy import integrate, stats
from scipy.special import gammaln

from pyhs3.context import Context
from pyhs3.data import BinnedData
from pyhs3.distributions import (
    BinCountsDensityDist,
    BinCountsDistribution,
    BinCountsExtendedDist,
    Distributions,
    registered_distributions,
)
from pyhs3.normalization import gauss_legendre_bin_integrals

# Non-uniform bin edges, shared by most tests: three bins of widths 0.5, 1.5
# and 2.0 on [0, 4].
EDGES = [0.0, 0.5, 2.0, 4.0]


def _quad_per_bin(f, edges):
    """Integral of ``f`` over each bin, from SciPy: shape ``(B,)``."""
    return np.array([integrate.quad(f, lo, hi)[0] for lo, hi in pairwise(edges)])


def _poisson_log_likelihood(counts, rates):
    """Sum over bins of the continuous Poisson log-pmf."""
    counts = np.asarray(counts, dtype=np.float64)
    return float(np.sum(counts * np.log(rates) - rates - gammaln(counts + 1.0)))


class TestGaussLegendreBinIntegrals:
    """Per-bin Gauss-Legendre integrals, vectorised over the bins."""

    def test_vector_integrand_matches_scipy(self):
        """An ``(N,)`` integrand gives one integral per bin, shape ``(B,)``."""
        x = pt.vector("x", dtype="float64")
        integrals = gauss_legendre_bin_integrals(pt.exp(-0.7 * x), x, EDGES)
        result = function([], integrals)()

        expected = _quad_per_bin(lambda t: np.exp(-0.7 * t), EDGES)
        assert result.shape == (3,)
        np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_batched_integrand_keeps_batch_axis(self):
        """An ``(N, 1)`` view times an ``(M,)`` batch integrates to ``(B, M)``."""
        x = pt.vector("x", dtype="float64")
        slopes = np.array([0.3, 1.1])
        integrand = pt.exp(-x[:, None] * pt.constant(slopes)[None, :])  # (N, M)
        result = function([], gauss_legendre_bin_integrals(integrand, x, EDGES))()

        expected = np.stack(
            [_quad_per_bin(lambda t, s=s: np.exp(-s * t), EDGES) for s in slopes],
            axis=1,
        )
        assert result.shape == (3, 2)
        np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_constant_integrand_gives_widths(self):
        """An integrand that does not depend on the variable integrates to c times each width."""
        x = pt.vector("x", dtype="float64")
        c = pt.scalar("c", dtype="float64")
        result = function([c], gauss_legendre_bin_integrals(c, x, EDGES))(2.5)

        assert result.shape == (3,)
        np.testing.assert_allclose(result, 2.5 * np.diff(EDGES), rtol=1e-12)

    def test_constant_batched_integrand_gives_widths(self):
        """A ``(1, M)`` integrand constant in the variable integrates to ``(B, M)``."""
        x = pt.vector("x", dtype="float64")
        values = pt.constant(np.array([[1.0, 3.0]]))  # (1, M)
        result = function([], gauss_legendre_bin_integrals(values, x, EDGES))()

        expected = np.outer(np.diff(EDGES), [1.0, 3.0])
        np.testing.assert_allclose(result, expected, rtol=1e-12)


class TestBinCountsExtendedDist:
    """``bincounts_extended_dist``: Poisson counts with rates lambda times the bin integrals of a PDF."""

    config: ClassVar[dict] = {
        "type": "bincounts_extended_dist",
        "name": "bc",
        "rate": "lam",
        "dist": "model",
        "axes": [{"name": "x", "edges": EDGES}],
    }
    counts: ClassVar[list[float]] = [3.0, 11.0, 7.0]

    @staticmethod
    def _context(mean=1.5, rate=20.0, counts=(3.0, 11.0, 7.0)):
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
            parameters={
                "x": x,
                "mu": mu,
                "lam": lam,
                "model": pdf,
                "bc_observed": pt.constant(np.asarray(counts, dtype=np.float64)),
            },
            observables={"x": (pt.constant(0.0), pt.constant(4.0))},
            views={"x": view},
        )
        return context, {"mu": mean, "lam": rate}

    @staticmethod
    def _expected_rates(mean, rate):
        """lambda times the per-bin integral of the Gaussian normalized on [0, 4]."""
        norm = stats.norm.cdf(4.0, mean) - stats.norm.cdf(0.0, mean)
        return rate * _quad_per_bin(lambda t: stats.norm.pdf(t, mean) / norm, EDGES)

    @staticmethod
    def _evaluate(context, values, expression):
        """Compile ``expression`` of ``mu`` and ``lam`` and evaluate it at ``values``."""
        inputs = [context["mu"], context["lam"]]
        return function(inputs, expression, on_unused_input="ignore")(
            values["mu"], values["lam"]
        )

    def test_from_collection_round_trip(self):
        """``bincounts_extended_dist`` loads as BinCountsExtendedDist and dumps unchanged."""
        dist = Distributions([self.config])["bc"]

        assert isinstance(dist, BinCountsExtendedDist)
        assert isinstance(dist, BinCountsDistribution)
        assert (
            registered_distributions["bincounts_extended_dist"] is BinCountsExtendedDist
        )
        assert BinCountsExtendedDist.hs3_since == "0.3"
        assert BinCountsExtendedDist.hs3_ref == "hs3.dist:bin-counts"
        assert dist.model_dump() == self.config
        assert dist.parameters == {"lam", "model", "bc_observed"}

    def test_regular_axis_round_trip(self):
        """Regular binning dumps as ``nbins``, ``min`` and ``max``."""
        config = {
            **self.config,
            "axes": [{"name": "x", "min": 0.0, "max": 4.0, "nbins": 4}],
        }
        assert Distributions([config])["bc"].model_dump() == config

    def test_without_axes_round_trip(self):
        """``axes`` is optional for the extended form and is not dumped when absent."""
        config = {key: value for key, value in self.config.items() if key != "axes"}
        dist = Distributions([config])["bc"]

        assert dist.axes is None
        assert dist.model_dump() == config

    def test_expected_counts_match_scipy(self):
        """The rates are lambda times the PDF's integral over each non-uniform bin."""
        dist = BinCountsExtendedDist(**self.config)
        context, values = self._context()
        rates = self._evaluate(context, values, dist.expected_counts(context))

        # (B, 1): the PDF's (N, 1) view keeps its length-1 batch axis.
        assert rates.shape == (3, 1)
        np.testing.assert_allclose(
            rates[:, 0], self._expected_rates(1.5, 20.0), rtol=1e-10
        )

    @pytest.mark.parametrize(("mean", "rate"), [(1.5, 20.0), (0.4, 7.0), (3.1, 45.0)])
    def test_log_expression_matches_scipy(self, mean, rate):
        """The log-density is the sum of the bins' Poisson log-pmfs, the parameter inside the PDF."""
        dist = BinCountsExtendedDist(**self.config)
        context, values = self._context(mean, rate)
        result = self._evaluate(context, values, dist.log_expression(context))

        expected = _poisson_log_likelihood(
            self.counts, self._expected_rates(mean, rate)
        )
        np.testing.assert_allclose(np.sum(result), expected, rtol=1e-10)

    def test_expression_is_exp_of_log_expression(self):
        """The probability-space density is the product of the Poisson pmfs."""
        dist = BinCountsExtendedDist(**self.config)
        context, values = self._context()
        result = self._evaluate(context, values, dist.expression(context))

        expected = np.exp(
            _poisson_log_likelihood(self.counts, self._expected_rates(1.5, 20.0))
        )
        np.testing.assert_allclose(np.sum(result), expected, rtol=1e-10)

    def test_gradient_is_finite_and_matches_finite_difference(self):
        """The gradients with respect to the rate and the PDF's mean are finite and correct."""
        dist = BinCountsExtendedDist(**self.config)
        context, values = self._context()
        log_l = pt.sum(dist.log_expression(context))
        grads = pt.grad(log_l, [context["mu"], context["lam"]])
        result = np.array(self._evaluate(context, values, grads))

        def reference(mean, rate):
            return _poisson_log_likelihood(
                self.counts, self._expected_rates(mean, rate)
            )

        step = 1e-6
        numeric = np.array(
            [
                (reference(1.5 + step, 20.0) - reference(1.5 - step, 20.0))
                / (2 * step),
                (reference(1.5, 20.0 + step) - reference(1.5, 20.0 - step))
                / (2 * step),
            ]
        )
        assert np.all(np.isfinite(result))
        np.testing.assert_allclose(result, numeric, rtol=1e-6)

    def test_batched_rate_gives_one_value_per_point(self):
        """A ``(1, M)`` batched rate gives ``(M,)`` log-likelihoods."""
        dist = BinCountsExtendedDist(**self.config)
        context, _ = self._context()
        rates = np.array([10.0, 20.0, 30.0])
        context.add_view("lam", pt.constant(rates)[None, :])  # (1, M)
        result = function([context["mu"]], dist.log_expression(context))(1.5)

        expected = [
            _poisson_log_likelihood(self.counts, self._expected_rates(1.5, rate))
            for rate in rates
        ]
        assert result.shape == (3,)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_without_axes_is_not_implemented(self):
        """Inferring the binning from a binned underlying distribution is not supported."""
        config = {key: value for key, value in self.config.items() if key != "axes"}
        dist = BinCountsExtendedDist(**config)
        context, _ = self._context()
        with pytest.raises(NotImplementedError, match=r"'bc'.*axes"):
            dist.expected_counts(context)

    def test_several_axes_are_not_implemented(self):
        """Bin integrals over more than one axis need multi-dimensional quadrature."""
        config = {
            **self.config,
            "axes": [
                {"name": "x", "edges": EDGES},
                {"name": "y", "edges": [0.0, 1.0]},
            ],
        }
        dist = BinCountsExtendedDist(**config)
        context, _ = self._context()
        with pytest.raises(NotImplementedError, match=r"'bc'.*2 axes.*issues/214"):
            dist.expected_counts(context)

    def test_axis_without_observable_raises(self):
        """The axis must name an observable the PDF is built on."""
        config = {**self.config, "axes": [{"name": "y", "edges": EDGES}]}
        dist = BinCountsExtendedDist(**config)
        context, _ = self._context()
        with pytest.raises(ValueError, match=r"'bc'.*axis 'y'"):
            dist.expected_counts(context)

    def test_scalar_axis_variable_raises(self):
        """An axis whose variable is a scalar parameter, not an observable, is rejected."""
        config = {**self.config, "axes": [{"name": "mu", "edges": EDGES}]}
        dist = BinCountsExtendedDist(**config)
        context, _ = self._context()
        with pytest.raises(ValueError, match=r"'bc'.*axis 'mu'"):
            dist.expected_counts(context)

    @pytest.mark.parametrize(
        "counts", [(3.0, 11.0), (3.0, 11.0, 7.0, 1.0)], ids=["too-few", "too-many"]
    )
    def test_wrong_number_of_counts_raises(self, counts):
        """The observed data must have one count per bin."""
        dist = BinCountsExtendedDist(**self.config)
        context, _ = self._context(counts=counts)
        with pytest.raises(ValueError, match=rf"'bc' has 3 bins.*{len(counts)} counts"):
            dist.log_expression(context)

    def test_scalar_observed_raises(self):
        """Observed data that is not a vector of counts is rejected."""
        dist = BinCountsExtendedDist(**self.config)
        context, _ = self._context()
        context.add_parameter("bc_observed", pt.scalar("bc_observed", dtype="float64"))
        with pytest.raises(ValueError, match=r"'bc' has 3 bins.*binned data"):
            dist.log_expression(context)

    def test_observed_counts_read_through_the_model_view(self):
        """Counts given as a free vector are read from the leaf, not the model's ``(N, 1)`` view."""
        dist = BinCountsExtendedDist(**self.config)
        context, values = self._context()
        observed = pt.vector("bc_observed", dtype="float64")
        context.add_parameter("bc_observed", observed)
        context.add_view("bc_observed", observed[:, None])  # (B, 1), as Model registers
        log_l = function(
            [context["mu"], context["lam"], observed], dist.log_expression(context)
        )(values["mu"], values["lam"], np.array(self.counts))

        expected = _poisson_log_likelihood(self.counts, self._expected_rates(1.5, 20.0))
        np.testing.assert_allclose(np.sum(log_l), expected, rtol=1e-10)

    def test_check_data_binning_accepts_same_edges(self):
        """Data binned like the distribution, given as regular binning, passes."""
        config = {
            **self.config,
            "axes": [{"name": "x", "min": 0.0, "max": 4.0, "nbins": 4}],
        }
        dist = BinCountsExtendedDist(**config)
        datum = BinnedData(
            name="obs",
            type="binned",
            contents=[1.0, 2.0, 3.0, 4.0],
            axes=[{"name": "x", "edges": [0.0, 1.0, 2.0, 3.0, 4.0]}],
        )
        dist.check_data_binning(datum)

    @pytest.mark.parametrize(
        "axes",
        [
            [{"name": "x", "edges": [0.0, 1.0, 2.0, 4.0]}],
            [{"name": "z", "edges": EDGES}],
            [{"name": "x", "edges": [0.0, 4.0]}],
            [{"name": "x", "categories": ["a", "b", "c"]}],
            [{"name": "x", "edges": EDGES}, {"name": "y", "edges": [0.0, 1.0]}],
        ],
        ids=["edges", "name", "nbins", "categorical", "axes"],
    )
    def test_check_data_binning_rejects_other_binning(self, axes):
        """Data binned differently from the distribution is rejected."""
        dist = BinCountsExtendedDist(**self.config)
        n_bins = math.prod(
            len(axis["categories"]) if "categories" in axis else len(axis["edges"]) - 1
            for axis in axes
        )
        datum = BinnedData(
            name="obs", type="binned", contents=[1.0] * n_bins, axes=axes
        )
        with pytest.raises(ValueError, match=r"'bc'.*'obs'.*binning"):
            dist.check_data_binning(datum)

    def test_check_data_binning_accepts_rounding_at_a_zero_edge(self):
        """A regular axis whose linspace edge rounds near 0 matches the irregular edges."""
        config = {
            **self.config,
            "axes": [{"name": "x", "min": -0.1, "max": 0.2, "nbins": 3}],
        }
        dist = BinCountsExtendedDist(**config)
        datum = BinnedData(
            name="obs",
            type="binned",
            contents=[1.0, 2.0, 3.0],
            axes=[{"name": "x", "edges": [-0.1, 0.0, 0.1, 0.2]}],
        )
        dist.check_data_binning(datum)

    def test_check_data_binning_rejects_other_widths_far_from_zero(self):
        """Edges offset by 1e9 still have to agree to a fraction of a bin width."""
        config = {
            **self.config,
            "axes": [{"name": "x", "edges": [1e9, 1e9 + 0.001, 1e9 + 0.002]}],
        }
        dist = BinCountsExtendedDist(**config)
        datum = BinnedData(
            name="obs",
            type="binned",
            contents=[1.0, 2.0],
            axes=[{"name": "x", "edges": [1e9, 1e9 + 0.0015, 1e9 + 0.002]}],
        )
        with pytest.raises(ValueError, match=r"'bc'.*'obs'.*binning"):
            dist.check_data_binning(datum)

    def test_check_data_binning_accepts_rounding_far_from_zero(self):
        """A regular axis offset by 1e9 matches its irregular edges despite rounding."""
        edges = np.linspace(1e9, 1e9 + 0.003, 4)
        config = {
            **self.config,
            "axes": [{"name": "x", "min": 1e9, "max": 1e9 + 0.003, "nbins": 3}],
        }
        dist = BinCountsExtendedDist(**config)
        datum = BinnedData(
            name="obs",
            type="binned",
            contents=[1.0, 2.0, 3.0],
            # One ulp off each interior edge, as a separate computation can give.
            axes=[
                {
                    "name": "x",
                    "edges": [*edges[:1], *np.nextafter(edges[1:-1], 0.0), *edges[-1:]],
                }
            ],
        )
        dist.check_data_binning(datum)


class TestBinCountsDensityDist:
    """``bincounts_density_dist``: Poisson counts with rates the bin integrals of a rate density."""

    config: ClassVar[dict] = {
        "type": "bincounts_density_dist",
        "name": "bc",
        "x": "x",
        "density": "f",
        "axes": [{"name": "x", "edges": EDGES}],
    }
    counts: ClassVar[list[float]] = [9.0, 14.0, 4.0]

    @staticmethod
    def _context(counts=(9.0, 14.0, 4.0)):
        """Context with the rate density f(x) = a exp(-x / tau), ``(N, 1)`` from the view of ``x``."""
        x = pt.vector("x", dtype="float64")
        a = pt.scalar("a", dtype="float64")
        tau = pt.scalar("tau", dtype="float64")
        view = x[:, None]
        return Context(
            parameters={
                "x": x,
                "a": a,
                "tau": tau,
                "f": a * pt.exp(-view / tau),
                "bc_observed": pt.constant(np.array(counts)),
            },
            observables={"x": (pt.constant(0.0), pt.constant(4.0))},
            views={"x": view},
        )

    @staticmethod
    def _expected_rates(a, tau):
        """Per-bin integrals of a exp(-x / tau), from SciPy."""
        return _quad_per_bin(lambda t: a * np.exp(-t / tau), EDGES)

    def test_from_collection_round_trip(self):
        """``bincounts_density_dist`` loads as BinCountsDensityDist and dumps unchanged."""
        dist = Distributions([self.config])["bc"]

        assert isinstance(dist, BinCountsDensityDist)
        assert isinstance(dist, BinCountsDistribution)
        assert (
            registered_distributions["bincounts_density_dist"] is BinCountsDensityDist
        )
        assert BinCountsDensityDist.hs3_since == "0.3"
        assert BinCountsDensityDist.hs3_ref == "hs3.dist:bin-counts"
        assert dist.model_dump() == self.config
        assert dist.parameters == {"x", "f", "bc_observed"}

    def test_axes_are_required(self):
        """``axes`` is required for the density form."""
        config = {key: value for key, value in self.config.items() if key != "axes"}
        with pytest.raises(ValidationError, match="axes"):
            Distributions([config])

    @pytest.mark.parametrize(("a", "tau"), [(10.0, 2.0), (25.0, 0.7)])
    def test_log_expression_matches_scipy(self, a, tau):
        """The rates are the density's integrals over each bin, the parameters inside the density."""
        dist = BinCountsDensityDist(**self.config)
        context = self._context()
        inputs = [context["a"], context["tau"]]
        rates = function(inputs, dist.expected_counts(context))(a, tau)
        result = function(inputs, dist.log_expression(context))(a, tau)

        expected_rates = self._expected_rates(a, tau)
        np.testing.assert_allclose(rates[:, 0], expected_rates, rtol=1e-10)
        np.testing.assert_allclose(
            np.sum(result),
            _poisson_log_likelihood(self.counts, expected_rates),
            rtol=1e-10,
        )

    def test_gradient_is_finite(self):
        """The gradients with respect to the density's parameters are finite."""
        dist = BinCountsDensityDist(**self.config)
        context = self._context()
        inputs = [context["a"], context["tau"]]
        grads = pt.grad(pt.sum(dist.log_expression(context)), inputs)
        result = np.array(function(inputs, grads)(10.0, 2.0))

        assert np.all(np.isfinite(result))

    def test_axis_other_than_x_raises(self):
        """The axis must be the variable ``x`` the density is a function of."""
        config = {**self.config, "axes": [{"name": "y", "edges": EDGES}]}
        dist = BinCountsDensityDist(**config)
        with pytest.raises(ValueError, match=r"'bc'.*axis 'y'.*'x'"):
            dist.expected_counts(self._context())

    def test_negative_rates_give_nan_even_for_empty_bins(self):
        """A negative rate is invalid, so log L is NaN even where the count is 0."""
        dist = BinCountsDensityDist(**self.config)
        context = self._context(counts=(0.0, 0.0, 0.0))
        inputs = [context["a"], context["tau"]]
        result = function(inputs, dist.log_expression(context))(-1.0, 2.0)

        assert np.isnan(np.sum(result))

    def test_zero_rates_with_empty_bins_give_zero(self):
        """A zero rate with a zero count is valid: P(0 | 0) = 1."""
        dist = BinCountsDensityDist(**self.config)
        context = self._context(counts=(0.0, 0.0, 0.0))
        inputs = [context["a"], context["tau"]]
        log_l = pt.sum(dist.log_expression(context))
        value, grad_a = function(inputs, [log_l, pt.grad(log_l, context["a"])])(
            0.0, 2.0
        )

        assert value == 0.0
        # d/da of -sum(rates) is -sum(integrals of exp(-x / tau)).
        np.testing.assert_allclose(
            grad_a, -np.sum(self._expected_rates(1.0, 2.0)), rtol=1e-10
        )

    def test_empty_axes_raise(self):
        """An empty binning raises the axis diagnostic, not an IndexError."""
        config = {**self.config, "axes": []}
        dist = BinCountsDensityDist(**config)
        with pytest.raises(ValueError, match=r"'bc'.*no axis.*'x'"):
            dist.expected_counts(self._context())

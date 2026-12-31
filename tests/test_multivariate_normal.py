"""
Unit tests for ``multivariate_normal_dist`` (HS3 v0.3).

The density is the k-dimensional normal distribution of the variates ``x``
with mean ``mean`` and covariance matrix ``covariances``, see
https://hep-statistics-serialization-standard.github.io/chapters/2.1.1_fundamental_distributions/#multivariate-normal-distribution.
It is normalized over the real line in every variate; a bounded range on any
variate needs multi-dimensional normalization
(https://github.com/scipp-atlas/pyhs3/issues/214).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pydantic import ValidationError
from scipy import stats

from pyhs3.context import Context
from pyhs3.distributions import MultivariateNormalDist, registered_distributions

#: A non-diagonal, positive-definite 3x3 covariance matrix.
COV3 = [
    [2.0, 0.6, -0.4],
    [0.6, 1.0, 0.3],
    [-0.4, 0.3, 1.5],
]
MEAN3 = [0.5, -1.0, 2.0]
COV2 = [[1.0, 0.8], [0.8, 2.0]]
MEAN2 = [0.5, -0.2]


def _spec(k: int, **overrides: Any) -> dict[str, Any]:
    """A ``multivariate_normal_dist`` of the variates ``x0, ..., x{k-1}``, all fields numeric."""
    cov, mean = (COV2, MEAN2) if k == 2 else (COV3, MEAN3)
    spec: dict[str, Any] = {
        "name": "mvn",
        "type": "multivariate_normal_dist",
        "x": [f"x{i}" for i in range(k)],
        "mean": mean,
        "covariances": cov,
    }
    spec.update(overrides)
    return spec


def _scalar_log_density(
    dist: MultivariateNormalDist,
    values: dict[str, float],
    ranges: dict[str, tuple[float, float]] | None = None,
) -> float:
    """``dist.log_expression`` with every name of ``values`` a scalar leaf."""
    leaves = {name: pt.dscalar(name) for name in values}
    context = Context(
        parameters={**leaves, **dist.constants},
        normalization_ranges={
            name: (pt.constant(lo, dtype="float64"), pt.constant(hi, dtype="float64"))
            for name, (lo, hi) in (ranges or {}).items()
        },
    )
    output = dist.log_expression(context)
    assert output.ndim == 0
    names = list(values)
    return float(
        pytensor.function([leaves[n] for n in names], output)(
            *(values[n] for n in names)
        )
    )


def _observable_context(
    dist: MultivariateNormalDist,
    bounds: dict[str, tuple[float, float]],
) -> tuple[Context, dict[str, pt.TensorVariable]]:
    """A context whose variates are observables: (N,) leaves seen as (N, 1) views."""
    leaves = {name: pt.dvector(name) for name in bounds}
    context = Context(
        parameters={**leaves, **dist.constants},
        observables={
            name: (pt.constant(lo, dtype="float64"), pt.constant(hi, dtype="float64"))
            for name, (lo, hi) in bounds.items()
        },
        views={name: leaf[:, None] for name, leaf in leaves.items()},
    )
    return context, leaves


class TestMultivariateNormalDistDensity:
    """The log density matches ``scipy.stats.multivariate_normal``."""

    @pytest.mark.parametrize("k", [2, 3])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_logpdf_matches_scipy(self, k, seed):
        """Numeric mean and non-diagonal covariance, at random points."""
        dist = MultivariateNormalDist(**_spec(k))
        point = np.random.default_rng(seed).normal(size=k) * 2.0
        got = _scalar_log_density(dist, {f"x{i}": point[i] for i in range(k)})
        expected = stats.multivariate_normal(
            dist.mean, np.array(dist.covariances)
        ).logpdf(point)
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_far_tail_stays_finite(self):
        """The log density is computed in log space, so it does not underflow."""
        dist = MultivariateNormalDist(**_spec(2))
        point = np.array([60.0, -50.0])
        got = _scalar_log_density(dist, {"x0": point[0], "x1": point[1]})
        expected = stats.multivariate_normal(MEAN2, COV2).logpdf(point)
        assert np.isfinite(got)
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_parameter_names_in_every_field(self):
        """Mean and covariance entries given as parameter names."""
        dist = MultivariateNormalDist(
            name="mvn",
            type="multivariate_normal_dist",
            x=["a", "b"],
            mean=["mu_a", "mu_b"],
            covariances=[["var_a", "cov_ab"], ["cov_ab", "var_b"]],
        )
        assert dist.parameters == {"a", "b", "mu_a", "mu_b", "var_a", "var_b", "cov_ab"}
        values = {
            "a": 0.3,
            "b": 1.4,
            "mu_a": -0.1,
            "mu_b": 0.9,
            "var_a": 1.5,
            "var_b": 0.7,
            "cov_ab": -0.4,
        }
        got = _scalar_log_density(dist, values)
        expected = stats.multivariate_normal(
            [-0.1, 0.9], [[1.5, -0.4], [-0.4, 0.7]]
        ).logpdf([0.3, 1.4])
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_mixed_names_and_values(self):
        """A variate, mean and covariance may each mix numbers and names."""
        dist = MultivariateNormalDist(
            name="mvn",
            type="multivariate_normal_dist",
            x=["a", 0.25],
            mean=[0.0, "mu_b"],
            covariances=[[1.0, "rho"], ["rho", 2.0]],
        )
        got = _scalar_log_density(dist, {"a": 0.4, "mu_b": -0.3, "rho": 0.5})
        expected = stats.multivariate_normal(
            [0.0, -0.3], [[1.0, 0.5], [0.5, 2.0]]
        ).logpdf([0.4, 0.25])
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_likelihood_is_exp_of_log_likelihood(self):
        """The probability-space density is the exponential of the log density."""
        dist = MultivariateNormalDist(**_spec(2))
        leaves = {"x0": pt.dscalar("x0"), "x1": pt.dscalar("x1")}
        context = Context(parameters={**leaves, **dist.constants})
        got = pytensor.function(list(leaves.values()), dist.likelihood(context))(
            0.1, 0.2
        )
        expected = stats.multivariate_normal(MEAN2, COV2).pdf([0.1, 0.2])
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_non_positive_definite_covariance_gives_nan(self):
        """A covariance from parameters that is not positive-definite gives NaN, not a number."""
        dist = MultivariateNormalDist(
            name="mvn",
            type="multivariate_normal_dist",
            x=["a", "b"],
            mean=[0.0, 0.0],
            covariances=[[1.0, "rho"], ["rho", 1.0]],
        )
        got = _scalar_log_density(dist, {"a": 0.1, "b": 0.2, "rho": 1.5})
        assert np.isnan(got)


class TestMultivariateNormalDistShapes:
    """Events of the observables and a batch of parameter values broadcast."""

    def test_events_give_one_log_density_per_event(self):
        """Each variate an observable of shape (N, 1): the log density is (N, 1)."""
        dist = MultivariateNormalDist(**_spec(3))
        inf = (-np.inf, np.inf)
        context, leaves = _observable_context(dist, dict.fromkeys(dist.x, inf))
        output = dist.log_expression(context)
        assert output.ndim == 2
        events = np.random.default_rng(3).normal(size=(5, 3))
        got = pytensor.function(list(leaves.values()), output)(*events.T)
        expected = stats.multivariate_normal(MEAN3, COV3).logpdf(events)
        assert got.shape == (5, 1)
        np.testing.assert_allclose(got[:, 0], expected, rtol=1e-12)

    def test_events_and_a_parameter_batch_give_n_by_m(self):
        """(N, 1) observables against (1, M) batched means give (N, M)."""
        dist = MultivariateNormalDist(**_spec(2, mean=["mu0", 0.3]))
        inf = (-np.inf, np.inf)
        context, leaves = _observable_context(dist, dict.fromkeys(dist.x, inf))
        mu0 = pt.dvector("mu0")
        context.add_parameter("mu0", mu0)
        context.add_view("mu0", mu0[None, :])
        output = dist.log_expression(context)
        events = np.array([[0.1, 0.2], [1.0, -0.5], [-0.7, 0.9], [2.0, 2.0]])
        mus = np.array([-0.5, 0.0, 0.5])
        got = pytensor.function([leaves["x0"], leaves["x1"], mu0], output)(
            events[:, 0], events[:, 1], mus
        )
        assert got.shape == (4, 3)
        for j, mu in enumerate(mus):
            expected = stats.multivariate_normal([mu, 0.3], COV2).logpdf(events)
            np.testing.assert_allclose(got[:, j], expected, rtol=1e-12)

    def test_batched_covariance_entry(self):
        """A batched covariance entry of shape (1, M) gives one density per value."""
        dist = MultivariateNormalDist(
            **_spec(2, covariances=[[1.0, "rho"], ["rho", 2.0]])
        )
        rho = pt.dvector("rho")
        leaves = {"x0": pt.dscalar("x0"), "x1": pt.dscalar("x1")}
        context = Context(
            parameters={**leaves, "rho": rho, **dist.constants},
            views={"rho": rho[None, :]},
        )
        output = dist.log_expression(context)
        rhos = np.array([-0.5, 0.0, 0.9])
        got = pytensor.function([leaves["x0"], leaves["x1"], rho], output)(
            0.4, -0.3, rhos
        )
        assert got.shape == (1, 3)
        for j, value in enumerate(rhos):
            expected = stats.multivariate_normal(
                MEAN2, [[1.0, value], [value, 2.0]]
            ).logpdf([0.4, -0.3])
            np.testing.assert_allclose(got[0, j], expected, rtol=1e-12)


class TestMultivariateNormalDistGradient:
    """The gradient of the log density agrees with finite differences."""

    def test_gradient_matches_finite_differences(self):
        """With respect to a variate, a mean and covariance entries."""
        dist = MultivariateNormalDist(
            name="mvn",
            type="multivariate_normal_dist",
            x=["a", "b", 0.2],
            mean=["mu_a", 0.0, "mu_c"],
            covariances=[
                ["var_a", "cov_ab", 0.1],
                ["cov_ab", 1.2, -0.3],
                [0.1, -0.3, 0.9],
            ],
        )
        names = ["a", "b", "mu_a", "mu_c", "var_a", "cov_ab"]
        leaves = {name: pt.dscalar(name) for name in names}
        context = Context(parameters={**leaves, **dist.constants})
        output = dist.log_expression(context)
        inputs = [leaves[n] for n in names]
        f = pytensor.function(inputs, output)
        grad = pytensor.function(inputs, pytensor.grad(output, inputs))
        point = np.array([0.3, -0.8, 0.1, 0.5, 1.7, 0.4])
        got = np.array(grad(*point))
        eps = 1e-6
        expected = np.array(
            [
                (f(*(point + eps * e)) - f(*(point - eps * e))) / (2 * eps)
                for e in np.eye(len(names))
            ]
        )
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-8)


class TestMultivariateNormalDistNormalization:
    """Closed form over the real line; a bounded range needs #214."""

    def test_unbounded_observables_use_the_closed_form(self):
        """Observables open on both sides: the density is the normalized closed form."""
        dist = MultivariateNormalDist(**_spec(2))
        inf = (-np.inf, np.inf)
        context, leaves = _observable_context(dist, dict.fromkeys(dist.x, inf))
        got = pytensor.function(list(leaves.values()), dist.log_expression(context))(
            np.array([0.2]), np.array([-0.4])
        )
        expected = stats.multivariate_normal(MEAN2, COV2).logpdf([0.2, -0.4])
        np.testing.assert_allclose(got[0, 0], expected, rtol=1e-12)

    def test_unbounded_observables_probability_space(self):
        """The probability-space density over unbounded observables is the closed form too."""
        dist = MultivariateNormalDist(**_spec(2))
        inf = (-np.inf, np.inf)
        context, leaves = _observable_context(dist, dict.fromkeys(dist.x, inf))
        got = pytensor.function(list(leaves.values()), dist.expression(context))(
            np.array([0.2]), np.array([-0.4])
        )
        expected = stats.multivariate_normal(MEAN2, COV2).pdf([0.2, -0.4])
        np.testing.assert_allclose(got[0, 0], expected, rtol=1e-12)

    @pytest.mark.parametrize(
        "bounds",
        [
            {"x0": (-5.0, 5.0), "x1": (-5.0, 5.0)},
            {"x0": (-5.0, 5.0), "x1": (-np.inf, np.inf)},
            {"x0": (0.0, np.inf), "x1": (-np.inf, np.inf)},
        ],
        ids=["both-bounded", "one-bounded", "half-open"],
    )
    def test_bounded_observable_is_not_implemented(self, bounds):
        """A bounded observable range needs N-D normalization, which pyhs3 lacks."""
        dist = MultivariateNormalDist(**_spec(2))
        context, _ = _observable_context(dist, bounds)
        with pytest.raises(NotImplementedError, match=r"Multi-dimensional.*issues/214"):
            dist.log_expression(context)
        with pytest.raises(NotImplementedError, match=r"Multi-dimensional.*issues/214"):
            dist.expression(context)

    def test_domain_range_on_a_variate_is_not_implemented(self):
        """A variate with a normalization range from the domains raises the same error."""
        dist = MultivariateNormalDist(**_spec(2))
        with pytest.raises(NotImplementedError, match=r"Multi-dimensional.*issues/214"):
            _scalar_log_density(
                dist, {"x0": 0.0, "x1": 0.0}, ranges={"x1": (-1.0, 1.0)}
            )

    def test_variates_are_the_x_entries(self):
        """A range on a name that is not a variate (here a mean) does not enter."""
        dist = MultivariateNormalDist(**_spec(2, mean=["mu", 0.0]))
        got = _scalar_log_density(
            dist, {"x0": 0.1, "x1": 0.2, "mu": 0.3}, ranges={"mu": (-1.0, 1.0)}
        )
        expected = stats.multivariate_normal([0.3, 0.0], COV2).logpdf([0.1, 0.2])
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_observable_reached_through_the_mean_is_not_implemented(self):
        """An unbounded observable that feeds the mean is not a variate: still #214."""
        dist = MultivariateNormalDist(**_spec(2, mean=["y", 0.0]))
        y = pt.dvector("y")
        x0, x1 = pt.dscalar("x0"), pt.dscalar("x1")
        inf = (pt.constant(-np.inf), pt.constant(np.inf))
        context = Context(
            parameters={"x0": x0, "x1": x1, "y": y, **dist.constants},
            observables={"y": inf},
            views={"y": y[:, None]},
        )
        with pytest.raises(NotImplementedError, match=r"Multi-dimensional.*issues/214"):
            dist.log_expression(context)

    def test_symbolic_bound_counts_as_bounded(self):
        """A bound that is not a constant cannot be shown infinite, so it is bounded."""
        dist = MultivariateNormalDist(**_spec(2))
        context, _ = _observable_context(dist, {"x1": (-np.inf, np.inf)})
        leaf = pt.dvector("x0")
        context = Context(
            parameters={**context.parameters, "x0": leaf},
            observables={
                **context.observables,
                "x0": (pt.dscalar("lo"), pt.constant(np.inf)),
            },
            views={"x0": leaf[:, None]},
        )
        with pytest.raises(NotImplementedError, match=r"Multi-dimensional.*issues/214"):
            dist.log_expression(context)


class TestMultivariateNormalDistValidation:
    """Shapes and symmetry of the fields are checked when the distribution is built."""

    def test_registered(self):
        """The HS3 type is registered, with its spec section."""
        assert registered_distributions["multivariate_normal_dist"] is (
            MultivariateNormalDist
        )
        assert MultivariateNormalDist.hs3_since == "0.3"
        assert MultivariateNormalDist.hs3_ref == "hs3.multivariate-normal-distribution"

    @pytest.mark.parametrize(
        "spec",
        [
            _spec(3),
            _spec(2, covariances=[["v0", "c"], ["c", 1.0]], mean=["m", 0.0]),
            _spec(2, x=["x0", 1.5]),
        ],
        ids=["numeric", "names", "mixed-x"],
    )
    def test_round_trip(self, spec):
        """``model_dump`` gives back the input."""
        assert MultivariateNormalDist(**spec).model_dump() == spec

    def test_mean_length_must_match(self):
        """``mean`` has one entry per variate."""
        with pytest.raises(ValidationError, match="mean"):
            MultivariateNormalDist(**_spec(2, mean=[0.0, 0.0, 0.0]))

    @pytest.mark.parametrize(
        "covariances",
        [[[1.0, 0.0]], [[1.0, 0.0], [0.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        ids=["too-few-rows", "short-row", "long-rows"],
    )
    def test_covariances_must_be_k_by_k(self, covariances):
        """``covariances`` has k rows of k entries."""
        with pytest.raises(ValidationError, match="covariances"):
            MultivariateNormalDist(**_spec(2, covariances=covariances))

    @pytest.mark.parametrize(
        "covariances",
        [[[1.0, 0.5], [0.4, 1.0]], [[1.0, "a"], ["b", 1.0]], [[1.0, "a"], [0.5, 1.0]]],
        ids=["values", "names", "name-and-value"],
    )
    def test_covariances_must_be_symmetric(self, covariances):
        """Entry (i, j) and entry (j, i) are the same value or the same name."""
        with pytest.raises(ValidationError, match="symmetric"):
            MultivariateNormalDist(**_spec(2, covariances=covariances))

    def test_numeric_covariances_must_be_positive_definite(self):
        """A numeric covariance matrix that is not positive-definite is refused."""
        with pytest.raises(ValidationError, match="positive-definite"):
            MultivariateNormalDist(**_spec(2, covariances=[[1.0, 2.0], [2.0, 1.0]]))

    def test_needs_a_variate(self):
        """An empty ``x`` is refused."""
        with pytest.raises(ValidationError, match="x"):
            MultivariateNormalDist(**_spec(2, x=[], mean=[], covariances=[]))

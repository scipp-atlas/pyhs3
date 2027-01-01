"""
Integration tests for the bin-count distributions in a workspace likelihood.

A ``bincounts_extended_dist`` or ``bincounts_density_dist`` paired with
binned data enters :attr:`pyhs3.Model.log_prob` as the sum of its bins'
Poisson log-pmfs.  The references are SciPy per-bin integrals.
"""

from __future__ import annotations

import copy
from itertools import pairwise

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import gammaln

from pyhs3 import Workspace
from pyhs3.exceptions import WorkspaceValidationError

# Non-uniform bins on [110, 140].
EDGES = [110.0, 118.0, 122.0, 125.0, 131.0, 140.0]
COUNTS = [4.0, 9.0, 13.0, 11.0, 3.0]


def _poisson_log_likelihood(counts, rates):
    """Sum over bins of the continuous Poisson log-pmf."""
    counts = np.asarray(counts, dtype=np.float64)
    return float(np.sum(counts * np.log(rates) - rates - gammaln(counts + 1.0)))


def _extended_workspace() -> dict:
    """A Gaussian signal of yield ``nsig`` on ``mass`` in [110, 140], fitted to binned data."""
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "bc",
                "type": "bincounts_extended_dist",
                "rate": "nsig",
                "dist": "signal",
                "axes": [{"name": "mass", "edges": EDGES}],
            },
            {
                "name": "signal",
                "type": "gaussian_dist",
                "x": "mass",
                "mean": "mu",
                "sigma": "sigma",
            },
        ],
        "data": [
            {
                "name": "binned_obs",
                "type": "binned",
                "contents": COUNTS,
                "axes": [{"name": "mass", "edges": EDGES}],
            }
        ],
        "likelihoods": [{"name": "L", "distributions": ["bc"], "data": ["binned_obs"]}],
        "domains": [
            {
                "name": "d",
                "type": "product_domain",
                "axes": [
                    {"name": "mu", "min": 110.0, "max": 140.0},
                    {"name": "sigma", "min": 0.1, "max": 20.0},
                    {"name": "nsig", "min": 0.0, "max": 200.0},
                ],
            }
        ],
        "parameter_points": [
            {
                "name": "p",
                "parameters": [
                    {"name": "mu", "value": 124.0},
                    {"name": "sigma", "value": 4.0},
                    {"name": "nsig", "value": 40.0},
                ],
            }
        ],
        "analyses": [
            {
                "name": "A",
                "likelihood": "L",
                "domains": ["d"],
                "init": "p",
                "parameters_of_interest": ["nsig"],
            }
        ],
    }


def _density_workspace() -> dict:
    """The rate density a exp(-(mass - 110) / tau) on [110, 140], fitted to binned data."""
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "bc",
                "type": "bincounts_density_dist",
                "x": "mass",
                "density": "f",
                "axes": [{"name": "mass", "edges": EDGES}],
            }
        ],
        "functions": [
            {
                "name": "f",
                "type": "generic",
                "expression": "a * exp(-(mass - 110) / tau)",
            }
        ],
        "data": [
            {
                "name": "binned_obs",
                "type": "binned",
                "contents": COUNTS,
                "axes": [{"name": "mass", "edges": EDGES}],
            }
        ],
        "likelihoods": [{"name": "L", "distributions": ["bc"], "data": ["binned_obs"]}],
        "domains": [
            {
                "name": "d",
                "type": "product_domain",
                "axes": [
                    {"name": "a", "min": 0.0, "max": 100.0},
                    {"name": "tau", "min": 0.1, "max": 100.0},
                ],
            }
        ],
        "parameter_points": [
            {
                "name": "p",
                "parameters": [
                    {"name": "a", "value": 3.0},
                    {"name": "tau", "value": 12.0},
                ],
            }
        ],
        "analyses": [{"name": "A", "likelihood": "L", "domains": ["d"], "init": "p"}],
    }


def _extended_reference(mu, sigma, nsig):
    """log L of the extended workspace: Gaussian truncated to [110, 140], integrated per bin."""
    norm = stats.norm.cdf(140.0, mu, sigma) - stats.norm.cdf(110.0, mu, sigma)
    integrals = np.array(
        [
            integrate.quad(lambda t: stats.norm.pdf(t, mu, sigma) / norm, lo, hi)[0]
            for lo, hi in pairwise(EDGES)
        ]
    )
    return _poisson_log_likelihood(COUNTS, nsig * integrals)


def _density_reference(a, tau):
    """log L of the density workspace from SciPy per-bin integrals."""
    rates = np.array(
        [
            integrate.quad(lambda t: a * np.exp(-(t - 110.0) / tau), lo, hi)[0]
            for lo, hi in pairwise(EDGES)
        ]
    )
    return _poisson_log_likelihood(COUNTS, rates)


class TestBinCountsExtendedLikelihood:
    """A ``bincounts_extended_dist`` paired with binned data in a workspace likelihood."""

    def test_workspace_round_trip(self):
        """The distributions dump back to the document they were loaded from."""
        spec = _extended_workspace()
        ws = Workspace(**spec)
        dumped = ws.model_dump(mode="json", exclude_none=True)["distributions"]
        assert dumped == spec["distributions"]

    @pytest.mark.parametrize(
        "point", [(124.0, 4.0, 40.0), (120.0, 2.5, 25.0), (131.0, 9.0, 60.0)]
    )
    def test_nll_matches_scipy(self, point):
        """The compiled NLL is minus the Poisson log-likelihood of the bin integrals."""
        nll = (
            Workspace(**_extended_workspace()).model("A", progress=False).compile_nll()
        )
        values = dict(zip(("mu", "sigma", "nsig"), point, strict=True))
        x = np.array([values[name] for name in nll.parameter_names])

        assert nll.value(x) == pytest.approx(-_extended_reference(*point), rel=1e-9)

    def test_gradient_is_finite_and_matches_finite_difference(self):
        """The NLL gradient is finite and agrees with central differences of the reference."""
        nll = (
            Workspace(**_extended_workspace()).model("A", progress=False).compile_nll()
        )
        point = {"mu": 124.0, "sigma": 4.0, "nsig": 33.0}
        x = np.array([point[name] for name in nll.parameter_names])
        grad = nll.grad(x)

        step = 1e-5
        numeric = []
        for i in range(len(x)):
            up, down = x.copy(), x.copy()
            up[i] += step
            down[i] -= step
            ref_up = dict(zip(nll.parameter_names, up, strict=True))
            ref_down = dict(zip(nll.parameter_names, down, strict=True))
            numeric.append(
                -(
                    _extended_reference(ref_up["mu"], ref_up["sigma"], ref_up["nsig"])
                    - _extended_reference(
                        ref_down["mu"], ref_down["sigma"], ref_down["nsig"]
                    )
                )
                / (2 * step)
            )
        assert np.all(np.isfinite(grad))
        np.testing.assert_allclose(grad, numeric, rtol=1e-5)

    def test_fitted_yield_is_the_total_count(self):
        """With every bin inside the PDF's range, the yield that minimizes the NLL is the total count."""
        nll = (
            Workspace(**_extended_workspace())
            .model("A", progress=False)
            .compile_nll(fixed={"mu": 124.0, "sigma": 4.0})
        )
        grid = np.linspace(30.0, 50.0, 2001)
        values = [nll.value(np.array([n])) for n in grid]
        assert grid[int(np.argmin(values))] == pytest.approx(sum(COUNTS), abs=0.01)

    def test_observed_data_holds_the_counts(self):
        """The observed counts are baked and listed under the distribution's name."""
        model = Workspace(**_extended_workspace()).model("A", progress=False)
        _ = model.log_prob
        np.testing.assert_array_equal(model.observed_data["bc"], COUNTS)

    def test_swapped_data_matches_a_model_built_with_that_data(self):
        """compile_nll(data_inputs=True) evaluates the distribution on other counts."""
        swapped = [1.0, 2.0, 30.0, 4.0, 5.0]
        swappable = (
            Workspace(**_extended_workspace())
            .model("A", progress=False)
            .compile_nll(data_inputs=True)
        )
        spec = _extended_workspace()
        spec["data"][0]["contents"] = swapped
        reference = Workspace(**spec).model("A", progress=False).compile_nll()

        x = np.array(
            [
                40.0 if n == "nsig" else 124.0 if n == "mu" else 4.0
                for n in swappable.parameter_names
            ]
        )
        assert swappable.value(x, data={"bc": swapped}) == pytest.approx(
            reference.value(x), rel=1e-12
        )

    def test_data_of_other_binning_raises(self):
        """Binned data whose edges differ from the distribution's axes is rejected."""
        spec = _extended_workspace()
        spec["distributions"][0]["axes"] = [
            {"name": "mass", "min": 110.0, "max": 140.0, "nbins": 5}
        ]
        model = Workspace(**spec).model("A", progress=False)
        with pytest.raises(ValueError, match=r"'bc'.*'binned_obs'.*binning"):
            _ = model.log_prob


class TestBinCountsDensityLikelihood:
    """A ``bincounts_density_dist`` paired with binned data in a workspace likelihood."""

    def test_workspace_round_trip(self):
        """The distribution dumps back to the document it was loaded from."""
        spec = _density_workspace()
        ws = Workspace(**spec)
        dumped = ws.model_dump(mode="json", exclude_none=True)["distributions"]
        assert dumped == spec["distributions"]

    @pytest.mark.parametrize("point", [(3.0, 12.0), (1.5, 30.0)])
    def test_log_prob_matches_scipy(self, point):
        """log_prob is the Poisson log-likelihood of the density's bin integrals."""
        nll = Workspace(**_density_workspace()).model("A", progress=False).compile_nll()
        values = dict(zip(("a", "tau"), point, strict=True))
        x = np.array([values[name] for name in nll.parameter_names])

        assert nll.value(x) == pytest.approx(-_density_reference(*point), rel=1e-9)
        assert np.all(np.isfinite(nll.grad(x)))

    def test_log_prob_needs_no_observable_input(self):
        """The bin integrals replace the observable, so it is no input of log_prob."""
        model = Workspace(**_density_workspace()).model("A", progress=False)
        names = set(model.pars("bc"))
        assert "mass" not in names
        assert {"a", "tau"} <= names

    def test_model_without_likelihood_takes_the_counts_as_input(self):
        """Built from a domain alone, the model reads the counts from ``bc_observed``."""
        model = Workspace(**_density_workspace()).model(domain="d", progress=False)
        result = model.logpdf(
            "bc",
            a=np.array(3.0),
            tau=np.array(12.0),
            bc_observed=np.array(COUNTS),
        )
        assert float(np.sum(result)) == pytest.approx(
            _density_reference(3.0, 12.0), rel=1e-9
        )

    def test_spec_without_axes_fails_validation(self):
        """A document whose density form omits ``axes`` does not validate."""
        spec = copy.deepcopy(_density_workspace())
        del spec["distributions"][0]["axes"]
        with pytest.raises(ValueError, match="axes"):
            Workspace(**spec)


class TestUnderlyingDistributionReferredToOnce:
    """HS3: the underlying distribution of a ``bincounts_extended_dist`` belongs to it alone."""

    def test_likelihood_listing_the_underlying_distribution_is_rejected(self):
        """A likelihood that lists the underlying distribution too is invalid."""
        spec = _extended_workspace()
        spec["data"].append({**spec["data"][0], "name": "more_obs"})
        spec["likelihoods"][0]["distributions"].append("signal")
        spec["likelihoods"][0]["data"].append("more_obs")
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        message = str(excinfo.value)
        assert "distributions['bc'] (bincounts_extended_dist)" in message
        assert "likelihoods['L']" in message
        assert "'signal'" in message

    def test_other_distribution_referring_to_it_is_rejected(self):
        """Another distribution built on the underlying distribution is invalid."""
        spec = _extended_workspace()
        spec["distributions"].append(
            {"name": "other", "type": "product_dist", "factors": ["signal"]}
        )
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        message = str(excinfo.value)
        assert "distributions['bc'] (bincounts_extended_dist)" in message
        assert "distributions['other'] (product_dist)" in message

    def test_rate_extended_dist_sharing_it_is_rejected(self):
        """A point process on the same underlying distribution is a second reference."""
        spec = _extended_workspace()
        spec["distributions"].append(
            {"name": "ppp", "type": "rate_extended_dist", "rate": 3.0, "dist": "signal"}
        )
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        message = str(excinfo.value)
        assert "distributions['bc'] (bincounts_extended_dist)" in message
        assert "distributions['ppp'] (rate_extended_dist)" in message

    def test_function_referring_to_it_is_rejected(self):
        """A function of the underlying distribution is a reference to it."""
        spec = _extended_workspace()
        spec["functions"] = [
            {"name": "g", "type": "product", "factors": ["signal", 2.0]}
        ]
        with pytest.raises(WorkspaceValidationError, match=r"functions\['g'\]"):
            Workspace(**spec)

    def test_only_reference_is_valid(self):
        """The bin-count distribution as the only component naming its distribution is valid."""
        Workspace(**_extended_workspace())

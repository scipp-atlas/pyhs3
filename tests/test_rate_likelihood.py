"""
Integration tests for the Poisson point process distributions in a workspace likelihood.

A ``rate_extended_dist`` or ``rate_density_dist`` paired with unbinned data
contributes the extended log-likelihood of HS3 v0.3, section 2.4
("Contribution of a pairing"), without the parameter-independent
``-ln Gamma(W + 1)``.  The references are closed forms.
"""

from __future__ import annotations

import contextlib
import copy

import numpy as np
import pytest

from pyhs3 import Workspace
from pyhs3.exceptions import WorkspaceValidationError

EVENTS = [0.2, 0.9, 1.4, 2.6, 3.1, 4.7]
WEIGHTS = [1.5, 0.5, 2.0, 1.0, 0.25, 3.0]
UPPER = 5.0


def _data(weights=None) -> dict:
    """Unbinned events on ``x`` in [0, 5], optionally weighted."""
    datum = {
        "name": "events",
        "type": "unbinned",
        "axes": [{"name": "x", "min": 0.0, "max": UPPER}],
        "entries": [[value] for value in EVENTS],
    }
    if weights is not None:
        datum["weights"] = weights
    return datum


def _extended_workspace(weights=None) -> dict:
    """An exponential shape of slope ``c`` with global rate ``nsig`` on ``x`` in [0, 5]."""
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {"name": "ppp", "type": "rate_extended_dist", "rate": "nsig", "dist": "m"},
            {"name": "m", "type": "exponential_dist", "x": "x", "c": "c"},
        ],
        "data": [_data(weights)],
        "likelihoods": [{"name": "L", "distributions": ["ppp"], "data": ["events"]}],
        "domains": [
            {
                "name": "d",
                "type": "product_domain",
                "axes": [
                    {"name": "c", "min": 0.01, "max": 10.0},
                    {"name": "nsig", "min": 0.0, "max": 100.0},
                ],
            }
        ],
        "parameter_points": [
            {
                "name": "p",
                "parameters": [
                    {"name": "c", "value": 0.6},
                    {"name": "nsig", "value": 8.0},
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


def _density_workspace(weights=None) -> dict:
    """The rate density ``a exp(-x / tau)`` on ``x`` in [0, 5]."""
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {"name": "ppp", "type": "rate_density_dist", "x": "x", "density": "f"}
        ],
        "functions": [
            {"name": "f", "type": "generic", "expression": "a * exp(-x / tau)"}
        ],
        "data": [_data(weights)],
        "likelihoods": [{"name": "L", "distributions": ["ppp"], "data": ["events"]}],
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
                    {"name": "tau", "value": 1.7},
                ],
            }
        ],
        "analyses": [{"name": "A", "likelihood": "L", "domains": ["d"], "init": "p"}],
    }


def _weights(weights):
    """The weight of each event: all 1 without weights."""
    return np.ones(len(EVENTS)) if weights is None else np.asarray(weights)


def _extended_reference(c, nsig, weights=None):
    """sum_k w_k ln m(x_k) + W ln(nsig) - nsig, m the exponential truncated to [0, 5]."""
    w = _weights(weights)
    log_m = np.log(c) - c * np.asarray(EVENTS) - np.log1p(-np.exp(-c * UPPER))
    return float(np.sum(w * log_m) + np.sum(w) * np.log(nsig) - nsig)


def _density_reference(a, tau, weights=None):
    """sum_k w_k ln f(x_k) - lambda, lambda the integral of f over [0, 5]."""
    w = _weights(weights)
    log_f = np.log(a) - np.asarray(EVENTS) / tau
    rate = a * tau * (1.0 - np.exp(-UPPER / tau))
    return float(np.sum(w * log_f) - rate)


def _nll(spec):
    """The workspace's compiled NLL; weighted data warns that its weights are baked in."""
    weighted = any("weights" in datum for datum in spec["data"])
    with (
        pytest.warns(UserWarning, match="weights")
        if weighted
        else contextlib.nullcontext()
    ):
        return Workspace(**spec).model("A", progress=False).compile_nll()


def _value(nll, point):
    """The NLL at the parameter values ``point``, keyed by name."""
    return nll.value(np.array([point[name] for name in nll.parameter_names]))


class TestRateExtendedLikelihood:
    """A ``rate_extended_dist`` paired with unbinned data in a workspace likelihood."""

    def test_workspace_round_trip(self):
        """The distributions dump back to the document they were loaded from."""
        spec = _extended_workspace()
        dumped = Workspace(**spec).model_dump(mode="json", exclude_none=True)
        assert dumped["distributions"] == spec["distributions"]

    @pytest.mark.parametrize("weights", [None, WEIGHTS], ids=["unweighted", "weighted"])
    @pytest.mark.parametrize("point", [(0.6, 8.0), (1.3, 2.5), (0.2, 40.0)])
    def test_nll_matches_closed_form(self, point, weights):
        """The NLL is minus the extended log-likelihood of the truncated exponential."""
        nll = _nll(_extended_workspace(weights))
        value = _value(nll, dict(zip(("c", "nsig"), point, strict=True)))
        assert value == pytest.approx(
            -_extended_reference(*point, weights=weights), rel=1e-9
        )

    def test_matches_single_summand_extended_mixture(self):
        """An extended mixture of one summand with coefficient ``nsig`` gives the same NLL."""
        mixture = copy.deepcopy(_extended_workspace())
        mixture["distributions"][0] = {
            "name": "ppp",
            "type": "mixture_dist",
            "summands": ["m"],
            "coefficients": ["nsig"],
            "extended": True,
        }
        point = {"c": 0.9, "nsig": 5.0}
        assert _value(_nll(_extended_workspace()), point) == pytest.approx(
            _value(_nll(mixture), point), rel=1e-12
        )

    def test_gradient_matches_closed_form(self):
        """The NLL gradient agrees with central differences of the reference."""
        nll = _nll(_extended_workspace())
        point = {"c": 0.6, "nsig": 8.0}
        grad = nll.grad(np.array([point[name] for name in nll.parameter_names]))
        h = 1e-6
        for index, name in enumerate(nll.parameter_names):
            up = {**point, name: point[name] + h}
            down = {**point, name: point[name] - h}
            expected = -(_extended_reference(**up) - _extended_reference(**down)) / (
                2 * h
            )
            assert grad[index] == pytest.approx(expected, rel=1e-6)

    def test_rate_is_fitted_to_the_number_of_events(self):
        """The rate that minimizes the NLL at fixed shape is the number of events."""
        nll = _nll(_extended_workspace())
        values = [
            _value(nll, {"c": 0.6, "nsig": nsig}) for nsig in (5.0, 6.0, 7.0)
        ]
        assert values[1] < values[0]
        assert values[1] < values[2]


class TestRateDensityLikelihood:
    """A ``rate_density_dist`` paired with unbinned data in a workspace likelihood."""

    def test_workspace_round_trip(self):
        """The distributions dump back to the document they were loaded from."""
        spec = _density_workspace()
        dumped = Workspace(**spec).model_dump(mode="json", exclude_none=True)
        assert dumped["distributions"] == spec["distributions"]

    @pytest.mark.parametrize("weights", [None, WEIGHTS], ids=["unweighted", "weighted"])
    @pytest.mark.parametrize("point", [(3.0, 1.7), (12.0, 0.4), (0.5, 20.0)])
    def test_nll_matches_closed_form(self, point, weights):
        """The NLL is the integral of f minus the weighted sum of ln f."""
        nll = _nll(_density_workspace(weights))
        value = _value(nll, dict(zip(("a", "tau"), point, strict=True)))
        assert value == pytest.approx(
            -_density_reference(*point, weights=weights), rel=1e-9
        )

    def test_gradient_matches_closed_form(self):
        """The NLL gradient agrees with central differences of the reference."""
        nll = _nll(_density_workspace())
        point = {"a": 3.0, "tau": 1.7}
        grad = nll.grad(np.array([point[name] for name in nll.parameter_names]))
        h = 1e-6
        for index, name in enumerate(nll.parameter_names):
            up = {**point, name: point[name] + h}
            down = {**point, name: point[name] - h}
            expected = -(_density_reference(**up) - _density_reference(**down)) / (
                2 * h
            )
            assert grad[index] == pytest.approx(expected, rel=1e-6)

    def test_pdf_is_normalized_density(self):
        """The model's density of the distribution is f divided by its integral."""
        model = Workspace(**_density_workspace()).model("A", progress=False)
        x = np.asarray(EVENTS)
        density = np.ravel(
            model.pdf("ppp", x=x, a=np.asarray(3.0), tau=np.asarray(1.7))
        )
        rate = 3.0 * 1.7 * (1.0 - np.exp(-UPPER / 1.7))
        np.testing.assert_allclose(density, 3.0 * np.exp(-x / 1.7) / rate, rtol=1e-10)


class TestUnderlyingDistributionReferredToOnce:
    """HS3: the underlying distribution of a ``rate_extended_dist`` belongs to it alone."""

    def test_likelihood_listing_the_underlying_distribution_is_rejected(self):
        """A likelihood that lists the underlying distribution too is invalid."""
        spec = _extended_workspace()
        spec["data"].append({**_data(), "name": "more_events"})
        spec["likelihoods"][0]["distributions"].append("m")
        spec["likelihoods"][0]["data"].append("more_events")
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        message = str(excinfo.value)
        assert "distributions['ppp'] (rate_extended_dist)" in message
        assert "likelihoods['L']" in message
        assert "'m'" in message

    def test_other_distribution_referring_to_it_is_rejected(self):
        """Another distribution built on the underlying distribution is invalid."""
        spec = _extended_workspace()
        spec["distributions"].append(
            {"name": "other", "type": "product_dist", "factors": ["m"]}
        )
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        message = str(excinfo.value)
        assert "distributions['ppp'] (rate_extended_dist)" in message
        assert "distributions['other'] (product_dist)" in message

    def test_two_point_processes_sharing_it_are_rejected(self):
        """Two ``rate_extended_dist`` on one underlying distribution name each other."""
        spec = _extended_workspace()
        spec["distributions"].append(
            {"name": "ppp2", "type": "rate_extended_dist", "rate": 3.0, "dist": "m"}
        )
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec)
        message = str(excinfo.value)
        assert "distributions['ppp2'] (rate_extended_dist)" in message
        assert "distributions['ppp'] (rate_extended_dist)" in message

    def test_function_referring_to_it_is_rejected(self):
        """A function of the underlying distribution is a reference to it."""
        spec = _extended_workspace()
        spec["functions"] = [{"name": "g", "type": "product", "factors": ["m", 2.0]}]
        with pytest.raises(WorkspaceValidationError, match=r"functions\['g'\]"):
            Workspace(**spec)

    def test_only_reference_is_valid(self):
        """The point process as the only component naming its distribution is valid."""
        Workspace(**_extended_workspace())

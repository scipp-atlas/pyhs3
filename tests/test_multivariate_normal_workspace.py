"""
Integration tests: a ``multivariate_normal_dist`` paired with unbinned 2-D data in a workspace.

HS3 v0.3 matches the variates of a distribution to the axes of its data by
name, so each of ``x`` and ``y`` is an observable fed event by event. See
https://hep-statistics-serialization-standard.github.io/chapters/2.1.1_fundamental_distributions/#multivariate-normal-distribution.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor
import pytest
from pytensor.graph.traversal import explicit_graph_inputs
from scipy import stats

from pyhs3 import Workspace

#: Unbinned 2-D events, one [x, y] pair per entry.
EVENTS = [[0.1, 0.4], [-1.2, 0.3], [0.8, 1.9], [2.1, -0.5], [-0.3, -0.9]]


def _workspace(x_axis: dict[str, Any], y_axis: dict[str, Any]) -> Workspace:
    """A bivariate normal in (x, y) with free means and correlation, paired with ``EVENTS``."""
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            {
                "name": "mvn",
                "type": "multivariate_normal_dist",
                "x": ["x", "y"],
                "mean": ["mu_x", "mu_y"],
                "covariances": [[1.0, "cov_xy"], ["cov_xy", 2.0]],
            }
        ],
        data=[
            {
                "name": "events",
                "type": "unbinned",
                "axes": [{"name": "x", **x_axis}, {"name": "y", **y_axis}],
                "entries": EVENTS,
            }
        ],
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                "axes": [
                    {"name": "mu_x", "min": -5.0, "max": 5.0},
                    {"name": "mu_y", "min": -5.0, "max": 5.0},
                    {"name": "cov_xy", "min": -1.0, "max": 1.0},
                ],
            }
        ],
        likelihoods=[{"name": "L", "distributions": ["mvn"], "data": ["events"]}],
        analyses=[{"name": "A", "likelihood": "L", "domains": ["main"], "init": "p"}],
        parameter_points=[
            {
                "name": "p",
                "parameters": [
                    {"name": "mu_x", "value": 0.0},
                    {"name": "mu_y", "value": 0.0},
                    {"name": "cov_xy", "value": 0.0},
                ],
            }
        ],
    )


class TestMultivariateNormalUnbinned2DWorkspace:
    """The log-likelihood of unbinned 2-D data is the sum of per-event log densities."""

    @pytest.mark.parametrize(
        ("mu_x", "mu_y", "cov_xy"), [(0.0, 0.0, 0.0), (0.4, -0.2, 0.7)]
    )
    def test_log_prob_matches_scipy(self, mu_x, mu_y, cov_xy):
        """Axes without bounds: the closed form, summed over the events."""
        model = _workspace({}, {}).model("A", progress=False)
        inputs = list(explicit_graph_inputs([model.log_prob]))
        events = np.array(EVENTS)
        values = {
            "mu_x": mu_x,
            "mu_y": mu_y,
            "cov_xy": cov_xy,
            "x": events[:, 0],
            "y": events[:, 1],
        }
        got = pytensor.function(inputs, model.log_prob)(
            *(values[var.name] for var in inputs)
        )
        expected = (
            stats.multivariate_normal([mu_x, mu_y], [[1.0, cov_xy], [cov_xy, 2.0]])
            .logpdf(events)
            .sum()
        )
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_round_trip(self):
        """The distribution dumps back to its input."""
        workspace = _workspace({}, {})
        assert workspace.distributions["mvn"].model_dump() == {
            "name": "mvn",
            "type": "multivariate_normal_dist",
            "x": ["x", "y"],
            "mean": ["mu_x", "mu_y"],
            "covariances": [[1.0, "cov_xy"], ["cov_xy", 2.0]],
        }

    def test_bounded_axes_are_not_implemented(self):
        """Bounded data axes need normalization over a box (issue #214)."""
        workspace = _workspace({"min": -5.0, "max": 5.0}, {"min": -5.0, "max": 5.0})
        with pytest.raises(NotImplementedError, match=r"Multi-dimensional.*issues/214"):
            workspace.model("A", progress=False)

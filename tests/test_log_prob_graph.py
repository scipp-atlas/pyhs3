"""The joint log-probability graph of a likelihood with every kind of term.

The likelihood pairs a HistFactory channel and a bin-count distribution with
binned data, a Gaussian with weighted unbinned data and another with point
data, and lists three constraint terms, two of which stack.  Its
``log_prob`` has a fixed size and value: restructuring
:func:`pyhs3.model.log_prob.build_log_prob` must change neither.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytensor
import pytest
from pytensor.graph.traversal import applys_between, explicit_graph_inputs

import pyhs3

EDGES = [0.0, 1.0, 2.0, 3.0]


def _workspace() -> pyhs3.Workspace:
    channel = {
        "name": "SR",
        "type": "histfactory_dist",
        "axes": [{"name": "obs_SR", "min": 0.0, "max": 1.0, "nbins": 2}],
        "samples": [
            {
                "name": "signal",
                "data": {"contents": [5.0, 10.0], "errors": [1.0, 2.0]},
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "parameters": ["mu"]},
                ],
            },
            {
                "name": "background",
                "data": {"contents": [50.0, 80.0], "errors": [5.0, 4.0]},
                "modifiers": [
                    {
                        "name": "alpha",
                        "type": "normsys",
                        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                        "parameters": ["alpha"],
                        "data": {"hi": 1.1, "lo": 0.9},
                    }
                ],
            },
        ],
    }
    distributions: list[dict[str, Any]] = [
        channel,
        {
            "name": "bc",
            "type": "bincounts_extended_dist",
            "rate": "nsig",
            "dist": "bc_shape",
            "axes": [{"name": "m", "edges": EDGES}],
        },
        {
            "name": "bc_shape",
            "type": "gaussian_dist",
            "x": "m",
            "mean": "mu_m",
            "sigma": 1.0,
        },
        {"name": "ev", "type": "gaussian_dist", "x": "x", "mean": "mu_x", "sigma": 1.0},
        {"name": "pt", "type": "gaussian_dist", "x": "y", "mean": "mu_y", "sigma": 2.0},
        {
            "name": "c_alpha",
            "type": "gaussian_dist",
            "x": "alpha",
            "mean": 0.0,
            "sigma": 1.0,
        },
        {
            "name": "c_mu_x",
            "type": "gaussian_dist",
            "x": "mu_x",
            "mean": 0.5,
            "sigma": 2.0,
        },
        {"name": "c_nsig", "type": "poisson_dist", "x": 40.0, "mean": "nsig"},
    ]
    data = [
        {
            "name": "obs_SR",
            "type": "binned",
            "contents": [57.0, 88.0],
            "axes": [{"name": "obs_SR", "min": 0.0, "max": 1.0, "nbins": 2}],
        },
        {
            "name": "obs_bc",
            "type": "binned",
            "contents": [12.0, 20.0, 9.0],
            "axes": [{"name": "m", "edges": EDGES}],
        },
        {
            "name": "obs_ev",
            "type": "unbinned",
            "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
            "entries": [[0.1], [0.7], [-0.4], [1.2]],
            "weights": [1.0, 0.5, 2.0, 1.5],
        },
        {
            "name": "obs_pt",
            "type": "point",
            "value": 0.3,
            "axes": [{"name": "y", "min": -5.0, "max": 5.0}],
        },
    ]
    parameters = {
        "mu": (1.0, 0.0, 10.0),
        "alpha": (0.2, -5.0, 5.0),
        "nsig": (38.0, 0.0, 200.0),
        "mu_m": (1.4, 0.0, 3.0),
        "mu_x": (0.3, -5.0, 5.0),
        "mu_y": (-0.2, -5.0, 5.0),
    }
    return pyhs3.Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=distributions,
        data=data,
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                "axes": [
                    {"name": n, "min": lo, "max": hi}
                    for n, (_, lo, hi) in parameters.items()
                ],
            }
        ],
        parameter_points=[
            {
                "name": "init",
                "parameters": [
                    {"name": n, "value": v} for n, (v, _, _) in parameters.items()
                ],
            }
        ],
        likelihoods=[
            {
                "name": "L",
                "distributions": ["SR", "bc", "ev", "pt"],
                "data": ["obs_SR", "obs_bc", "obs_ev", "obs_pt"],
                "aux_distributions": ["c_alpha", "c_mu_x", "c_nsig"],
            }
        ],
        analyses=[
            {"name": "A", "likelihood": "L", "domains": ["main"], "init": "init"}
        ],
    )


@pytest.fixture(scope="module")
def log_prob() -> tuple[pyhs3.Model, Any, list[Any]]:
    model = _workspace().model("A", progress=False)
    with pytest.warns(UserWarning, match="weights") as record:
        tensor = model.log_prob
    return model, tensor, list(record)


class TestLogProbWithEveryKindOfTerm:
    def test_node_count(self, log_prob):
        _, tensor, _ = log_prob
        inputs = list(explicit_graph_inputs([tensor]))
        assert len(list(applys_between(inputs, [tensor]))) == NODE_COUNT

    def test_value(self, log_prob):
        model, tensor, _ = log_prob
        inputs = {v.name: v for v in explicit_graph_inputs([tensor]) if v.name}
        fn = pytensor.function(list(inputs.values()), tensor, mode="FAST_COMPILE")
        values = {**model.data, **model.nominal_params}
        value = float(fn(**{name: values[name] for name in inputs}))
        assert value == pytest.approx(LOG_PROB, rel=1e-12)

    def test_records_the_constraint_terms(self, log_prob):
        model, _, _ = log_prob
        assert list(model.auxdata) == ["c_alpha", "c_mu_x", "c_nsig"]

    def test_weights_warning_points_at_model_log_prob(self, log_prob):
        _, _, record = log_prob
        assert [Path(w.filename).parts[-2:] for w in record] == [("model", "core.py")]


# The size and value of log_prob, fixed by build_log_prob's structure:
# a change to either is a change to the graph, not a restructuring.
NODE_COUNT = 218
LOG_PROB = -25.861994374917032

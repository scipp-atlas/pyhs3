"""The families and the size of the graph :class:`~pyhs3.model.graph.GraphBuilder` builds.

Each case pins, for a representative workspace and target, the families
:func:`~pyhs3.networks.plan_families` plans and the node count of
``log_prob``: restructuring how the dependency graph is built, pruned and
planned must change neither.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pytensor.graph.traversal import applys_between, explicit_graph_inputs
from test_log_prob_graph import _workspace as every_term_workspace
from test_model_distribution_families import _workspace as dist_family_workspace
from test_model_function_families import _workspace as func_family_workspace

import pyhs3
from pyhs3 import networks
from pyhs3.model import graph as graph_module

TESTS = Path(__file__).parent


def _load(relative: str) -> Callable[[], pyhs3.Workspace]:
    def load() -> pyhs3.Workspace:
        return pyhs3.Workspace(**json.loads((TESTS / relative).read_text()))

    return load


CASES: dict[str, tuple[Callable[[], pyhs3.Workspace], dict[str, Any]]] = {
    "every_term": (every_term_workspace, {"analysis": "A"}),
    "distribution_families": (dist_family_workspace, {"analysis": "A"}),
    "function_families": (func_family_workspace, {"analysis": "A"}),
    "function_families_domain": (func_family_workspace, {"domain": "main"}),
    "root_histfactory": (
        _load("test_histfactory/root_histfactory_hs3.json"),
        {
            "likelihood": "ModelConfig_obsData_likelihood",
            "domain": "default_domain",
            "parameter_set": "default_values",
        },
    ),
    "rf501_domain": (
        _load("test_pdf/rf501_simultaneouspdf.json"),
        {"domain": "default_domain"},
    ),
}

# The families planned for each case: (family name, member names).
FAMILIES: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "every_term": [],
    "distribution_families": [
        (
            "family:GaussianDist:g0_model",
            ("g0_sig", "g0_bkg", "constr_a", "constr_b", "constr_c"),
        ),
        ("family:GaussianDist:g1_model", ("g1_sig", "g1_bkg")),
    ],
    "function_families": [
        ("family:InterpolationFunction:g0", ("g0_interp0", "g0_interp1")),
        ("family:InterpolationFunction:g1", ("g1_interp0", "g1_interp1")),
    ],
    "function_families_domain": [
        ("family:InterpolationFunction:g0", ("g0_interp0", "g0_interp1")),
        ("family:InterpolationFunction:g1", ("g1_interp0", "g1_interp1")),
    ],
    "root_histfactory": [],
    "rf501_domain": [
        ("family:GaussianDist:model", ("gx", "px")),
        ("family:GaussianDist:model_ctl", ("gx_ctl", "px_ctl")),
    ],
}

# The node count of log_prob for each case with a likelihood.
LOG_PROB_NODES = {
    "every_term": 218,
    "distribution_families": 164,
    "function_families": 191,
    "root_histfactory": 100,
}


def _build(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[pyhs3.Model, list[networks.Family]]:
    planned: list[networks.Family] = []

    def spy(*args: Any, **kwargs: Any) -> list[networks.Family]:
        families = networks.plan_families(*args, **kwargs)
        planned.extend(families)
        return families

    monkeypatch.setattr(graph_module, "plan_families", spy)
    make, target = CASES[case]
    return make().model(**target, progress=False), planned


@pytest.mark.parametrize("case", sorted(FAMILIES))
def test_family_plan(case, monkeypatch):
    model, planned = _build(case, monkeypatch)
    assert [(f.name, f.members) for f in planned] == FAMILIES[case]
    # Family nodes are generated names, never entities of the model.
    assert not any(name.startswith("family:") for name in model._entity_types)


@pytest.mark.parametrize("case", sorted(LOG_PROB_NODES))
def test_log_prob_node_count(case, monkeypatch):
    model, _ = _build(case, monkeypatch)
    with warnings.catch_warnings():
        # The every-term likelihood warns about its weighted data.
        warnings.simplefilter("ignore", UserWarning)
        tensor = model.log_prob
    inputs = list(explicit_graph_inputs([tensor]))
    assert len(list(applys_between(inputs, [tensor]))) == LOG_PROB_NODES[case]

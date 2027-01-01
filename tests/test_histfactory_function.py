"""The ``histfactory`` function: the expected bin yields of a HistFactory prediction.

HS3 v0.3 (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md):
"The function ``histfactory`` evaluates the expected bin yields; the
distribution ``histfactory_dist`` additionally specifies the observation
model". Both hold the same axes, samples and modifiers.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from pyhs3 import Workspace
from pyhs3.distributions.histfactory.modifiers import NormSysModifier
from pyhs3.functions import Functions, HistFactoryFunction
from pyhs3.networks import build_dependency_graph

CODE4 = {"type": "mult", "in": "poly6", "out": "exp"}
CODE4P = {"type": "add", "in": "poly6", "out": "poly1"}

PREDICTION = {
    "name": "SR_yields",
    "axes": [{"name": "x_SR", "min": 0.0, "max": 2.0, "nbins": 2}],
    "default_interpolation": CODE4,
    "samples": [
        {
            "name": "signal",
            "data": {"contents": [5.0, 10.0]},
            "modifiers": [{"name": "mu", "type": "normfactor", "parameters": ["mu"]}],
        },
        {
            "name": "background",
            "data": {"contents": [50.0, 60.0]},
            "modifiers": [
                {
                    "name": "norm",
                    "type": "normsys",
                    "parameters": ["alpha"],
                    "data": {"hi": 1.1, "lo": 0.9},
                },
                {
                    "name": "shape",
                    "type": "histosys",
                    "parameters": ["beta"],
                    "interpolation": CODE4P,
                    "data": {
                        "hi": {"contents": [53.0, 62.0]},
                        "lo": {"contents": [48.0, 57.0]},
                    },
                },
                {
                    "name": "stat",
                    "type": "staterror",
                    "parameters": ["gamma_0", "gamma_1"],
                },
            ],
        },
    ],
}

VALUES = {"mu": 1.2, "alpha": 0.5, "beta": -0.7, "gamma_0": 1.05, "gamma_1": 0.9}


def _workspace() -> Workspace:
    """The prediction as a ``histfactory`` function and as a ``histfactory_dist``."""
    return Workspace(
        metadata={"hs3_version": "0.3"},
        functions=[{**PREDICTION, "type": "histfactory"}],
        distributions=[{**PREDICTION, "type": "histfactory_dist", "name": "SR"}],
        parameter_points=[
            {
                "name": "pp",
                "parameters": [{"name": k, "value": v} for k, v in VALUES.items()],
            }
        ],
        domains=[{"name": "dom", "type": "product_domain", "axes": []}],
    )


def test_function_is_registered():
    """``histfactory`` in ``functions`` parses as a HistFactoryFunction."""
    functions = Functions([{**PREDICTION, "type": "histfactory"}])
    assert isinstance(functions["SR_yields"], HistFactoryFunction)
    assert functions["SR_yields"].parameters == set(VALUES)


def test_function_round_trip():
    """The function dumps back to its input."""
    spec = {**PREDICTION, "type": "histfactory"}
    assert HistFactoryFunction(**spec).model_dump() == spec


def test_function_needs_an_interpolation():
    """As for the distribution, a normsys without interpolation needs a default."""
    spec = {**PREDICTION, "type": "histfactory", "default_interpolation": None}
    with pytest.raises(ValidationError, match="default_interpolation"):
        HistFactoryFunction(**spec)


def test_function_value_is_the_distributions_expected_data():
    """The function's value is the distribution's mean of each bin, shape (2,)."""
    model = _workspace().model(domain="dom", parameter_set="pp", progress=False)
    expected = model.expected_data(**{k: np.array(v) for k, v in VALUES.items()})
    yields = model.functions["SR_yields"].eval(
        {model.parameters[k]: np.array(v) for k, v in VALUES.items()}
    )
    assert yields.shape == (2,)
    np.testing.assert_allclose(yields, expected["SR"], rtol=1e-14)


def test_dependency_graph_has_no_modifier_nodes():
    """The function and the distribution feed on their modifiers' parameters directly.

    The graph holds the two predictions, the distribution's observed bin
    counts and the parameters the modifiers use, and no node for a modifier:
    nothing would consume one.
    """
    ws = _workspace()
    graph = build_dependency_graph(ws.functions, ws.distributions)
    assert set(graph.graph.node_names) == {"SR_yields", "SR", "SR_observed", *VALUES}


def test_modifier_is_not_an_entity():
    """A modifier has no node, so the model knows no entity by its position name."""
    model = _workspace().model(domain="dom", parameter_set="pp", progress=False)
    with pytest.raises(ValueError, match="SR/1/0/normsys"):
        model.entity_type("SR/1/0/normsys")


def test_model_has_no_modifiers_attribute():
    """A model exposes no per-modifier tensors: the predictions hold them."""
    model = _workspace().model(domain="dom", parameter_set="pp", progress=False)
    assert not hasattr(model, "modifiers")


def test_normsys_expression_is_built_once_per_prediction(monkeypatch):
    """Each normsys enters its own prediction's kernel once."""
    calls: list[str] = []
    add_to_kernel = NormSysModifier.add_to_kernel

    def spy(self, kernel, sample):
        calls.append(self.name)
        return add_to_kernel(self, kernel, sample)

    monkeypatch.setattr(NormSysModifier, "add_to_kernel", spy)
    _workspace().model(domain="dom", parameter_set="pp", progress=False)
    # One normsys in the histfactory function and one in the histfactory_dist.
    assert calls == ["norm", "norm"]

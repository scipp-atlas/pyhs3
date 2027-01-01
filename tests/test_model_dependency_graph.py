"""The dependency graph a Workspace builds its models and checks its analyses from.

The graph holds the workspace's functions and distributions and the
parameters they reference; a parameter point adds nothing to it.  So a model
built without a likelihood has only the parameters it references, and a
parameter point entry named like a function is rejected only when a model is
built with that parameter point.
"""

from __future__ import annotations

from typing import Any

import pytest

from pyhs3 import Workspace
from pyhs3.exceptions import DuplicateEntityError


def _workspace(
    functions: list[dict[str, Any]] | None = None,
    points: list[dict[str, Any]] | None = None,
) -> Workspace:
    """A Gaussian in ``x`` with mean ``m`` and its analysis, over domain ``main``."""
    return Workspace(
        metadata={"hs3_version": "0.3"},
        functions=functions
        or [{"type": "product", "name": "m", "factors": ["mu", "scale"]}],
        distributions=[
            {"type": "gaussian_dist", "name": "g", "x": "x", "mean": "m", "sigma": 1.0}
        ],
        data=[
            {
                "type": "unbinned",
                "name": "d",
                "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                "entries": [[0.5], [1.0]],
            }
        ],
        likelihoods=[{"name": "L", "distributions": ["g"], "data": ["d"]}],
        domains=[
            {
                "type": "product_domain",
                "name": "main",
                "axes": [
                    {"name": "mu", "min": -5.0, "max": 5.0},
                    {"name": "scale", "min": 0.1, "max": 5.0},
                ],
            }
        ],
        parameter_points=points
        or [
            {
                "name": "init",
                "parameters": [
                    {"name": "mu", "value": 1.0},
                    {"name": "scale", "value": 1.0},
                ],
            }
        ],
        analyses=[
            {"name": "A", "likelihood": "L", "domains": ["main"], "init": "init"}
        ],
    )


POINTS = [
    {
        "name": "init",
        "parameters": [
            {"name": "mu", "value": 1.0},
            {"name": "scale", "value": 1.0},
            {"name": "unused", "value": 3.0},
        ],
    },
    {
        "name": "clash",
        "parameters": [
            {"name": "mu", "value": 1.0},
            {"name": "scale", "value": 1.0},
            {"name": "m", "value": 2.0},
        ],
    },
]


class TestParameterPointEntries:
    def test_domain_model_has_only_the_parameters_it_references(self):
        model = _workspace(points=POINTS).model(
            domain="main", parameter_set="init", progress=False
        )
        assert set(model.parameters) == {"mu", "scale", "x", "constant_g_sigma"}

    def test_unreferenced_entry_is_not_a_parameter_to_vectorize(self):
        with pytest.raises(ValueError, match="not a parameter of the model"):
            _workspace(points=POINTS).model(
                domain="main", parameter_set="init", vectorize=["unused"]
            )

    @pytest.mark.parametrize(
        "target",
        [{"analysis": "A"}, {"likelihood": "L"}, {"domain": "main"}],
        ids=["analysis", "likelihood", "domain"],
    )
    def test_entry_named_like_a_function_fails_the_model_build(self, target):
        with pytest.raises(
            DuplicateEntityError,
            match=r"'m': defined as both a parameter and a function",
        ):
            _workspace(points=POINTS).model(
                **target, parameter_set="clash", progress=False
            )

    def test_a_clash_in_another_parameter_point_is_not_an_error(self):
        ws = _workspace(points=POINTS)
        assert "m" in ws.model("A", progress=False).functions
        # Resolving a context builds no model, so it checks no entry.
        assert ws.parameter_context("A", parameter_set="clash").parameter_set.name == (
            "clash"
        )


class TestCycles:
    def test_cyclic_workspace_fails_before_the_analysis_checks(self):
        # "extra" is in no domain, which the analysis checks would report.
        ws = _workspace(
            functions=[
                {"type": "product", "name": "m", "factors": ["mu", "k"]},
                {"type": "product", "name": "k", "factors": ["m", "extra"]},
            ]
        )
        with pytest.raises(
            ValueError,
            match=r"Circular dependency detected in graph: '(m|k)' depends on "
            r"'(m|k)', which depends on '\1'",
        ):
            ws.model("A", progress=False)

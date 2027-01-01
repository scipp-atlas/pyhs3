"""The dependency graph a Workspace builds its models and checks its analyses from.

The graph holds the workspace's functions and distributions and the
parameters they reference; a parameter point adds nothing to it.  So a model
built without a likelihood has only the parameters it references, and a
parameter point entry named like a function is rejected only when a model is
built with that parameter point.  Each operation builds the graph once.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_to_hifa import (
    NORMSYS,
    TestParameterSet,
    hs3_of,
    make_spec,
    observations_to_fixed_axes,
)

from pyhs3 import Model, Workspace, networks
from pyhs3 import workspace as workspace_module
from pyhs3.exceptions import DuplicateEntityError
from pyhs3.hifa import to_hifa
from pyhs3.model import core as model_core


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


def _without_init() -> dict[str, Any]:
    """A HistFactory analysis with no init that needs no parameter point."""
    hs3 = hs3_of(make_spec([NORMSYS]))
    observations_to_fixed_axes(hs3)
    del hs3["analyses"][0]["init"]
    return hs3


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


class _Counter:
    """Wraps a function and counts its calls."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function
        self.calls = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.function(*args, **kwargs)


@pytest.fixture
def graph_builds(monkeypatch: pytest.MonkeyPatch) -> _Counter:
    """Count the dependency-graph builds, wherever they are made."""
    counter = _Counter(networks.build_dependency_graph)
    monkeypatch.setattr(workspace_module, "build_dependency_graph", counter)
    monkeypatch.setattr(model_core, "build_dependency_graph", counter)
    return counter


@pytest.fixture
def factorings(monkeypatch: pytest.MonkeyPatch) -> dict[str, _Counter]:
    """Count the likelihood factorings and the component collections they walk."""
    counters = {
        name: _Counter(getattr(Workspace, name))
        for name in ("_factor_likelihood", "_components")
    }
    for name, counter in counters.items():
        monkeypatch.setattr(
            Workspace,
            name,
            lambda self, *a, _c=counter, **k: _c(self, *a, **k),
        )
    return counters


class TestOneGraphPerOperation:
    @pytest.mark.parametrize(
        "target",
        [{"analysis": "A"}, {"likelihood": "L"}, {"domain": "main"}],
        ids=["analysis", "likelihood", "domain"],
    )
    def test_model(self, graph_builds, target):
        _workspace().model(**target, progress=False)
        assert graph_builds.calls == 1

    def test_parameter_context_of_an_analysis(self, graph_builds):
        _workspace().parameter_context("A")
        assert graph_builds.calls == 1

    def test_model_built_directly(self, graph_builds):
        ws = _workspace()
        Model(
            context=ws.parameter_context(likelihood="L"),
            distributions=ws.distributions,
            functions=ws.functions,
            progress=False,
        )
        assert graph_builds.calls == 1

    def test_model_factors_the_likelihood_once(self, factorings):
        ws = _workspace()
        # Loading the workspace factors its likelihoods too.
        for counter in factorings.values():
            counter.calls = 0
        ws.model("A", progress=False)
        assert {name: c.calls for name, c in factorings.items()} == {
            "_factor_likelihood": 1,
            "_components": 1,
        }

    @pytest.mark.parametrize(
        "hs3",
        [
            pytest.param(TestParameterSet.root_like, id="needs a parameter point"),
            pytest.param(_without_init, id="needs none"),
        ],
    )
    def test_to_hifa_of_an_analysis_without_init(self, graph_builds, hs3):
        to_hifa(Workspace(**hs3()))
        assert graph_builds.calls == 1

"""
Tests for ParameterContext and Workspace.parameter_context.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy import stats

from pyhs3 import Workspace
from pyhs3.domains import Domain, ProductDomain
from pyhs3.exceptions import MissingInitialValueError, UnlistedParameterError
from pyhs3.parameter_context import ParameterContext
from pyhs3.parameter_points import ParameterPoint, ParameterSet

_WS_DICT: dict = {
    "metadata": {"hs3_version": "0.2"},
    "distributions": [
        {
            "name": "sig",
            "type": "gaussian_dist",
            "x": "x",
            "mean": "mu",
            "sigma": "sigma",
        }
    ],
    "parameter_points": [
        {
            "name": "nominal",
            "parameters": [
                {"name": "mu", "value": 0.0},
                {"name": "sigma", "value": 1.0, "const": True},
            ],
        },
        {
            "name": "alt",
            "parameters": [
                {"name": "mu", "value": 1.0},
                {"name": "sigma", "value": 2.0},
            ],
        },
    ],
    "domains": [
        {
            "name": "first_domain",
            "type": "product_domain",
            "axes": [
                {"name": "mu", "min": -10.0, "max": 10.0},
                {"name": "sigma", "min": 0.1, "max": 10.0},
            ],
        },
        {
            "name": "second_domain",
            "type": "product_domain",
            "axes": [{"name": "nu", "min": 0.0}],
        },
    ],
    "data": [
        {
            "name": "obs",
            "type": "unbinned",
            "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
            "entries": [[0.5], [1.0]],
        }
    ],
    "likelihoods": [{"name": "L", "distributions": ["sig"], "data": ["obs"]}],
    "analyses": [
        {
            "name": "A",
            "likelihood": "L",
            "parameters_of_interest": ["mu"],
            "domains": ["first_domain"],
            "init": "nominal",
        },
        {
            "name": "merged",
            "likelihood": "L",
            "domains": ["first_domain", "second_domain"],
            "init": "nominal",
        },
    ],
}


@pytest.fixture
def ws() -> Workspace:
    return Workspace(**_WS_DICT)


class TestParameterContext:
    """The resolved views a ParameterContext gives of its parameter set and domain."""

    @pytest.fixture
    def context(self) -> ParameterContext:
        return ParameterContext(
            parameter_set=ParameterSet(
                name="point",
                parameters=[
                    ParameterPoint(name="mu", value=1.5),
                    ParameterPoint(name="lumi", value=1.0, const=True),
                ],
            ),
            domain=ProductDomain(
                name="dom",
                axes=[
                    {"name": "mu", "min": 0.0, "max": 5.0},
                    {"name": "lumi", "min": 0.9},
                    {"name": "fixed", "value": 2.0},
                    {"name": "channel", "categories": ["SR", "CR"]},
                ],
            ),
            parameters_of_interest=("mu",),
        )

    def test_name_is_parameter_set_name(self, context):
        assert context.name == "point"

    def test_values(self, context):
        """A fixed axis gives its parameter's value (HS3 v0.3 section 2.5)."""
        assert context.values == {"mu": 1.5, "lumi": 1.0, "fixed": 2.0}

    def test_const(self, context):
        """A parameter with a fixed axis is not free."""
        assert context.const == frozenset({"lumi", "fixed"})

    def test_fixed(self, context):
        assert context.fixed == {"fixed": 2.0}

    def test_categorical(self, context):
        assert context.categorical == frozenset({"channel"})

    def test_bounds_skip_fixed_and_categorical_axes(self, context):
        assert context.bounds == {"mu": (0.0, 5.0), "lumi": (0.9, np.inf)}

    def test_parameters_of_interest(self, context):
        assert context.parameters_of_interest == ("mu",)

    def test_frozen(self, context):
        with pytest.raises(dataclasses.FrozenInstanceError):
            context.parameters_of_interest = ()  # type: ignore[misc]

    def test_defaults(self):
        context = ParameterContext(parameter_set=ParameterSet(name="p"))
        assert context.bounds == {}
        assert context.parameters_of_interest == ()
        assert context.values == {}
        assert context.const == frozenset()

    def test_bounds_of_untyped_domain_are_empty(self):
        context = ParameterContext(
            parameter_set=ParameterSet(name="p"),
            domain=Domain(name="d", type="unknown"),
        )
        assert context.bounds == {}


class TestParameterContextValidation:
    """A parameter point must agree with the domain it is used with."""

    @staticmethod
    def _context(*points: ParameterPoint) -> ParameterContext:
        return ParameterContext(
            parameter_set=ParameterSet(name="point", parameters=list(points)),
            domain=ProductDomain(
                name="dom",
                axes=[
                    {"name": "fixed", "value": 2.0},
                    {"name": "channel", "categories": ["SR", "CR"]},
                ],
            ),
        )

    @pytest.mark.parametrize("const", [False, True])
    def test_same_value_for_fixed_axis_accepted(self, const):
        context = self._context(ParameterPoint(name="fixed", value=2.0, const=const))
        assert context.values == {"fixed": 2.0}
        assert context.const == frozenset({"fixed"})

    def test_conflicting_value_for_fixed_axis_rejected(self):
        """A parameter point that assigns a fixed parameter a different value is invalid."""
        with pytest.raises(
            ValueError, match=r"'fixed' is fixed at 2\.0 by domain 'dom'"
        ):
            self._context(ParameterPoint(name="fixed", value=3.0))

    def test_category_value_accepted(self):
        context = self._context(ParameterPoint(name="channel", value="CR"))
        assert context.values == {"fixed": 2.0}
        assert context.categorical == frozenset({"channel"})

    def test_unknown_category_rejected(self):
        with pytest.raises(ValueError, match="'VR' is not one of the categories"):
            self._context(ParameterPoint(name="channel", value="VR"))

    def test_string_value_without_categorical_axis_rejected(self):
        with pytest.raises(ValueError, match="no categorical axis named 'mu'"):
            self._context(ParameterPoint(name="mu", value="SR"))

    def test_number_for_categorical_axis_rejected(self):
        with pytest.raises(ValueError, match="'channel' is categorical"):
            self._context(ParameterPoint(name="channel", value=1.0))


class TestWorkspaceParameterContextAnalysis:
    """Workspace.parameter_context for an analysis target."""

    def test_init_resolution(self, ws):
        context = ws.parameter_context(ws.analyses["A"])
        assert context.name == "nominal"
        assert context.values == {"mu": 0.0, "sigma": 1.0}
        assert context.const == frozenset({"sigma"})
        assert context.bounds == {"mu": (-10.0, 10.0), "sigma": (0.1, 10.0)}

    def test_parameters_of_interest(self, ws):
        assert ws.parameter_context(ws.analyses["A"]).parameters_of_interest == ("mu",)

    def test_no_parameters_of_interest(self, ws):
        assert ws.parameter_context(ws.analyses["merged"]).parameters_of_interest == ()

    def test_merged_domains(self, ws):
        context = ws.parameter_context(ws.analyses["merged"])
        assert context.bounds == {
            "mu": (-10.0, 10.0),
            "sigma": (0.1, 10.0),
            "nu": (0.0, np.inf),
        }

    @pytest.mark.parametrize("override", ["alt", 1])
    def test_parameter_set_override_replaces_init(self, ws, override):
        context = ws.parameter_context(ws.analyses["A"], parameter_set=override)
        assert context.name == "alt"
        assert context.values == {"mu": 1.0, "sigma": 2.0}
        assert context.const == frozenset()

    def test_parameter_set_instance_override(self, ws):
        custom = ParameterSet(
            name="custom",
            parameters=[
                ParameterPoint(name="mu", value=7.0),
                ParameterPoint(name="sigma", value=2.0),
            ],
        )
        context = ws.parameter_context(ws.analyses["A"], parameter_set=custom)
        assert context.parameter_set is custom
        assert context.values == {"mu": 7.0, "sigma": 2.0}

    def test_no_init_has_no_starting_values(self):
        """Without an init, the free parameters have no starting values."""
        ws = Workspace(
            **{
                **_WS_DICT,
                "analyses": [
                    {"name": "A", "likelihood": "L", "domains": ["first_domain"]}
                ],
            }
        )
        with pytest.raises(MissingInitialValueError, match="mu, sigma"):
            ws.parameter_context(ws.analyses["A"])

    def test_domain_override_raises(self, ws):
        with pytest.raises(ValueError, match="domain override"):
            ws.parameter_context(ws.analyses["A"], domain="second_domain")

    def test_unknown_init_raises(self):
        ws = Workspace(
            **{
                **_WS_DICT,
                "analyses": [
                    {
                        "name": "A",
                        "likelihood": "L",
                        "domains": ["first_domain"],
                        "init": "missing",
                    }
                ],
            }
        )
        with pytest.raises(ValueError, match="unknown parameter set 'missing'"):
            ws.parameter_context(ws.analyses["A"])

    def test_section_2_7_violation_raises(self, ws):
        """sigma is outside the domain and only const in 'nominal', not in 'alt'."""
        ws = Workspace(
            **{
                **_WS_DICT,
                "analyses": [
                    {
                        "name": "A",
                        "likelihood": "L",
                        "domains": ["second_domain"],
                        "init": "nominal",
                    }
                ],
            }
        )
        with pytest.raises(UnlistedParameterError, match=r"section 2\.7") as excinfo:
            ws.parameter_context(ws.analyses["A"])
        assert excinfo.value.parameters == ["mu"]

    def test_section_2_7_checks_override(self):
        """The override replaces init as the referenced parameter point."""
        ws = Workspace(
            **{
                **_WS_DICT,
                "analyses": [
                    {
                        "name": "A",
                        "likelihood": "L",
                        "domains": ["second_domain"],
                    }
                ],
            }
        )
        fixed = ParameterSet(
            name="fixed",
            parameters=[
                ParameterPoint(name="mu", value=0.0, const=True),
                ParameterPoint(name="sigma", value=1.0, const=True),
            ],
        )
        with pytest.raises(UnlistedParameterError):
            ws.parameter_context(ws.analyses["A"])
        assert ws.parameter_context(ws.analyses["A"], parameter_set=fixed).const == {
            "mu",
            "sigma",
        }


class TestWorkspaceParameterContextOtherTargets:
    """Workspace.parameter_context for likelihood, name and domain-index targets."""

    def test_likelihood_defaults(self, ws):
        context = ws.parameter_context(ws.likelihoods["L"])
        assert context.name == "nominal"
        assert context.bounds == {"mu": (-10.0, 10.0), "sigma": (0.1, 10.0)}
        assert context.parameters_of_interest == ()

    def test_likelihood_overrides(self, ws):
        context = ws.parameter_context(
            ws.likelihoods["L"], parameter_set="alt", domain="second_domain"
        )
        assert context.name == "alt"
        assert context.bounds == {"nu": (0.0, np.inf)}

    def test_name_resolves_to_analysis(self, ws):
        assert ws.parameter_context("A").parameters_of_interest == ("mu",)

    def test_name_resolves_to_likelihood(self, ws):
        assert ws.parameter_context("L", domain=1).bounds == {"nu": (0.0, np.inf)}

    def test_name_falls_back_to_domain(self, ws):
        assert ws.parameter_context("second_domain").bounds == {"nu": (0.0, np.inf)}

    def test_name_analysis_domain_override_raises(self, ws):
        with pytest.raises(ValueError, match="domain override"):
            ws.parameter_context("A", domain=0)

    def test_domain_index(self, ws):
        context = ws.parameter_context(1, parameter_set="alt")
        assert context.name == "alt"
        assert context.bounds == {"nu": (0.0, np.inf)}

    def test_model_uses_context(self, ws):
        """Workspace.model builds from the same resolution as parameter_context."""
        model = ws.model(ws.analyses["A"], progress=False)
        assert model.free_params == {"mu": 0.0}


def _fixed_axis_ws(
    init_parameters: list[dict], mu_axis: dict | None = None
) -> Workspace:
    """A Gaussian whose sigma has a fixed axis in the analysis domain."""
    ws_dict = {
        **_WS_DICT,
        "parameter_points": [{"name": "init", "parameters": init_parameters}],
        "domains": [
            {
                "name": "dom",
                "type": "product_domain",
                "axes": [
                    mu_axis or {"name": "mu", "min": -10.0, "max": 10.0},
                    {"name": "sigma", "value": 2.0},
                ],
            }
        ],
        "analyses": [
            {"name": "A", "likelihood": "L", "domains": ["dom"], "init": "init"}
        ],
    }
    return Workspace(**ws_dict)


class TestWorkspaceFixedAxis:
    """A fixed domain axis bakes its parameter in as a constant (HS3 v0.3 section 2.5)."""

    def test_fixed_parameter_need_not_be_in_parameter_point(self):
        ws = _fixed_axis_ws([{"name": "mu", "value": 0.5}])
        context = ws.parameter_context(ws.analyses["A"])
        assert context.values == {"mu": 0.5, "sigma": 2.0}
        assert context.const == frozenset({"sigma"})
        assert context.bounds == {"mu": (-10.0, 10.0)}

    def test_fixed_parameter_is_baked(self):
        ws = _fixed_axis_ws([{"name": "mu", "value": 0.5}])
        model = ws.model(ws.analyses["A"], progress=False)
        assert model.free_params == {"mu": 0.5}
        nll = model.compile_nll()
        assert nll.parameter_names == ("mu",)
        # Gaussian(x | mu=0.5, sigma=2) truncated to the data range [-5, 5].
        x = np.array([0.5, 1.0])
        norm = stats.norm(loc=0.5, scale=2.0)
        expected = -np.sum(norm.logpdf(x) - np.log(norm.cdf(5.0) - norm.cdf(-5.0)))
        np.testing.assert_allclose(nll.value(np.array([0.5])), expected, rtol=1e-10)

    def test_conflicting_parameter_point_rejected(self):
        ws = _fixed_axis_ws(
            [{"name": "mu", "value": 0.5}, {"name": "sigma", "value": 1.0}]
        )
        with pytest.raises(ValueError, match=r"'sigma' is fixed at 2\.0"):
            ws.model(ws.analyses["A"], progress=False)

    def test_categorical_parameter_not_implemented(self):
        """Parsing accepts a categorical parameter; building a model with one is not supported."""
        ws_dict = {
            **_WS_DICT,
            "parameter_points": [
                {
                    "name": "init",
                    "parameters": [
                        {"name": "mu", "value": 0.5},
                        {"name": "sigma", "value": "wide"},
                    ],
                }
            ],
            "domains": [
                {
                    "name": "dom",
                    "type": "product_domain",
                    "axes": [
                        {"name": "mu", "min": -10.0, "max": 10.0},
                        {"name": "sigma", "categories": ["narrow", "wide"]},
                    ],
                }
            ],
            "analyses": [
                {"name": "A", "likelihood": "L", "domains": ["dom"], "init": "init"}
            ],
        }
        ws = Workspace(**ws_dict)
        assert ws.parameter_context(ws.analyses["A"]).categorical == {"sigma"}
        with pytest.raises(NotImplementedError, match="categorical parameter 'sigma'"):
            ws.model(ws.analyses["A"], progress=False)


@pytest.mark.parametrize(
    ("axis", "expected"),
    [
        ({"name": "mu"}, (-np.inf, np.inf)),
        ({"name": "mu", "min": 0.0}, (0.0, np.inf)),
        ({"name": "mu", "max": 3.0}, (-np.inf, 3.0)),
    ],
    ids=["unbounded", "lower", "upper"],
)
def test_unbounded_domain_axis_reaches_compiled_bounds(axis, expected):
    """An absent bound of a continuous domain axis is -inf/inf in CompiledNLL.bounds."""
    ws = _fixed_axis_ws([{"name": "mu", "value": 0.5}], mu_axis=axis)
    nll = ws.model(ws.analyses["A"], progress=False).compile_nll()
    assert nll.parameter_names == ("mu",)
    assert tuple(nll.bounds[0]) == expected

"""
Tests for ParameterContext and Workspace.parameter_context.
"""

from __future__ import annotations

import dataclasses
from functools import partial

import numpy as np
import pytest
from scipy import stats

from pyhs3 import Workspace
from pyhs3.domains import Domain, ProductDomain
from pyhs3.exceptions import (
    AnalysisParameterError,
    MissingInitialValueError,
    UnlistedParameterError,
)
from pyhs3.parameter_context import ParameterContext
from pyhs3.parameter_points import ParameterPoint, ParameterSet

_WS_DICT: dict = {
    "metadata": {"hs3_version": "0.3"},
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

    def test_categories(self, context):
        assert context.categories == {"channel": ["SR", "CR"]}

    def test_bounds_skip_fixed_and_categorical_axes(self, context):
        assert context.bounds == {"mu": (0.0, 5.0), "lumi": (0.9, np.inf)}

    def test_parameters_of_interest(self, context):
        assert context.parameters_of_interest == ("mu",)

    def test_frozen(self, context):
        with pytest.raises(dataclasses.FrozenInstanceError):
            context.parameters_of_interest = ()

    def test_defaults(self):
        context = ParameterContext(parameter_set=ParameterSet(name="p"))
        assert context.bounds == {}
        assert context.parameters_of_interest == ()
        assert context.values == {}
        assert context.const == frozenset()

    @pytest.mark.parametrize(
        ("name", "value"), [("mu", -1.0), ("mu", 6.0), ("lumi", 0.5)]
    )
    def test_warn_outside_domain(self, context, name, value):
        """A value below or above its axis warns, naming how it is held."""
        with pytest.warns(UserWarning, match=f"Parameter '{name}' is held at"):
            context.warn_outside_domain(name, value, "is held at")

    @pytest.mark.parametrize(
        ("name", "value"), [("mu", 2.0), ("lumi", 7.0), ("unbounded", 1e9)]
    )
    def test_no_warning_inside_domain(self, context, name, value, recwarn):
        """A value inside its axis, or of a parameter with no axis, is silent."""
        context.warn_outside_domain(name, value, "is held at")
        assert not recwarn.list

    def test_warning_points_at_the_given_frame(self, context):
        """stacklevel counts from the method's caller, as for warnings.warn."""
        with pytest.warns(UserWarning, match="outside domain") as record:
            context.warn_outside_domain("mu", -1.0, "is held at", stacklevel=1)
        assert record[0].filename == __file__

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
        assert context.categories == {"channel": ["SR", "CR"]}

    @pytest.mark.parametrize(
        ("name", "value"),
        [("channel", "VR"), ("mu", "SR"), ("channel", 1.0)],
        ids=["unknown-category", "string-without-categorical-axis", "number"],
    )
    def test_value_not_a_category_rejected(self, name, value):
        """Only a categorical parameter takes a string, and only one of its categories."""
        with pytest.raises(
            ValueError, match=f"{value!r} for '{name}' is not one of the categories"
        ):
            self._context(ParameterPoint(name=name, value=value))


class TestWorkspaceParameterContextAnalysis:
    """Workspace.parameter_context for an analysis target."""

    def test_init_resolution(self, ws):
        context = ws.parameter_context("A")
        assert context.name == "nominal"
        assert context.values == {"mu": 0.0, "sigma": 1.0}
        assert context.const == frozenset({"sigma"})
        assert context.bounds == {"mu": (-10.0, 10.0), "sigma": (0.1, 10.0)}

    def test_parameters_of_interest(self, ws):
        assert ws.parameter_context("A").parameters_of_interest == ("mu",)

    def test_no_parameters_of_interest(self, ws):
        assert ws.parameter_context("merged").parameters_of_interest == ()

    def test_merged_domains(self, ws):
        context = ws.parameter_context("merged")
        assert context.bounds == {
            "mu": (-10.0, 10.0),
            "sigma": (0.1, 10.0),
            "nu": (0.0, np.inf),
        }

    def test_parameter_set_override_replaces_init(self, ws):
        context = ws.parameter_context("A", parameter_set="alt")
        assert context.name == "alt"
        assert context.values == {"mu": 1.0, "sigma": 2.0}
        assert context.const == frozenset()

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
            ws.parameter_context("A")

    def test_domain_override_raises(self, ws):
        with pytest.raises(ValueError, match="domain= cannot be given"):
            ws.parameter_context("A", domain="second_domain")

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
            ws.parameter_context("A")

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
            ws.parameter_context("A")
        assert excinfo.value.parameters == ["mu"]

    def test_unlisted_parameter_error_is_an_analysis_parameter_error(self):
        """A caller catching AnalysisParameterError also catches a section 2.7 violation."""
        err = UnlistedParameterError("message", ["mu"], ["fixed"])
        assert isinstance(err, AnalysisParameterError)
        assert err.parameters == ["mu"]
        assert err.const_parameter_sets == ["fixed"]
        assert str(err) == "message"

    def test_section_2_7_checks_override(self):
        """The override replaces init as the referenced parameter point."""
        ws = Workspace(
            **{
                **_WS_DICT,
                "parameter_points": [
                    *_WS_DICT["parameter_points"],
                    {
                        "name": "fixed",
                        "parameters": [
                            {"name": "mu", "value": 0.0, "const": True},
                            {"name": "sigma", "value": 1.0, "const": True},
                        ],
                    },
                ],
                "analyses": [
                    {
                        "name": "A",
                        "likelihood": "L",
                        "domains": ["second_domain"],
                    }
                ],
            }
        )
        with pytest.raises(UnlistedParameterError):
            ws.parameter_context("A")
        assert ws.parameter_context("A", parameter_set="fixed").const == {
            "mu",
            "sigma",
        }


_AVAILABLE = "analyses: A, merged; likelihoods: L; domains: first_domain, second_domain"


class TestWorkspaceTargetNamesIssue508:
    """Workspace.model and parameter_context take the kind of target by keyword, by name."""

    @pytest.fixture(params=["model", "parameter_context"])
    def resolve(self, request, ws):
        """Workspace.model (without a progress bar) or Workspace.parameter_context."""
        if request.param == "model":
            return partial(ws.model, progress=False)
        return ws.parameter_context

    def test_positional_name_is_an_analysis(self, ws):
        assert ws.parameter_context("A") == ws.parameter_context(analysis="A")
        assert ws.parameter_context("A").parameters_of_interest == ("mu",)

    def test_positional_name_is_not_a_likelihood(self, resolve):
        with pytest.raises(ValueError, match="no analysis named 'L'") as excinfo:
            resolve("L")
        assert _AVAILABLE in str(excinfo.value)

    def test_analysis_parameter_set_replaces_init(self, ws):
        context = ws.parameter_context(analysis="A", parameter_set="alt")
        assert context.name == "alt"
        assert context.parameters_of_interest == ("mu",)

    def test_likelihood(self, ws):
        context = ws.parameter_context(likelihood="L")
        assert context.name == "nominal"
        assert context.bounds == {"mu": (-10.0, 10.0), "sigma": (0.1, 10.0)}
        assert context.parameters_of_interest == ()

    def test_likelihood_domain_and_parameter_set(self, ws):
        context = ws.parameter_context(
            likelihood="L", domain="second_domain", parameter_set="alt"
        )
        assert context.name == "alt"
        assert context.bounds == {"nu": (0.0, np.inf)}

    def test_domain_only(self, ws):
        context = ws.parameter_context(domain="second_domain", parameter_set="alt")
        assert context.name == "alt"
        assert context.bounds == {"nu": (0.0, np.inf)}
        assert context.parameters_of_interest == ()

    def test_domain_only_falls_back_to_first_parameter_point(self, ws):
        assert ws.parameter_context(domain="first_domain").name == "nominal"

    def test_model_uses_context(self, ws):
        """Workspace.model builds from the same resolution as parameter_context."""
        model = ws.model("A", progress=False)
        assert model.free_params == {"mu": 0.0}

    def test_model_of_likelihood(self, ws):
        model = ws.model(likelihood="L", progress=False)
        np.testing.assert_allclose(model.data["x"], [0.5, 1.0])

    def test_model_of_domain_builds_full_graph(self, ws):
        model = ws.model(domain="first_domain", progress=False)
        assert "sig" in model.distributions
        with pytest.raises(RuntimeError, match="likelihood context"):
            _ = model.data

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"domain": "second_domain"},
            {"domain": "second_domain", "parameter_set": "alt"},
        ],
    )
    @pytest.mark.parametrize(
        ("args", "target"),
        [(("A",), {}), ((), {"analysis": "A"})],
        ids=["positional", "keyword"],
    )
    def test_analysis_with_domain_raises(self, resolve, kwargs, args, target):
        with pytest.raises(
            ValueError, match="domain= cannot be given with an analysis"
        ):
            resolve(*args, **target, **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"parameter_set": "alt"}],
        ids=["nothing", "parameter_set-only"],
    )
    def test_no_target_raises(self, resolve, kwargs):
        with pytest.raises(
            ValueError, match="no analysis, likelihood or domain"
        ) as excinfo:
            resolve(**kwargs)
        assert _AVAILABLE in str(excinfo.value)

    @pytest.mark.parametrize(
        ("args", "kwargs"),
        [
            ((), {"analysis": "A", "likelihood": "L"}),
            (("A",), {"likelihood": "L"}),
            (("A",), {"analysis": "A"}),
        ],
        ids=[
            "analysis-and-likelihood",
            "positional-and-likelihood",
            "positional-and-analysis",
        ],
    )
    def test_more_than_one_target_raises(self, resolve, args, kwargs):
        with pytest.raises(ValueError, match="more than one target") as excinfo:
            resolve(*args, **kwargs)
        assert _AVAILABLE in str(excinfo.value)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"analysis": "nope"}, "no analysis named 'nope'"),
            ({"likelihood": "nope"}, "no likelihood named 'nope'"),
            ({"domain": "nope"}, "no domain named 'nope'"),
            ({"likelihood": "L", "domain": "nope"}, "no domain named 'nope'"),
            ({"analysis": 0}, "no analysis named 0"),
            ({"likelihood": "L", "domain": 0}, "no domain named 0"),
        ],
    )
    def test_unknown_name_raises(self, resolve, kwargs, match):
        with pytest.raises(ValueError, match=match) as excinfo:
            resolve(**kwargs)
        assert _AVAILABLE in str(excinfo.value)

    @pytest.mark.parametrize("parameter_set", ["nope", 1])
    @pytest.mark.parametrize(
        "kwargs", [{"analysis": "A"}, {"likelihood": "L"}, {"domain": "first_domain"}]
    )
    def test_unknown_parameter_set_raises(self, resolve, kwargs, parameter_set):
        with pytest.raises(
            ValueError,
            match=rf"no parameter point named {parameter_set!r} in the workspace "
            r"\(parameter points: nominal, alt\)",
        ):
            resolve(**kwargs, parameter_set=parameter_set)

    def test_parameter_set_object_raises(self, resolve):
        """A parameter point built in Python bypasses load-time validation."""
        with pytest.raises(ValueError, match="no parameter point named"):
            resolve(likelihood="L", parameter_set=ParameterSet(name="nominal"))

    def test_empty_workspace_lists_none(self):
        ws = Workspace(metadata={"hs3_version": "0.3"})
        with pytest.raises(
            ValueError,
            match="analyses: none; likelihoods: none; domains: none",
        ):
            ws.parameter_context(domain="d")

    @pytest.fixture
    def ws_likelihood_only(self) -> Workspace:
        """The workspace without domains, parameter points or analyses."""
        return Workspace(
            **{
                key: value
                for key, value in _WS_DICT.items()
                if key not in {"domains", "parameter_points", "analyses"}
            }
        )

    def test_likelihood_without_domains_or_parameter_points(self, ws_likelihood_only):
        """A likelihood still builds when the workspace lists no domains or points."""
        context = ws_likelihood_only.parameter_context(likelihood="L")
        assert context.name == "default"
        assert context.bounds == {}

    def test_no_parameter_points_lists_none(self, ws_likelihood_only):
        with pytest.raises(ValueError, match=r"\(parameter points: none\)"):
            ws_likelihood_only.parameter_context(likelihood="L", parameter_set="p")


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
        context = ws.parameter_context("A")
        assert context.values == {"mu": 0.5, "sigma": 2.0}
        assert context.const == frozenset({"sigma"})
        assert context.bounds == {"mu": (-10.0, 10.0)}

    def test_fixed_parameter_is_baked(self):
        ws = _fixed_axis_ws([{"name": "mu", "value": 0.5}])
        model = ws.model("A", progress=False)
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
            ws.model("A", progress=False)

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
        assert ws.parameter_context("A").categories == {"sigma": ["narrow", "wide"]}
        with pytest.raises(NotImplementedError, match="categorical parameter 'sigma'"):
            ws.model("A", progress=False)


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
    nll = ws.model("A", progress=False).compile_nll()
    assert nll.parameter_names == ("mu",)
    assert tuple(nll.bounds[0]) == expected

"""
Tests for ws.model(analysis) / ws.model(likelihood=...) — joint log-prob interface.
"""

from __future__ import annotations

import json

import numpy as np
import pytensor
import pytest
from pydantic import ValidationError
from scipy.special import logsumexp
from scipy.stats import norm, truncnorm

try:
    import jax.numpy as jnp

    _HAS_JAX = True
except ImportError:
    _HAS_JAX = False

from pytensor.graph.fg import FunctionGraph
from pytensor.graph.rewriting.basic import MergeOptimizer
from pytensor.graph.traversal import explicit_graph_inputs

from pyhs3 import Workspace, from_hifa, jaxify
from pyhs3.data import PointData
from pyhs3.distributions import Distributions
from pyhs3.distributions.basic import GaussianDist
from pyhs3.distributions.composite import ProductDist
from pyhs3.distributions.histfactory import HistFactoryDistChannel
from pyhs3.distributions.mixture import MixtureDist
from pyhs3.domains import ProductDomain
from pyhs3.exceptions import MissingInitialValueError, WorkspaceValidationError
from pyhs3.functions import Functions
from pyhs3.likelihoods import Likelihood
from pyhs3.model import Model
from pyhs3.parameter_context import ParameterContext
from pyhs3.parameter_points import ParameterPoint, ParameterSet

# ---------------------------------------------------------------------------
# Minimal two-Gaussian-channel workspace
# ---------------------------------------------------------------------------

_WS_DICT: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {
            "name": "gauss1",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": "mean",
            "sigma": 1.0,
        },
        {
            "name": "gauss2",
            "type": "gaussian_dist",
            "x": "y_obs",
            "mean": "mean",
            "sigma": 2.0,
        },
    ],
    "domains": [
        {
            "name": "main",
            "type": "product_domain",
            "axes": [{"name": "mean", "min": -10.0, "max": 10.0}],
        }
    ],
    "data": [
        {
            "name": "data1",
            "type": "unbinned",
            "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
            "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
        },
        {
            "name": "data2",
            "type": "unbinned",
            "axes": [{"name": "y_obs", "min": -10.0, "max": 10.0}],
            "entries": [[0.5], [1.5], [2.5], [3.5], [4.5]],
        },
    ],
    "likelihoods": [
        {"name": "L", "distributions": ["gauss1", "gauss2"], "data": ["data1", "data2"]}
    ],
    "analyses": [
        {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
    ],
    "parameter_points": [
        {"name": "params", "parameters": [{"name": "mean", "value": 2.0}]}
    ],
}


def _ws() -> Workspace:
    return Workspace(**_WS_DICT)


def _truncnorm_logpdf(
    x: float, loc: float, scale: float, low: float, high: float
) -> float:
    a = (low - loc) / scale
    b = (high - loc) / scale
    return float(truncnorm.logpdf(x, a, b, loc=loc, scale=scale))


# ---------------------------------------------------------------------------
# ws.model(analysis) construction
# ---------------------------------------------------------------------------


def test_model_from_analysis_returns_model():
    ws = _ws()
    model = ws.model("A")
    assert isinstance(model, Model)


def test_model_from_analysis_auto_derives_domain():
    ws = _ws()
    model = ws.model("A")
    # mean should be bounded to [-10, 10] (from analysis domain)
    assert "mean" in model.parameters


def test_model_from_likelihood_returns_model():
    ws = _ws()
    model = ws.model(likelihood="L")
    assert isinstance(model, Model)


def test_model_from_likelihood_prefers_named_default_domain():
    """ws.model(likelihood=...) uses default_domain before falling back to domains[0]."""
    ws = Workspace(
        **{
            **_WS_DICT,
            "domains": [
                {
                    "name": "a_nondefault_domain",
                    "type": "product_domain",
                    "axes": [{"name": "mean", "min": -1.0, "max": 1.0}],
                },
                {
                    "name": "default_domain",
                    "type": "product_domain",
                    "axes": [{"name": "mean", "min": -10.0, "max": 10.0}],
                },
                {
                    "name": "non_default_domain",
                    "type": "product_domain",
                    "axes": [{"name": "mean", "min": -5.0, "max": 5.0}],
                },
            ],
            "analyses": [],
        }
    )

    model = ws.model(likelihood="L", progress=False)

    assert model.context.domain.name == "default_domain"


def test_model_legacy_int_still_works():
    ws = _ws()
    model = ws.model(domain="main")
    assert isinstance(model, Model)
    assert set(model.distributions) == {"gauss1", "gauss2"}


def test_likelihood_model_prunes_unrelated_distribution_branch():
    """Likelihood models build only roots and their dependency closure."""
    ws = Workspace(
        **{
            **_WS_DICT,
            "likelihoods": [
                {"name": "L", "distributions": ["gauss1"], "data": ["data1"]}
            ],
        }
    )

    model = ws.model("A", progress=False)

    assert set(model.distributions) == {"gauss1"}
    assert "x_obs" in model.parameters
    assert "y_obs" not in model.parameters


def test_likelihood_model_retains_aux_distribution_branch():
    """Auxiliary distributions are roots of the retained graph."""
    ws = Workspace(
        **{
            **_WS_DICT,
            # gauss2 is auxiliary (no paired data), so y_obs is a parameter, not
            # an observable, so HS3 section 2.7 needs it in a referenced domain and
            # it needs a starting value in init.
            "parameter_points": [
                {
                    "name": "params",
                    "parameters": [
                        {"name": "mean", "value": 2.0},
                        {"name": "y_obs", "value": 0.0},
                    ],
                }
            ],
            "domains": [
                {
                    **_WS_DICT["domains"][0],
                    "axes": [
                        *_WS_DICT["domains"][0]["axes"],
                        {"name": "y_obs", "min": -10.0, "max": 10.0},
                    ],
                }
            ],
            "likelihoods": [
                {
                    "name": "L",
                    "distributions": ["gauss1"],
                    "data": ["data1"],
                    "aux_distributions": ["gauss2"],
                }
            ],
        }
    )

    model = ws.model("A", progress=False)

    assert set(model.distributions) == {"gauss1", "gauss2"}
    assert "x_obs" in model.parameters
    assert "y_obs" in model.parameters


def test_model_from_analysis_no_init_has_no_starting_values():
    """ws.model(analysis) with no init uses an empty ParameterSet, so free parameters lack values."""
    ws = Workspace(
        **{
            **_WS_DICT,
            "analyses": [
                # no "init" key → analysis.init is None → param_set = None branch
                {"name": "A", "likelihood": "L", "domains": ["main"]}
            ],
        }
    )
    with pytest.raises(MissingInitialValueError, match="mean"):
        ws.model("A", progress=False)


def test_model_from_analysis_no_parameter_points_raises():
    """ws.model(analysis) raises when workspace has no parameter_points but analysis has init."""
    ws = Workspace(
        **{
            **_WS_DICT,
            # Explicitly pass parameter_points=None so the workspace has none
            "parameter_points": None,
            "analyses": [
                {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
            ],
        }
    )
    with pytest.raises(ValueError, match="no parameter_points"):
        ws.model("A", progress=False)


def test_model_from_analysis_unknown_init_raises():
    """ws.model(analysis) raises when analysis.init references a non-existent parameter set."""
    ws_bad = Workspace(
        **{
            **_WS_DICT,
            "analyses": [
                {
                    "name": "A",
                    "likelihood": "L",
                    "domains": ["main"],
                    "init": "nonexistent_params",
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="nonexistent_params"):
        ws_bad.model("A", progress=False)


# ---------------------------------------------------------------------------
# HS3 section 2.7: every likelihood parameter must be in a referenced domain
# or const in the referenced parameter point
# ---------------------------------------------------------------------------


def _ws_with_unlisted_width(analysis: dict, parameter_points: list[dict]) -> Workspace:
    """_WS_DICT with gauss1's sigma as a parameter 'width' that no domain lists."""
    distributions = [
        {**_WS_DICT["distributions"][0], "sigma": "width"},
        _WS_DICT["distributions"][1],
    ]
    return Workspace(
        **{
            **_WS_DICT,
            "distributions": distributions,
            "analyses": [
                {"name": "A", "likelihood": "L", "domains": ["main"], **analysis}
            ],
            "parameter_points": parameter_points,
        }
    )


_FREE_WIDTH = {
    "name": "free_width",
    "parameters": [{"name": "mean", "value": 2.0}, {"name": "width", "value": 1.0}],
}
_FIXED_WIDTH = {
    "name": "fixed_width",
    "parameters": [
        {"name": "mean", "value": 2.0},
        {"name": "width", "value": 1.0, "const": True},
    ],
}


def test_model_from_analysis_unlisted_parameter_without_init_raises():
    """A likelihood parameter outside the domains, with no referenced parameter point, is invalid."""
    ws = _ws_with_unlisted_width({}, [_FIXED_WIDTH])
    with pytest.raises(
        WorkspaceValidationError, match=r"analyses\['A'\]: violates HS3 section 2\.7"
    ) as excinfo:
        ws.model("A", progress=False)
    assert "width" in str(excinfo.value)
    assert "no init" in str(excinfo.value)


def test_model_from_analysis_unlisted_parameter_not_const_in_init_raises():
    """Listing the parameter in the init point is not enough: it must be const there."""
    ws = _ws_with_unlisted_width({"init": "free_width"}, [_FREE_WIDTH])
    with pytest.raises(WorkspaceValidationError, match="width"):
        ws.model("A", progress=False)


def test_model_from_analysis_unlisted_parameter_const_in_init():
    """A parameter that is const in the init point is valid and is not a free graph input."""
    ws = _ws_with_unlisted_width({"init": "fixed_width"}, [_FIXED_WIDTH])
    model = ws.model("A", progress=False)
    inputs = {v.name for v in explicit_graph_inputs([model.log_prob]) if v.name}
    assert "width" not in inputs
    assert "mean" in inputs


def test_model_from_analysis_parameter_set_override_counts_as_referenced():
    """An explicit parameter_set replaces init as the referenced parameter point."""
    ws = _ws_with_unlisted_width({}, [_FREE_WIDTH, _FIXED_WIDTH])
    model = ws.model("A", parameter_set="fixed_width", progress=False)
    inputs = {v.name for v in explicit_graph_inputs([model.log_prob]) if v.name}
    assert "width" not in inputs


def test_model_from_analysis_unlisted_parameter_error_suggests_parameter_set():
    """The error names the parameter points in which every offending parameter is const."""
    ws = _ws_with_unlisted_width({}, [_FREE_WIDTH, _FIXED_WIDTH])
    with pytest.raises(WorkspaceValidationError) as excinfo:
        ws.model("A", progress=False)
    message = str(excinfo.value)
    assert "parameter_set='fixed_width'" in message
    assert "free_width" not in message


def test_model_from_analysis_suggestion_must_hold_every_unlisted_parameter_const():
    """A suggested parameter set replaces init, so it must make every unlisted parameter const.

    'width' is const in init but 'shift' is not; 'only_shift' marks only shift const and
    would free width again, so only 'both' is a valid suggestion.
    """
    distributions = [
        {**_WS_DICT["distributions"][0], "sigma": "width"},
        {**_WS_DICT["distributions"][1], "sigma": "shift"},
    ]
    point = {"name": "mean", "value": 2.0}
    ws = Workspace(
        **{
            **_WS_DICT,
            "distributions": distributions,
            "analyses": [
                {"name": "A", "likelihood": "L", "domains": ["main"], "init": "init"}
            ],
            "parameter_points": [
                {
                    "name": "init",
                    "parameters": [
                        point,
                        {"name": "width", "value": 1.0, "const": True},
                        {"name": "shift", "value": 2.0},
                    ],
                },
                {
                    "name": "only_shift",
                    "parameters": [
                        point,
                        {"name": "width", "value": 1.0},
                        {"name": "shift", "value": 2.0, "const": True},
                    ],
                },
                {
                    "name": "both",
                    "parameters": [
                        point,
                        {"name": "width", "value": 1.0, "const": True},
                        {"name": "shift", "value": 2.0, "const": True},
                    ],
                },
            ],
        }
    )
    with pytest.raises(WorkspaceValidationError) as excinfo:
        ws.model("A", progress=False)
    assert excinfo.value.parameters == ["shift"]
    assert excinfo.value.const_parameter_sets == ["both"]
    assert "only_shift" not in str(excinfo.value)


def _ws_with_listed_sigma(init_parameters: list[dict]) -> Workspace:
    """_WS_DICT with gauss1's sigma as a domain-listed parameter, and an init point."""
    distributions = [
        {**_WS_DICT["distributions"][0], "sigma": "sigma"},
        _WS_DICT["distributions"][1],
    ]
    axes = [
        {"name": "mean", "min": -10.0, "max": 10.0},
        {"name": "sigma", "min": 0.1, "max": 10.0},
    ]
    return Workspace(
        **{
            **_WS_DICT,
            "distributions": distributions,
            "domains": [{**_WS_DICT["domains"][0], "axes": axes}],
            "analyses": [
                {"name": "A", "likelihood": "L", "domains": ["main"], "init": "init"}
            ],
            "parameter_points": [{"name": "init", "parameters": init_parameters}],
        }
    )


def test_model_from_analysis_free_parameter_missing_from_init_raises():
    """A free parameter with no starting value in init is an error at model construction."""
    ws = _ws_with_listed_sigma([{"name": "mean", "value": 2.0}])
    with pytest.raises(MissingInitialValueError, match="sigma") as excinfo:
        ws.model("A", progress=False)
    assert excinfo.value.parameters == ["sigma"]
    assert "init" in str(excinfo.value)


def test_model_from_analysis_complete_init_builds_and_compiles():
    """With a starting value for every free parameter the model builds and compiles."""
    ws = _ws_with_listed_sigma(
        [{"name": "mean", "value": 2.0}, {"name": "sigma", "value": 1.0}]
    )
    model = ws.model("A", progress=False)
    nll = model.compile_nll(gradient=False)
    assert set(nll.parameter_names) == {"mean", "sigma"}


def test_model_from_analysis_const_parameter_needs_no_init_entry_beyond_const():
    """A const parameter in init is not free, so it needs no further starting value."""
    ws = _ws_with_listed_sigma(
        [
            {"name": "mean", "value": 2.0},
            {"name": "sigma", "value": 1.0, "const": True},
        ]
    )
    model = ws.model("A", progress=False)
    assert model.compile_nll(gradient=False).parameter_names == ("mean",)


def test_compile_nll_missing_starting_values_lists_all_names():
    """compile_nll names every free parameter lacking a starting value and points at parameter_set=."""
    ws = _ws_with_listed_sigma([])
    # A model built from the likelihood with an empty parameter set has no values.
    model = ws.model(likelihood="L", parameter_set="init", progress=False)
    with pytest.raises(ValueError, match="parameter_set=") as excinfo:
        model.compile_nll(gradient=False)
    assert "mean" in str(excinfo.value)
    assert "sigma" in str(excinfo.value)


def test_model_from_analysis_multi_domain_merges():
    """ws.model(analysis) merges multiple domains into a single ProductDomain."""
    ws_multi = Workspace(
        **{
            **_WS_DICT,
            "domains": [
                {
                    "name": "main",
                    "type": "product_domain",
                    "axes": [{"name": "mean", "min": -10.0, "max": 10.0}],
                },
                {
                    "name": "nuis",
                    "type": "product_domain",
                    "axes": [{"name": "sigma_nuis", "min": -5.0, "max": 5.0}],
                },
            ],
            "analyses": [
                {
                    "name": "A",
                    "likelihood": "L",
                    "domains": ["main", "nuis"],
                    "init": "params",
                }
            ],
        }
    )
    model = ws_multi.model("A", progress=False)
    assert "mean" in model.context.bounds
    assert "sigma_nuis" in model.context.bounds


def _ws_two_domains_sharing_mean(second_axis: dict) -> dict:
    """A workspace whose analysis lists two domains that both have ``mean``."""
    return {
        **_WS_DICT,
        "domains": [
            {
                "name": "main",
                "type": "product_domain",
                "axes": [{"name": "mean", "min": -10.0, "max": 10.0}],
            },
            {
                "name": "nuis",
                "type": "product_domain",
                "axes": [second_axis, {"name": "sigma_nuis", "min": -5.0, "max": 5.0}],
            },
        ],
        "analyses": [
            {
                "name": "A",
                "likelihood": "L",
                "domains": ["main", "nuis"],
                "init": "params",
            }
        ],
    }


def test_model_from_analysis_domains_sharing_an_identical_axis():
    """A parameter two domains give the identical axis is bounded once."""
    ws = Workspace(
        **_ws_two_domains_sharing_mean({"name": "mean", "min": -10.0, "max": 10.0})
    )
    model = ws.model("A", progress=False)
    assert model.context.bounds["mean"] == (-10.0, 10.0)
    assert "sigma_nuis" in model.context.bounds


def test_workspace_rejects_domains_giving_a_parameter_different_axes():
    """Two domains of one analysis may not give a parameter different axes."""
    with pytest.raises(
        WorkspaceValidationError,
        match=r"analyses\['A'\]: domains 'main' and 'nuis' give parameter 'mean' different axes",
    ):
        Workspace(
            **_ws_two_domains_sharing_mean({"name": "mean", "min": 0.0, "max": 1.0})
        )


# ---------------------------------------------------------------------------
# data and nominal_params properties
# ---------------------------------------------------------------------------


def test_likelihood_data_arrays_returns_numpy_dict():
    ws = _ws()
    d = ws.likelihoods["L"].data_arrays()
    assert "x_obs" in d
    assert "y_obs" in d
    np.testing.assert_array_equal(d["x_obs"], [1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(d["y_obs"], [0.5, 1.5, 2.5, 3.5, 4.5])


def test_likelihood_data_arrays_skips_binned_data():
    """BinnedData has no entries field → skipped by data_arrays()."""
    ws = Workspace(**_WS_BINNED)
    d = ws.likelihoods["L"].data_arrays()
    assert d == {}


def test_likelihood_data_arrays_skips_point_data_without_axes():
    """PointData has axes=None by default → no variate name → skipped by data_arrays()."""
    ws = Workspace(
        **{
            **_WS_DICT,
            "data": [
                {"name": "data1", "type": "point", "value": 1.0},
                _WS_DICT["data"][1],
            ],
        }
    )
    d = ws.likelihoods["L"].data_arrays()
    # data1 is PointData with axes=None → skipped; data2 (UnbinnedData) is included
    assert "x_obs" not in d
    assert "y_obs" in d


def test_likelihood_data_arrays_includes_point_data_with_axes():
    """PointData with axes is a one-entry dataset for the axis variate."""
    ws = Workspace(**_WS_POINT)
    d = ws.likelihoods["L"].data_arrays()
    assert list(d) == ["x"]
    np.testing.assert_array_equal(d["x"], [1.5])


def test_log_prob_warns_for_weighted_data():
    ws_w = Workspace(
        **{
            **_WS_DICT,
            "data": [
                {
                    "name": "data1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
                    "weights": [1.0, 1.0, 1.0, 1.0, 0.0],
                },
                {
                    "name": "data2",
                    "type": "unbinned",
                    "axes": [{"name": "y_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[0.5], [1.5], [2.5], [3.5], [4.5]],
                },
            ],
        }
    )
    model = ws_w.model("A", progress=False)
    with pytest.warns(UserWarning, match="weights"):
        _ = model.log_prob


@pytest.mark.parametrize(
    "weights",
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 0.0, 0.0],
    ],
    ids=["all-zero", "net-zero"],
)
def test_log_prob_raises_for_zero_total_weight(weights):
    ws_w = Workspace(
        **{
            **_WS_DICT,
            "data": [
                {
                    "name": "data1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
                    "weights": weights,
                },
                _WS_DICT["data"][1],
            ],
        }
    )
    model = ws_w.model("A", progress=False)
    with (
        pytest.warns(UserWarning, match="weights"),
        pytest.raises(ValueError, match="invalid total weight"),
    ):
        _ = model.log_prob


@pytest.mark.parametrize(
    "weights",
    [
        [1.0, float("inf"), 1.0, 1.0, 1.0],
        [1.0, float("nan"), 1.0, 1.0, 1.0],
    ],
    ids=["inf", "nan"],
)
def test_log_prob_raises_for_nonfinite_weight(weights):
    ws_w = Workspace(
        **{
            **_WS_DICT,
            "data": [
                {
                    "name": "data1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
                    "weights": weights,
                },
                _WS_DICT["data"][1],
            ],
        }
    )
    model = ws_w.model("A", progress=False)
    with (
        pytest.warns(UserWarning, match="weights"),
        pytest.raises(ValueError, match="invalid total weight"),
    ):
        _ = model.log_prob


def test_model_data_from_analysis():
    ws = _ws()
    model = ws.model("A")
    d = model.data
    assert "x_obs" in d
    assert "y_obs" in d
    np.testing.assert_array_equal(d["x_obs"], [1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(d["y_obs"], [0.5, 1.5, 2.5, 3.5, 4.5])


def test_model_nominal_params_from_analysis():
    ws = _ws()
    model = ws.model("A")
    p = model.nominal_params
    assert "mean" in p
    assert p["mean"] == pytest.approx(2.0)


def test_model_free_params_excludes_const():
    """free_params must omit const=True parameters; nominal_params must keep them."""
    ws = Workspace(
        **{
            **_WS_DICT,
            "parameter_points": [
                {
                    "name": "params",
                    "parameters": [
                        {"name": "mean", "value": 2.0},
                        {"name": "fixed_scale", "value": 3.0, "const": True},
                    ],
                }
            ],
        }
    )
    model = ws.model("A")

    # nominal_params includes const parameters
    assert "mean" in model.nominal_params
    assert "fixed_scale" in model.nominal_params

    # free_params excludes const parameters
    assert "mean" in model.free_params
    assert "fixed_scale" not in model.free_params
    assert model.free_params["mean"] == pytest.approx(2.0)


def test_model_free_params_excludes_observables():
    """An observable with an initial value is not a free parameter and stays an (N,) vector."""
    ws = Workspace(
        **{
            **_WS_DICT,
            "parameter_points": [
                {
                    "name": "params",
                    "parameters": [
                        {"name": "mean", "value": 2.0},
                        {"name": "x_obs", "value": 0.0},
                    ],
                }
            ],
        }
    )
    model = ws.model("A")

    assert "x_obs" in model.nominal_params
    assert "x_obs" not in model.free_params
    assert "y_obs" not in model.free_params
    assert model.free_params == {"mean": pytest.approx(2.0)}
    # (N,) vector: one entry per event in the data
    assert model.parameters["x_obs"].ndim == 1
    assert model.data["x_obs"].shape == (5,)


def test_model_data_raises_without_likelihood():
    ws = _ws()
    model = ws.model(domain="main")  # legacy, no likelihood
    with pytest.raises(RuntimeError, match="likelihood context"):
        _ = model.data


# ---------------------------------------------------------------------------
# log_prob property — structure
# ---------------------------------------------------------------------------


def test_log_prob_is_tensor_variable():
    ws = _ws()
    model = ws.model("A")
    assert hasattr(model.log_prob, "type")


def test_log_prob_raises_without_likelihood():
    ws = _ws()
    model = ws.model(domain="main")
    with pytest.raises(RuntimeError, match="likelihood context"):
        _ = model.log_prob


def test_log_prob_has_free_symbolic_inputs():

    ws = _ws()
    model = ws.model("A")
    inputs = {v.name for v in explicit_graph_inputs([model.log_prob]) if v.name}
    # Both observables and parameters should be free symbolic inputs
    assert "mean" in inputs
    assert "x_obs" in inputs
    assert "y_obs" in inputs


# ---------------------------------------------------------------------------
# log_prob numerical accuracy
# ---------------------------------------------------------------------------


def test_log_prob_matches_truncnorm():
    """Joint log-prob evaluated at workspace defaults matches scipy truncnorm."""

    ws = _ws()
    model = ws.model("A")

    inputs_map = {
        v.name: v for v in explicit_graph_inputs([model.log_prob]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), model.log_prob)
    # log_prob is 0-d for scalar parameters
    val = float(fn(**model.data, **model.nominal_params).item())

    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    events2 = [0.5, 1.5, 2.5, 3.5, 4.5]
    lp = sum(_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in events1) + sum(
        _truncnorm_logpdf(y, 2.0, 2.0, -10.0, 10.0) for y in events2
    )

    assert abs(val - lp) < 1e-6, f"got {val}, expected {lp}"


def test_nll_is_minus_two_log_prob():
    """NLL = -2 * log_prob is correct."""

    ws = _ws()
    model = ws.model("A")
    nll_expr = -2.0 * model.log_prob

    inputs_map = {
        v.name: v for v in explicit_graph_inputs([nll_expr]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), nll_expr)
    nll_val = float(fn(**model.data, **model.nominal_params).item())

    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    events2 = [0.5, 1.5, 2.5, 3.5, 4.5]
    lp = sum(_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in events1) + sum(
        _truncnorm_logpdf(y, 2.0, 2.0, -10.0, 10.0) for y in events2
    )
    expected = -2.0 * lp

    assert abs(nll_val - expected) < 1e-6, f"got {nll_val}, expected {expected}"


def test_log_prob_reusable_with_different_data():
    """Same Model evaluates correctly with different event data (same axis bounds)."""

    ws = _ws()
    model = ws.model("A")

    inputs_map = {
        v.name: v for v in explicit_graph_inputs([model.log_prob]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), model.log_prob)

    alt_data = {
        "x_obs": np.array([-1.0, 0.0, 1.0]),
        "y_obs": np.array([-0.5, 0.5, 1.5]),
    }
    val = float(fn(**alt_data, **model.nominal_params).item())

    expected_lp = sum(
        _truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in alt_data["x_obs"]
    ) + sum(_truncnorm_logpdf(y, 2.0, 2.0, -10.0, 10.0) for y in alt_data["y_obs"])
    assert abs(val - expected_lp) < 1e-6


# ---------------------------------------------------------------------------
# JAX integration
# ---------------------------------------------------------------------------

_skip_no_jax = pytest.mark.skipif(not _HAS_JAX, reason="JAX not installed")


@_skip_no_jax
def test_log_prob_jaxify_evaluates():

    ws = _ws()
    model = ws.model("A")
    jg = jaxify(model.log_prob)
    val = jg(**{k: jnp.array(v) for k, v in model.data.items()}, mean=jnp.float64(2.0))
    assert jnp.isfinite(val[0])


@_skip_no_jax
def test_nll_jaxify_matches_truncnorm():

    ws = _ws()
    model = ws.model("A")
    nll = -2.0 * model.log_prob
    jg = jaxify(nll)

    val = float(
        jg(**{k: jnp.array(v) for k, v in model.data.items()}, mean=jnp.float64(2.0))[
            0
        ].item()
    )

    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    events2 = [0.5, 1.5, 2.5, 3.5, 4.5]
    lp = sum(_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in events1) + sum(
        _truncnorm_logpdf(y, 2.0, 2.0, -10.0, 10.0) for y in events2
    )
    expected = -2.0 * lp

    assert abs(val - expected) < 1e-5, f"got {val}, expected {expected}"


# ---------------------------------------------------------------------------
# log_prob coverage: skipped / constant-fallback / aux_distributions paths
# ---------------------------------------------------------------------------

_WS_BINNED: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {
            "name": "signal",
            "type": "gaussian_dist",
            "x": "mass",
            "mean": "mu",
            "sigma": 1.0,
        }
    ],
    "domains": [
        {
            "name": "d",
            "type": "product_domain",
            "axes": [{"name": "mu", "min": -10.0, "max": 10.0}],
        }
    ],
    "data": [
        {
            "name": "binned_obs",
            "type": "binned",
            "contents": [10, 20, 15],
            "axes": [{"name": "mass", "edges": [110.0, 120.0, 130.0, 140.0]}],
        }
    ],
    "likelihoods": [{"name": "L", "distributions": ["signal"], "data": ["binned_obs"]}],
    "parameter_points": [{"name": "p", "parameters": [{"name": "mu", "value": 125.0}]}],
}

_WS_AUX: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {
            "name": "gauss1",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": "mean",
            "sigma": 1.0,
        },
        {
            "name": "constraint",
            "type": "gaussian_dist",
            "x": "alpha",
            "mean": 0.0,
            "sigma": 1.0,
        },
    ],
    "domains": [
        {
            "name": "main",
            "type": "product_domain",
            "axes": [
                {"name": "mean", "min": -10.0, "max": 10.0},
                {"name": "alpha", "min": -5.0, "max": 5.0},
            ],
        }
    ],
    "data": [
        {
            "name": "data1",
            "type": "unbinned",
            "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
            "entries": [[1.0], [2.0], [3.0]],
        }
    ],
    "likelihoods": [
        {
            "name": "L",
            "distributions": ["gauss1"],
            "data": ["data1"],
            "aux_distributions": ["constraint"],
        }
    ],
    "analyses": [
        {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
    ],
    "parameter_points": [
        {
            "name": "params",
            "parameters": [
                {"name": "mean", "value": 0.0},
                {"name": "alpha", "value": 0.0},
            ],
        }
    ],
}


_WS_POINT: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {"name": "g", "type": "gaussian_dist", "x": "x", "mean": "mu", "sigma": "s"}
    ],
    "parameter_points": [
        {
            "name": "default",
            "parameters": [
                {"name": "mu", "value": 0.0},
                {"name": "s", "value": 1.0},
                {"name": "x", "value": 0.0},
            ],
        }
    ],
    "domains": [
        {
            "name": "d",
            "type": "product_domain",
            "axes": [
                {"name": "mu", "min": -5.0, "max": 5.0},
                {"name": "s", "min": 0.1, "max": 5.0},
                {"name": "x", "min": -10.0, "max": 10.0},
            ],
        }
    ],
    "data": [
        {
            "name": "obs",
            "type": "point",
            "value": 1.5,
            "axes": [{"name": "x", "min": -10.0, "max": 10.0}],
        }
    ],
    "likelihoods": [{"name": "L", "distributions": ["g"], "data": ["obs"]}],
    "analyses": [{"name": "A", "likelihood": "L", "domains": ["d"], "init": "default"}],
}


@pytest.mark.parametrize(("mu", "s"), [(0.0, 1.0), (1.0, 2.0)])
def test_log_prob_point_data_with_axes(mu, s):
    """Point data with axes evaluates the paired pdf at the point value."""
    ws = Workspace(**_WS_POINT)
    model = ws.model("A", progress=False)
    fn = pytensor.function(
        list(explicit_graph_inputs(model.log_prob)),
        model.log_prob,
        on_unused_input="ignore",
    )
    inputs = {v.name: v for v in explicit_graph_inputs(model.log_prob)}
    # Observable x is a (1,) vector; mu and s are scalars.
    values = {"x": np.array([1.5]), "mu": mu, "s": s}
    # log_prob has shape (M,) for the parameter batch size; here M == 1.
    result = fn(*[values[name] for name in inputs]).item()
    # The 1.5 sits well inside [-10, 10], so the truncation is negligible only
    # to the extent of the Gaussian tails; compare to the truncated normal.
    expected = truncnorm.logpdf(1.5, (-10.0 - mu) / s, (10.0 - mu) / s, loc=mu, scale=s)
    assert result == pytest.approx(expected, rel=1e-6)
    assert result == pytest.approx(norm.logpdf(1.5, mu, s), abs=1e-4)


def test_point_data_with_several_axes_raises_at_construction():
    axes = [
        {"name": "x", "min": 0.0, "max": 1.0},
        {"name": "y", "min": 0.0, "max": 1.0},
    ]
    with pytest.raises(ValidationError, match="exactly one axis"):
        PointData(name="obs", value=1.0, axes=axes)
    with pytest.raises(ValidationError, match="exactly one axis"):
        Workspace(
            **{
                **_WS_POINT,
                "data": [{"name": "obs", "type": "point", "value": 1.0, "axes": axes}],
            }
        )


def test_log_prob_point_data_without_axes_raises():
    """Without axes pyhs3 cannot determine the paired distribution's variate."""
    ws = Workspace(
        **{**_WS_POINT, "data": [{"name": "obs", "type": "point", "value": 1.5}]}
    )
    model = ws.model("A", progress=False)
    with pytest.raises(ValueError, match=r"'g'.*'obs'.*single variate.*axes"):
        _ = model.log_prob


def test_log_prob_inline_number_raises():
    """An in-line number supplies the single variate, which pyhs3 cannot
    determine; HS3 v0.3 section 2.4 then requires rejecting the document."""
    ws = Workspace(
        **{**_WS_POINT, "likelihoods": [{**_WS_POINT["likelihoods"][0], "data": [1.5]}]}
    )
    assert ws.likelihoods["L"].data == [1.5]
    model = ws.model("A", progress=False)
    with pytest.raises(ValueError, match=r"'g'.*in-line value 1\.5.*single variate"):
        _ = model.log_prob


class TestPureModel:
    """A likelihood with ``data: null`` groups distributions without data."""

    @pytest.fixture
    def ws(self):
        return Workspace(
            **{
                **_WS_POINT,
                "data": [],
                "likelihoods": [{"name": "L", "distributions": ["g"], "data": None}],
            }
        )

    def test_builds_and_evaluates_its_distributions(self, ws):
        model = ws.model("A", progress=False)
        # Without data, x is a parameter like mu and s.
        np.testing.assert_allclose(
            model.logpdf("g", x=np.array(1.5), mu=np.array(0.0), s=np.array(1.0)),
            norm.logpdf(1.5),
        )

    def test_log_prob_raises(self, ws):
        """It has no terms until data is paired with its distributions."""
        model = ws.model("A", progress=False)
        with pytest.raises(
            RuntimeError, match=r"likelihoods\['L'\]: is a pure model.*data"
        ):
            _ = model.log_prob


def test_aux_distribution_on_an_observable_raises():
    """Names of an aux distribution take values from domains or the parameter
    point, never from the likelihood's data (HS3 v0.3, section 2.4)."""
    constraint = {**_WS_AUX["distributions"][1], "x": "x_obs"}
    with pytest.raises(
        WorkspaceValidationError,
        match=r"'L'.*aux distribution 'constraint'.*'x_obs'.*data",
    ):
        Workspace(
            **{
                **_WS_AUX,
                "distributions": [_WS_AUX["distributions"][0], constraint],
            }
        )


def test_log_prob_point_data_as_auxiliary_measurement():
    """A point datum constrains a nuisance alongside an unbinned channel."""
    ws = Workspace(
        **{
            **_WS_AUX,
            "distributions": [
                *_WS_AUX["distributions"][:1],
                {
                    "name": "constraint",
                    "type": "gaussian_dist",
                    "x": "alpha_obs",
                    "mean": "alpha",
                    "sigma": 1.0,
                },
            ],
            "data": [
                *_WS_AUX["data"],
                {
                    "name": "aux",
                    "type": "point",
                    "value": 0.5,
                    "axes": [{"name": "alpha_obs", "min": -5.0, "max": 5.0}],
                },
            ],
            "likelihoods": [
                {
                    "name": "L",
                    "distributions": ["gauss1", "constraint"],
                    "data": ["data1", "aux"],
                }
            ],
        }
    )
    d = ws.likelihoods["L"].data_arrays()
    np.testing.assert_array_equal(d["alpha_obs"], [0.5])
    model = ws.model(likelihood="L", progress=False)
    inputs = {v.name: v for v in explicit_graph_inputs(model.log_prob)}
    fn = pytensor.function(list(inputs.values()), model.log_prob)
    # Observables are (N,) vectors, parameters are scalars.
    values = {
        "x_obs": np.array([1.0, 2.0, 3.0]),
        "alpha_obs": np.array([0.5]),
        "mean": 0.5,
        "alpha": 1.0,
    }
    result = fn(*[values[name] for name in inputs]).item()
    # Each pdf is normalized over its observable's axis bounds.
    channel = truncnorm.logpdf(
        [1.0, 2.0, 3.0], (-10.0 - 0.5) / 1.0, (10.0 - 0.5) / 1.0, loc=0.5, scale=1.0
    ).sum()
    constraint = truncnorm.logpdf(
        0.5, (-5.0 - 1.0) / 1.0, (5.0 - 1.0) / 1.0, loc=1.0, scale=1.0
    )
    assert result == pytest.approx(channel + constraint, rel=1e-6)


def test_log_prob_binned_data_with_non_histfactory_dist_raises():
    """A continuous pdf paired with BinnedData has no defined likelihood in HS3."""
    ws = Workspace(**_WS_BINNED)
    model = ws.model(likelihood="L", progress=False)
    with pytest.raises(
        ValueError, match=r"'signal'.*'binned_obs'.*issues/93.*unbinned"
    ):
        _ = model.log_prob


def test_model_unknown_likelihood_distribution_raises():
    """A likelihood naming a distribution the model lacks fails when the graph is built.

    A Workspace rejects the reference when it resolves its likelihoods; a
    Model built directly must not prune the missing root and build an empty
    graph instead.
    """
    likelihood = Likelihood(name="L", distributions=["gauss1", "missing"], data=None)
    with pytest.raises(
        WorkspaceValidationError,
        match=r"likelihoods\['L'\]: references unknown distribution 'missing'",
    ):
        Model(
            context=ParameterContext(
                parameter_set=ParameterSet(name="default", parameters=[]),
                domain=ProductDomain(name="default", axes=[]),
            ),
            distributions=Distributions(
                [GaussianDist(name="gauss1", x="x_obs", mean="mean", sigma=1.0)]
            ),
            functions=Functions([]),
            progress=False,
            mode="FAST_COMPILE",
            likelihood=likelihood,
        )


def test_log_prob_string_datum_raises():
    """A data reference no workspace resolved has nothing to evaluate."""
    likelihood = Likelihood(name="L", distributions=["gauss1"], data=["data1"])
    model = Model(
        context=ParameterContext(
            parameter_set=ParameterSet(
                name="default", parameters=[ParameterPoint(name="mean", value=0.0)]
            ),
            domain=ProductDomain(name="default", axes=[]),
        ),
        distributions=Distributions(
            [GaussianDist(name="gauss1", x="x_obs", mean="mean", sigma=1.0)]
        ),
        functions=Functions([]),
        progress=False,
        mode="FAST_COMPILE",
        likelihood=likelihood,
    )
    with pytest.raises(
        WorkspaceValidationError, match=r"likelihoods\['L'\].*'data1'.*unresolved"
    ):
        _ = model.log_prob


def test_log_prob_aux_distributions_contributes_to_log_prob():
    """aux_distributions present → those distribution values enter log_prob."""
    ws = Workspace(**_WS_AUX)
    model = ws.model("A", progress=False)
    lp_without_aux = model.log_prob  # would be different without "constraint"

    # Build a workspace identical except aux_distributions removed.
    ws_no_aux = Workspace(
        **{
            **_WS_AUX,
            "likelihoods": [
                {"name": "L", "distributions": ["gauss1"], "data": ["data1"]}
            ],
        }
    )
    model_no_aux = ws_no_aux.model("A", progress=False)
    lp_without_aux_expr = model_no_aux.log_prob

    inputs_with = {
        v.name: v for v in explicit_graph_inputs([lp_without_aux]) if v.name is not None
    }
    inputs_without = {
        v.name: v
        for v in explicit_graph_inputs([lp_without_aux_expr])
        if v.name is not None
    }
    fn_with = pytensor.function(list(inputs_with.values()), lp_without_aux)
    fn_without = pytensor.function(list(inputs_without.values()), lp_without_aux_expr)

    common = {"x_obs": np.array([1.0, 2.0, 3.0]), "mean": np.float64(0.0)}
    val_with = float(fn_with(**common, alpha=np.float64(0.0)).item())
    val_without = float(fn_without(**common).item())

    # With the constraint, log_prob gains an extra log(N(0|0,1)) term.
    assert val_with != pytest.approx(val_without)
    assert val_with < val_without  # constraint N(0|0,1) < 1, so log < 0


# ---------------------------------------------------------------------------
# Weighted data: log_prob is sum(w_i * log f(x_i)), not a weighted average
# ---------------------------------------------------------------------------


def test_log_prob_weighted_data_sums_weighted_logpdf():
    """Weighted unbinned data contributes sum(w_i * log f(x_i)) at full scale."""
    weights = [2.0, 1.0, 1.0, 1.0, 3.0]
    ws_w = Workspace(
        **{
            **_WS_DICT,
            "data": [
                {
                    "name": "data1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
                    "weights": weights,
                },
                _WS_DICT["data"][1],
            ],
        }
    )
    model = ws_w.model("A", progress=False)
    with pytest.warns(UserWarning, match="weights"):
        lp_expr = model.log_prob

    inputs_map = {
        v.name: v for v in explicit_graph_inputs([lp_expr]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), lp_expr)
    val = float(fn(**model.data, **model.nominal_params).item())

    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    events2 = [0.5, 1.5, 2.5, 3.5, 4.5]
    expected = sum(
        w * _truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0)
        for w, x in zip(weights, events1, strict=True)
    ) + sum(_truncnorm_logpdf(y, 2.0, 2.0, -10.0, 10.0) for y in events2)

    assert val == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# The likelihood is exactly its listed terms (HS3 v0.3, section 2.4)
# ---------------------------------------------------------------------------

_WS_PRODUCT_CONSTRAINT: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {
            "name": "shape1",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": "mean",
            "sigma": 1.0,
        },
        {
            "name": "constr_alpha",
            "type": "gaussian_dist",
            "x": "alpha",
            "mean": 0.0,
            "sigma": 1.0,
        },
        {
            "name": "channel1",
            "type": "product_dist",
            "factors": ["shape1", "constr_alpha"],
        },
    ],
    "domains": [
        {
            "name": "main",
            "type": "product_domain",
            "axes": [
                {"name": "mean", "min": -10.0, "max": 10.0},
                {"name": "alpha", "min": -5.0, "max": 5.0},
            ],
        }
    ],
    "data": [
        {
            "name": "data1",
            "type": "unbinned",
            "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
            "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
        },
    ],
    "likelihoods": [{"name": "L", "distributions": ["channel1"], "data": ["data1"]}],
    "analyses": [
        {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
    ],
    "parameter_points": [
        {
            "name": "params",
            "parameters": [
                {"name": "mean", "value": 2.0},
                {"name": "alpha", "value": 0.5},
            ],
        }
    ],
}


def _evaluate_log_prob(model) -> float:
    lp_expr = model.log_prob
    inputs_map = {
        v.name: v for v in explicit_graph_inputs([lp_expr]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), lp_expr)
    values = {**model.data, **model.nominal_params}
    return float(fn(**{name: values[name] for name in inputs_map}).item())


def test_log_prob_product_dist_is_a_plain_product_on_every_entry():
    """A factor of parameters alone enters the density of every entry.

    HS3 v0.3 has no constraint concept inside a product: paired with N
    entries, the product contributes prod_k PDF(x_k), so the factor on alpha
    enters N times.
    """
    ws = Workspace(**_WS_PRODUCT_CONSTRAINT)
    model = ws.model("A", progress=False)

    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    shape_lp = sum(_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in events1)
    # alpha has no data axis, so its domain axis [-5, 5] is the normalization
    # range of the factor on alpha (HS3 v0.3 section 2.1).
    constraint_lp = _truncnorm_logpdf(0.5, 0.0, 1.0, -5.0, 5.0)

    assert _evaluate_log_prob(model) == pytest.approx(
        shape_lp + len(events1) * constraint_lp, abs=1e-6
    )


def test_log_prob_rejects_a_distribution_on_none_of_its_data_axes():
    """A distribution that depends on no axis of its unbinned data has no
    per-entry density to evaluate; pyhs3 rejects it rather than guess how
    often it enters."""
    ws_dict = {
        **_WS_PRODUCT_CONSTRAINT,
        "likelihoods": [
            {"name": "L", "distributions": ["constr_alpha"], "data": ["data1"]}
        ],
    }
    ws = Workspace(**ws_dict)
    model = ws.model("A", progress=False)
    with pytest.raises(ValueError, match=r"'constr_alpha'.*no axis of.*'data1'"):
        _ = model.log_prob


def test_log_prob_empty_product_contributes_nothing():
    """A product of no factors has density 1 on every entry."""
    ws_dict = {
        **_WS_PRODUCT_CONSTRAINT,
        "distributions": [
            *_WS_PRODUCT_CONSTRAINT["distributions"],
            {"name": "empty", "type": "product_dist", "factors": []},
        ],
        "data": [
            *_WS_PRODUCT_CONSTRAINT["data"],
            {
                "name": "data2",
                "type": "unbinned",
                "axes": [{"name": "y_obs", "min": -10.0, "max": 10.0}],
                "entries": [[0.5], [1.5]],
            },
        ],
        "likelihoods": [
            {
                "name": "L",
                "distributions": ["shape1", "empty"],
                "data": ["data1", "data2"],
            }
        ],
    }
    ws = Workspace(**ws_dict)
    model = ws.model("A", progress=False)

    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    shape_lp = sum(_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in events1)

    assert _evaluate_log_prob(model) == pytest.approx(shape_lp, abs=1e-6)


def test_log_prob_term_listed_twice_enters_twice():
    """No deduplication across the terms of a likelihood (HS3 v0.3, 2.4)."""
    ws_dict = {
        **_WS_PRODUCT_CONSTRAINT,
        "likelihoods": [
            {
                "name": "L",
                "distributions": ["shape1"],
                "data": ["data1"],
                "aux_distributions": ["constr_alpha", "constr_alpha"],
            }
        ],
    }
    ws = Workspace(**ws_dict)
    model = ws.model("A", progress=False)

    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    shape_lp = sum(_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in events1)
    # alpha has no data axis, so its domain axis [-5, 5] is the normalization
    # range of the factor on alpha (HS3 v0.3 section 2.1).
    constraint_lp = _truncnorm_logpdf(0.5, 0.0, 1.0, -5.0, 5.0)

    assert _evaluate_log_prob(model) == pytest.approx(
        shape_lp + 2 * constraint_lp, abs=1e-6
    )


# ---------------------------------------------------------------------------
# Extended MixtureDist channels: Poisson yield term included in log_prob
# ---------------------------------------------------------------------------

_WS_EXTENDED_MIXTURE: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {
            "name": "sig",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": "mean",
            "sigma": 1.0,
        },
        {
            "name": "bkg",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": 0.0,
            "sigma": 2.0,
        },
        {
            "name": "mix",
            "type": "mixture_dist",
            "summands": ["sig", "bkg"],
            "coefficients": ["c_sig", "c_bkg"],
            "extended": True,
        },
    ],
    "domains": [
        {
            "name": "main",
            "type": "product_domain",
            "axes": [
                {"name": "mean", "min": -10.0, "max": 10.0},
                {"name": "c_sig", "min": 0.0, "max": 100.0},
                {"name": "c_bkg", "min": 0.0, "max": 100.0},
            ],
        }
    ],
    "data": [
        {
            "name": "data1",
            "type": "unbinned",
            "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
            "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
        },
    ],
    "likelihoods": [{"name": "L", "distributions": ["mix"], "data": ["data1"]}],
    "analyses": [
        {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
    ],
    "parameter_points": [
        {
            "name": "params",
            "parameters": [
                {"name": "mean", "value": 2.0},
                {"name": "c_sig", "value": 30.0},
                {"name": "c_bkg", "value": 20.0},
            ],
        }
    ],
}


def _extended_mixture_logprob(
    events: list[float], mean: float, c_sig: float, c_bkg: float
) -> float:
    """Reference extended log-likelihood: sum_j log(sum_i c_i f_i(x_j)) - nu.

    Equivalent to sum_j log(PDF(x_j)) + N*log(nu) - nu with nu = sum_i c_i
    (RooFit RooAddPdf extended-likelihood convention, up to the data-only
    -log(N!) constant which pyhs3 omits).
    """
    nu = c_sig + c_bkg
    lp = sum(
        np.log(
            c_sig * np.exp(_truncnorm_logpdf(x, mean, 1.0, -10.0, 10.0))
            + c_bkg * np.exp(_truncnorm_logpdf(x, 0.0, 2.0, -10.0, 10.0))
        )
        for x in events
    )
    return float(lp - nu)


def test_log_prob_extended_mixture_includes_poisson_term():
    """Extended MixtureDist channel includes the -nu Poisson yield term."""
    ws = Workspace(**_WS_EXTENDED_MIXTURE)
    model = ws.model("A", progress=False)
    lp_expr = model.log_prob

    inputs_map = {
        v.name: v for v in explicit_graph_inputs([lp_expr]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), lp_expr)
    val = float(fn(**model.data, **model.nominal_params).item())

    expected = _extended_mixture_logprob(
        [1.0, 2.0, 3.0, 4.0, 5.0], mean=2.0, c_sig=30.0, c_bkg=20.0
    )
    assert val == pytest.approx(expected, abs=1e-6)


def test_log_prob_extended_mixture_depends_on_yield():
    """log_prob changes by -delta(nu) when only the total yield changes."""
    ws = Workspace(**_WS_EXTENDED_MIXTURE)
    model = ws.model("A", progress=False)
    lp_expr = model.log_prob

    inputs_map = {
        v.name: v for v in explicit_graph_inputs([lp_expr]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), lp_expr)

    params = dict(model.nominal_params)
    val_nominal = float(fn(**model.data, **params).item())
    # Double both yields: the normalized PDF (shape) is unchanged, so the
    # difference comes from N*log(2) - nu_extra in the extended term.
    params["c_sig"] = np.float64(60.0)
    params["c_bkg"] = np.float64(40.0)
    val_doubled = float(fn(**model.data, **params).item())

    n_events = 5
    expected_delta = n_events * np.log(2.0) - 50.0
    assert val_doubled - val_nominal == pytest.approx(expected_delta, abs=1e-6)


def test_log_prob_product_extended_mixture_with_constraint():
    """ProductDist(extended mixture, factor on alpha): the mixture adds its
    yield term once, and the factor on alpha enters on every entry."""
    ws_dict = {
        **_WS_EXTENDED_MIXTURE,
        "distributions": [
            *_WS_EXTENDED_MIXTURE["distributions"],
            {
                "name": "constr_alpha",
                "type": "gaussian_dist",
                "x": "alpha",
                "mean": 0.0,
                "sigma": 1.0,
            },
            {
                "name": "channel1",
                "type": "product_dist",
                "factors": ["mix", "constr_alpha"],
            },
        ],
        "likelihoods": [
            {"name": "L", "distributions": ["channel1"], "data": ["data1"]}
        ],
        "domains": [
            {
                **_WS_EXTENDED_MIXTURE["domains"][0],
                "axes": [
                    *_WS_EXTENDED_MIXTURE["domains"][0]["axes"],
                    {"name": "alpha", "min": -5.0, "max": 5.0},
                ],
            }
        ],
        "parameter_points": [
            {
                "name": "params",
                "parameters": [
                    *_WS_EXTENDED_MIXTURE["parameter_points"][0]["parameters"],
                    {"name": "alpha", "value": 0.5},
                ],
            }
        ],
    }
    ws = Workspace(**ws_dict)
    model = ws.model("A", progress=False)
    lp_expr = model.log_prob

    inputs_map = {
        v.name: v for v in explicit_graph_inputs([lp_expr]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), lp_expr)
    val = float(fn(**model.data, **model.nominal_params).item())

    events = [1.0, 2.0, 3.0, 4.0, 5.0]
    # alpha has no data axis, so its domain axis [-5, 5] is the normalization
    # range of the factor on alpha (HS3 v0.3 section 2.1).
    expected = _extended_mixture_logprob(
        events, mean=2.0, c_sig=30.0, c_bkg=20.0
    ) + len(events) * _truncnorm_logpdf(0.5, 0.0, 1.0, -5.0, 5.0)
    assert val == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# Extended MixtureDist: log-sum-exp stability when every component
# underflows to 0.0 in probability space (far into both tails).
# ---------------------------------------------------------------------------

_WS_EXTENDED_MIXTURE_FAR_TAILS: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {
            "name": "sig",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": -40.0,
            "sigma": 1.0,
        },
        {
            "name": "bkg",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": 40.0,
            "sigma": 1.0,
        },
        {
            "name": "mix",
            "type": "mixture_dist",
            "summands": ["sig", "bkg"],
            "coefficients": ["c_sig", "c_bkg"],
            "extended": True,
        },
    ],
    "domains": [
        {
            "name": "main",
            "type": "product_domain",
            "axes": [
                {"name": "c_sig", "min": 0.0, "max": 100.0},
                {"name": "c_bkg", "min": 0.0, "max": 100.0},
            ],
        }
    ],
    "data": [
        {
            "name": "data1",
            "type": "unbinned",
            # A single event at x=0: exactly 40 sigma from both means (each
            # sigma=1), so exp(-0.5*40**2) = exp(-800) underflows to exactly
            # 0.0 in float64 for both components.
            "axes": [{"name": "x_obs", "min": -100.0, "max": 100.0}],
            "entries": [[0.0]],
        },
    ],
    "likelihoods": [{"name": "L", "distributions": ["mix"], "data": ["data1"]}],
    "analyses": [
        {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
    ],
    "parameter_points": [
        {
            "name": "params",
            "parameters": [
                {"name": "c_sig", "value": 30.0},
                {"name": "c_bkg", "value": 20.0},
            ],
        }
    ],
}


def test_log_prob_extended_mixture_far_tails_stays_finite():
    """model.log_prob stays finite when both mixture components underflow.

    At x=0, both 'sig' (mean=-40) and 'bkg' (mean=40) are 40 sigma away, so
    their probability-space densities underflow to exactly 0.0 in float64:
    the old pt.log(Σc_i f_i) path would see log(0.0) = -inf here even though
    each component's analytic log-density is finite.  log_prob_terms instead
    builds the per-event term as logsumexp(log c_i + log f_i) directly from
    each summand's log-space expression, which stays finite.

    The reference combines each summand's own (independently compiled)
    logpdf via scipy.special.logsumexp in plain Python -- an evaluation path
    entirely independent of the PyTensor-graph-level logsumexp built inside
    log_prob_terms, so agreement is a genuine cross-check rather than a
    tautology.
    """
    ws = Workspace(**_WS_EXTENDED_MIXTURE_FAR_TAILS)
    model = ws.model("A", progress=False)

    # Each component's raw probability-space density underflows to exactly
    # 0.0 -- the condition that made the old pt.log(...) path return -inf.
    x_obs = np.array([0.0])
    assert model.pdf("sig", x_obs=x_obs) == 0.0
    assert model.pdf("bkg", x_obs=x_obs) == 0.0

    lp_expr = model.log_prob
    inputs_map = {
        v.name: v for v in explicit_graph_inputs([lp_expr]) if v.name is not None
    }
    fn = pytensor.function(list(inputs_map.values()), lp_expr)
    val = float(fn(**model.data, **model.nominal_params).item())
    assert np.isfinite(val)

    log_sig = float(model.logpdf("sig", x_obs=x_obs).item())
    log_bkg = float(model.logpdf("bkg", x_obs=x_obs).item())
    assert np.isfinite(log_sig)
    assert np.isfinite(log_bkg)

    nu = 30.0 + 20.0
    expected = logsumexp([np.log(30.0) + log_sig, np.log(20.0) + log_bkg]) - nu
    assert val == pytest.approx(expected, rel=1e-9)


def test_log_prob_has_no_structurally_duplicate_nodes():
    """Subexpressions shared by different distributions appear once in log_prob.

    The two summands differ (sigma 1 and 2), so they are not shared as HS3
    objects, but both build ``x_obs - mean`` and broadcast the same inputs.
    log_prob must hand PyTensor a graph in which its merge rewrite has
    nothing left to merge, and the value must be unchanged.
    """
    spec = json.loads(json.dumps(_WS_EXTENDED_MIXTURE))
    spec["distributions"][1] = {
        "name": "bkg",
        "type": "gaussian_dist",
        "x": "x_obs",
        "mean": "mean",
        "sigma": 2.0,
    }
    ws = Workspace(**spec)
    model = ws.model("A", progress=False)
    log_prob = model.log_prob

    inputs = list(explicit_graph_inputs([log_prob]))
    fgraph = FunctionGraph(inputs, [log_prob], clone=True)
    before = len(fgraph.apply_nodes)
    MergeOptimizer().rewrite(fgraph)
    assert len(fgraph.apply_nodes) == before

    events = [1.0, 2.0, 3.0, 4.0, 5.0]
    expected = (
        sum(
            np.log(
                30.0 * np.exp(_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0))
                + 20.0 * np.exp(_truncnorm_logpdf(x, 2.0, 2.0, -10.0, 10.0))
            )
            for x in events
        )
        - 50.0
    )
    value = pytensor.function(
        [v for v in inputs if v.name is not None], log_prob, on_unused_input="ignore"
    )(
        **{
            name: val
            for name, val in {**model.free_params, **model.data}.items()
            if name in {v.name for v in inputs}
        }
    )
    # The Gaussians are normalised by 64-point Gauss-Legendre quadrature on
    # [-10, 10], accurate to ~1e-10 relative here.
    np.testing.assert_allclose(value, expected, rtol=1e-8)


def _two_summand_mixture(bkg: dict) -> Workspace:
    spec = json.loads(json.dumps(_WS_EXTENDED_MIXTURE))
    spec["distributions"][1] = {"name": "bkg", "type": "gaussian_dist", **bkg}
    return Workspace(**spec)


def test_identical_distributions_share_one_expression():
    """Distributions equal in every field but ``name`` are built once.

    ``sig`` and ``bkg`` reference the same observable, mean and width, so the
    second is an alias of the first and reuses its tensors.
    """
    ws = _two_summand_mixture({"x": "x_obs", "mean": "mean", "sigma": 1.0})
    model = ws.model("A", progress=False)

    assert model.log_distributions["bkg"] is model.log_distributions["sig"]
    assert model.distributions["bkg"] is model.distributions["sig"]


@pytest.mark.parametrize(
    "bkg",
    [
        {"x": "x_obs", "mean": "mean", "sigma": 2.0},  # different constant
        {"x": "x_obs", "mean": 0.0, "sigma": 1.0},  # constant instead of parameter
    ],
    ids=["different_sigma", "different_mean_reference"],
)
def test_distributions_differing_in_a_field_are_built_separately(bkg):
    """Any differing field (value or reference) means a separate expression."""
    ws = _two_summand_mixture(bkg)
    model = ws.model("A", progress=False)

    assert model.log_distributions["bkg"] is not model.log_distributions["sig"]


@pytest.mark.parametrize(
    ("cls", "shares"),
    [
        (MixtureDist, False),
        (HistFactoryDistChannel, False),
        (GaussianDist, True),
        (ProductDist, True),
    ],
)
def test_distribution_classes_declare_whether_identical_objects_share(cls, shares):
    """Classes that keep per-object build state opt out of sharing.

    MixtureDist caches its coefficient and yield nodes on the object for
    log_prob_terms, and HistFactoryDistChannel resolves its observed data by
    its own name, so an alias would miss that state.
    """
    assert cls.share_identical_expressions is shares


def _extended_mixture_model(c_sig: float, c_bkg: float):
    spec = json.loads(json.dumps(_WS_EXTENDED_MIXTURE))
    for parameter in spec["parameter_points"][0]["parameters"]:
        if parameter["name"] == "c_sig":
            parameter["value"] = c_sig
        if parameter["name"] == "c_bkg":
            parameter["value"] = c_bkg
    spec["domains"][0]["axes"][2]["min"] = -100.0
    ws = Workspace(**spec)
    model = ws.model("A", progress=False)
    inputs = {v.name: v for v in explicit_graph_inputs([model.log_prob]) if v.name}
    fn = pytensor.function(list(inputs.values()), model.log_prob)
    return model, inputs, fn


def test_log_prob_extended_mixture_negative_coefficient_positive_density():
    """A negative coefficient with a positive total density gives the linear-sum value.

    HS3 defines the mixture as sum_i c_i f_i without restricting the sign of
    c_i (https://github.com/scipp-atlas/pyhs3/issues/348); ROOT's RooAddPdf
    accepts it too.
    """
    model, _, fn = _extended_mixture_model(c_sig=30.0, c_bkg=-0.2)
    events = [1.0, 2.0, 3.0, 4.0, 5.0]
    expected = _extended_mixture_logprob(events, mean=2.0, c_sig=30.0, c_bkg=-0.2)
    assert np.isfinite(expected)

    value = float(fn(**model.data, **model.nominal_params).item())

    assert value == pytest.approx(expected, rel=1e-10)


def test_log_prob_extended_mixture_negative_density_is_nan():
    """Where sum_i c_i f_i(x) < 0 for an event the log-likelihood is NaN."""
    model, _, fn = _extended_mixture_model(c_sig=1.0, c_bkg=-5.0)

    value = float(fn(**model.data, **model.nominal_params).item())

    assert np.isnan(value)


def test_log_prob_extended_mixture_negative_coefficient_gradient():
    """The gradient with respect to a negative coefficient matches finite differences."""
    model, inputs, _ = _extended_mixture_model(c_sig=30.0, c_bkg=-0.2)
    grad_fn = pytensor.function(
        list(inputs.values()), pytensor.grad(model.log_prob.sum(), inputs["c_bkg"])
    )
    events = [1.0, 2.0, 3.0, 4.0, 5.0]
    step = 1e-6
    expected = (
        _extended_mixture_logprob(events, mean=2.0, c_sig=30.0, c_bkg=-0.2 + step)
        - _extended_mixture_logprob(events, mean=2.0, c_sig=30.0, c_bkg=-0.2 - step)
    ) / (2 * step)

    value = float(grad_fn(**model.data, **model.nominal_params))

    assert value == pytest.approx(expected, rel=1e-6)


def test_log_prob_extended_mixture_zero_coefficient_gradient_is_finite():
    """The gradient at a coefficient of exactly zero is finite and correct.

    d/dc_b [sum_j log(c_s f_s(x_j) + c_b f_b(x_j)) - (c_s + c_b)]
        = sum_j f_b(x_j) / (c_s f_s(x_j) + c_b f_b(x_j)) - 1,
    which is finite at c_b = 0 (e.g. a spurious-signal yield whose nuisance
    parameter starts at zero).  Writing the term with log|c_b| would give
    1/c_b * 0 = NaN there.
    """
    model, inputs, _ = _extended_mixture_model(c_sig=30.0, c_bkg=0.0)
    grad_fn = pytensor.function(
        list(inputs.values()), pytensor.grad(model.log_prob.sum(), inputs["c_bkg"])
    )
    events = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    f_sig = np.exp([_truncnorm_logpdf(x, 2.0, 1.0, -10.0, 10.0) for x in events])
    f_bkg = np.exp([_truncnorm_logpdf(x, 0.0, 2.0, -10.0, 10.0) for x in events])
    expected = float(np.sum(f_bkg / (30.0 * f_sig)) - 1.0)

    value = float(grad_fn(**model.data, **model.nominal_params))

    assert np.isfinite(value)
    assert value == pytest.approx(expected, rel=1e-8)


def test_log_prob_extended_mixture_batched_and_scalar_coefficients():
    """A (M,) coefficient batch next to a scalar coefficient gives M values.

    The coefficients are stacked with a common shape among themselves, so a
    profile scan over one yield (vector) alongside a fixed scalar yield must
    evaluate every scan point exactly as the unbatched model does.
    """
    ws = Workspace(**json.loads(json.dumps(_WS_EXTENDED_MIXTURE)))
    model = ws.model("A", vectorize=["c_sig"], progress=False)
    inputs = {v.name: v for v in explicit_graph_inputs([model.log_prob]) if v.name}
    fn = pytensor.function(list(inputs.values()), model.log_prob)
    scan = np.array([10.0, 30.0, 55.0])
    events = [1.0, 2.0, 3.0, 4.0, 5.0]

    values = fn(**{**model.data, **model.nominal_params, "c_sig": scan})

    assert values.shape == (3,)
    expected = [
        _extended_mixture_logprob(events, mean=2.0, c_sig=c, c_bkg=20.0) for c in scan
    ]
    # Gaussians are normalised by 64-point Gauss-Legendre quadrature on
    # [-10, 10], accurate to ~1e-10 relative against the exact reference.
    np.testing.assert_allclose(values, expected, rtol=1e-8)


class TestLogProbBatchedShape:
    """log_prob is (M,) for M parameter points, whichever term a batched parameter enters.

    Batched non-observable parameters reach distributions as (1, M) views;
    every likelihood term must still combine into a 1-D (M,) result
    (https://github.com/scipp-atlas/pyhs3/issues/358).  With only scalar
    parameters, log_prob is 0-d.
    """

    @staticmethod
    def _evaluate(spec: dict, values: dict[str, object]) -> np.ndarray:
        ws = Workspace(**json.loads(json.dumps(spec)))
        model = ws.model("A", progress=False)
        inputs = [v for v in explicit_graph_inputs([model.log_prob]) if v.name]
        fn = pytensor.function(inputs, model.log_prob)
        return fn(**{**model.data, **model.nominal_params, **values})

    @pytest.mark.parametrize(
        ("spec", "name", "scan"),
        [
            pytest.param(_WS_DICT, "mean", [-0.5, 0.3, 1.2], id="shape"),
            pytest.param(_WS_EXTENDED_MIXTURE, "c_sig", [10.0, 30.0, 55.0], id="yield"),
            pytest.param(
                _WS_PRODUCT_CONSTRAINT,
                "alpha",
                [-1.0, 0.5, 2.0],
                id="product_constraint",
            ),
            pytest.param(_WS_AUX, "alpha", [-1.0, 0.5, 2.0], id="aux_constraint"),
        ],
    )
    def test_batched_parameter_gives_one_value_per_point(self, spec, name, scan):
        ws = Workspace(**json.loads(json.dumps(spec)))
        model = ws.model("A", vectorize=[name], progress=False)
        inputs = [v for v in explicit_graph_inputs([model.log_prob]) if v.name]
        fn = pytensor.function(inputs, model.log_prob)

        values = fn(**{**model.data, **model.nominal_params, name: np.array(scan)})

        assert model.log_prob.type.ndim == 1
        assert values.shape == (len(scan),)
        expected = [self._evaluate(spec, {name: np.float64(v)}).item() for v in scan]
        np.testing.assert_allclose(values, expected, rtol=1e-12)

    @pytest.mark.parametrize(
        "spec",
        [_WS_DICT, _WS_EXTENDED_MIXTURE, _WS_PRODUCT_CONSTRAINT, _WS_AUX],
        ids=["shape", "yield", "product_constraint", "aux_constraint"],
    )
    def test_scalar_parameters_give_a_scalar(self, spec):
        assert self._evaluate(spec, {}).shape == ()

    def test_histfactory_scalar_parameters_give_a_scalar(self):
        ws = from_hifa(
            {
                "channels": [
                    {
                        "name": "SR",
                        "samples": [
                            {
                                "name": "signal",
                                "data": [5.0, 10.0],
                                "modifiers": [
                                    {"name": "mu", "type": "normfactor", "data": None}
                                ],
                            },
                            {
                                "name": "background",
                                "data": [50.0, 60.0],
                                "modifiers": [],
                            },
                        ],
                    }
                ],
                "observations": [{"name": "SR", "data": [55.0, 70.0]}],
                "measurements": [
                    {"name": "meas", "config": {"poi": "mu", "parameters": []}}
                ],
                "version": "1.0.0",
            }
        )
        model = ws.model("meas", progress=False)

        assert model.log_prob.type.ndim == 0

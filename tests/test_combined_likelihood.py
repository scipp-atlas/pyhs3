"""
Integration tests: combined_dist, combined data and array_dist in a workspace.

A combined distribution paired with a combined data set contributes the
product over its keys of the contributions of its components, each paired
with the sub-data set of the same key, and an array distribution the product
of its components (HS3 v0.3, sections 2.1.2 and 2.4,
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md
and https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md).
"""

from __future__ import annotations

import re

import numpy as np
import pytensor
import pytest
from pytensor.graph.traversal import explicit_graph_inputs
from scipy.stats import norm, truncnorm

from pyhs3 import Workspace
from pyhs3.exceptions import WorkspaceValidationError

_AXIS_X_SR = {"name": "x_sr", "min": -10.0, "max": 10.0}
_AXIS_X_CR = {"name": "x_cr", "min": -10.0, "max": 10.0}
_SR_ENTRIES = [[0.5], [1.5], [-0.3]]
_CR_ENTRIES = [[2.0], [1.0]]


def _base() -> dict:
    """Two Gaussian channels, joined by a combined_dist and paired directly."""
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "g_sr",
                "type": "gaussian_dist",
                "x": "x_sr",
                "mean": "mu",
                "sigma": 1.0,
            },
            {
                "name": "g_cr",
                "type": "gaussian_dist",
                "x": "x_cr",
                "mean": "mu",
                "sigma": 2.0,
            },
            {
                "name": "g_vr",
                "type": "gaussian_dist",
                "x": "x_vr",
                "mean": "mu",
                "sigma": 3.0,
            },
            {
                "name": "model",
                "type": "combined_dist",
                "columns": ["channel"],
                "components": [
                    {"key": ["SR"], "dist": "g_sr"},
                    {"key": ["CR"], "dist": "g_cr"},
                    {"key": ["VR"], "dist": "g_vr"},
                ],
            },
        ],
        "data": [
            {
                "name": "data_sr",
                "type": "unbinned",
                "axes": [_AXIS_X_SR],
                "entries": _SR_ENTRIES,
            },
            {
                "name": "data_cr",
                "type": "unbinned",
                "axes": [_AXIS_X_CR],
                "entries": _CR_ENTRIES,
            },
            {
                "name": "obs",
                "type": "combined",
                "columns": ["channel"],
                "components": [
                    {"key": ["SR"], "dataset": "data_sr"},
                    {"key": ["CR"], "dataset": "data_cr"},
                ],
            },
        ],
        "domains": [
            {
                "name": "main",
                "type": "product_domain",
                "axes": [{"name": "mu", "min": -5.0, "max": 5.0}],
            },
            {
                "name": "labels",
                "type": "product_domain",
                "axes": [{"name": "channel", "categories": ["SR", "CR", "VR"]}],
            },
        ],
        "parameter_points": [
            {"name": "start", "parameters": [{"name": "mu", "value": 0.7}]}
        ],
        "likelihoods": [
            {"name": "combined", "distributions": ["model"], "data": ["obs"]},
            {
                "name": "direct",
                "distributions": ["g_sr", "g_cr"],
                "data": ["data_sr", "data_cr"],
            },
        ],
        "analyses": [
            {
                "name": "A",
                "likelihood": "combined",
                "domains": ["main"],
                "init": "start",
            }
        ],
    }


def _log_prob(
    ws: Workspace, likelihood: str, parameter_set: str | None = None
) -> float:
    """The likelihood's log_prob at the starting point of ``parameter_set``."""
    model = ws.model(likelihood=likelihood, parameter_set=parameter_set, progress=False)
    inputs = [v for v in explicit_graph_inputs([model.log_prob]) if v.name]
    fn = pytensor.function(inputs, model.log_prob)
    point = {**model.data, **model.nominal_params}
    return float(fn(**{v.name: point[v.name] for v in inputs}))


def _distribution(spec: dict, name: str) -> dict:
    return next(d for d in spec["distributions"] if d["name"] == name)


def _datum(spec: dict, name: str) -> dict:
    return next(d for d in spec["data"] if d["name"] == name)


class TestCombinedEvaluation:
    """A combined pair contributes the product of its keys' pairs."""

    def test_equals_the_directly_paired_terms(self):
        ws = Workspace(**_base())
        combined = _log_prob(ws, "combined")
        assert combined == pytest.approx(_log_prob(ws, "direct"), rel=1e-12)
        expected = sum(
            truncnorm.logpdf(x, (-10 - 0.7) / s, (10 - 0.7) / s, loc=0.7, scale=s)
            for entries, s in ((_SR_ENTRIES, 1.0), (_CR_ENTRIES, 2.0))
            for (x,) in entries
        )
        assert combined == pytest.approx(expected, rel=1e-10)

    def test_a_key_without_sub_data_set_contributes_nothing(self):
        """'A key of components without a sub-data set in the paired combined data set contributes no factor'."""
        ws = Workspace(**_base())
        model = ws.model(likelihood="combined", progress=False)
        _ = model.log_prob
        assert "g_vr" not in model.log_distributions
        assert "x_vr" not in model.parameters

    def test_the_columns_introduce_no_parameter(self):
        """'the axis declares labels only and introduces no variable or observable'."""
        ws = Workspace(**_base())
        model = ws.model("A", progress=False)
        _ = model.log_prob
        assert "channel" not in model.parameters
        assert set(model.free_params) == {"mu"}

    def test_extended_component_adds_its_own_poisson_term(self):
        """'an extended m_c contributes its own Poisson term'."""
        spec = _base()
        spec["distributions"].append(
            {
                "name": "ext_cr",
                "type": "mixture_dist",
                "summands": ["g_cr"],
                "coefficients": ["n_cr"],
                "extended": True,
            }
        )
        _distribution(spec, "model")["components"][1]["dist"] = "ext_cr"
        spec["likelihoods"][1]["distributions"] = ["g_sr", "ext_cr"]
        spec["parameter_points"][0]["parameters"].append({"name": "n_cr", "value": 4.0})
        ws = Workspace(**spec)
        combined = _log_prob(ws, "combined")
        assert combined == pytest.approx(_log_prob(ws, "direct"), rel=1e-12)
        without_yield = _log_prob(Workspace(**_base()), "combined")
        # One Poisson term for the two CR entries: 2 log(4) - 4, up to -log(2!).
        assert combined - without_yield == pytest.approx(
            2 * np.log(4.0) - 4.0, rel=1e-6, abs=1e-6
        )

    def test_zero_entries_of_an_extended_component_contribute_exp_minus_nu(self):
        """'a present unbinned sub-data set with zero entries still contributes the factor exp(-nu_c)'."""
        spec = _base()
        spec["distributions"].append(
            {
                "name": "ext_cr",
                "type": "mixture_dist",
                "summands": ["g_cr"],
                "coefficients": ["n_cr"],
                "extended": True,
            }
        )
        _distribution(spec, "model")["components"][1]["dist"] = "ext_cr"
        _datum(spec, "data_cr")["entries"] = []
        spec["parameter_points"][0]["parameters"].append({"name": "n_cr", "value": 4.0})
        sr_only = _base()
        _datum(sr_only, "obs")["components"].pop()
        expected = _log_prob(Workspace(**sr_only), "combined") - 4.0
        assert _log_prob(Workspace(**spec), "combined") == pytest.approx(
            expected, rel=1e-12
        )

    def test_nested_combined_equals_flat(self):
        """'A component may itself be a combined distribution'."""
        spec = _base()
        spec["distributions"].append(
            {
                "name": "g_b",
                "type": "gaussian_dist",
                "x": "x_b",
                "mean": "mu",
                "sigma": 0.5,
            }
        )
        spec["distributions"].append(
            {
                "name": "outer",
                "type": "combined_dist",
                "columns": ["region"],
                "components": [
                    {"key": ["A"], "dist": "model"},
                    {"key": ["B"], "dist": "g_b"},
                ],
            }
        )
        spec["data"].append(
            {
                "name": "data_b",
                "type": "unbinned",
                "axes": [{"name": "x_b", "min": -10.0, "max": 10.0}],
                "entries": [[0.1]],
            }
        )
        spec["data"].append(
            {
                "name": "outer_obs",
                "type": "combined",
                "columns": ["region"],
                "components": [
                    {"key": ["A"], "dataset": "obs"},
                    {"key": ["B"], "dataset": "data_b"},
                ],
            }
        )
        spec["domains"][1]["axes"].append({"name": "region", "categories": ["A", "B"]})
        spec["likelihoods"] += [
            {"name": "nested", "distributions": ["outer"], "data": ["outer_obs"]},
            {
                "name": "flat",
                "distributions": ["g_sr", "g_cr", "g_b"],
                "data": ["data_sr", "data_cr", "data_b"],
            },
        ]
        ws = Workspace(**spec)
        assert _log_prob(ws, "nested") == pytest.approx(
            _log_prob(ws, "flat"), rel=1e-12
        )

    def test_a_listed_combined_pair_enters_per_listing(self):
        """Union composition applies within a listed distribution, not across terms."""
        spec = _base()
        spec["likelihoods"].append(
            {
                "name": "twice",
                "distributions": ["model", "model"],
                "data": ["obs", "obs"],
            }
        )
        ws = Workspace(**spec)
        assert _log_prob(ws, "twice") == pytest.approx(
            2 * _log_prob(ws, "combined"), rel=1e-12
        )


class TestUnionComposition:
    """Identical factors of a combined distribution enter once."""

    @staticmethod
    def _same_dist_under_two_keys(cr_entries: list[list[float]]) -> dict:
        spec = _base()
        _distribution(spec, "model")["components"][1]["dist"] = "g_sr"
        spec["data"].append(
            {
                "name": "data_sr2",
                "type": "unbinned",
                "axes": [_AXIS_X_SR],
                "entries": cr_entries,
            }
        )
        _datum(spec, "obs")["components"][1]["dataset"] = "data_sr2"
        spec["likelihoods"].append(
            {"name": "sr_only", "distributions": ["g_sr"], "data": ["data_sr"]}
        )
        return spec

    def test_identical_factors_under_two_keys_enter_once(self):
        """'Identical factors ... are contained in the set once'."""
        ws = Workspace(**self._same_dist_under_two_keys(_SR_ENTRIES))
        assert _log_prob(ws, "combined") == pytest.approx(
            _log_prob(ws, "sr_only"), rel=1e-12
        )

    def test_identical_factors_need_the_same_observed_values(self):
        """'the sub-data sets with these keys must supply the same observed values'."""
        with pytest.raises(WorkspaceValidationError, match="different observed values"):
            Workspace(**self._same_dist_under_two_keys([[0.5], [1.5], [-0.2]]))

    @staticmethod
    def _same_dist_on_binned_data(cr_contents: list[float]) -> dict:
        """The channel g_bin under two keys, each paired with a histogram of x_bin."""
        spec = _base()
        spec["distributions"].append(
            {
                "name": "g_bin",
                "type": "histfactory_dist",
                "axes": [{"name": "x_bin", "min": -2.0, "max": 2.0, "nbins": 2}],
                "samples": [
                    {
                        "name": "signal",
                        "data": {"contents": [2.0, 5.0]},
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
                        ],
                    }
                ],
            }
        )
        components = _distribution(spec, "model")["components"]
        components[0]["dist"] = "g_bin"
        components[1]["dist"] = "g_bin"
        axis = {"name": "x_bin", "min": -2.0, "max": 2.0, "nbins": 2}
        spec["data"] += [
            {"name": "hist_sr", "type": "binned", "axes": [axis], "contents": [3, 4]},
            {
                "name": "hist_cr",
                "type": "binned",
                "axes": [axis],
                "contents": cr_contents,
            },
        ]
        _datum(spec, "obs")["components"] = [
            {"key": ["SR"], "dataset": "hist_sr"},
            {"key": ["CR"], "dataset": "hist_cr"},
        ]
        spec["likelihoods"].append(
            {"name": "bin_only", "distributions": ["g_bin"], "data": ["hist_sr"]}
        )
        return spec

    def test_identical_factors_on_binned_data_enter_once(self):
        """The variates of a factor paired with binned data are its axes and bin counts."""
        ws = Workspace(**self._same_dist_on_binned_data([3, 4]))
        assert _log_prob(ws, "combined") == pytest.approx(
            _log_prob(ws, "bin_only"), rel=1e-12
        )

    def test_identical_factors_on_binned_data_need_the_same_counts(self):
        with pytest.raises(WorkspaceValidationError, match="different observed values"):
            Workspace(**self._same_dist_on_binned_data([3, 5]))

    def test_structurally_identical_factors_under_different_names_enter_once(self):
        """Identity is decided by what nodes encode, not by their names."""
        spec = self._same_dist_under_two_keys(_SR_ENTRIES)
        spec["distributions"].append(
            {
                "name": "g_sr_copy",
                "type": "gaussian_dist",
                "x": "x_sr",
                "mean": "mu",
                "sigma": 1.0,
            }
        )
        _distribution(spec, "model")["components"][1]["dist"] = "g_sr_copy"
        ws = Workspace(**spec)
        assert _log_prob(ws, "combined") == pytest.approx(
            _log_prob(ws, "sr_only"), rel=1e-12
        )

    def test_factors_that_share_a_variate_must_be_identical(self):
        """'Two factors of such a set that are not identical must not share a variate'."""
        spec = self._same_dist_under_two_keys(_SR_ENTRIES)
        spec["distributions"].append(
            {
                "name": "g_sr_wide",
                "type": "gaussian_dist",
                "x": "x_sr",
                "mean": "mu",
                "sigma": 5.0,
            }
        )
        _distribution(spec, "model")["components"][1]["dist"] = "g_sr_wide"
        with pytest.raises(WorkspaceValidationError, match="share the variate 'x_sr'"):
            Workspace(**spec)

    def test_overlapping_array_distributions_enter_each_component_once(self):
        """The non-normative example of Composition of factors: shared components x2, x3 enter once."""
        axes = {
            name: {"name": name, "min": -5.0, "max": 5.0}
            for name in ("x1", "x2", "x3", "x4")
        }
        values = {"x1": 0.3, "x2": -0.4, "x3": 1.1, "x4": 0.2}

        def _array(name: str, xs: tuple[str, ...]) -> dict:
            return {
                "name": name,
                "type": "array_dist",
                "component_type": "gaussian_dist",
                "default_parameters": {"sigma": 1.0},
                "components": [{"x": x, "mean": f"m_{x}"} for x in xs],
            }

        def _unbinned(name: str, xs: tuple[str, ...]) -> dict:
            return {
                "name": name,
                "type": "unbinned",
                "axes": [axes[x] for x in xs],
                "entries": [[values[x] for x in xs]],
            }

        spec = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                _array("z_a", ("x1", "x2", "x3")),
                _array("z_b", ("x2", "x3", "x4")),
                {
                    "name": "union",
                    "type": "combined_dist",
                    "columns": ["part"],
                    "components": [
                        {"key": ["a"], "dist": "z_a"},
                        {"key": ["b"], "dist": "z_b"},
                    ],
                },
            ],
            "data": [
                _unbinned("d_a", ("x1", "x2", "x3")),
                _unbinned("d_b", ("x2", "x3", "x4")),
                {
                    "name": "obs",
                    "type": "combined",
                    "columns": ["part"],
                    "components": [
                        {"key": ["a"], "dataset": "d_a"},
                        {"key": ["b"], "dataset": "d_b"},
                    ],
                },
            ],
            "domains": [
                {
                    "name": "labels",
                    "type": "product_domain",
                    "axes": [{"name": "part", "categories": ["a", "b"]}],
                }
            ],
            "parameter_points": [
                {
                    "name": "start",
                    "parameters": [
                        {"name": f"m_{x}", "value": 0.1 * i}
                        for i, x in enumerate(values)
                    ],
                }
            ],
            "likelihoods": [{"name": "L", "distributions": ["union"], "data": ["obs"]}],
        }
        ws = Workspace(**spec)
        expected = sum(
            truncnorm.logpdf(values[x], -5 - 0.1 * i, 5 - 0.1 * i, loc=0.1 * i)
            for i, x in enumerate(values)
        )
        assert _log_prob(ws, "L") == pytest.approx(expected, rel=1e-10)

    @staticmethod
    def _deep_nesting(depth: int) -> dict:
        """Two combined distributions per level, each over both of the level below.

        At level ``k`` both keys of ``p_k`` and ``q_k`` refer to ``p_{k-1}``
        and ``q_{k-1}``, paired with the same sub-data set ``d_{k-1}``; level
        0 is the Gaussian ``g`` paired with ``d_0``. Every path ends in the
        one pair (``g``, ``d_0``), reached in ``2**depth`` ways.
        """
        spec = _base()
        names = {"p": "g_sr", "q": "g_sr"}
        data = "data_sr"
        for level in range(1, depth + 1):
            for name, other in (("p", "q"), ("q", "p")):
                spec["distributions"].append(
                    {
                        "name": f"{name}_{level}",
                        "type": "combined_dist",
                        "columns": ["half"],
                        "components": [
                            {"key": ["a"], "dist": names[name]},
                            {"key": ["b"], "dist": names[other]},
                        ],
                    }
                )
            spec["data"].append(
                {
                    "name": f"d_{level}",
                    "type": "combined",
                    "columns": ["half"],
                    "components": [
                        {"key": ["a"], "dataset": data},
                        {"key": ["b"], "dataset": data},
                    ],
                }
            )
            names = {"p": f"p_{level}", "q": f"q_{level}"}
            data = f"d_{level}"
        spec["domains"][1]["axes"].append({"name": "half", "categories": ["a", "b"]})
        spec["likelihoods"].append(
            {"name": "deep", "distributions": [names["p"]], "data": [data]}
        )
        spec["likelihoods"].append(
            {"name": "sr_only", "distributions": ["g_sr"], "data": ["data_sr"]}
        )
        return spec

    def test_expand_pairs_each_shared_factor_once(self):
        """Pairs shared by several keys are expanded and kept once."""
        ws = Workspace(**self._deep_nesting(3))
        pairs = ws.distributions["p_3"].expand(ws.data["d_3"])
        assert [(factor.name, datum.name) for factor, datum in pairs] == [
            ("g_sr", "data_sr")
        ]

    def test_deeply_shared_nesting_loads(self):
        """25 levels of shared components expand without 2**25 pairs."""
        ws = Workspace(**self._deep_nesting(25))
        assert _log_prob(ws, "deep") == pytest.approx(
            _log_prob(ws, "sr_only"), rel=1e-12
        )


def _array_spec() -> dict:
    """An array of Gaussian constraints, as a pair and as aux distributions."""
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "gauss_constraints",
                "type": "array_dist",
                "component_type": "gaussian_dist",
                "default_parameters": {"sigma": 1.0},
                "components": [
                    {"x": "nom_a", "mean": "alpha_a"},
                    {"x": "nom_b", "mean": "alpha_b", "sigma": 0.5},
                ],
            },
            {
                "name": "c_a",
                "type": "gaussian_dist",
                "x": "nom_a",
                "mean": "alpha_a",
                "sigma": 1.0,
            },
            {
                "name": "c_b",
                "type": "gaussian_dist",
                "x": "nom_b",
                "mean": "alpha_b",
                "sigma": 0.5,
            },
        ],
        "data": [
            {
                "name": "global_observables",
                "type": "unbinned",
                "axes": [
                    {"name": "nom_a", "min": -5.0, "max": 5.0},
                    {"name": "nom_b", "min": -5.0, "max": 5.0},
                ],
                "entries": [[0.2, -0.1]],
            },
            {
                "name": "obs_a",
                "type": "point",
                "value": 0.2,
                "axes": [{"name": "nom_a", "min": -5.0, "max": 5.0}],
            },
            {
                "name": "obs_b",
                "type": "point",
                "value": -0.1,
                "axes": [{"name": "nom_b", "min": -5.0, "max": 5.0}],
            },
        ],
        "parameter_points": [
            {
                "name": "start",
                "parameters": [
                    {"name": "alpha_a", "value": 0.4},
                    {"name": "alpha_b", "value": -0.3},
                ],
            },
            {
                "name": "aux_start",
                "parameters": [
                    {"name": "alpha_a", "value": 0.4},
                    {"name": "alpha_b", "value": -0.3},
                    {"name": "nom_a", "value": 0.2, "const": True},
                    {"name": "nom_b", "value": -0.1, "const": True},
                ],
            },
        ],
        "likelihoods": [
            {
                "name": "array",
                "distributions": ["gauss_constraints"],
                "data": ["global_observables"],
            },
            {
                "name": "separate",
                "distributions": ["c_a", "c_b"],
                "data": ["obs_a", "obs_b"],
            },
            {
                "name": "array_aux",
                "distributions": [],
                "data": [],
                "aux_distributions": ["gauss_constraints"],
            },
            {
                "name": "separate_aux",
                "distributions": [],
                "data": [],
                "aux_distributions": ["c_a", "c_b"],
            },
        ],
    }


class TestArrayInAProduct:
    """The factors of an array inside a product reach the variates of the product."""

    @staticmethod
    def _with_product(spec: dict) -> dict:
        """Add ``prod``, a product of the array ``arr`` over ``x_sr``."""
        spec["distributions"] += [
            {
                "name": "arr",
                "type": "array_dist",
                "component_type": "gaussian_dist",
                "default_parameters": {"sigma": 1.0},
                "components": [{"x": "x_sr", "mean": "mu"}],
            },
            {"name": "prod", "type": "product_dist", "factors": ["arr"]},
        ]
        return spec

    def test_shares_a_variate_with_another_factor(self):
        """'Two factors of such a set that are not identical must not share a variate'."""
        spec = self._with_product(
            TestUnionComposition._same_dist_under_two_keys(_SR_ENTRIES)
        )
        _distribution(spec, "model")["components"][0]["dist"] = "prod"
        with pytest.raises(WorkspaceValidationError, match="share the variate 'x_sr'"):
            Workspace(**spec)

    def test_as_aux_distribution_refers_to_the_data(self):
        """The names of an aux distribution take no values from the data (section 2.4)."""
        spec = self._with_product(_base())
        spec["likelihoods"][1]["aux_distributions"] = ["prod"]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"'direct'.*aux distribution 'prod'.*'x_sr'.*data",
        ):
            Workspace(**spec)


class TestArrayEvaluation:
    """An array distribution is the product of its components."""

    def test_paired_with_unbinned_data_equals_the_product_of_its_components(self):
        ws = Workspace(**_array_spec())
        array = _log_prob(ws, "array")
        assert array == pytest.approx(_log_prob(ws, "separate"), rel=1e-12)
        expected = truncnorm.logpdf(0.2, -5 - 0.4, 5 - 0.4, loc=0.4) + truncnorm.logpdf(
            -0.1, (-5 + 0.3) / 0.5, (5 + 0.3) / 0.5, loc=-0.3, scale=0.5
        )
        assert array == pytest.approx(expected, rel=1e-10)

    def test_as_aux_distribution_equals_the_product_of_its_components(self):
        ws = Workspace(**_array_spec())
        array = _log_prob(ws, "array_aux", parameter_set="aux_start")
        assert array == pytest.approx(
            _log_prob(ws, "separate_aux", parameter_set="aux_start"), rel=1e-12
        )
        # Aux distributions are normalized over the natural support.
        expected = norm.logpdf(0.2, loc=0.4) + norm.logpdf(-0.1, loc=-0.3, scale=0.5)
        assert array == pytest.approx(expected, rel=1e-10)

    def test_each_component_is_a_constraint_term_with_its_own_auxdata(self):
        ws = Workspace(**_array_spec())
        model = ws.model(
            likelihood="array_aux", parameter_set="aux_start", progress=False
        )
        assert model.auxdata == {
            "gauss_constraints[nom_a]": pytest.approx(0.2),
            "gauss_constraints[nom_b]": pytest.approx(-0.1),
        }

    def test_in_a_combined_distribution(self):
        spec = _array_spec()
        spec["distributions"].append(
            {
                "name": "combined_model",
                "type": "combined_dist",
                "columns": ["kind"],
                "components": [{"key": ["aux"], "dist": "gauss_constraints"}],
            }
        )
        spec["data"].append(
            {
                "name": "obs",
                "type": "combined",
                "columns": ["kind"],
                "components": [{"key": ["aux"], "dataset": "global_observables"}],
            }
        )
        spec["domains"] = [
            {
                "name": "labels",
                "type": "product_domain",
                "axes": [{"name": "kind", "categories": ["aux"]}],
            }
        ]
        spec["likelihoods"].append(
            {"name": "combined", "distributions": ["combined_model"], "data": ["obs"]}
        )
        ws = Workspace(**spec)
        assert _log_prob(ws, "combined") == pytest.approx(
            _log_prob(ws, "separate"), rel=1e-12
        )

    def test_model_without_likelihood_builds_combined_and_array_nodes(self):
        """Every distribution has a density of its own, built in a model without a likelihood."""
        spec = _base()
        spec["distributions"] += _array_spec()["distributions"]
        # The means of the array factors are parameters a model must define.
        spec["parameter_points"][0]["parameters"] += _array_spec()["parameter_points"][
            0
        ]["parameters"]
        spec["likelihoods"] = [spec["likelihoods"][0]]
        spec["analyses"] = []
        ws = Workspace(**spec)
        model = ws.model(domain="main", progress=False)
        # x_sr and x_cr are observables of the likelihood's data, shape (1,).
        point = {"mu": 0.7, "x_sr": [0.5], "x_cr": [2.0], "x_vr": 1.0}
        combined = model.logpdf_unsafe("model", **point)
        components = sum(
            model.logpdf_unsafe(name, **point) for name in ("g_sr", "g_cr", "g_vr")
        )
        np.testing.assert_allclose(combined, components, rtol=1e-12)
        point = {"alpha_a": 0.4, "alpha_b": -0.3, "nom_a": 0.2, "nom_b": -0.1}
        array = model.logpdf_unsafe("gauss_constraints", **point)
        factors = model.logpdf_unsafe("c_a", **point) + model.logpdf_unsafe(
            "c_b", **point
        )
        np.testing.assert_allclose(array, factors, rtol=1e-12)


def _rejects(spec: dict, match: str) -> None:
    with pytest.raises(WorkspaceValidationError, match=match):
        Workspace(**spec)


class TestSelectionKeys:
    """Columns are categorical axes of the domains (HS3 v0.3, section 2.5)."""

    def test_rejects_a_column_no_domain_declares(self):
        spec = _base()
        spec["domains"].pop()
        _rejects(
            spec,
            re.escape(
                "distributions['model'] (combined_dist): the column 'channel' is "
                "declared by no categorical axis"
            ),
        )

    def test_rejects_a_column_of_combined_data_no_domain_declares(self):
        spec = _base()
        _datum(spec, "obs")["columns"] = ["region"]
        _rejects(
            spec,
            re.escape("data['obs'] (combined): the column 'region' is declared by no"),
        )

    def test_rejects_a_label_outside_the_categories(self):
        spec = _base()
        _datum(spec, "obs")["components"][1]["key"] = ["XR"]
        _rejects(
            spec,
            re.escape("data['obs'] (combined): in the key ['XR'], 'XR' is not one of"),
        )

    def test_rejects_domains_that_disagree_on_the_categories(self):
        spec = _base()
        spec["domains"].append(
            {
                "name": "more_labels",
                "type": "product_domain",
                "axes": [{"name": "channel", "categories": ["SR", "CR"]}],
            }
        )
        _rejects(
            spec,
            re.escape(
                "domains['more_labels'] (product_domain): declares the categorical "
                "axis 'channel' with categories other than domains["
            ),
        )

    def test_rejects_an_unknown_component_distribution(self):
        spec = _base()
        _distribution(spec, "model")["components"][2]["dist"] = "missing"
        _rejects(
            spec,
            re.escape(
                "distributions['model'] (combined_dist): references unknown "
                "distribution 'missing'"
            ),
        )

    def test_rejects_an_unknown_sub_data_set(self):
        spec = _base()
        _datum(spec, "obs")["components"][1]["dataset"] = "missing"
        _rejects(
            spec,
            re.escape("data['obs'] (combined): references unknown data 'missing'"),
        )


class TestPairing:
    """A combined_dist pairs with combined data, key by key."""

    def test_rejects_combined_dist_paired_with_other_data(self):
        spec = _base()
        spec["likelihoods"][0]["data"] = ["data_sr"]
        _rejects(
            spec,
            "combined_dist 'model' must be paired with combined data, not 'data_sr'",
        )

    def test_rejects_combined_dist_paired_with_an_in_line_number(self):
        spec = _base()
        spec["likelihoods"][0]["data"] = [1.5]
        _rejects(
            spec, "combined_dist 'model' must be paired with combined data, not 1.5"
        )

    def test_rejects_combined_data_paired_with_another_distribution(self):
        spec = _base()
        spec["likelihoods"][1]["data"] = ["obs", "data_cr"]
        _rejects(
            spec, "combined data 'obs' is paired with 'g_sr', which is no combined_dist"
        )

    def test_rejects_different_columns(self):
        """'columns must equal the columns of the paired combined data set, in the same order'."""
        spec = _base()
        spec["domains"][1]["axes"].append({"name": "kind", "categories": ["physics"]})
        _distribution(spec, "model")["columns"] = ["channel", "kind"]
        for component in _distribution(spec, "model")["components"]:
            component["key"].append("physics")
        _datum(spec, "obs")["columns"] = ["kind", "channel"]
        for component in _datum(spec, "obs")["components"]:
            component["key"].insert(0, "physics")
        _rejects(spec, r"columns \['channel', 'kind'\] of combined_dist 'model'")

    def test_rejects_a_key_with_no_component(self):
        """'The paired combined data set must not list a key that has no entry in components'."""
        spec = _base()
        _distribution(spec, "model")["components"].pop(1)
        _rejects(
            spec,
            r"lists the key \['CR'\], which has no entry in the components of combined_dist 'model'",
        )

    def test_rejects_a_nested_combined_dist_paired_with_other_data(self):
        """'the sub-data set with its key must be a combined data set'."""
        spec = _base()
        spec["distributions"].append(
            {
                "name": "outer",
                "type": "combined_dist",
                "columns": ["channel"],
                "components": [{"key": ["SR"], "dist": "model"}],
            }
        )
        spec["data"].append(
            {
                "name": "outer_obs",
                "type": "combined",
                "columns": ["channel"],
                "components": [{"key": ["SR"], "dataset": "data_sr"}],
            }
        )
        spec["likelihoods"].append(
            {"name": "nested", "distributions": ["outer"], "data": ["outer_obs"]}
        )
        _rejects(
            spec,
            "combined_dist 'model' must be paired with combined data, not 'data_sr'",
        )

    def test_rejects_combined_dist_as_aux_distribution(self):
        spec = _base()
        spec["likelihoods"][1]["aux_distributions"] = ["model"]
        _rejects(
            spec,
            re.escape(
                "distributions['model'] (combined_dist) is listed in aux_distributions"
            ),
        )

    def test_pure_model_may_list_a_combined_dist(self):
        spec = _base()
        spec["likelihoods"].append(
            {"name": "pure", "distributions": ["model"], "data": None}
        )
        ws = Workspace(**spec)
        assert ws.likelihoods["pure"].data is None


class TestArrayParameters:
    """'The parameters must not depend, directly or through functions, on any observable x_k of the same Array distribution'."""

    def test_rejects_a_parameter_that_is_another_component_observable(self):
        spec = _array_spec()
        _distribution(spec, "gauss_constraints")["components"][1]["mean"] = "nom_a"
        _rejects(
            spec, "array_dist 'gauss_constraints': component 'nom_b' depends on 'nom_a'"
        )

    def test_rejects_a_parameter_that_is_its_own_observable(self):
        spec = _array_spec()
        _distribution(spec, "gauss_constraints")["components"][0]["mean"] = "nom_a"
        _rejects(
            spec, "array_dist 'gauss_constraints': component 'nom_a' depends on 'nom_a'"
        )

    def test_rejects_a_parameter_that_depends_on_an_observable_through_a_function(self):
        spec = _array_spec()
        spec["functions"] = [
            {"name": "shifted", "type": "sum", "summands": ["alpha_b", "nom_a"]}
        ]
        _distribution(spec, "gauss_constraints")["default_parameters"]["sigma"] = (
            "shifted"
        )
        _rejects(spec, "component 'nom_a' depends on 'nom_a'")

    def test_rejects_a_default_list_parameter_on_an_observable(self):
        spec = _array_spec()
        array = _distribution(spec, "gauss_constraints")
        array["component_type"] = "polynomial_dist"
        array["default_parameters"] = {"coefficients": [1.0, "nom_b"]}
        array["components"] = [{"x": "nom_a"}, {"x": "nom_b"}]
        _rejects(spec, "component 'nom_a' depends on 'nom_b'")


class TestGlobalNamespace:
    """Combined data, combined and array distributions define names; factors do not.

    HS3 v0.3, Global namespace
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/1_introduction.md).
    """

    def test_combined_data_name_is_in_the_namespace(self):
        spec = _base()
        _datum(spec, "obs")["name"] = "model"
        spec["likelihoods"][0]["data"] = ["model"]
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "'model' is defined 2 times: as distributions['model'] "
                "(combined_dist) and as data['model'] (combined)"
            ),
        ):
            Workspace(**spec)

    def test_array_dist_name_is_in_the_namespace(self):
        spec = _array_spec()
        spec["parameter_points"][0]["name"] = "gauss_constraints"
        with pytest.raises(
            WorkspaceValidationError,
            match="'gauss_constraints' is defined 2 times: as distribution",
        ):
            Workspace(**spec)

    def test_factor_names_are_not_in_the_namespace(self):
        """A factor is named {array}[{x}], which is no identifier and no document name."""
        ws = Workspace(**_array_spec())
        array = ws.distributions["gauss_constraints"]
        assert [factor.name for factor in array.factors] == [
            "gauss_constraints[nom_a]",
            "gauss_constraints[nom_b]",
        ]
        assert "gauss_constraints[nom_a]" not in ws.distributions

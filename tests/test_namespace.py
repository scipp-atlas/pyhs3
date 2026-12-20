"""
Unit tests for the HS3 v0.3 global namespace, identifier and reserved-name rules.

HS3 v0.3, sections "Global namespace" and "Identifiers":
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/1_introduction.md
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from pyhs3 import Workspace
from pyhs3.generic_parse import RESERVED_NAMES


def _workspace(**overrides: Any) -> dict[str, Any]:
    """A small valid workspace whose top-level objects all have distinct names."""
    spec: dict[str, Any] = {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "model",
                "type": "gaussian_dist",
                "x": "x",
                "mean": "mu_shift",
                "sigma": 1.0,
            }
        ],
        "functions": [{"name": "mu_shift", "type": "sum", "summands": ["mu", 1.0]}],
        "data": [
            {
                "name": "obs",
                "type": "point",
                "value": 0.5,
                "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
            }
        ],
        "likelihoods": [{"name": "lh", "distributions": ["model"], "data": ["obs"]}],
        "domains": [
            {
                "name": "dom",
                "type": "product_domain",
                "axes": [
                    {"name": "mu", "min": -1.0, "max": 1.0},
                    {"name": "x", "min": -5.0, "max": 5.0},
                ],
            }
        ],
        "parameter_points": [
            {"name": "init", "parameters": [{"name": "mu", "value": 0.0}]}
        ],
        "analyses": [
            {"name": "ana", "likelihood": "lh", "domains": ["dom"], "init": "init"}
        ],
    }
    spec.update(overrides)
    return spec


class TestIdentifiers:
    """Names referable from generic expressions are identifiers."""

    @pytest.mark.parametrize("name", ["a.b", "1x", "mu-1", "m yy", "µ", ""])
    def test_distribution_name(self, name):
        """A distribution name must be an identifier."""
        spec = _workspace()
        spec["distributions"].append(
            {"name": name, "type": "gaussian_dist", "x": "x", "mean": 0.0, "sigma": 1.0}
        )
        with pytest.raises(ValidationError, match="is not an identifier"):
            Workspace(**spec)

    def test_function_name(self):
        """A function name must be an identifier."""
        spec = _workspace()
        spec["functions"].append({"name": "f.1", "type": "sum", "summands": ["mu"]})
        with pytest.raises(ValidationError, match=r"'f\.1' is not an identifier"):
            Workspace(**spec)

    @pytest.mark.parametrize("axis", [{"min": 0.0, "max": 1.0}, {"value": 1.0}])
    def test_domain_axis_name(self, axis):
        """A domain axis lists a parameter or variable, whose name is an identifier."""
        spec = _workspace()
        spec["domains"][0]["axes"].append({"name": "alpha-JES", **axis})
        with pytest.raises(ValidationError, match="'alpha-JES' is not an identifier"):
            Workspace(**spec)

    def test_names_not_referable_from_expressions(self):
        """Data, likelihoods, domains, parameter points and analyses are not restricted."""
        spec = _workspace()
        spec["data"][0]["name"] = "obs data"
        spec["likelihoods"][0]["name"] = "lh.1"
        spec["likelihoods"][0]["data"] = ["obs data"]
        spec["domains"][0]["name"] = "dom-1"
        spec["domains"][0]["axes"].append({"name": "region set", "categories": ["SR"]})
        spec["parameter_points"][0]["name"] = "init/0"
        spec["analyses"][0].update(
            {
                "name": "ana 1",
                "likelihood": "lh.1",
                "domains": ["dom-1"],
                "init": "init/0",
            }
        )
        Workspace(**spec)


class TestReservedNames:
    """Names the expression grammar reserves cannot name a referable object."""

    def test_reserved_names(self):
        """The constants, ``ifelse`` and the functions of the grammar are reserved."""
        assert {
            "PI",
            "EULER",
            "TRUE",
            "FALSE",
            "ifelse",
            "exp",
            "log",
            "sqrt",
            "abs",
            "floor",
            "ceil",
            "pow",
            "min",
            "max",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "erf",
        } == RESERVED_NAMES

    @pytest.mark.parametrize("name", sorted(RESERVED_NAMES))
    def test_distribution(self, name):
        """A distribution may not take a reserved name."""
        spec = _workspace()
        spec["distributions"].append(
            {"name": name, "type": "gaussian_dist", "x": "x", "mean": 0.0, "sigma": 1.0}
        )
        with pytest.raises(ValidationError, match=f"'{name}' is reserved"):
            Workspace(**spec)

    @pytest.mark.parametrize("name", ["PI", "exp"])
    def test_function(self, name):
        """A function may not take a reserved name."""
        spec = _workspace()
        spec["functions"].append({"name": name, "type": "sum", "summands": ["mu"]})
        with pytest.raises(ValidationError, match=f"'{name}' is reserved"):
            Workspace(**spec)

    @pytest.mark.parametrize("name", ["EULER", "max"])
    def test_domain_axis(self, name):
        """A parameter listed in a domain may not take a reserved name."""
        spec = _workspace()
        spec["domains"][0]["axes"].append({"name": name, "min": 0.0, "max": 1.0})
        with pytest.raises(ValidationError, match=f"'{name}' is reserved"):
            Workspace(**spec)

    @pytest.mark.parametrize("name", ["pi", "e", "Exp", "true"])
    def test_lookalikes_are_not_reserved(self, name):
        """Only the exact spellings of the grammar are reserved."""
        spec = _workspace()
        spec["domains"][0]["axes"].append({"name": name, "min": 0.0, "max": 1.0})
        Workspace(**spec)

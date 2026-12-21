"""Checks an analysis must pass when its model is built, not when the workspace loads.

A workspace can hold several analyses with different configurations, so these
are checked only for the analysis a model is built from: every parameter of
interest is a parameter of the analysis's likelihood.
"""

from __future__ import annotations

from typing import Any

import pytest

from pyhs3 import Workspace
from pyhs3.exceptions import UnknownParameterOfInterestError


def _histfactory_workspace(
    modifier: dict[str, Any],
    *,
    errors: list[float],
    points: list[dict[str, Any]],
    parameters_of_interest: list[str] | None = None,
) -> Workspace:
    """One two-bin channel with a ``mu`` normfactor and ``modifier`` on its sample."""
    gammas = modifier.get("parameters", [])
    axis = {"name": "obs_x_c", "min": 0.0, "max": 2.0, "nbins": 2}
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            {
                "type": "histfactory_dist",
                "name": "model_c",
                "axes": [axis],
                "samples": [
                    {
                        "name": "s",
                        "data": {"contents": [10.0, 20.0], "errors": errors},
                        "modifiers": [
                            {
                                "type": "normfactor",
                                "name": "mu",
                                "parameters": ["mu"],
                            },
                            modifier,
                        ],
                    }
                ],
            }
        ],
        data=[
            {
                "type": "binned",
                "name": "obsData_c",
                "axes": [axis],
                "contents": [11.0, 19.0],
            }
        ],
        likelihoods=[
            {"name": "L", "distributions": ["model_c"], "data": ["obsData_c"]}
        ],
        domains=[
            {
                "name": "D",
                "type": "product_domain",
                "axes": [
                    {"name": name, "min": 0.0, "max": 10.0} for name in ["mu", *gammas]
                ],
            }
        ],
        parameter_points=[{"name": "init", "parameters": points}],
        analyses=[
            {
                "name": "A",
                "likelihood": "L",
                "domains": ["D"],
                "init": "init",
                "parameters_of_interest": parameters_of_interest or ["mu"],
            }
        ],
    )


def _points(*, gamma_1_const: bool) -> list[dict[str, Any]]:
    return [
        {"name": "mu", "value": 1.0},
        {"name": "gamma_0", "value": 1.0},
        {"name": "gamma_1", "value": 1.0, "const": gamma_1_const},
    ]


SHAPEFACTOR = {
    "type": "shapefactor",
    "name": "shapefactor",
    "parameters": ["gamma_0", "gamma_1"],
}


class TestParametersOfInterest:
    def test_unknown_poi_loads_but_raises_at_model_build(self):
        """A POI the likelihood does not use only fails for the analysis built."""
        ws = _histfactory_workspace(
            SHAPEFACTOR,
            errors=[0.0, 0.0],
            points=_points(gamma_1_const=True),
            parameters_of_interest=["mu_SIG"],
        )
        with pytest.raises(UnknownParameterOfInterestError, match="mu_SIG") as excinfo:
            ws.model(ws.analyses["A"], progress=False)
        assert excinfo.value.parameters == ["mu_SIG"]

    def test_const_poi_is_accepted(self):
        """A POI held const in the parameter point is still a parameter of the model."""
        points = [
            {**p, "const": True} if p["name"] == "mu" else p
            for p in _points(gamma_1_const=True)
        ]
        ws = _histfactory_workspace(SHAPEFACTOR, errors=[0.0, 0.0], points=points)
        model = ws.model(ws.analyses["A"], progress=False)
        assert model.context.parameters_of_interest == ("mu",)

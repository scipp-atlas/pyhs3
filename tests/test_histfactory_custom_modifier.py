"""A ``custom`` modifier in a workspace, scaling a sample by a function's value.

HS3 v0.3 (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md):
"A ``custom`` modifier is a multiplicative modifier that scales the sample
with the value of an arbitrary function f defined in the top-level component
``functions``. The ``name`` of the modifier is the name of f. If f depends on
the observables, it acts as a shape factor, otherwise as a normalization
factor."
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from pyhs3 import Workspace
from pyhs3.hifa import to_hifa

CODE4 = {"type": "mult", "in": "poly6", "out": "exp"}

#: Signal scaled by mu_ggF * mu_VBF through a custom modifier, background
#: scaled by a normsys, so that the custom factor meets the kernel's other
#: sample factors.
CHANNEL = {
    "name": "SR",
    "type": "histfactory_dist",
    "axes": [{"name": "x_SR", "min": 0.0, "max": 2.0, "nbins": 2}],
    "default_interpolation": CODE4,
    "samples": [
        {
            "name": "signal",
            "data": {"contents": [5.0, 10.0]},
            "modifiers": [{"name": "mu_signal", "type": "custom"}],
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
                }
            ],
        },
    ],
}

MU_SIGNAL = {"name": "mu_signal", "type": "product", "factors": ["mu_ggF", "mu_VBF"]}

OBSERVED = [61.0, 75.0]
VALUES = {"mu_ggF": 1.2, "mu_VBF": 0.8, "alpha": 0.0}


def _workspace(function=MU_SIGNAL) -> Workspace:
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[CHANNEL],
        functions=[function],
        data=[
            {
                "name": "obs_SR",
                "type": "binned",
                "axes": CHANNEL["axes"],
                "contents": OBSERVED,
            }
        ],
        likelihoods=[{"name": "L", "distributions": ["SR"], "data": ["obs_SR"]}],
        analyses=[
            {
                "name": "fit",
                "likelihood": "L",
                "parameters_of_interest": ["mu_ggF"],
                "domains": ["dom"],
            }
        ],
        parameter_points=[
            {
                "name": "pp",
                "parameters": [{"name": k, "value": v} for k, v in VALUES.items()],
            }
        ],
        domains=[
            {
                "name": "dom",
                "type": "product_domain",
                "axes": [
                    {"name": "mu_ggF", "min": 0.0, "max": 10.0},
                    {"name": "mu_VBF", "min": 0.0, "max": 10.0},
                    {"name": "alpha", "min": -5.0, "max": 5.0},
                ],
            }
        ],
    )


class TestCustomModifierInWorkspace:
    """The custom modifier's function scales its sample in the expected yields."""

    def test_expected_yields(self):
        model = _workspace().model(domain="dom", parameter_set="pp", progress=False)
        expected = model.expected_data(**{k: np.array(v) for k, v in VALUES.items()})
        mu = VALUES["mu_ggF"] * VALUES["mu_VBF"]
        # (B,) = (2,): signal scaled by mu, background at its nominal.
        np.testing.assert_allclose(
            expected["SR"], [5.0 * mu + 50.0, 10.0 * mu + 60.0], rtol=1e-14
        )

    def test_function_parameters_are_model_parameters(self):
        model = _workspace().model(domain="dom", parameter_set="pp", progress=False)
        assert {"mu_ggF", "mu_VBF", "alpha"} <= set(model.parameters)

    def test_log_density_matches_poisson(self):
        model = _workspace().model(domain="dom", parameter_set="pp", progress=False)
        mu = VALUES["mu_ggF"] * VALUES["mu_VBF"]
        rates = np.array([5.0 * mu + 50.0, 10.0 * mu + 60.0])
        result = model.logpdf(
            "SR",
            SR_observed=np.array(OBSERVED),
            **{k: np.array(v) for k, v in VALUES.items()},
        )
        assert float(np.sum(result)) == pytest.approx(
            poisson.logpmf(OBSERVED, rates).sum(), rel=1e-12
        )

    def test_function_of_the_observable_is_rejected(self):
        """The shape-factor case: a function of the channel's observable."""
        function = {
            "name": "mu_signal",
            "type": "generic",
            "expression": "mu_ggF * x_SR",
        }
        with pytest.raises(NotImplementedError, match=r"mu_signal.*observable"):
            _workspace(function).model(domain="dom", parameter_set="pp", progress=False)

    def test_pyhf_has_no_custom_modifier(self):
        with pytest.raises(ValueError, match="custom modifier 'mu_signal'"):
            to_hifa(_workspace(), likelihood="L")

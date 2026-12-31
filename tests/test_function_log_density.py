"""
Unit tests for the analytic log density of functions used as densities.

A function such as ``gauss_model_function`` can stand in for a density, e.g. as
a summand of a ``mixture_model`` or ``mixture_dist``. The model builder
registers the function's analytic log density next to its probability-space
value, so that composites reading ``Context.log_density`` stay finite in the
tail, where the probability-space value underflows to 0.
See https://github.com/scipp-atlas/pyhs3/issues/561.
"""

from __future__ import annotations

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from scipy import stats

from pyhs3 import Workspace
from pyhs3.functions import (
    BatchableFunction,
    GaussModelFunction,
    InterpolationFunction,
    TruthModelFunction,
)
from pyhs3.networks import build_dependency_graph, plan_families
from pyhs3.parameter_points import ParameterSet

T_MIN, T_MAX = -10.0, 10.0

GAUSS_1 = {
    "name": "gm1",
    "type": "gauss_model_function",
    "x": "dt",
    "mean": "bias1",
    "sigma": "sigma1",
}
GAUSS_2 = {
    "name": "gm2",
    "type": "gauss_model_function",
    "x": "dt",
    "mean": "bias2",
    "sigma": "sigma2",
}
MIXTURE_MODEL = {
    "name": "mix",
    "type": "mixture_model",
    "summands": ["gm1", "gm2"],
    "coefficients": ["gm1frac"],
    "extended": False,
}
MIXTURE_DIST = {**MIXTURE_MODEL, "type": "mixture_dist"}

#: Narrow Gaussians far from the point evaluated, so that both summands
#: underflow to 0 in probability space.
TAIL_PARS = {"bias1": 0.0, "sigma1": 0.05, "bias2": 0.0, "sigma2": 0.1, "gm1frac": 0.5}
TAIL_DT = -9.5
#: log(0.5 N(-9.5 | 0, 0.05) + 0.5 N(-9.5 | 0, 0.1)), from the closed form.
TAIL_LOG_DENSITY = -4511.80950062077


class BatchableGaussModelFunction(GaussModelFunction, BatchableFunction):
    """A ``gauss_model_function`` the model builder batches as a family."""

    @classmethod
    def batch_expressions(cls, members, context, _functions):
        return {m.name: m.expression(context) for m in members}


def _workspace(distributions: list[dict], functions: list) -> Workspace:
    """A workspace with ``dt`` on [-10, 10] as the observable of every pdf."""
    likelihoods = [
        {"name": f"L_{d['name']}", "distributions": [d["name"]], "data": ["d"]}
        for d in distributions
    ]
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=distributions,
        functions=functions,
        data=[
            {
                "name": "d",
                "type": "unbinned",
                "axes": [{"name": "dt", "min": T_MIN, "max": T_MAX}],
                "entries": [[0.5]],
            }
        ],
        likelihoods=likelihoods,
        parameter_points=[
            {
                "name": "default_values",
                "parameters": [{"name": k, "value": v} for k, v in TAIL_PARS.items()],
            }
        ],
        domains=[
            {
                "name": "default_domain",
                "type": "product_domain",
                "axes": [
                    {"name": "dt", "min": T_MIN, "max": T_MAX},
                    {"name": "bias1", "min": -2.0, "max": 2.0},
                    {"name": "sigma1", "min": 0.01, "max": 5.0},
                    {"name": "bias2", "min": -2.0, "max": 2.0},
                    {"name": "sigma2", "min": 0.01, "max": 10.0},
                    {"name": "gm1frac", "min": 0.0, "max": 1.0},
                ],
            }
        ],
    )


def _model(distribution: dict, functions: list):
    ws = _workspace([distribution], functions)
    return ws.model(
        likelihood=f"L_{distribution['name']}", progress=False, mode="FAST_COMPILE"
    )


def _mixture_log_density(dt, pars):
    """log(f N(dt | bias1, sigma1) + (1 - f) N(dt | bias2, sigma2)) by SciPy."""
    frac = pars["gm1frac"]
    return np.logaddexp(
        np.log(frac) + stats.norm.logpdf(dt, pars["bias1"], pars["sigma1"]),
        np.log(1 - frac) + stats.norm.logpdf(dt, pars["bias2"], pars["sigma2"]),
    )


class TestFunctionLogDensityHook:
    """The hook is absent by default and analytic for the Gaussian resolution model."""

    def test_default_is_none(self):
        truth = TruthModelFunction(name="tm", x="dt")
        assert truth.log_density_expression({"dt": pt.dvector("dt")}) is None

    def test_default_is_none_for_a_non_density(self):
        interp = InterpolationFunction(
            name="f",
            high=["hi"],
            low=["lo"],
            nom="nom",
            interpolations=[{"type": "add", "in": "poly1", "out": None}],
            positiveDefinite=False,
            vars=["alpha"],
        )
        assert interp.log_density_expression({}) is None

    def test_gauss_model_log_density_matches_scipy(self):
        function = GaussModelFunction(**GAUSS_1)
        dt = pt.dvector("dt")
        mean = pt.dscalar("bias1")
        sigma = pt.dscalar("sigma1")
        log_expr = function.log_density_expression(
            {"dt": dt, "bias1": mean, "sigma1": sigma}
        )
        values = pytensor.function([dt, mean, sigma], log_expr)
        # -9.5 is 190 sigma from the mean: exp() of it underflows to 0.
        xs = np.array([-9.5, -3.0, -0.2, 0.0, 1.5, 4.0])
        np.testing.assert_allclose(
            values(xs, 0.3, 0.05), stats.norm.logpdf(xs, 0.3, 0.05), rtol=1e-14
        )


class TestMixtureOfFunctionsInTheTail:
    """Mixtures of Gaussian resolution functions stay finite where both underflow."""

    @pytest.mark.parametrize("mixture", [MIXTURE_MODEL, MIXTURE_DIST])
    def test_tail_log_density_is_exact(self, mixture):
        model = _model(mixture, [GAUSS_1, GAUSS_2])
        value = model.logpdf_unsafe("mix", dt=np.array([TAIL_DT]), **TAIL_PARS).item()
        assert value == pytest.approx(TAIL_LOG_DENSITY, rel=1e-12)
        assert value == pytest.approx(_mixture_log_density(TAIL_DT, TAIL_PARS))

    @pytest.mark.parametrize("mixture", [MIXTURE_MODEL, MIXTURE_DIST])
    def test_values_away_from_the_tail_are_unchanged(self, mixture):
        model = _model(mixture, [GAUSS_1, GAUSS_2])
        pars = {**TAIL_PARS, "bias1": 0.3, "sigma1": 1.0, "sigma2": 5.0}
        xs = np.array([-8.0, -1.0, 0.0, 2.5, 9.0])
        log_values = model.logpdf_unsafe("mix", dt=xs, **pars).ravel()
        values = model.pdf_unsafe("mix", dt=xs, **pars).ravel()
        np.testing.assert_allclose(log_values, _mixture_log_density(xs, pars))
        np.testing.assert_allclose(np.log(values), log_values, rtol=1e-12)

    def test_density_function_dist_of_a_gauss_model_function(self):
        """``density_function_dist`` reads the function's log density as well."""
        dist = {"name": "dens", "type": "density_function_dist", "function": "gm2"}
        model = _model(dist, [GAUSS_2])
        values = model.logpdf_unsafe(
            "dens", dt=np.array([TAIL_DT, 0.0]), bias2=0.0, sigma2=0.1
        ).ravel()
        assert np.isfinite(values).all()
        # The normalization over dt on [-10, 10] cancels in the difference.
        expected = stats.norm.logpdf(TAIL_DT, 0.0, 0.1) - stats.norm.logpdf(
            0.0, 0.0, 0.1
        )
        assert values[0] - values[1] == pytest.approx(expected, rel=1e-12)


class TestFunctionFamilyLogDensity:
    """Functions batched as one family register the same log density as on their own."""

    def test_family_matches_the_per_entry_path(self):
        batched = [
            BatchableGaussModelFunction(**GAUSS_1),
            BatchableGaussModelFunction(**GAUSS_2),
        ]
        ws = _workspace([MIXTURE_DIST], batched)
        graph, _ = build_dependency_graph(
            ParameterSet(name="p", parameters=[]), ws.functions, ws.distributions
        )
        families = plan_families(graph, [*ws.functions, *ws.distributions], ["mix"])
        assert [sorted(f.members) for f in families] == [["gm1", "gm2"]]

        family_model = ws.model(likelihood="L_mix", progress=False, mode="FAST_COMPILE")
        per_entry_model = _model(MIXTURE_DIST, [GAUSS_1, GAUSS_2])
        xs = np.array([TAIL_DT, -1.0, 0.0, 2.5])
        family = family_model.logpdf_unsafe("mix", dt=xs, **TAIL_PARS).ravel()
        per_entry = per_entry_model.logpdf_unsafe("mix", dt=xs, **TAIL_PARS).ravel()
        np.testing.assert_allclose(family, per_entry, rtol=1e-12)
        assert family[0] == pytest.approx(TAIL_LOG_DENSITY, rel=1e-12)

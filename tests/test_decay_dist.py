"""
Unit tests for ``decay_dist`` and its resolution models (HS3 v0.3, provisional).

``decay_dist`` is the decay basis (single-sided, double-sided or flipped
exponential) convolved with a resolution model, ``gauss_model_function`` or
``truth_model_function``. See
https://hep-statistics-serialization-standard.github.io/chapters/2.1.1_fundamental_distributions/#decay-distribution
and https://hep-statistics-serialization-standard.github.io/chapters/2.2_functions/#gaussian-resolution-model.
"""

from __future__ import annotations

import numpy as np
import pytensor
import pytest
from scipy import integrate, special, stats

from pyhs3 import Workspace
from pyhs3.base import DecayType
from pyhs3.distributions import DecayDist
from pyhs3.exceptions import WorkspaceValidationError
from pyhs3.functions import GaussModelFunction, TruthModelFunction

T_MIN, T_MAX = -10.0, 10.0

GAUSS_MODEL = {
    "name": "gm1",
    "type": "gauss_model_function",
    "x": "dt",
    "mean": "bias1",
    "sigma": "sigma1",
}
TRUTH_MODEL = {"name": "tm", "type": "truth_model_function", "x": "dt"}


def _decay(resolution: str, decay_type: int, name: str = "decay") -> dict:
    return {
        "name": name,
        "type": "decay_dist",
        "t": "dt",
        "tau": "tau",
        "resolutionModel": resolution,
        "decayType": decay_type,
    }


def _workspace(distributions: list[dict], functions: list[dict]) -> Workspace:
    """A workspace with ``dt`` on [-10, 10] as the observable of every pdf."""
    likelihoods = [
        {"name": f"L_{dist['name']}", "distributions": [dist["name"]], "data": ["d"]}
        for dist in distributions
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
                "parameters": [
                    {"name": "tau", "value": 1.548},
                    {"name": "bias1", "value": 0.0},
                    {"name": "sigma1", "value": 1.0},
                ],
            }
        ],
        domains=[
            {
                "name": "default_domain",
                "type": "product_domain",
                "axes": [
                    {"name": "dt", "min": T_MIN, "max": T_MAX},
                    {"name": "tau", "min": 0.05, "max": 5.0},
                    {"name": "bias1", "min": -2.0, "max": 2.0},
                    {"name": "sigma1", "min": 0.01, "max": 5.0},
                ],
            }
        ],
    )


def _model(distribution: dict, functions: list[dict]):
    ws = _workspace([distribution], functions)
    return ws.model(
        likelihood=f"L_{distribution['name']}", progress=False, mode="FAST_COMPILE"
    )


def _basis(s: float, tau: float, decay_type: int) -> float:
    if decay_type == DecayType.SINGLE_SIDED:
        return np.exp(-s / tau) if s >= 0 else 0.0
    if decay_type == DecayType.FLIPPED:
        return np.exp(s / tau) if s <= 0 else 0.0
    return np.exp(-abs(s) / tau)


def _numerical_convolution(t, tau, mean, sigma, decay_type):
    """(B * R)(t) by quadrature over the decay time t' of the basis."""

    def integrand(s):
        return _basis(s, tau, decay_type) * stats.norm.pdf(t - s, mean, sigma)

    # Split at the basis' kink at 0 so quad resolves both sides accurately.
    left = integrate.quad(integrand, -np.inf, 0.0, epsabs=0, epsrel=1e-12, limit=500)
    right = integrate.quad(integrand, 0.0, np.inf, epsabs=0, epsrel=1e-12, limit=500)
    return left[0] + right[0]


def _numerical_gauss_decay_pdf(t, tau, mean, sigma, decay_type):
    # Integrating (B * R)(t) over [T_MIN, T_MAX] first, by Fubini, leaves one
    # quadrature over t' of B(t') times the Gaussian probability of the domain.
    def integrand(s):
        mass = stats.norm.cdf(T_MAX - s, mean, sigma) - stats.norm.cdf(
            T_MIN - s, mean, sigma
        )
        return _basis(s, tau, decay_type) * mass

    norm = sum(
        integrate.quad(integrand, lo, hi, epsabs=0, epsrel=1e-12, limit=500)[0]
        for lo, hi in [(-np.inf, 0.0), (0.0, np.inf)]
    )
    return _numerical_convolution(t, tau, mean, sigma, decay_type) / norm


class TestGaussModelFunction:
    """The Gaussian resolution model evaluated on its own is the Gaussian density."""

    def test_round_trip(self):
        function = GaussModelFunction(**GAUSS_MODEL)
        assert function.model_dump() == GAUSS_MODEL
        assert function.parameters == {"dt", "bias1", "sigma1"}

    def test_standalone_is_the_gaussian_density(self):
        function = GaussModelFunction(**GAUSS_MODEL)
        dt = pytensor.tensor.dvector("dt")
        mean = pytensor.tensor.dscalar("bias1")
        sigma = pytensor.tensor.dscalar("sigma1")
        expr = function.expression({"dt": dt, "bias1": mean, "sigma1": sigma})
        values = pytensor.function([dt, mean, sigma], expr)
        xs = np.array([-3.0, -0.2, 0.0, 1.5, 4.0])
        np.testing.assert_allclose(
            values(xs, 0.3, 1.7), stats.norm.pdf(xs, 0.3, 1.7), rtol=1e-14
        )


class TestTruthModelFunction:
    """The truth resolution model evaluated on its own is RooTruthModel's delta."""

    def test_round_trip(self):
        function = TruthModelFunction(**TRUTH_MODEL)
        assert function.model_dump() == TRUTH_MODEL
        assert function.parameters == {"dt"}

    def test_standalone_is_one_at_zero_and_zero_elsewhere(self):
        function = TruthModelFunction(**TRUTH_MODEL)
        dt = pytensor.tensor.dvector("dt")
        values = pytensor.function([dt], function.expression({"dt": dt}))
        np.testing.assert_array_equal(
            values(np.array([-1.0, 0.0, 1e-300, 2.0])), [0.0, 1.0, 0.0, 0.0]
        )


class TestDecayDistFields:
    """Validation, parameters and round trip of ``decay_dist``."""

    def test_round_trip(self):
        spec = _decay("gm1", 0, name="decay_gm1")
        dist = DecayDist(**spec)
        assert dist.model_dump() == spec
        assert dist.decayType is DecayType.SINGLE_SIDED

    def test_depends_on_its_resolution_model(self):
        """The resolution model is a dependency, so the model builds it, and its parameters, first."""
        dist = DecayDist(**_decay("gm1", 1))
        assert dist.parameters == {"dt", "tau", "gm1"}

    def test_numeric_tau_becomes_a_constant(self):
        dist = DecayDist(**{**_decay("gm1", 2), "tau": 1.5})
        assert dist.model_dump()["tau"] == 1.5
        assert "constant_decay_tau" in dist.parameters

    def test_rejects_an_unknown_decay_type(self):
        with pytest.raises(ValueError, match="decayType"):
            DecayDist(**_decay("gm1", 3))

    def test_unresolved_resolution_model_raises(self):
        dist = DecayDist(**_decay("gm1", 0))
        with pytest.raises(RuntimeError, match="not resolved; a Workspace resolves it"):
            _ = dist.resolution_model


class TestDecayDistWorkspaceResolution:
    """A workspace resolves the resolution model ``resolutionModel`` names."""

    def test_resolves_the_named_function(self):
        ws = _workspace([_decay("gm1", 0)], [GAUSS_MODEL])
        assert ws.distributions["decay"].resolution_model is ws.functions["gm1"]

    def test_unknown_resolution_model(self):
        with pytest.raises(WorkspaceValidationError, match="'missing'"):
            _workspace([_decay("missing", 0)], [GAUSS_MODEL])

    def test_resolution_model_of_another_type(self):
        """A plain function or distribution is no resolution model."""
        functions = [GAUSS_MODEL, {"name": "s", "type": "sum", "summands": ["tau"]}]
        with pytest.raises(WorkspaceValidationError, match="no resolution model"):
            _workspace([_decay("s", 0)], functions)

    def test_callers_objects_are_left_unresolved(self):
        """The workspace resolves its own copy, not the object passed in."""
        dist = DecayDist(**_decay("gm1", 0))
        ws = Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[dist],
            functions=[GAUSS_MODEL],
        )
        assert ws.distributions["decay"] is not dist
        with pytest.raises(RuntimeError, match="not resolved"):
            _ = dist.resolution_model


# RooDecay(dt, tau, model, type).getVal({dt}) with dt on [-10, 10], computed
# with ROOT 6.38.04 for bias1 = 0.3 and sigma1 = 1.0, at XS for tau = 1.548
# (first row) and tau = 0.6 (second row).
ROOFIT_XS = np.array([-9.5, -3.0, -0.7, 0.0, 0.4, 1.3, 4.0, 9.9])
ROOFIT_TAUS = (1.548, 0.6)
ROOFIT_DECAY = {
    ("gm1", 0): [
        [3.42367972073685e-23, 0.000267211580322573, 0.0759212927734294, 0.166628421681176, 0.218769321136516, 0.266906484524218, 0.0730013990513757, 0.00161646032773967],
        [8.04004219548819e-23, 0.000557004434026539, 0.13555069788976, 0.271212141789392, 0.331530564248289, 0.318757275727252, 0.013729821780615, 7.52183817035557e-07],
    ],
    ("gm1", 1): [
        [0.000710004365281229, 0.0472441158175929, 0.171349313857689, 0.20306960699698, 0.206248563947102, 0.171349313857689, 0.0365171200364079, 0.000807925688576546],
        [2.69481595568366e-07, 0.0132371868774482, 0.227153959381207, 0.309656084312388, 0.318327849310502, 0.227153959381207, 0.00692878446649034, 3.76091863107237e-07],
    ],
    ("gm1", 2): [
        [0.0014194739883835, 0.0941856392412216, 0.266705463006474, 0.239483346511331, 0.193737236808134, 0.0758641123960789, 6.03192790570732e-05, 2.42629082399377e-22],
        [5.38963126060598e-07, 0.0259173662587785, 0.318757198751713, 0.348100017551696, 0.30512513756099, 0.135550665156114, 0.000127748794723572, 5.69268676449559e-22],
    ],
    ("tm", 0): [
        [0.0, 0.0, 0.0, 0.647007318641685, 0.499675892518369, 0.279377614702901, 0.0488316309421254, 0.00108005154719782],
        [0.0, 0.0, 0.0, 1.66666676296248, 0.855695247827573, 0.190931417686017, 0.00212105645811565, 1.13760062845018e-07],
    ],
    ("tm", 1): [
        [0.000699254522792067, 0.0465825463631152, 0.205822478642715, 0.323503659320842, 0.249837946259185, 0.139688807351451, 0.0244158154710627, 0.00054002577359891],
        [1.1078717345788e-07, 0.00561495615698927, 0.259502701588912, 0.83333338148124, 0.427847623913786, 0.0954657088430083, 0.00106052822905783, 5.68800314225091e-08],
    ],
    ("tm", 2): [
        [0.00139850904558413, 0.0931650927262304, 0.41164495728543, 0.647007318641685, 0.0, 0.0, 0.0, 0.0],
        [2.21574346915761e-07, 0.0112299123139785, 0.519005403177823, 1.66666676296248, 0.0, 0.0, 0.0, 0.0],
    ],
}  # fmt: skip


class TestDecayDistAgainstRooFit:
    """The normalized density agrees with RooFit's RooDecay to rounding."""

    @pytest.mark.parametrize(("resolution", "decay_type"), list(ROOFIT_DECAY))
    def test_matches_roodecay(self, resolution, decay_type):
        functions = [GAUSS_MODEL, TRUTH_MODEL]
        model = _model(_decay(resolution, decay_type), functions)
        for tau, expected in zip(
            ROOFIT_TAUS, ROOFIT_DECAY[(resolution, decay_type)], strict=True
        ):
            values = model.pdf_unsafe(
                "decay", dt=ROOFIT_XS, tau=tau, bias1=0.3, sigma1=1.0
            ).ravel()
            np.testing.assert_allclose(values, expected, rtol=1e-12, atol=0)


class TestGaussDecayAgainstNumericalConvolution:
    """The Gaussian closed form agrees with the convolution done by quadrature."""

    @pytest.mark.parametrize("decay_type", [0, 1, 2])
    @pytest.mark.parametrize(
        ("tau", "mean", "sigma"),
        [(1.548, 0.0, 1.0), (0.6, 0.3, 0.2), (3.0, -1.0, 5.0), (0.2, 0.5, 2.0)],
    )
    def test_density(self, decay_type, tau, mean, sigma):
        model = _model(_decay("gm1", decay_type), [GAUSS_MODEL])
        # Includes both tails: far left of the mean, where the single-sided
        # density is ~1e-31 for sigma = 0.2, and far right.
        xs = np.array([-9.0, -2.0, 0.0, 0.5, 3.0, 9.5])
        values = model.pdf_unsafe(
            "decay", dt=xs, tau=tau, bias1=mean, sigma1=sigma
        ).ravel()
        expected = [
            _numerical_gauss_decay_pdf(x, tau, mean, sigma, decay_type) for x in xs
        ]
        np.testing.assert_allclose(values, expected, rtol=1e-8, atol=1e-300)


class TestDecayDistLogSpace:
    """The log density stays finite where the density underflows."""

    @staticmethod
    def _log_single_sided_convolution(t, tau, mean, sigma):
        """log (B * N)(t) from exp(s^2/2tau^2 - u/tau) * Phi((u - s^2/tau)/s)."""
        u = t - mean
        return (
            sigma**2 / (2 * tau**2)
            - u / tau
            + special.log_ndtr((u - sigma**2 / tau) / sigma)
        )

    def test_left_tail_is_finite(self):
        """At t = -9.5, sigma = 0.1 the single-sided density is ~exp(-4500)."""
        tau, mean, sigma = 1.548, 0.0, 0.1
        model = _model(_decay("gm1", 0), [GAUSS_MODEL])
        xs = np.array([-9.5, -5.0, 0.0, 5.0])
        log_values = model.logpdf_unsafe(
            "decay", dt=xs, tau=tau, bias1=mean, sigma1=sigma
        ).ravel()
        assert np.all(np.isfinite(log_values))
        norm = tau * (
            stats.norm.cdf(T_MAX, mean, sigma)
            - np.exp(self._log_single_sided_convolution(T_MAX, tau, mean, sigma))
            - stats.norm.cdf(T_MIN, mean, sigma)
            + np.exp(self._log_single_sided_convolution(T_MIN, tau, mean, sigma))
        )
        expected = self._log_single_sided_convolution(xs, tau, mean, sigma) - np.log(
            norm
        )
        np.testing.assert_allclose(log_values, expected, rtol=1e-12)

    @pytest.mark.parametrize("decay_type", [0, 1, 2])
    def test_gradient_is_finite_and_correct(self, decay_type):
        """Both sides of the erfcx/erfc switch, and its branch point at the mean, have finite gradients."""
        model = _model(_decay("gm1", decay_type), [GAUSS_MODEL])
        log_density = model.log_distributions["decay"].sum()
        inputs = [model.parameters[name] for name in ("dt", "tau", "bias1", "sigma1")]
        grads = pytensor.grad(log_density, inputs[1:])
        evaluate = pytensor.function(inputs, [log_density, *grads])
        # dt = bias1 is the double-sided branch point where both sides are equal.
        xs = np.array([-9.5, 0.0, 0.3, 9.5])
        point = {"tau": 1.548, "bias1": 0.0, "sigma1": 0.1}
        value, *gradient = evaluate(xs, *point.values())
        assert np.isfinite(value)
        assert np.all(np.isfinite(gradient))
        step = 1e-6
        for name, analytic in zip(point, gradient, strict=True):
            up = evaluate(xs, *{**point, name: point[name] + step}.values())[0]
            down = evaluate(xs, *{**point, name: point[name] - step}.values())[0]
            assert analytic == pytest.approx((up - down) / (2 * step), rel=1e-5)


class TestDecayDistNormalization:
    """The analytic integral over ``t``, and the quadrature fallback."""

    @pytest.mark.parametrize("resolution", ["gm1", "tm"])
    @pytest.mark.parametrize("decay_type", [0, 1, 2])
    def test_density_integrates_to_one(self, resolution, decay_type):
        model = _model(_decay(resolution, decay_type), [GAUSS_MODEL, TRUTH_MODEL])

        def density(x):
            return model.pdf_unsafe(
                "decay", dt=np.array([x]), tau=0.8, bias1=0.2, sigma1=0.7
            ).item()

        integral = integrate.quad(density, T_MIN, T_MAX, points=[0.0], limit=200)[0]
        assert integral == pytest.approx(1.0, rel=1e-9)

    def test_uses_the_analytic_integral(self):
        ws = _workspace([_decay("gm1", 1)], [GAUSS_MODEL])
        model = ws.model(likelihood="L_decay", progress=False, mode="FAST_COMPILE")
        context = model._build_context  # pylint: disable=protected-access
        dist = ws.distributions["decay"]
        assert dist.normalization_expression(context, "dt") is not None

    def test_tau_depending_on_t_falls_back_to_quadrature(self):
        """An antiderivative in t needs tau constant in t; otherwise quadrature integrates."""
        functions = [
            GAUSS_MODEL,
            {"name": "tau_t", "type": "generic", "expression": "tau + 0.01 * dt"},
        ]
        decay = {**_decay("gm1", 0), "tau": "tau_t"}
        ws = _workspace([decay], functions)
        model = ws.model(likelihood="L_decay", progress=False, mode="FAST_COMPILE")
        context = model._build_context  # pylint: disable=protected-access
        assert ws.distributions["decay"].normalization_expression(context, "dt") is None

        def density(x):
            return model.pdf_unsafe(
                "decay", dt=np.array([x]), tau=1.0, bias1=0.0, sigma1=1.0
            ).item()

        # 64-point Gauss-Legendre quadrature of a smooth density.
        integral = integrate.quad(density, T_MIN, T_MAX, limit=200)[0]
        assert integral == pytest.approx(1.0, rel=1e-6)

    def test_other_observable_falls_back_to_quadrature(self):
        """Only the decay time ``t`` has an antiderivative."""
        ws = _workspace([_decay("gm1", 0)], [GAUSS_MODEL])
        model = ws.model(likelihood="L_decay", progress=False, mode="FAST_COMPILE")
        context = model._build_context  # pylint: disable=protected-access
        assert (
            ws.distributions["decay"].normalization_expression(context, "tau") is None
        )

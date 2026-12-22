"""
Tests for HistFactory interpolation functions.

Test coverage for all interpolation functions including previously uncovered ones
and comparison with pyhf implementations.
"""

from __future__ import annotations

import math

import numpy as np
import pyhf.interpolators
import pytensor.tensor as pt
import pytest
from numpy.polynomial import Polynomial
from pytensor import function
from pytensor.compile.mode import Mode
from pytensor.graph.traversal import io_toposort
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.rewriting.elemwise import (
    local_upcast_elemwise_constant_inputs,
)

from pyhs3.distributions.histfactory.interpolations import (
    _code4_coefficient_matrix,
    _code4_coefficient_tensor,
    _code4_exponent_tensor,
    interpolate_code4,
    interpolate_exp,
    interpolate_lin,
    interpolate_parabolic,
    interpolate_poly6,
)


class TestCode4ConstantCaching:
    """Tests for shared immutable code4 graph constants."""

    def test_cache_reuses_matching_tensor_configurations(self):
        """Equivalent code4 calls reuse coefficient and exponent tensors."""
        _code4_coefficient_tensor.cache_clear()
        _code4_exponent_tensor.cache_clear()

        matrix = _code4_coefficient_tensor(1.0, "float64")
        exponents = _code4_exponent_tensor("float64", 0)

        assert _code4_coefficient_tensor(1.0, "float64") is matrix
        assert _code4_exponent_tensor("float64", 0) is exponents

    def test_cache_separates_dtype_alpha0_and_ndim(self):
        """Configuration changes must produce distinct cached tensors."""
        _code4_coefficient_tensor.cache_clear()
        _code4_exponent_tensor.cache_clear()

        matrix = _code4_coefficient_tensor(1.0, "float64")
        exponents = _code4_exponent_tensor("float64", 0)

        assert _code4_coefficient_tensor(1.0, "float32") is not matrix
        assert _code4_coefficient_tensor(2.0, "float64") is not matrix
        assert _code4_exponent_tensor("float32", 0) is not exponents
        assert _code4_exponent_tensor("float64", 1) is not exponents

        assert exponents.type.shape == (5,)
        assert _code4_exponent_tensor("float64", 1).type.shape == (5, 1)


class TestInterpolationFunctions:
    """Test the interpolation functions used by HistFactory modifiers."""

    def test_linear_interpolation(self):
        """Test linear interpolation function."""
        alpha = pt.dscalar("alpha")
        nom = pt.constant(1.0)
        hi = pt.constant(1.2)
        lo = pt.constant(0.8)

        result = interpolate_lin(alpha, nom, hi, lo)
        f = function([alpha], result)

        # Test key points
        assert np.isclose(f(0.0), 1.0)  # At nominal
        assert np.isclose(f(1.0), 1.2)  # At hi
        assert np.isclose(f(-1.0), 0.8)  # At lo
        assert np.isclose(f(0.5), 1.1)  # Halfway to hi
        assert np.isclose(f(-0.5), 0.9)  # Halfway to lo

    def test_parabolic_interpolation(self):
        """Test parabolic interpolation function."""
        alpha = pt.dscalar("alpha")
        nom = pt.constant(1.0)
        hi = pt.constant(1.2)
        lo = pt.constant(0.8)

        result = interpolate_parabolic(alpha, nom, hi, lo)
        f = function([alpha], result)

        # Test key points
        assert np.isclose(f(0.0), 1.0)  # At nominal
        # Note: parabolic may not exactly hit hi/lo at ±1

    def test_poly6_interpolation(self):
        """Test 6th-order polynomial interpolation function."""
        alpha = pt.dscalar("alpha")
        nom = pt.constant(1.0)
        hi = pt.constant(1.2)
        lo = pt.constant(0.8)

        result = interpolate_poly6(alpha, nom, hi, lo)
        f = function([alpha], result)

        # Test key points
        assert np.isclose(f(0.0), 1.0)  # At nominal


class TestInterpolationFunctionsCoverage:
    """Test uncovered interpolation functions."""

    def setup_method(self):
        """Set up test data."""
        self.alpha_values = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
        self.nom = 100.0
        self.hi = 120.0
        self.lo = 80.0

    def test_interpolate_exp(self):
        """Test interpolate_exp function."""
        for alpha_val in self.alpha_values:
            alpha = pt.constant(alpha_val)
            nom = pt.constant(self.nom)
            hi = pt.constant(self.hi)
            lo = pt.constant(self.lo)

            result = interpolate_exp(alpha, nom, hi, lo)
            result_val = result.eval()

            # Check that result is reasonable
            assert isinstance(result_val, (float, np.floating, np.ndarray))
            assert result_val > 0  # Should be positive for positive inputs

            # Check boundary conditions
            if alpha_val == 0:
                assert result_val == pytest.approx(self.nom)
            elif alpha_val == 1:
                assert result_val == pytest.approx(self.hi)
            elif alpha_val == -1:
                assert result_val == pytest.approx(self.lo)


class TestInterpolationPyhfComparison:
    """Compare interpolation results with pyhf reference implementations."""

    def test_lin_vs_pyhf_code0(self):
        """Test that interpolate_lin matches pyhf.interpolators.code0."""

        alpha_vals = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
        nom = 1.0
        hi = 2.0
        lo = 0.5

        # pyhf format: [nsysts, nsamples, nvariations, nbins] where nvariations = [down, nominal, up]
        histogramssets = [[[[lo], [nom], [hi]]]]

        interpolator = pyhf.interpolators.code0(histogramssets, subscribe=False)

        for alpha_val in alpha_vals:
            # Our implementation
            alpha = pt.constant(alpha_val)
            nom_t = pt.constant(nom)
            hi_t = pt.constant(hi)
            lo_t = pt.constant(lo)

            our_result = interpolate_lin(alpha, nom_t, hi_t, lo_t)
            our_val = our_result.eval()

            # pyhf implementation returns additive deltas
            alphasets = pyhf.tensorlib.astensor([[alpha_val]])
            pyhf_deltas = interpolator(alphasets)
            pyhf_result = nom + pyhf.tensorlib.tolist(pyhf_deltas)[0][0][0][0]

            assert our_val == pytest.approx(pyhf_result), (
                f"Mismatch at alpha={alpha_val}: our={our_val}, pyhf={pyhf_result}"
            )

    def test_exp_vs_pyhf_code1(self):
        """Test that interpolate_exp matches pyhf.interpolators.code1."""

        alpha_vals = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
        nom = 1.0
        hi = 1.1
        lo = 0.9

        # pyhf format: [nsysts, nsamples, nvariations, nbins] where nvariations = [down, nominal, up]
        histogramssets = [[[[lo], [nom], [hi]]]]

        interpolator = pyhf.interpolators.code1(histogramssets, subscribe=False)

        for alpha_val in alpha_vals:
            # Our implementation
            alpha = pt.constant(alpha_val)
            nom_t = pt.constant(nom)
            hi_t = pt.constant(hi)
            lo_t = pt.constant(lo)

            our_result = interpolate_exp(alpha, nom_t, hi_t, lo_t)
            our_val = our_result.eval()

            # pyhf implementation returns multiplicative factors
            alphasets = pyhf.tensorlib.astensor([[alpha_val]])
            pyhf_factors = interpolator(alphasets)
            pyhf_result = nom * pyhf.tensorlib.tolist(pyhf_factors)[0][0][0][0]

            assert our_val == pytest.approx(pyhf_result), (
                f"Mismatch at alpha={alpha_val}: our={our_val}, pyhf={pyhf_result}"
            )

    def test_parabolic_vs_pyhf_code2_slow_formula(self):
        """Test that interpolate_parabolic matches pyhf's code2 formula within |alpha| <= 1."""
        # Based on pyhf's _slow_code2.summand implementation which is the reference.
        # Only the central quadratic region is compared: pyhf's extrapolation for
        # |alpha| > 1 omits the (a+b)/(a-b) offsets and is discontinuous at
        # alpha=+-1 (https://github.com/scikit-hep/pyhf/issues/2729), whereas
        # pyhs3 deliberately uses ROOT's continuous extrapolation instead.

        alpha_vals = [-1.0, -0.5, 0.0, 0.5, 1.0]
        nom = 1.0
        hi = 2.0
        lo = 0.5

        # pyhf slow formula coefficients (reference implementation)
        a = 0.5 * (hi + lo) - nom  # 0.25
        b = 0.5 * (hi - lo)  # 0.75

        for alpha_val in alpha_vals:
            # Our implementation
            alpha = pt.constant(alpha_val)
            nom_t = pt.constant(nom)
            hi_t = pt.constant(hi)
            lo_t = pt.constant(lo)

            our_result = interpolate_parabolic(alpha, nom_t, hi_t, lo_t)
            our_val = our_result.eval()

            # Expected result based on pyhf slow formula, |alpha| <= 1 branch
            delta = a * alpha_val * alpha_val + b * alpha_val

            expected = nom + delta

            assert our_val == pytest.approx(expected), (
                f"Mismatch at alpha={alpha_val}: our={our_val}, expected={expected}"
            )

    def test_code4_vs_pyhf(self):
        """Test that interpolate_code4 matches pyhf.interpolators.code4."""

        alpha_vals = [-2.0, -1.0, -0.5, -0.35, 0.0, 0.35, 0.5, 1.0, 2.0]
        nom = 100.0
        hi = 120.0
        lo = 80.0

        # pyhf format: [nsysts, nsamples, nvariations, nbins] where nvariations = [down, nominal, up]
        histogramssets = [[[[lo], [nom], [hi]]]]

        interpolator = pyhf.interpolators.code4(histogramssets, subscribe=False)

        for alpha_val in alpha_vals:
            # Our implementation
            alpha = pt.constant(alpha_val)
            nom_t = pt.constant(nom)
            hi_t = pt.constant(hi)
            lo_t = pt.constant(lo)

            our_result = interpolate_code4(alpha, nom_t, hi_t, lo_t)
            our_val = our_result.eval()

            # pyhf implementation returns multiplicative factors
            alphasets = pyhf.tensorlib.astensor([[alpha_val]])
            pyhf_factors = interpolator(alphasets)
            pyhf_result = nom * pyhf.tensorlib.tolist(pyhf_factors)[0][0][0][0]

            assert our_val == pytest.approx(pyhf_result), (
                f"Mismatch at alpha={alpha_val}: our={our_val}, pyhf={pyhf_result}"
            )

    def test_code4_nondefault_alpha0_vs_pyhf(self):
        """Test that interpolate_code4 honors a non-default alpha0.

        Regression: the polynomial coefficient matrix was hardcoded for
        alpha0=1, so alpha0=2.0 produced a polynomial discontinuous with the
        exponential branches at alpha=+-2.  Pin against pyhf (whose code4
        builds its inversion matrix from alpha0) across interior, boundary,
        and extrapolation values, and check continuity explicitly just inside
        both boundaries.
        """

        alpha0 = 2.0
        alpha_vals = [-2.5, -2.0, -1.5, -0.5, 0.0, 0.5, 1.5, 2.0, 2.5]
        nom = 100.0
        hi = 120.0
        lo = 80.0

        # pyhf format: [nsysts, nsamples, nvariations, nbins] where nvariations = [down, nominal, up]
        histogramssets = [[[[lo], [nom], [hi]]]]

        interpolator = pyhf.interpolators.code4(
            histogramssets, subscribe=False, alpha0=alpha0
        )

        nom_t = pt.constant(nom)
        hi_t = pt.constant(hi)
        lo_t = pt.constant(lo)

        for alpha_val in alpha_vals:
            our_result = interpolate_code4(
                pt.constant(alpha_val), nom_t, hi_t, lo_t, alpha0=alpha0
            )
            our_val = our_result.eval()

            # pyhf implementation returns multiplicative factors
            alphasets = pyhf.tensorlib.astensor([[alpha_val]])
            pyhf_factors = interpolator(alphasets)
            pyhf_result = nom * pyhf.tensorlib.tolist(pyhf_factors)[0][0][0][0]

            assert our_val == pytest.approx(pyhf_result), (
                f"Mismatch at alpha={alpha_val}: our={our_val}, pyhf={pyhf_result}"
            )

        # Continuity at +-alpha0: values immediately inside the polynomial
        # region must match the exponential branch value at the boundary.
        eps = 1e-6
        for boundary, ratio in ((alpha0, hi / nom), (-alpha0, lo / nom)):
            inside_alpha = boundary - math.copysign(eps, boundary)
            inside_val = interpolate_code4(
                pt.constant(inside_alpha), nom_t, hi_t, lo_t, alpha0=alpha0
            ).eval()
            boundary_val = nom * ratio**alpha0
            assert inside_val == pytest.approx(boundary_val, rel=1e-4), (
                f"Discontinuity at alpha={boundary}: "
                f"inside={inside_val}, boundary={boundary_val}"
            )

    def test_poly6_vs_pyhf_code4p(self):
        """Test that interpolate_poly6 matches pyhf.interpolators.code4p."""

        alpha_vals = [-2.0, -1.0, -0.5, -0.35, 0.0, 0.35, 0.5, 1.0, 2.0]
        nom = 100.0
        hi = 120.0
        lo = 80.0

        # pyhf format: [nsysts, nsamples, nvariations, nbins] where nvariations = [down, nominal, up]
        histogramssets = [[[[lo], [nom], [hi]]]]

        interpolator = pyhf.interpolators.code4p(histogramssets, subscribe=False)

        for alpha_val in alpha_vals:
            # Our implementation
            alpha = pt.constant(alpha_val)
            nom_t = pt.constant(nom)
            hi_t = pt.constant(hi)
            lo_t = pt.constant(lo)

            our_result = interpolate_poly6(alpha, nom_t, hi_t, lo_t)
            our_val = our_result.eval()

            # pyhf implementation returns additive deltas
            alphasets = pyhf.tensorlib.astensor([[alpha_val]])
            pyhf_deltas = interpolator(alphasets)
            pyhf_result = nom + pyhf.tensorlib.tolist(pyhf_deltas)[0][0][0][0]

            assert our_val == pytest.approx(pyhf_result), (
                f"Mismatch at alpha={alpha_val}: our={our_val}, pyhf={pyhf_result}"
            )


class TestCode4Regression:
    """Regression tests for HistFactory code4 interpolation."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_code4_reuses_ratio_logarithms(self, dtype):
        """Code4 should reuse logs across derivative terms."""
        alpha = pt.scalar("alpha", dtype=dtype)
        nom = pt.scalar("nom", dtype=dtype)
        hi = pt.scalar("hi", dtype=dtype)
        lo = pt.scalar("lo", dtype=dtype)

        result = interpolate_code4(alpha, nom, hi, lo)

        log_nodes = [
            node
            for node in io_toposort([], [result])
            if isinstance(node.op, Elemwise)
            and type(node.op.scalar_op).__name__ == "Log"
        ]

        assert len(log_nodes) == 2

    def test_code4_avoids_implicit_add_constant_upcast(self):
        """Code4 should construct additive constants at the output dtype."""
        alpha = pt.dscalar("alpha")
        nom = pt.dscalar("nom")
        hi = pt.dscalar("hi")
        lo = pt.dscalar("lo")

        result = interpolate_code4(alpha, nom, hi, lo)

        candidates = [
            node
            for node in io_toposort([], [result])
            if isinstance(node.op, Elemwise)
            and type(node.op.scalar_op).__name__ == "Add"
            and local_upcast_elemwise_constant_inputs.transform(None, node)
        ]

        assert candidates == []

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_code4_scalar_boundaries_and_extrapolation(self, dtype):
        alpha = pt.scalar("alpha", dtype=dtype)
        nom = pt.constant(100.0, dtype=dtype)
        hi = pt.constant(120.0, dtype=dtype)
        lo = pt.constant(80.0, dtype=dtype)

        result = interpolate_code4(alpha, nom, hi, lo)
        evaluate = function([alpha], result)

        expected = {
            -2.0: 64.0,
            -1.0: 80.0,
            0.0: 100.0,
            1.0: 120.0,
            2.0: 144.0,
        }

        tolerance = 1e-5 if dtype == "float32" else 1e-12

        for alpha_value, expected_value in expected.items():
            evaluated = evaluate(alpha_value)

            assert np.asarray(evaluated).dtype == np.dtype(dtype)
            assert evaluated == pytest.approx(
                expected_value,
                rel=tolerance,
                abs=tolerance,
            )

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_code4_vector_values(self, dtype):
        alpha = pt.scalar("alpha", dtype=dtype)
        nom = pt.vector("nom", dtype=dtype)
        hi = pt.vector("hi", dtype=dtype)
        lo = pt.vector("lo", dtype=dtype)

        result = interpolate_code4(alpha, nom, hi, lo)
        evaluate = function([alpha, nom, hi, lo], result)

        nom_value = np.asarray([1.0, 2.0, 4.0], dtype=dtype)
        hi_value = np.asarray([1.2, 2.5, 5.0], dtype=dtype)
        lo_value = np.asarray([0.8, 1.5, 3.0], dtype=dtype)

        tolerance = 1e-5 if dtype == "float32" else 1e-12

        np.testing.assert_allclose(
            evaluate(0.0, nom_value, hi_value, lo_value),
            nom_value,
            rtol=tolerance,
            atol=tolerance,
        )
        np.testing.assert_allclose(
            evaluate(1.0, nom_value, hi_value, lo_value),
            hi_value,
            rtol=tolerance,
            atol=tolerance,
        )
        np.testing.assert_allclose(
            evaluate(-1.0, nom_value, hi_value, lo_value),
            lo_value,
            rtol=tolerance,
            atol=tolerance,
        )

    def test_code4_vector_alpha_matches_scalar_evaluation(self):
        alpha = pt.dvector("alpha")
        nom = pt.dvector("nom")
        hi = pt.dvector("hi")
        lo = pt.dvector("lo")

        vector_result = interpolate_code4(alpha, nom, hi, lo)

        alpha_values = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0])
        nom_values = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
        hi_values = nom_values * 1.2
        lo_values = nom_values * 0.8

        vector_values = vector_result.eval(
            {
                alpha: alpha_values,
                nom: nom_values,
                hi: hi_values,
                lo: lo_values,
            }
        )

        scalar_values = [
            float(
                interpolate_code4(
                    pt.constant(alpha_value),
                    pt.constant(nom_value),
                    pt.constant(hi_value),
                    pt.constant(lo_value),
                ).eval()
            )
            for alpha_value, nom_value, hi_value, lo_value in zip(
                alpha_values,
                nom_values,
                hi_values,
                lo_values,
                strict=True,
            )
        ]

        np.testing.assert_allclose(
            vector_values,
            scalar_values,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_code4_matrix_alpha_broadcasts_against_vector_templates(self):
        """Cover rank alignment when alpha has more dimensions than templates."""
        alpha = pt.tensor("alpha", shape=(None, 1), dtype="float64")
        nom = pt.dvector("nom")
        hi = pt.dvector("hi")
        lo = pt.dvector("lo")

        result = interpolate_code4(alpha, nom, hi, lo)
        evaluate = function([alpha, nom, hi, lo], result)

        alpha_values = np.asarray([[-0.5], [0.0], [0.35], [0.8]])
        nom_values = np.asarray([1.0, 2.0, 4.0])
        hi_values = np.asarray([1.2, 2.6, 5.5])
        lo_values = np.asarray([0.8, 1.4, 2.7])

        actual = evaluate(alpha_values, nom_values, hi_values, lo_values)

        expected = np.asarray(
            [
                [
                    float(
                        interpolate_code4(
                            pt.constant(alpha_value),
                            pt.constant(nom_value),
                            pt.constant(hi_value),
                            pt.constant(lo_value),
                        ).eval()
                    )
                    for nom_value, hi_value, lo_value in zip(
                        nom_values, hi_values, lo_values, strict=True
                    )
                ]
                for alpha_value in alpha_values[:, 0]
            ]
        )

        assert actual.shape == (alpha_values.shape[0], nom_values.shape[0])
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_code4_known_interior_values(self):
        alpha = pt.dscalar("alpha")
        nom = pt.dvector("nom")
        hi = pt.dvector("hi")
        lo = pt.dvector("lo")

        result = interpolate_code4(alpha, nom, hi, lo)
        evaluate = function([alpha, nom, hi, lo], result)

        nom_value = np.asarray([1.0, 2.0, 3.0, 4.0])
        hi_value = np.asarray([1.2, 2.7, 4.1, 5.8])
        lo_value = np.asarray([0.8, 1.3, 2.2, 3.1])

        actual = evaluate(0.35, nom_value, hi_value, lo_value)

        # Use independent scalar evaluations so differently shaped hi/lo ratios
        # catch any accidental mixing of the polynomial coefficient axis.
        expected = np.asarray(
            [
                float(
                    interpolate_code4(
                        pt.constant(0.35),
                        pt.constant(nom),
                        pt.constant(hi),
                        pt.constant(lo),
                    ).eval()
                )
                for nom, hi, lo in zip(nom_value, hi_value, lo_value, strict=True)
            ]
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
            atol=1e-12,
        )


class TestParabolicBoundaryContinuity:
    """Tests pinning interpolate_parabolic's continuous boundary behavior.

    interpolate_parabolic's linear extrapolation branches (|alpha| > 1) include the
    "+ (hi - nom)" / "+ (lo - nom)" offsets so the function is continuous at
    alpha=+-1, matching ROOT's FlexibleInterpVar code 2
    (RooFit::Detail::MathFuncs::flexibleInterpSingle, case 2). pyhf's code2
    interpolator omits these offsets and is discontinuous at the boundary;
    pyhs3 deliberately diverges from pyhf here in favor of continuity
    (https://github.com/scikit-hep/pyhf/issues/2729). These tests pin the
    numeric values just inside/outside the boundary so any regression back to
    the discontinuous form is caught explicitly.
    """

    def test_continuity_at_positive_boundary(self):
        """Pin values approaching alpha=1 from both sides: no jump."""
        nom = pt.constant(1.0)
        hi = pt.constant(2.0)
        lo = pt.constant(0.5)

        just_below = interpolate_parabolic(pt.constant(0.999), nom, hi, lo).eval()
        at_boundary = interpolate_parabolic(pt.constant(1.0), nom, hi, lo).eval()
        just_above = interpolate_parabolic(pt.constant(1.001), nom, hi, lo).eval()

        # quadratic: nom + a*alpha^2 + b*alpha with a=0.25, b=0.75
        assert just_below == pytest.approx(1.99875025)
        assert at_boundary == pytest.approx(2.0)
        # linear extrapolation continues from hi: nom + (b+2a)(alpha-1) + (a+b)
        assert just_above == pytest.approx(2.00125)
        # adjacent values stay within the expected local slope (~1.25 per unit alpha)
        assert abs(just_above - at_boundary) < 0.002
        assert abs(at_boundary - just_below) < 0.002

    def test_continuity_at_negative_boundary(self):
        """Pin values approaching alpha=-1 from both sides: no jump."""
        nom = pt.constant(1.0)
        hi = pt.constant(2.0)
        lo = pt.constant(0.5)

        just_above = interpolate_parabolic(pt.constant(-0.999), nom, hi, lo).eval()
        at_boundary = interpolate_parabolic(pt.constant(-1.0), nom, hi, lo).eval()
        just_below = interpolate_parabolic(pt.constant(-1.001), nom, hi, lo).eval()

        # quadratic: nom + a*alpha^2 + b*alpha with a=0.25, b=0.75
        assert just_above == pytest.approx(0.50025025)
        assert at_boundary == pytest.approx(0.5)
        # linear extrapolation continues from lo: nom + (b-2a)(alpha+1) + (a-b)
        assert just_below == pytest.approx(0.49975)
        # adjacent values stay within the expected local slope (~0.25 per unit alpha)
        assert abs(just_below - at_boundary) < 0.002
        assert abs(at_boundary - just_above) < 0.002

    def test_central_region_is_pure_quadratic(self):
        """The |alpha| <= 1 region is exactly nom + a*alpha^2 + b*alpha.

        The continuity fix only touches the extrapolation branches; the central
        quadratic region matches pyhf's code2 formula exactly.
        """
        nom_val, hi_val, lo_val = 1.0, 2.0, 0.5
        nom = pt.constant(nom_val)
        hi = pt.constant(hi_val)
        lo = pt.constant(lo_val)

        a = 0.5 * ((hi_val - nom_val) + (lo_val - nom_val))  # 0.25
        b = 0.5 * ((hi_val - nom_val) - (lo_val - nom_val))  # 0.75

        for alpha_val in [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]:
            result = interpolate_parabolic(pt.constant(alpha_val), nom, hi, lo).eval()
            expected = nom_val + a * alpha_val**2 + b * alpha_val
            assert result == expected, (
                f"alpha={alpha_val}: got {result}, expected {expected}"
            )


_ALL_INTERPOLATIONS = [
    interpolate_lin,
    interpolate_exp,
    interpolate_code4,
    interpolate_parabolic,
    interpolate_poly6,
]


def _second_derivative(fn, alpha):
    """Elementwise d2f/dalpha2 of ``fn`` at the templates below.

    Every interpolation is elementwise in alpha, so the Hessian of the summed
    output is diagonal and ``grad(sum(grad(sum(f))))`` is that diagonal, with
    alpha's shape.
    """
    nom = pt.constant(np.asarray([100.0, 2.0, 4.0]))  # (3,)
    hi = pt.constant(np.asarray([120.0, 2.6, 5.5]))  # (3,)
    lo = pt.constant(np.asarray([80.0, 1.4, 2.7]))  # (3,)
    result = fn(alpha, nom, hi, lo)
    first = pt.grad(result.sum(), alpha)
    return pt.grad(first.sum(), alpha)


class TestSecondDerivativeAtZero:
    """The second derivative in alpha is finite at alpha = 0.

    alpha = 0 is the nominal starting point of every fit and the minimum of an
    Asimov fit, where minimizers and uncertainty estimates evaluate the Hessian.
    """

    @pytest.mark.parametrize("fn", _ALL_INTERPOLATIONS, ids=lambda fn: fn.__name__)
    def test_scalar_alpha(self, fn):
        alpha = pt.dscalar("alpha")
        second = function([alpha], _second_derivative(fn, alpha))(0.0)
        assert np.isfinite(second)

    @pytest.mark.parametrize("fn", _ALL_INTERPOLATIONS, ids=lambda fn: fn.__name__)
    def test_vector_alpha(self, fn):
        # alpha (3,) pairs elementwise with the (3,) templates.
        alpha = pt.dvector("alpha")
        second = function([alpha], _second_derivative(fn, alpha))(
            np.asarray([0.0, 0.5, -0.3])
        )
        assert second.shape == (3,)
        assert np.all(np.isfinite(second))

    @pytest.mark.parametrize("fn", _ALL_INTERPOLATIONS, ids=lambda fn: fn.__name__)
    def test_matrix_alpha(self, fn):
        # alpha (2, 1) broadcasts against the (3,) templates to (2, 3); the
        # gradient sums over the broadcast axis back to alpha's (2, 1).
        alpha = pt.tensor("alpha", shape=(None, 1), dtype="float64")
        second = function([alpha], _second_derivative(fn, alpha))(
            np.asarray([[0.0], [0.4]])
        )
        assert second.shape == (2, 1)
        assert np.all(np.isfinite(second))


class TestCode4DerivativesMatchPolynomial:
    """Code4's value and first two derivatives match the closed-form polynomial.

    Inside |alpha| < 1 the code4 factor is ``1 + sum_i a_i alpha**i``, whose
    coefficients follow from the boundary conditions in numpy.
    """

    @staticmethod
    def _coefficients(nom, hi, lo):
        hi_ratio, lo_ratio = hi / nom, lo / nom
        log_hi, log_lo = np.log(hi_ratio), np.log(lo_ratio)
        b = np.asarray(
            [
                hi_ratio - 1.0,
                lo_ratio - 1.0,
                log_hi * hi_ratio,
                -log_lo * lo_ratio,
                log_hi**2 * hi_ratio,
                log_lo**2 * lo_ratio,
            ]
        )
        return _code4_coefficient_matrix(1.0) @ b  # (6,): a_1 .. a_6

    @pytest.mark.parametrize("alpha_value", [-0.9, -0.35, 0.0, 1e-3, 0.35, 0.9])
    def test_value_first_and_second_derivative(self, alpha_value):
        nom_value, hi_value, lo_value = 100.0, 120.0, 80.0
        factor = Polynomial([1.0, *self._coefficients(nom_value, hi_value, lo_value)])
        expected = [nom_value * factor.deriv(order)(alpha_value) for order in range(3)]

        alpha = pt.dscalar("alpha")
        nom, hi, lo = (
            pt.constant(value, dtype="float64")
            for value in (nom_value, hi_value, lo_value)
        )
        result = interpolate_code4(alpha, nom, hi, lo)
        first = pt.grad(result, alpha)
        second = pt.grad(first, alpha)
        actual = function([alpha], [result, first, second])(alpha_value)

        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def _spec_code4_factor(alpha, u, v):
    """The HS3 v0.3 ``I_5`` factor, written from the spec in numpy.

    ``alpha`` is a 1-D array; ``u = y_+/y_0`` and ``v = y_-/y_0`` are scalars.
    Returns an array with ``alpha``'s shape.  The coefficients ``a .. f`` and
    ``S_0 .. A_2`` follow the "multiplicative, polynomial (6th degree)
    interpolation and exponential extrapolation" example of the HistFactory
    chapter, including its convention ``log t := 0`` for ``t <= 0``.
    """

    def log(t):
        return math.log(t) if t > 0 else 0.0

    s0, a0 = 0.5 * (u + v), 0.5 * (u - v)
    s1 = 0.5 * (u * log(u) - v * log(v))
    a1 = 0.5 * (u * log(u) + v * log(v))
    s2 = 0.5 * (u * log(u) ** 2 + v * log(v) ** 2)
    a2 = 0.5 * (u * log(u) ** 2 - v * log(v) ** 2)
    coefficients = [
        (15 * a0 - 7 * s1 + a2) / 8,
        (-24 + 24 * s0 - 9 * a1 + s2) / 8,
        (-5 * a0 + 5 * s1 - a2) / 4,
        (12 - 12 * s0 + 7 * a1 - s2) / 4,
        (3 * a0 - 3 * s1 + a2) / 8,
        (-8 + 8 * s0 - 5 * a1 + s2) / 8,
    ]
    interior = Polynomial([1.0, *coefficients])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            alpha >= 1,
            np.power(u, alpha),
            np.where(alpha <= -1, np.power(v, -alpha), interior(alpha)),
        )


class TestCode4NonPositiveRatio:
    """``interpolate_code4`` follows the spec when ``lo/nom`` is zero or negative.

    The HS3 v0.3 HistFactory chapter defines ``I_5`` with ``log t := 0`` for
    ``t <= 0``, so the response is finite for every ``|alpha| < 1`` and is 1 at
    ``alpha = 0``.  The templates use a nominal of 50 so that the ratio, and
    not the raw ``lo``, is what the checks exercise.
    """

    nom_value = 50.0
    hi_value = 60.0

    # Interior points and extrapolation points with an integer exponent on the
    # negative side, where a negative ratio raised to -alpha is real.
    alphas = np.concatenate([np.linspace(-0.95, 0.95, 39), [-2.0, -1.0, 1.0, 1.5, 2.0]])

    @pytest.fixture(params=[0.0, -10.0], ids=["lo_zero", "lo_negative"])
    def lo_value(self, request):
        return request.param

    def _evaluate(self, lo_value, mode=None):
        """Compiled ``(value, d value / d alpha)`` for a (n,) alpha vector."""
        alpha = pt.dvector("alpha")
        result = interpolate_code4(
            alpha,
            pt.constant(self.nom_value, dtype="float64"),
            pt.constant(self.hi_value, dtype="float64"),
            pt.constant(lo_value, dtype="float64"),
        )
        # Each output element depends on its own alpha only, so the gradient
        # of the sum is the elementwise derivative, with alpha's shape (n,).
        return function([alpha], [result, pt.grad(result.sum(), alpha)], mode=mode)

    def test_nominal_at_alpha_zero(self, lo_value):
        value, _ = self._evaluate(lo_value)(np.asarray([0.0]))
        np.testing.assert_allclose(value, [self.nom_value], rtol=1e-15)

    def test_values_match_spec_formula(self, lo_value):
        value, _ = self._evaluate(lo_value)(self.alphas)
        expected = self.nom_value * _spec_code4_factor(
            self.alphas, self.hi_value / self.nom_value, lo_value / self.nom_value
        )
        assert np.all(np.isfinite(value))
        np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)

    # Without graph rewrites, nothing simplifies 0 * NaN away, so the second
    # mode checks that no unselected branch puts NaN into the gradient.
    @pytest.mark.parametrize(
        "mode",
        [None, Mode(linker="py", optimizer=None)],
        ids=["default", "no_rewrites"],
    )
    def test_gradient_is_finite_and_matches_spec_polynomial(self, lo_value, mode):
        _, gradient = self._evaluate(lo_value, mode)(self.alphas)
        u, v = self.hi_value / self.nom_value, lo_value / self.nom_value
        # v**(-alpha) of a negative v is real only at integer alpha, so it has
        # no derivative for alpha <= -1.
        differentiable = (self.alphas > -1) | (v >= 0)
        assert np.all(np.isfinite(gradient[differentiable]))

        interior = np.abs(self.alphas) < 1
        # Recover the spec polynomial from its values: degree 6 through 39
        # interior points is exact up to round-off.
        polynomial = Polynomial.fit(
            self.alphas[interior],
            _spec_code4_factor(self.alphas[interior], u, v),
            deg=6,
        )
        np.testing.assert_allclose(
            gradient[interior],
            self.nom_value * polynomial.deriv()(self.alphas[interior]),
            rtol=1e-9,
            atol=1e-9,
        )

    @pytest.mark.parametrize(
        "mode",
        [None, Mode(linker="py", optimizer=None)],
        ids=["default", "no_rewrites"],
    )
    def test_gradient_with_respect_to_lo_is_finite(self, lo_value, mode):
        """The guarded log has a finite derivative at a ratio <= 0."""
        lo = pt.dscalar("lo")
        result = interpolate_code4(
            pt.constant(np.asarray([-0.5, 0.0, 0.5])),  # (3,)
            pt.constant(self.nom_value, dtype="float64"),
            pt.constant(self.hi_value, dtype="float64"),
            lo,
        )
        gradient = function([lo], pt.grad(result.sum(), lo), mode=mode)(lo_value)
        assert np.isfinite(gradient)

    def test_positive_ratios_unchanged(self):
        """Positive ratios give the values the plain-log implementation gave.

        ``expected`` was produced by ``interpolate_code4`` before the guarded
        log, for templates covering an up-shift, a ratio of 0.05 and a ``hi``
        below the nominal.
        """
        alphas = np.asarray([-2.0, -1.0, -0.75, -0.3, 0.0, 0.2, 0.6, 0.95, 1.0, 1.7])
        nom = np.asarray([100.0, 2.0, 4.0])  # (3,)
        hi = np.asarray([120.0, 2.6, 3.5])  # (3,)
        lo = np.asarray([80.0, 0.1, 4.4])  # (3,)
        expected = np.asarray(
            [
                [6.4000000000000014e01, 5.0000000000000010e-03, 4.8400000000000007e00],
                [8.0000000000000000e01, 1.0000000000000001e-01, 4.4000000000000004e00],
                [8.4640934086670171e01, 2.7879834171343687e-01, 4.2981885714398542e00],
                [9.3829807006498925e01, 1.2899022720861875e00, 4.1264319790444688e00],
                [1.0000000000000000e02, 2.0000000000000000e00, 4.0000000000000000e00],
                [1.0395566459875991e02, 2.2865508882672017e00, 3.9046488007960587e00],
                [1.1169437937791129e02, 2.4453300329340837e00, 3.6974853163284425e00],
                [1.1891159873406581e02, 2.5665609526138615e00, 3.5234685115847122e00],
                [1.2000000000000000e02, 2.6000000000000001e00, 3.5000000000000000e00],
                [1.3633523726386662e02, 3.1241630713616764e00, 3.1876723947778198e00],
            ]
        )  # (10, 3)

        alpha = pt.dvector("alpha")
        # alpha (10, 1) broadcasts against the (3,) templates to (10, 3).
        result = interpolate_code4(
            alpha[:, None], pt.constant(nom), pt.constant(hi), pt.constant(lo)
        )
        np.testing.assert_allclose(
            function([alpha], result)(alphas), expected, rtol=1e-14, atol=0.0
        )

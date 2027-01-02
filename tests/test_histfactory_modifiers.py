"""
Tests for HistFactory modifier implementations.

Test coverage for all modifier types: their parameters and how they apply.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pyhf.interpolators
import pytensor.tensor as pt
import pytest
from pydantic import ValidationError
from pytensor import function as pytensor_function
from pytensor.graph.basic import Variable

from pyhs3.context import Context
from pyhs3.distributions.histfactory.interpolations import Interpolation
from pyhs3.distributions.histfactory.modifiers import (
    CustomModifier,
    HistoSysData,
    HistoSysDataContents,
    HistoSysModifier,
    Modifiers,
    NormFactorModifier,
    NormSysData,
    NormSysModifier,
    ShapeFactorModifier,
    StatErrorModifier,
)

# HS3 v0.3 interpolation descriptors of the pyhf/ROOT codes these tests use.
CODE0 = {"type": "add", "in": "poly1", "out": None}
CODE1 = {"type": "mult", "in": "exp", "out": None}
CODE4 = {"type": "mult", "in": "poly6", "out": "exp"}


class TestNormFactorModifier:
    """Test NormFactorModifier functionality."""

    def test_normfactor_creation(self):
        """Test creating a normfactor modifier."""
        modifier = NormFactorModifier(name="mu", parameters=["mu"])

        assert modifier.name == "mu"
        assert modifier.parameter == "mu"
        assert modifier.type == "normfactor"
        assert modifier.is_multiplicative
        assert not modifier.is_additive
        assert modifier.constraints is None

    def test_normfactor_apply(self):
        """Test applying normfactor modifier."""
        modifier = NormFactorModifier(name="mu", parameters=["mu"])

        # Set up context and rates
        context = Context({"mu": pt.constant(1.5)})
        rates = pt.constant([10.0, 20.0, 30.0])

        # Apply modifier
        result = modifier.apply(context, rates)
        result_val = result.eval()

        # Should scale all rates by 1.5
        expected = np.array([15.0, 30.0, 45.0])
        np.testing.assert_allclose(result_val, expected)


class TestNormSysModifier:
    """Test NormSysModifier functionality."""

    def test_normsys_creation(self):
        """Test creating a normsys modifier."""
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi",
            parameters=["alpha_lumi"],
            data=data,
            interpolation=CODE1,
            constraints=["alpha_lumi_constraint"],
        )

        assert modifier.name == "lumi"
        assert modifier.parameter == "alpha_lumi"
        assert modifier.type == "normsys"
        assert modifier.is_multiplicative
        assert not modifier.is_additive

    @pytest.mark.parametrize(
        ("interpolation", "pyhf_interpolator"),
        [(CODE1, pyhf.interpolators.code1), (CODE4, pyhf.interpolators.code4)],
    )
    @pytest.mark.parametrize("alpha", [-1.5, -0.7, -0.3, 0.3, 0.7, 1.5])
    def test_normsys_float32_exact_factors_keep_float64_precision(
        self, interpolation, pyhf_interpolator, alpha
    ):
        """hi/lo values exact in float32 (0.5, 1.5) still interpolate in float64.

        PyTensor infers float32 for a Python float that float32 represents
        exactly, so an expression built only from the hi/lo constants would be
        evaluated in float32 (about 1e-8 relative error) unless the constants
        are float64.
        """
        data = NormSysData(hi=1.5, lo=0.5)
        modifier = NormSysModifier(
            name="ns", parameters=["alpha"], data=data, interpolation=interpolation
        )
        context = Context({"alpha": pt.constant(np.float64(alpha))})

        factor = modifier.expression(context).eval()

        interpolator = pyhf_interpolator([[[[0.5], [1.0], [1.5]]]], subscribe=False)
        expected = pyhf.tensorlib.tolist(
            interpolator(pyhf.tensorlib.astensor([[alpha]]))
        )[0][0][0][0]
        np.testing.assert_allclose(factor, expected, rtol=1e-14)

    def test_normsys_holds_no_pytensor_variables(self):
        """A validated normsys holds only its data, no PyTensor graph.

        A workspace can hold tens of thousands of normsys modifiers, and a
        model deep-copies every HistFactory channel it joins into one kernel:
        PyTensor constants built at validation make both the load and the
        copy pay for graph objects that only the per-entry path reads.
        """
        modifier = NormSysModifier(
            name="lumi",
            parameters=["alpha_lumi"],
            data=NormSysData(hi=1.1, lo=0.9),
            interpolation=CODE1,
        )
        assert not any(
            isinstance(value, Variable)
            for value in (modifier.__pydantic_private__ or {}).values()
        )

    def test_normsys_expression_reads_the_current_data(self):
        """expression() uses hi/lo as they are when it is built, not at validation."""
        modifier = NormSysModifier(
            name="lumi",
            parameters=["alpha_lumi"],
            data=NormSysData(hi=1.1, lo=0.9),
            interpolation=CODE1,
        )
        modifier.data.hi = 1.3
        context = Context({"alpha_lumi": pt.constant(1.0)})
        assert modifier.expression(context).eval() == pytest.approx(1.3, rel=1e-14)

    def test_normsys_apply_positive_alpha(self):
        """Test applying normsys modifier with positive alpha."""
        data = NormSysData(hi=1.2, lo=0.8)
        modifier = NormSysModifier(
            name="lumi", parameters=["alpha_lumi"], data=data, interpolation=CODE1
        )

        # Set up context and rates
        context = Context({"alpha_lumi": pt.constant(1.0)})
        rates = pt.constant([100.0, 200.0])

        # Apply modifier - should give hi value (1.2)
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([120.0, 240.0])  # 100*1.2, 200*1.2
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_normsys_apply_negative_alpha(self):
        """Test applying normsys modifier with negative alpha."""
        data = NormSysData(hi=1.2, lo=0.8)
        modifier = NormSysModifier(
            name="lumi", parameters=["alpha_lumi"], data=data, interpolation=CODE1
        )

        # Set up context and rates
        context = Context({"alpha_lumi": pt.constant(-1.0)})
        rates = pt.constant([100.0, 200.0])

        # Apply modifier - should give lo value (0.8)
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([80.0, 160.0])  # 100*0.8, 200*0.8
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)


class TestHistoSysModifier:
    """Test HistoSysModifier functionality."""

    def test_histosys_creation(self):
        """Test creating a histosys modifier."""
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0, 15.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)

        modifier = HistoSysModifier(
            name="shape_unc", parameters=["alpha_shape"], data=data, interpolation=CODE0
        )

        assert modifier.name == "shape_unc"
        assert modifier.parameter == "alpha_shape"
        assert modifier.type == "histosys"
        assert not modifier.is_multiplicative
        assert modifier.is_additive

    def test_histosys_data_validation(self):
        """Test histosys data validation for mismatched lengths."""
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0])  # Wrong length

        with pytest.raises(
            ValueError,
            match="histosys data contents for hi \\(2\\) and lo \\(1\\) must have same length",
        ):
            HistoSysData(hi=hi_contents, lo=lo_contents)

    def test_histosys_apply_positive_alpha(self):
        """Test applying histosys modifier with positive alpha."""
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0, 15.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)

        modifier = HistoSysModifier(
            name="shape_unc", parameters=["alpha_shape"], data=data, interpolation=CODE0
        )

        # Set up context and rates
        context = Context({"alpha_shape": pt.constant(1.0)})
        rates = pt.constant([10.0, 20.0])

        # Apply modifier - should add (hi - nominal) = ([15,25] - [10,20]) = [5,5]
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([15.0, 25.0])  # Should equal hi values
        np.testing.assert_allclose(result_val, expected)

    def test_histosys_apply_negative_alpha(self):
        """Test applying histosys modifier with negative alpha."""
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0, 15.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)

        modifier = HistoSysModifier(
            name="shape_unc", parameters=["alpha_shape"], data=data, interpolation=CODE0
        )

        # Set up context and rates
        context = Context({"alpha_shape": pt.constant(-1.0)})
        rates = pt.constant([10.0, 20.0])

        # Apply modifier - should add (lo - nominal) = ([5,15] - [10,20]) = [-5,-5]
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([5.0, 15.0])  # Should equal lo values
        np.testing.assert_allclose(result_val, expected)


def _pyhf_bins(interpolator, lo, nom, hi, alpha):
    """pyhf's interpolation of one histogram set ``(lo, nom, hi)``, shape (B,)."""
    histogramssets = [[[list(lo), list(nom), list(hi)]]]
    interpolate = interpolator(histogramssets, subscribe=False)
    return np.asarray(
        pyhf.tensorlib.tolist(interpolate(pyhf.tensorlib.astensor([[alpha]])))[0][0][0]
    )


class TestMultiplicativeHistoSysModifier:
    """A histosys whose interpolation has type ``mult``: kappa = I, bin by bin.

    HS3 v0.3, HistFactory
    (https://hep-statistics-serialization-standard.github.io/chapters/3.3_histfactory/#sec:histfactory):
    the response is I for the triplet (lo_i, y_i, hi_i), and "with the type
    ``mult`` it is multiplicative, kappa = I".
    """

    NOMINAL = np.array([10.0, 20.0, 4.0])
    HI = np.array([12.0, 21.0, 3.0])
    LO = np.array([9.0, 18.5, 4.6])

    @classmethod
    def _modifier(cls, interpolation, hi=None, lo=None):
        hi = cls.HI if hi is None else hi
        lo = cls.LO if lo is None else lo
        return HistoSysModifier(
            name="hs",
            parameters=["alpha"],
            data=HistoSysData(
                hi=HistoSysDataContents(contents=list(hi)),
                lo=HistoSysDataContents(contents=list(lo)),
            ),
            interpolation=interpolation,
        )

    def test_mult_histosys_is_multiplicative(self):
        modifier = self._modifier(CODE1)
        assert modifier.is_multiplicative
        assert not modifier.is_additive

    def test_mult_channel_default_makes_histosys_multiplicative(self):
        """Without its own interpolation, the channel default decides."""
        modifier = self._modifier(None)
        modifier.resolve_interpolation(Interpolation.model_validate(CODE4))
        assert modifier.is_multiplicative

    @pytest.mark.parametrize("alpha", [-1.5, -0.5, 0.0, 0.5, 1.5])
    @pytest.mark.parametrize(
        ("interpolation", "pyhf_interpolator"),
        [
            pytest.param(CODE1, pyhf.interpolators.code1, id="code1"),
            pytest.param(
                {"type": "mult", "in": "exp", "out": "exp"},
                pyhf.interpolators.code1,
                id="mult-exp-exp",
            ),
            pytest.param(CODE4, pyhf.interpolators.code4, id="code5"),
        ],
    )
    def test_factor_matches_pyhf(self, interpolation, pyhf_interpolator, alpha):
        """pyhf's code1 and code4 give the factor of (lo_i, y_i, hi_i) per bin."""
        modifier = self._modifier(interpolation)
        context = Context({"alpha": pt.constant(np.float64(alpha))})
        kappa = _pyhf_bins(pyhf_interpolator, self.LO, self.NOMINAL, self.HI, alpha)
        factor = modifier.response(context, pt.constant(self.NOMINAL)).eval()
        np.testing.assert_allclose(factor, kappa, rtol=1e-12)
        applied = modifier.apply(context, pt.constant(self.NOMINAL)).eval()
        np.testing.assert_allclose(applied, self.NOMINAL * kappa, rtol=1e-12)

    @pytest.mark.parametrize("alpha", [-1.5, -0.5, 0.0, 0.5, 1.5])
    def test_code6_is_one_plus_code4p_of_the_ratios(self, alpha):
        """{mult, poly6, poly1} is ROOT code 6: 1 + code 4 in ratio space."""
        modifier = self._modifier({"type": "mult", "in": "poly6", "out": "poly1"})
        context = Context({"alpha": pt.constant(np.float64(alpha))})
        delta = _pyhf_bins(
            pyhf.interpolators.code4p,
            self.LO / self.NOMINAL,
            np.ones(3),
            self.HI / self.NOMINAL,
            alpha,
        )
        factor = modifier.response(context, pt.constant(self.NOMINAL)).eval()
        np.testing.assert_allclose(factor, 1.0 + delta, rtol=1e-12)

    @pytest.mark.parametrize(
        "interpolation",
        [CODE1, CODE4, {"type": "mult", "in": "poly6", "out": "poly1"}],
    )
    @pytest.mark.parametrize("alpha", [-1.5, -0.5, 0.0, 0.5, 1.5])
    def test_zero_nominal_bin_has_factor_one(self, interpolation, alpha):
        """hi/y and lo/y are undefined where y = 0; the factor there is 1."""
        nominal = np.array([0.0, 20.0, 0.0])
        modifier = self._modifier(
            interpolation, hi=np.array([3.0, 21.0, 0.0]), lo=np.array([0.0, 18.5, 0.0])
        )
        alpha_var = pt.dscalar("alpha")
        factor = modifier.response(Context({"alpha": alpha_var}), pt.constant(nominal))
        gradient = pt.grad(pt.sum(factor), alpha_var)
        value, slope = (
            np.asarray(v)
            for v in pytensor_function([alpha_var], [factor, gradient])(alpha)
        )
        assert np.all(np.isfinite(value))
        assert np.isfinite(slope)
        np.testing.assert_array_equal(value[[0, 2]], [1.0, 1.0])


class TestShapeFactorModifier:
    """Test ShapeFactorModifier functionality."""

    def test_shapefactor_creation(self):
        """Test creating a shapefactor modifier."""
        modifier = ShapeFactorModifier(
            name="shape_factor", parameters=["gamma_bin0", "gamma_bin1"]
        )

        assert modifier.name == "shape_factor"
        assert modifier.parameters == ["gamma_bin0", "gamma_bin1"]
        assert modifier.type == "shapefactor"
        assert modifier.is_multiplicative
        assert not modifier.is_additive

    def test_shapefactor_apply(self):
        """Test applying shapefactor modifier."""
        modifier = ShapeFactorModifier(
            name="shape_factor", parameters=["gamma_bin0", "gamma_bin1"]
        )

        # Set up context and rates
        context = Context(
            {"gamma_bin0": pt.constant(1.1), "gamma_bin1": pt.constant(0.9)}
        )
        rates = pt.constant([10.0, 20.0])

        # Apply modifier
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([11.0, 18.0])  # 10*1.1, 20*0.9
        np.testing.assert_allclose(result_val, expected)


class TestStatErrorModifier:
    """Test StatErrorModifier functionality."""

    def test_staterror_creation(self):
        """Test creating a staterror modifier."""
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
        )

        assert modifier.name == "stat_unc"
        assert modifier.parameters == ["gamma_stat_bin0", "gamma_stat_bin1"]
        assert modifier.type == "staterror"
        assert modifier.is_multiplicative
        assert not modifier.is_additive

    def test_staterror_apply(self):
        """Test applying staterror modifier."""
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
        )

        # Set up context and rates
        context = Context(
            {"gamma_stat_bin0": pt.constant(1.02), "gamma_stat_bin1": pt.constant(0.98)}
        )
        rates = pt.constant([50.0, 75.0])

        # Apply modifier
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([51.0, 73.5])  # 50*1.02, 75*0.98
        np.testing.assert_allclose(result_val, expected)


class TestModifierEdgeCases:
    """Test edge cases and error conditions for modifiers."""

    def test_interpolation_method_variations(self):
        """Test different interpolation methods for normsys."""
        data_code1 = NormSysData(hi=1.2, lo=0.8)
        data_code4 = NormSysData(hi=1.2, lo=0.8)

        modifier_code1 = NormSysModifier(
            name="test1", parameters=["alpha"], data=data_code1, interpolation=CODE1
        )
        modifier_code4 = NormSysModifier(
            name="test4", parameters=["alpha"], data=data_code4, interpolation=CODE4
        )

        context = Context({"alpha": pt.constant(0.5)})
        rates = pt.constant([100.0])

        # Apply both interpolations
        result1 = modifier_code1.apply(context, rates).eval()
        result4 = modifier_code4.apply(context, rates).eval()

        # Both should be reasonable interpolation results
        assert isinstance(result1, (float, np.floating, np.ndarray))
        assert isinstance(result4, (float, np.floating, np.ndarray))
        assert result1 > 0
        assert result4 > 0

        # Test that they both work correctly at alpha=0 (should give nominal)
        context_zero = Context({"alpha": pt.constant(0.0)})
        result1_zero = modifier_code1.apply(context_zero, rates).eval()
        result4_zero = modifier_code4.apply(context_zero, rates).eval()

        np.testing.assert_allclose(result1_zero, 100.0, rtol=1e-6)
        np.testing.assert_allclose(result4_zero, 100.0, rtol=1e-6)


#: One valid modifier of each type, as it appears in an HS3 v0.3 document.
VALID_MODIFIERS = {
    "normfactor": {"name": "mu", "type": "normfactor", "parameters": ["mu"]},
    "normsys": {
        "name": "lumi",
        "type": "normsys",
        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
        "parameters": ["alpha_lumi"],
        "data": {"hi": 1.1, "lo": 0.9},
        "constraints": ["alpha_lumi_constraint"],
    },
    "histosys": {
        "name": "shape",
        "type": "histosys",
        "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
        "parameters": ["alpha_shape"],
        "data": {"hi": {"contents": [11.0]}, "lo": {"contents": [9.0]}},
        "constraints": ["alpha_shape_constraint"],
    },
    "shapefactor": {
        "name": "sf",
        "type": "shapefactor",
        "parameters": ["gamma_sf_0"],
        "constraints": [None],
    },
    "staterror": {
        "name": "staterror",
        "type": "staterror",
        "parameters": ["gamma_stat_0"],
        "constraints": ["gamma_stat_0_constraint"],
    },
}


class TestUnknownModifierKeys:
    """A key a modifier does not define is an error, not silently ignored.

    Ignoring one changes the likelihood without warning: for example HS3
    v0.2's ``constraint`` on a ``normsys`` would leave its parameter
    unconstrained.
    """

    @pytest.mark.parametrize("modifier_type", sorted(VALID_MODIFIERS))
    def test_valid_modifier_loads(self, modifier_type):
        (modifier,) = Modifiers.model_validate([VALID_MODIFIERS[modifier_type]])
        assert modifier.type == modifier_type

    @pytest.mark.parametrize("modifier_type", sorted(VALID_MODIFIERS))
    @pytest.mark.parametrize("key", ["constraint", "constraint_type", "unexpected"])
    def test_unknown_key_is_rejected(self, modifier_type, key):
        modifier = {**VALID_MODIFIERS[modifier_type], key: "Poisson"}
        with pytest.raises(ValidationError, match=key):
            Modifiers.model_validate([modifier])


class TestModifierInterpolationDescriptor:
    """``histosys`` and ``normsys`` respond as their HS3 v0.3 ``interpolation`` says."""

    @staticmethod
    def _normsys_factor(interpolation, alpha, hi=1.2, lo=0.7):
        modifier = NormSysModifier(
            name="ns",
            parameters=["alpha"],
            data=NormSysData(hi=hi, lo=lo),
            interpolation=interpolation,
        )
        context = Context({"alpha": pt.constant(np.float64(alpha))})
        return float(modifier.expression(context).eval())

    @pytest.mark.parametrize(
        ("alpha", "expected"),
        [(0.5, 1.1), (1.0, 1.2), (2.0, 1.4), (-0.5, 0.85), (-2.0, 0.4)],
    )
    def test_normsys_add_is_one_plus_response(self, alpha, expected):
        """For type ``add`` the factor is 1 + I with the triplet (lo, 1, hi)."""
        factor = self._normsys_factor(
            {"type": "add", "in": "poly1", "out": None}, alpha
        )
        np.testing.assert_allclose(factor, expected, rtol=1e-12)

    @pytest.mark.parametrize("alpha", [-1.5, -0.4, 0.0, 0.6, 2.2])
    def test_normsys_mult_exp_is_response(self, alpha):
        """For type ``mult`` the factor is I itself."""
        factor = self._normsys_factor({"type": "mult", "in": "exp", "out": None}, alpha)
        expected = 1.2**alpha if alpha >= 0 else 0.7 ** (-alpha)
        np.testing.assert_allclose(factor, expected, rtol=1e-12)

    @pytest.mark.parametrize("alpha", [-1.5, -0.4, 0.6, 2.2])
    def test_normsys_poly6_poly1_add_equals_mult(self, alpha):
        """With nominal 1, I6 = 1 + I4, so both types give one factor."""
        add = self._normsys_factor(
            {"type": "add", "in": "poly6", "out": "poly1"}, alpha
        )
        mult = self._normsys_factor(
            {"type": "mult", "in": "poly6", "out": "poly1"}, alpha
        )
        np.testing.assert_allclose(add, mult, rtol=1e-12)

    def test_normsys_descriptor_changes_the_factor(self):
        """Different descriptors give different factors outside the anchors."""
        exp = self._normsys_factor({"type": "mult", "in": "exp", "out": None}, 2.0)
        lin = self._normsys_factor({"type": "add", "in": "poly1", "out": None}, 2.0)
        assert exp != pytest.approx(lin)

    @pytest.mark.parametrize("alpha", [-2.0, -0.5, 0.3, 1.5])
    def test_histosys_add_poly2_poly1(self, alpha):
        """A histosys with ``{add, poly2, poly1}`` adds I3 bin by bin."""
        nominal = np.array([10.0, 20.0])
        hi = np.array([13.0, 21.0])
        lo = np.array([8.0, 18.5])
        modifier = HistoSysModifier(
            name="hs",
            parameters=["alpha"],
            data=HistoSysData(
                hi=HistoSysDataContents(contents=list(hi)),
                lo=HistoSysDataContents(contents=list(lo)),
            ),
            interpolation={"type": "add", "in": "poly2", "out": "poly1"},
        )
        context = Context({"alpha": pt.constant(np.float64(alpha))})
        result = modifier.apply(context, pt.constant(nominal)).eval()
        s = 0.5 * (hi + lo) - nominal
        d = 0.5 * (hi - lo)
        if alpha > 1:
            delta = (2 * s + d) * (alpha - 1) + hi - nominal
        elif alpha < -1:
            delta = -(2 * s - d) * (alpha + 1) + lo - nominal
        else:
            delta = s * alpha**2 + d * alpha
        np.testing.assert_allclose(result, nominal + delta, rtol=1e-12)

    def test_unresolved_modifier_cannot_evaluate(self):
        """Without its own interpolation and no channel default, there is no response."""
        modifier = NormSysModifier(
            name="ns", parameters=["alpha"], data=NormSysData(hi=1.1, lo=0.9)
        )
        with pytest.raises(ValueError, match="no 'interpolation'"):
            modifier.expression(Context({"alpha": pt.constant(0.5)}))

    def test_serializes_interpolation_by_alias_and_omits_none(self):
        """``in`` is written as ``in``; a modifier without one writes no key."""
        with_own = NormSysModifier(
            name="ns",
            parameters=["alpha"],
            data=NormSysData(hi=1.1, lo=0.9),
            interpolation={"type": "mult", "in": "poly6", "out": "exp"},
        )
        without = NormSysModifier(
            name="ns", parameters=["alpha"], data=NormSysData(hi=1.1, lo=0.9)
        )
        assert with_own.model_dump()["interpolation"] == {
            "type": "mult",
            "in": "poly6",
            "out": "exp",
        }
        assert "interpolation" not in without.model_dump()

    def test_data_interpolation_key_is_rejected(self):
        """pyhs3's HS3 v0.2 ``data.interpolation`` code is not read."""
        with pytest.raises(ValidationError, match="interpolation"):
            NormSysData(hi=1.1, lo=0.9, interpolation="code4")


class TestOptionalModifierNames:
    """HS3 v0.3: a modifier's ``name`` is optional, "unique within this sample".

    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md
    """

    @staticmethod
    def _unnamed(modifier_type):
        return {k: v for k, v in VALID_MODIFIERS[modifier_type].items() if k != "name"}

    @pytest.mark.parametrize("modifier_type", sorted(VALID_MODIFIERS))
    def test_unnamed_modifier_loads_and_dumps_without_name(self, modifier_type):
        spec = self._unnamed(modifier_type)
        (modifier,) = Modifiers.model_validate([spec])
        assert modifier.name is None
        assert modifier.model_dump() == spec

    def test_two_unnamed_modifiers_of_one_type(self):
        modifiers = Modifiers.model_validate(
            [self._unnamed("normsys"), self._unnamed("normsys")]
        )
        assert len(modifiers) == 2

    def test_unnamed_modifier_is_named_by_its_parameters_in_messages(self):
        spec = {**self._unnamed("normsys"), "constraints": ["a", "b"]}
        with pytest.raises(
            ValidationError, match="normsys modifier on 'alpha_lumi' has 2 constraints"
        ):
            Modifiers.model_validate([spec])


class TestCustomModifier:
    """HS3 v0.3's ``custom`` modifier scales a sample by a function's value.

    "A ``custom`` modifier is a multiplicative modifier that scales the sample
    with the value of an arbitrary function f defined in the top-level
    component ``functions``. The ``name`` of the modifier is the name of f.
    [...] Its parameters are the parameters of f; the components
    ``parameters``, ``data`` and ``constraints`` are not used for this type."
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md
    """

    SPEC: ClassVar[dict[str, str]] = {"name": "mu_scaled", "type": "custom"}

    def test_loads_and_dumps_back(self):
        (modifier,) = Modifiers.model_validate([self.SPEC])
        assert isinstance(modifier, CustomModifier)
        assert modifier.is_multiplicative
        assert modifier.model_dump() == self.SPEC

    def test_depends_on_its_function(self):
        assert CustomModifier(name="mu_scaled").dependencies == {"mu_scaled"}

    def test_scales_the_rates_by_the_function(self):
        modifier = CustomModifier(name="mu_scaled")
        context = Context({"mu_scaled": pt.constant(1.5)})
        rates = pt.constant([10.0, 20.0, 30.0])  # (B,) = (3,)
        np.testing.assert_allclose(
            modifier.apply(context, rates).eval(), [15.0, 30.0, 45.0]
        )

    def test_needs_a_name(self):
        with pytest.raises(ValidationError, match="name"):
            Modifiers.model_validate([{"type": "custom"}])

    @pytest.mark.parametrize(
        ("key", "value"),
        [("parameters", ["mu"]), ("constraints", [None]), ("data", {}), ("x", 1)],
    )
    def test_unused_key_is_rejected(self, key, value):
        """A key the spec gives no meaning for this type is an error, not ignored."""
        with pytest.raises(ValidationError, match=key):
            Modifiers.model_validate([{**self.SPEC, key: value}])

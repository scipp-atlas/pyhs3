"""
Tests for HistFactory modifier implementations.

Test coverage for all modifier types and their constraint handling.
"""

from __future__ import annotations

import math

import numpy as np
import pyhf.interpolators
import pytensor.tensor as pt
import pytest
from pydantic import ValidationError
from scipy.stats import norm as scipy_norm

from pyhs3.context import Context
from pyhs3.distributions.basic import GaussianDist, PoissonDist
from pyhs3.distributions.histfactory.data import SampleData
from pyhs3.distributions.histfactory.modifiers import (
    HistoSysData,
    HistoSysDataContents,
    HistoSysModifier,
    Modifiers,
    NormFactorModifier,
    NormSysData,
    NormSysModifier,
    ShapeFactorModifier,
    ShapeSysData,
    ShapeSysModifier,
    StatErrorData,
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
        modifier = NormFactorModifier(name="mu", parameter="mu")

        assert modifier.name == "mu"
        assert modifier.parameter == "mu"
        assert modifier.type == "normfactor"
        assert modifier.is_multiplicative
        assert not modifier.is_additive
        assert modifier.auxdata == 0.0
        assert modifier.constraint is None

    def test_normfactor_apply(self):
        """Test applying normfactor modifier."""
        modifier = NormFactorModifier(name="mu", parameter="mu")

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
            parameter="alpha_lumi",
            data=data,
            interpolation=CODE1,
            constraint="Gauss",
        )

        assert modifier.name == "lumi"
        assert modifier.parameter == "alpha_lumi"
        assert modifier.type == "normsys"
        assert modifier.is_multiplicative
        assert not modifier.is_additive
        assert modifier.constraint == "Gauss"
        assert modifier.auxdata == 0.0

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
            name="ns", parameter="alpha", data=data, interpolation=interpolation
        )
        context = Context({"alpha": pt.constant(np.float64(alpha))})

        factor = modifier.expression(context).eval()

        interpolator = pyhf_interpolator([[[[0.5], [1.0], [1.5]]]], subscribe=False)
        expected = pyhf.tensorlib.tolist(
            interpolator(pyhf.tensorlib.astensor([[alpha]]))
        )[0][0][0][0]
        np.testing.assert_allclose(factor, expected, rtol=1e-14)

    def test_normsys_apply_positive_alpha(self):
        """Test applying normsys modifier with positive alpha."""
        data = NormSysData(hi=1.2, lo=0.8)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, interpolation=CODE1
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
            name="lumi", parameter="alpha_lumi", data=data, interpolation=CODE1
        )

        # Set up context and rates
        context = Context({"alpha_lumi": pt.constant(-1.0)})
        rates = pt.constant([100.0, 200.0])

        # Apply modifier - should give lo value (0.8)
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([80.0, 160.0])  # 100*0.8, 200*0.8
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_normsys_make_constraint_gauss(self):
        """Test creating Gaussian constraint."""
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, constraint="Gauss"
        )

        context = Context({"alpha_lumi": pt.constant(0.0)})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should be a valid probability value
        assert isinstance(constraint_val, (float, np.floating, np.ndarray))
        assert constraint_val > 0

    def test_normsys_make_constraint_poisson(self):
        """Test creating Poisson constraint."""
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, constraint="Poisson"
        )

        # Create context and sample data
        context = Context({"alpha_lumi": pt.constant(1.0)})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        # Test constraint creation
        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should produce a positive constraint value
        assert constraint_val > 0

    def test_normsys_make_constraint_lognormal(self):
        """Test creating LogNormal constraint."""
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, constraint="LogNormal"
        )

        # Create context and sample data
        context = Context({"alpha_lumi": pt.constant(1.0)})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        # Test constraint creation
        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should produce a positive constraint value
        assert constraint_val > 0


class TestHistoSysModifier:
    """Test HistoSysModifier functionality."""

    def test_histosys_creation(self):
        """Test creating a histosys modifier."""
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0, 15.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)

        modifier = HistoSysModifier(
            name="shape_unc", parameter="alpha_shape", data=data, interpolation=CODE0
        )

        assert modifier.name == "shape_unc"
        assert modifier.parameter == "alpha_shape"
        assert modifier.type == "histosys"
        assert not modifier.is_multiplicative
        assert modifier.is_additive
        assert modifier.auxdata == 0.0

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
            name="shape_unc", parameter="alpha_shape", data=data, interpolation=CODE0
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
            name="shape_unc", parameter="alpha_shape", data=data, interpolation=CODE0
        )

        # Set up context and rates
        context = Context({"alpha_shape": pt.constant(-1.0)})
        rates = pt.constant([10.0, 20.0])

        # Apply modifier - should add (lo - nominal) = ([5,15] - [10,20]) = [-5,-5]
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([5.0, 15.0])  # Should equal lo values
        np.testing.assert_allclose(result_val, expected)

    def test_histosys_make_constraint_poisson(self):
        """Test creating Poisson constraint for histosys."""
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0, 15.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)

        modifier = HistoSysModifier(
            name="shape_unc",
            parameter="alpha_shape",
            data=data,
            interpolation=CODE0,
            constraint="Poisson",
        )

        # Create context and sample data
        context = Context({"alpha_shape": pt.constant(1.0)})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        # Test constraint creation
        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should produce a positive constraint value
        assert constraint_val > 0

    def test_histosys_make_constraint_lognormal(self):
        """Test creating LogNormal constraint for histosys."""
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0, 15.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)

        modifier = HistoSysModifier(
            name="shape_unc",
            parameter="alpha_shape",
            data=data,
            interpolation=CODE0,
            constraint="LogNormal",
        )

        # Create context and sample data
        context = Context({"alpha_shape": pt.constant(1.0)})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        # Test constraint creation
        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should produce a positive constraint value
        assert constraint_val > 0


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
        assert modifier.auxdata == []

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


class TestShapeSysModifier:
    """Test ShapeSysModifier functionality."""

    def test_shapesys_creation(self):
        """Test creating a shapesys modifier."""
        data = ShapeSysData(vals=[0.1, 0.15])
        modifier = ShapeSysModifier(
            name="uncorr_unc",
            parameters=["gamma_uncorr_bin0", "gamma_uncorr_bin1"],
            data=data,
        )

        assert modifier.name == "uncorr_unc"
        assert modifier.parameters == ["gamma_uncorr_bin0", "gamma_uncorr_bin1"]
        assert modifier.type == "shapesys"
        assert modifier.is_multiplicative
        assert not modifier.is_additive
        assert modifier.constraint == "Poisson"
        assert modifier.auxdata == [0.1, 0.15]

    def test_shapesys_apply(self):
        """Test applying shapesys modifier."""
        data = ShapeSysData(vals=[0.1, 0.15])
        modifier = ShapeSysModifier(
            name="uncorr_unc",
            parameters=["gamma_uncorr_bin0", "gamma_uncorr_bin1"],
            data=data,
        )

        # Set up context and rates
        context = Context(
            {
                "gamma_uncorr_bin0": pt.constant(1.05),
                "gamma_uncorr_bin1": pt.constant(0.95),
            }
        )
        rates = pt.constant([100.0, 200.0])

        # Apply modifier
        result = modifier.apply(context, rates)
        result_val = result.eval()

        expected = np.array([105.0, 190.0])  # 100*1.05, 200*0.95
        np.testing.assert_allclose(result_val, expected)

    def test_shapesys_make_constraint(self):
        """Test creating shapesys Poisson constraints."""
        data = ShapeSysData(vals=[0.06, 0.1346153846153846])
        modifier = ShapeSysModifier(
            name="uncorr_bkguncrt",
            parameters=["uncorr_bkguncrt_0", "uncorr_bkguncrt_1"],
            data=data,
        )

        context = Context(
            {
                "uncorr_bkguncrt_0": pt.constant(1.0),
                "uncorr_bkguncrt_1": pt.constant(1.0),
            }
        )
        sample_data = SampleData(contents=[50.0, 52.0], errors=[3.0, 3.5])

        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should be a valid probability value
        assert isinstance(constraint_val, (float, np.floating, np.ndarray))
        assert constraint_val > 0


class TestStatErrorModifier:
    """Test StatErrorModifier functionality."""

    def test_staterror_creation(self):
        """Test creating a staterror modifier."""
        data = StatErrorData(uncertainties=[1.0, 1.5])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            data=data,
        )

        assert modifier.name == "stat_unc"
        assert modifier.parameters == ["gamma_stat_bin0", "gamma_stat_bin1"]
        assert modifier.type == "staterror"
        assert modifier.is_multiplicative
        assert not modifier.is_additive
        assert modifier.constraint == "Gauss"
        assert modifier.auxdata == [1.0, 1.0]

    def test_staterror_apply(self):
        """Test applying staterror modifier."""
        data = StatErrorData(uncertainties=[1.0, 1.5])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            data=data,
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

    def test_staterror_make_constraint(self):
        """Test creating staterror Gaussian constraints."""
        data = StatErrorData(uncertainties=[2.0, 3.0])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            data=data,
        )

        context = Context(
            {"gamma_stat_bin0": pt.constant(1.0), "gamma_stat_bin1": pt.constant(1.0)}
        )
        sample_data = SampleData(contents=[50.0, 75.0], errors=[2.0, 3.0])

        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should be a valid probability value
        assert isinstance(constraint_val, (float, np.floating, np.ndarray))
        assert constraint_val > 0

    def test_staterror_empty_parameters_edge_case(self):
        """Test StatError edge case when parameters and uncertainties are empty."""
        # Create a StatError modifier with empty parameters/uncertainties
        data = StatErrorData(uncertainties=[])
        modifier = StatErrorModifier(name="stat", parameters=[], data=data)

        # Create context and sample data
        context = Context({})
        sample_data = SampleData(contents=[], errors=[])

        # Test constraint creation - should return constant 1.0 for empty case
        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        # Should return 1.0 when there are no constraints
        assert constraint_val == pytest.approx(1.0)

    def test_make_constraint_requires_data(self):
        """Test that make_constraint raises ValueError when data=None (BB-full mode guard).

        In BB-lite mode the StatErrorModifier carries no per-bin StatErrorData;
        make_constraint() must never be called on such a modifier (the channel
        builds the constraint at a higher level). This guards against accidentally
        calling the per-sample path in lite mode.
        """
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0"],
            data=None,
        )
        context = Context({"gamma_stat_bin0": pt.constant(1.0)})
        sample_data = SampleData(contents=[50.0], errors=[2.0])

        with pytest.raises(ValueError, match="data is required for BB-full mode"):
            modifier.make_constraint(context, sample_data)

    def test_make_constraint_poisson_constraint(self):
        """make_constraint() with constraint='Poisson' builds Poisson (not Gaussian) terms.

        For each bin: Poisson(tau | gamma * tau) where tau = (nominal / uncertainty)^2.
        """
        data = StatErrorData(uncertainties=[1.0, 2.0])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            constraint="Poisson",
            data=data,
        )

        context = Context(
            {"gamma_stat_bin0": pt.constant(1.0), "gamma_stat_bin1": pt.constant(1.0)}
        )
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = float(constraint.eval())

        # sigma_value = uncertainty/nominal = [1/10, 2/20] = [0.1, 0.1]
        # tau = 1/sigma_value^2 = [100, 100]
        # At gamma=1.0: Poisson(tau | tau) = exp(tau*log(tau) - tau - lgamma(tau+1))
        tau = np.array([1.0 / 0.1**2, 1.0 / 0.1**2])  # [100, 100]
        log_factors = (
            tau * np.log(tau) - tau - np.array([math.lgamma(t + 1.0) for t in tau])
        )
        expected = float(np.exp(np.sum(log_factors)))
        # rtol=1e-4 to accommodate PyTensor float32 gammaln precision
        np.testing.assert_allclose(constraint_val, expected, rtol=1e-4)

    def test_make_constraint_poisson_skips_zero_yield_bin(self):
        """make_constraint() with Poisson must skip bins where nominal_yield <= 0.

        When nominal_yield=0 the formula tau=(nu/sigma)^2 is undefined.  Without
        the skip the code fell back to sigma_value=1 → tau=1, silently inserting a
        spurious Poisson(1 | gamma) factor.
        """
        data = StatErrorData(uncertainties=[1.0, 1.0])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            constraint="Poisson",
            data=data,
        )

        context = Context(
            {"gamma_stat_bin0": pt.constant(1.0), "gamma_stat_bin1": pt.constant(1.0)}
        )
        # bin 0: nominal_yield=0 (skip), bin 1: nominal_yield=10 (include)
        sample_data = SampleData(contents=[0.0, 10.0], errors=[0.0, 1.0])

        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = float(constraint.eval())

        # Only bin 1 contributes: sigma_value=1/10=0.1, tau=100
        tau = 1.0 / 0.1**2  # 100
        log_factor = tau * np.log(tau) - tau - math.lgamma(tau + 1.0)
        expected = float(np.exp(log_factor))
        np.testing.assert_allclose(constraint_val, expected, rtol=1e-4)

    def test_make_constraint_poisson_all_bins_skipped(self):
        """make_constraint()/log_constraint() with Poisson return the
        no-constraint constant (1.0 / 0.0) when every bin has
        nominal_yield <= 0 and is therefore skipped, even though
        ``self.parameters`` is non-empty."""
        data = StatErrorData(uncertainties=[1.0, 1.0])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            constraint="Poisson",
            data=data,
        )
        context = Context(
            {"gamma_stat_bin0": pt.constant(1.0), "gamma_stat_bin1": pt.constant(1.0)}
        )
        sample_data = SampleData(contents=[0.0, 0.0], errors=[0.0, 0.0])

        constraint_val = float(modifier.make_constraint(context, sample_data).eval())
        assert constraint_val == pytest.approx(1.0)

        log_constraint_val = float(modifier.log_constraint(context, sample_data).eval())
        assert log_constraint_val == pytest.approx(0.0)


class TestModifierConstraintTypes:
    """Test different constraint types for modifiers."""

    def test_normsys_poisson_constraint(self):
        """Test normsys with Poisson constraint."""
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, constraint="Poisson"
        )

        context = Context({"alpha_lumi": pt.constant(1.0)})
        sample_data = SampleData(contents=[10.0], errors=[1.0])

        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        assert isinstance(constraint_val, (float, np.floating, np.ndarray))
        assert constraint_val > 0

    def test_normsys_lognormal_constraint(self):
        """Test normsys with LogNormal constraint."""
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, constraint="LogNormal"
        )

        context = Context(
            {"alpha_lumi": pt.constant(1.0)}
        )  # Use positive value for LogNormal
        sample_data = SampleData(contents=[10.0], errors=[1.0])

        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        assert isinstance(constraint_val, (float, np.floating, np.ndarray))
        # For LogNormal, may be very small but should be finite
        assert np.isfinite(constraint_val)

    def test_histosys_different_constraints(self):
        """Test histosys with different constraint types."""
        hi_contents = HistoSysDataContents(contents=[15.0])
        lo_contents = HistoSysDataContents(contents=[5.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)

        # Test Gaussian constraint (most common case)
        modifier_gauss = HistoSysModifier(
            name="shape_unc", parameter="alpha_shape", data=data, constraint="Gauss"
        )

        context = Context({"alpha_shape": pt.constant(0.0)})
        sample_data = SampleData(contents=[10.0], errors=[1.0])

        constraint = modifier_gauss.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        assert isinstance(constraint_val, (float, np.floating, np.ndarray))
        assert constraint_val > 0

        # Test Poisson constraint (should work but may be very small for x=0)
        modifier_poisson = HistoSysModifier(
            name="shape_unc", parameter="alpha_shape", data=data, constraint="Poisson"
        )

        constraint_poisson = modifier_poisson.make_constraint(context, sample_data)
        constraint_val_poisson = constraint_poisson.eval()

        assert isinstance(constraint_val_poisson, (float, np.floating, np.ndarray))
        # Poisson(x=1.0|mean=1.0) gives positive value
        assert constraint_val_poisson >= 0

        # Test LogNormal constraint with positive parameter (skip for now due to implementation issues)
        # modifier_lognormal = HistoSysModifier(
        #     name="shape_unc",
        #     parameter="alpha_shape",
        #     data=data,
        #     constraint="LogNormal"
        # )
        #
        # context_positive = Context({"alpha_shape": pt.constant(1.0)})
        # constraint_lognormal = modifier_lognormal.make_constraint(context_positive, sample_data)
        # constraint_val_lognormal = constraint_lognormal.eval()
        #
        # assert isinstance(constraint_val_lognormal, (float, np.floating, np.ndarray))
        # assert np.isfinite(constraint_val_lognormal)


class TestModifierEdgeCases:
    """Test edge cases and error conditions for modifiers."""

    def test_zero_nominal_yield_staterror(self):
        """Test staterror with zero nominal yield."""
        data = StatErrorData(uncertainties=[1.0])
        modifier = StatErrorModifier(
            name="stat_unc", parameters=["gamma_stat_bin0"], data=data
        )

        context = Context({"gamma_stat_bin0": pt.constant(1.0)})
        sample_data = SampleData(contents=[0.0], errors=[1.0])  # Zero nominal

        # Should handle gracefully and set sigma to 1.0
        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        assert isinstance(constraint_val, (float, np.floating, np.ndarray))
        assert constraint_val > 0

    def test_empty_parameters_staterror(self):
        """Test staterror with empty parameters list."""
        data = StatErrorData(uncertainties=[])
        modifier = StatErrorModifier(name="stat_unc", parameters=[], data=data)

        context = Context({})
        sample_data = SampleData(contents=[], errors=[])

        # Should return constant 1.0 for empty case
        constraint = modifier.make_constraint(context, sample_data)
        constraint_val = constraint.eval()

        assert constraint_val == 1.0

    def test_interpolation_method_variations(self):
        """Test different interpolation methods for normsys."""
        data_code1 = NormSysData(hi=1.2, lo=0.8)
        data_code4 = NormSysData(hi=1.2, lo=0.8)

        modifier_code1 = NormSysModifier(
            name="test1", parameter="alpha", data=data_code1, interpolation=CODE1
        )
        modifier_code4 = NormSysModifier(
            name="test4", parameter="alpha", data=data_code4, interpolation=CODE4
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


# ---------------------------------------------------------------------------
# Layer 2 of #243: log_constraint() on the modifier hierarchy.
#
# log_constraint() must agree with log(make_constraint()) at ordinary
# parameter values (where make_constraint() is representable in float64) and
# must stay finite where make_constraint() underflows to 0.0.
# ---------------------------------------------------------------------------


class TestLogConstraintParity:
    """log_constraint() == log(make_constraint()) at ordinary parameter values."""

    @pytest.mark.parametrize("constraint_type", ["Gauss", "Poisson", "LogNormal"])
    def test_normsys(self, constraint_type):
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, constraint=constraint_type
        )
        context = Context({"alpha_lumi": pt.constant(1.0, dtype="float64")})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        prob = float(modifier.make_constraint(context, sample_data).eval())
        log_prob = float(modifier.log_constraint(context, sample_data).eval())
        assert log_prob == pytest.approx(math.log(prob), rel=1e-10)

    @pytest.mark.parametrize("constraint_type", ["Gauss", "Poisson", "LogNormal"])
    def test_histosys(self, constraint_type):
        hi_contents = HistoSysDataContents(contents=[15.0, 25.0])
        lo_contents = HistoSysDataContents(contents=[5.0, 15.0])
        data = HistoSysData(hi=hi_contents, lo=lo_contents)
        modifier = HistoSysModifier(
            name="shape_unc",
            parameter="alpha_shape",
            data=data,
            interpolation=CODE0,
            constraint=constraint_type,
        )
        context = Context({"alpha_shape": pt.constant(1.0, dtype="float64")})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        prob = float(modifier.make_constraint(context, sample_data).eval())
        log_prob = float(modifier.log_constraint(context, sample_data).eval())
        assert log_prob == pytest.approx(math.log(prob), rel=1e-10)

    def test_shapesys(self):
        data = ShapeSysData(vals=[0.06, 0.1346153846153846])
        modifier = ShapeSysModifier(
            name="uncorr_bkguncrt",
            parameters=["uncorr_bkguncrt_0", "uncorr_bkguncrt_1"],
            data=data,
        )
        context = Context(
            {
                "uncorr_bkguncrt_0": pt.constant(1.02, dtype="float64"),
                "uncorr_bkguncrt_1": pt.constant(0.98, dtype="float64"),
            }
        )
        sample_data = SampleData(contents=[50.0, 52.0], errors=[3.0, 3.5])

        prob = float(modifier.make_constraint(context, sample_data).eval())
        log_prob = float(modifier.log_constraint(context, sample_data).eval())
        assert log_prob == pytest.approx(math.log(prob), rel=1e-8)

    @pytest.mark.parametrize("constraint_type", ["Gauss", "Poisson"])
    def test_staterror(self, constraint_type):
        data = StatErrorData(uncertainties=[2.0, 3.0])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            constraint=constraint_type,
            data=data,
        )
        context = Context(
            {
                "gamma_stat_bin0": pt.constant(1.02, dtype="float64"),
                "gamma_stat_bin1": pt.constant(0.98, dtype="float64"),
            }
        )
        sample_data = SampleData(contents=[50.0, 75.0], errors=[2.0, 3.0])

        prob = float(modifier.make_constraint(context, sample_data).eval())
        log_prob = float(modifier.log_constraint(context, sample_data).eval())
        assert log_prob == pytest.approx(math.log(prob), rel=1e-8)

    def test_staterror_poisson_skips_zero_yield_bin(self):
        """Parity must also hold when a zero-yield bin is skipped (Poisson)."""
        data = StatErrorData(uncertainties=[1.0, 1.0])
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0", "gamma_stat_bin1"],
            constraint="Poisson",
            data=data,
        )
        context = Context(
            {
                "gamma_stat_bin0": pt.constant(1.0, dtype="float64"),
                "gamma_stat_bin1": pt.constant(1.0, dtype="float64"),
            }
        )
        sample_data = SampleData(contents=[0.0, 10.0], errors=[0.0, 1.0])

        prob = float(modifier.make_constraint(context, sample_data).eval())
        log_prob = float(modifier.log_constraint(context, sample_data).eval())
        assert log_prob == pytest.approx(math.log(prob), rel=1e-8)

    def test_staterror_empty_parameters_edge_case(self):
        """log_constraint() with no parameters returns log(1.0) == 0.0."""
        data = StatErrorData(uncertainties=[])
        modifier = StatErrorModifier(name="stat", parameters=[], data=data)
        context = Context({})
        sample_data = SampleData(contents=[], errors=[])

        log_constraint = modifier.log_constraint(context, sample_data)
        assert float(log_constraint.eval()) == pytest.approx(0.0)

    def test_staterror_log_constraint_requires_data(self):
        """log_constraint() raises ValueError when data=None (BB-full mode guard),
        mirroring make_constraint()'s guard."""
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=["gamma_stat_bin0"],
            data=None,
        )
        context = Context({"gamma_stat_bin0": pt.constant(1.0, dtype="float64")})
        sample_data = SampleData(contents=[50.0], errors=[2.0])

        with pytest.raises(ValueError, match="data is required for BB-full mode"):
            modifier.log_constraint(context, sample_data)


class TestLogConstraintUnderflow:
    """log_constraint() stays finite where make_constraint() underflows to 0.0."""

    def test_normsys_gauss_alpha_40_matches_scipy_norm_logpdf(self):
        """At |alpha|=40 the Gaussian constraint underflows in probability
        space but log_constraint() must stay finite and match
        scipy.stats.norm.logpdf(alpha) (the constraint is N(0 | alpha, 1))."""
        data = NormSysData(hi=1.1, lo=0.9)
        modifier = NormSysModifier(
            name="lumi", parameter="alpha_lumi", data=data, constraint="Gauss"
        )
        context = Context({"alpha_lumi": pt.constant(40.0, dtype="float64")})
        sample_data = SampleData(contents=[10.0, 20.0], errors=[1.0, 2.0])

        prob = float(modifier.make_constraint(context, sample_data).eval())
        assert prob == 0.0  # probability-space underflow

        log_prob = float(modifier.log_constraint(context, sample_data).eval())
        assert math.isfinite(log_prob)
        assert log_prob == pytest.approx(float(scipy_norm.logpdf(40.0)), rel=1e-10)


def _spy_init_calls(monkeypatch, cls):
    """Wrap ``cls.__init__`` to count constructions, returning a mutable counter.

    Used to assert that per-bin constraint helpers build ONE vectorized
    GaussianDist/PoissonDist per modifier call instead of one scalar
    distribution object per bin (#230 review perf item).
    """
    calls = {"count": 0}
    original_init = cls.__init__

    def wrapped(self, *args, **kwargs):
        calls["count"] += 1
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(cls, "__init__", wrapped)
    return calls


class TestVectorizedBinConstraints:
    """Per-bin constraint helpers build ONE constraint distribution per modifier
    call (vectorized over bins), not one scalar distribution per bin.

    Structural regression test for the #230 review perf item: constructing a
    GaussianDist/PoissonDist per bin inflates Python-side graph construction,
    PyTensor compile time, and JAX traces for wide (many-bin) channels.
    """

    N_BINS = 8

    def test_shapesys_builds_one_poisson_per_call(self, monkeypatch):
        calls = _spy_init_calls(monkeypatch, PoissonDist)

        params = [f"gamma_{i}" for i in range(self.N_BINS)]
        vals = [0.1 + 0.01 * i for i in range(self.N_BINS)]
        modifier = ShapeSysModifier(
            name="uncorr_bkguncrt", parameters=params, data=ShapeSysData(vals=vals)
        )
        context = Context({p: pt.constant(1.0, dtype="float64") for p in params})
        sample_data = SampleData(
            contents=[100.0 + i for i in range(self.N_BINS)], errors=[5.0] * self.N_BINS
        )

        modifier.make_constraint(context, sample_data)
        assert calls["count"] == 1

        calls["count"] = 0
        modifier.log_constraint(context, sample_data)
        assert calls["count"] == 1

    @pytest.mark.parametrize("constraint_type", ["Gauss", "Poisson"])
    def test_staterror_bbfull_builds_one_dist_per_call(
        self, monkeypatch, constraint_type
    ):
        dist_cls = GaussianDist if constraint_type == "Gauss" else PoissonDist
        calls = _spy_init_calls(monkeypatch, dist_cls)

        params = [f"gamma_{i}" for i in range(self.N_BINS)]
        modifier = StatErrorModifier(
            name="stat_unc",
            parameters=params,
            constraint=constraint_type,
            data=StatErrorData(uncertainties=[2.0] * self.N_BINS),
        )
        context = Context({p: pt.constant(1.0, dtype="float64") for p in params})
        sample_data = SampleData(
            contents=[100.0 + i for i in range(self.N_BINS)], errors=[5.0] * self.N_BINS
        )

        modifier.make_constraint(context, sample_data)
        assert calls["count"] == 1

        calls["count"] = 0
        modifier.log_constraint(context, sample_data)
        assert calls["count"] == 1


#: One valid modifier of each type, as it appears in an HS3 v0.2 document.
VALID_MODIFIERS = {
    "normfactor": {"name": "mu", "type": "normfactor", "parameter": "mu"},
    "normsys": {
        "name": "lumi",
        "type": "normsys",
        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
        "parameter": "alpha_lumi",
        "data": {"hi": 1.1, "lo": 0.9},
        "constraint": "Gauss",
    },
    "histosys": {
        "name": "shape",
        "type": "histosys",
        "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
        "parameter": "alpha_shape",
        "data": {"hi": {"contents": [11.0]}, "lo": {"contents": [9.0]}},
        "constraint": "Gauss",
    },
    "shapefactor": {"name": "sf", "type": "shapefactor", "parameters": ["gamma_sf_0"]},
    "shapesys": {
        "name": "ss",
        "type": "shapesys",
        "parameters": ["gamma_ss_0"],
        "data": {"vals": [0.5]},
        "constraint": "Poisson",
    },
    "staterror": {
        "name": "staterror",
        "type": "staterror",
        "parameters": ["gamma_stat_0"],
        "constraint": "Poisson",
    },
}


class TestUnknownModifierKeys:
    """A key a modifier does not define is an error, not silently ignored.

    Ignoring one changes the likelihood without warning: for example ROOT's
    ``constraint_type`` on a ``staterror`` would leave pyhs3's default
    constraint in place.
    """

    @pytest.mark.parametrize("modifier_type", sorted(VALID_MODIFIERS))
    def test_valid_modifier_loads(self, modifier_type):
        (modifier,) = Modifiers.model_validate([VALID_MODIFIERS[modifier_type]])
        assert modifier.type == modifier_type

    @pytest.mark.parametrize("modifier_type", sorted(VALID_MODIFIERS))
    @pytest.mark.parametrize(
        "key", ["constraint_type", "constraint_name", "unexpected"]
    )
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
            parameter="alpha",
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
            parameter="alpha",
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

    def test_histosys_mult_is_not_implemented(self):
        """A multiplicative histosys is valid HS3 v0.3 that pyhs3 does not evaluate."""
        with pytest.raises(NotImplementedError, match="multiplicative histosys"):
            HistoSysModifier(
                name="hs",
                parameter="alpha",
                data=HistoSysData(
                    hi=HistoSysDataContents(contents=[12.0]),
                    lo=HistoSysDataContents(contents=[8.0]),
                ),
                interpolation={"type": "mult", "in": "poly6", "out": "exp"},
            )

    def test_unresolved_modifier_cannot_evaluate(self):
        """Without its own interpolation and no channel default, there is no response."""
        modifier = NormSysModifier(
            name="ns", parameter="alpha", data=NormSysData(hi=1.1, lo=0.9)
        )
        with pytest.raises(ValueError, match="no 'interpolation'"):
            modifier.expression(Context({"alpha": pt.constant(0.5)}))

    def test_serializes_interpolation_by_alias_and_omits_none(self):
        """``in`` is written as ``in``; a modifier without one writes no key."""
        with_own = NormSysModifier(
            name="ns",
            parameter="alpha",
            data=NormSysData(hi=1.1, lo=0.9),
            interpolation={"type": "mult", "in": "poly6", "out": "exp"},
        )
        without = NormSysModifier(
            name="ns", parameter="alpha", data=NormSysData(hi=1.1, lo=0.9)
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

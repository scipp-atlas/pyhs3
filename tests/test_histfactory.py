"""
Tests for HistFactory distribution implementation.

Test the HistFactoryDist class with various modifiers and configurations.
"""

from __future__ import annotations

import json
import platform
import warnings

import numpy as np
import pytensor.tensor as pt
import pytest
from pytensor import function

try:
    import pyhf

    HAS_PYHF = True
except ImportError:
    HAS_PYHF = False

from pydantic import ValidationError

import pyhs3
from pyhs3.axes import BinnedAxes
from pyhs3.context import Context
from pyhs3.distributions import HistFactoryDistChannel
from pyhs3.distributions.histfactory.modifiers import (
    HistoSysModifier,
    NormFactorModifier,
    NormSysModifier,
    ShapeFactorModifier,
    StatErrorModifier,
)


class TestHistFactoryDist:
    """Test the HistFactoryDist distribution."""

    def test_basic_creation(self):
        """Test basic HistFactoryDist creation."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [5.0, 3.0], "errors": [1.0, 1.0]},
                "modifiers": [],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        assert dist.name == "test_channel"
        assert dist.type == "histfactory_dist"
        assert len(dist.axes) == 1
        assert len(dist.samples) == 1

    def test_normfactor_modifier(self):
        """Test HistFactoryDist with normfactor modifier."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [5.0, 3.0], "errors": [1.0, 1.0]},
                "modifiers": [
                    {
                        "name": "mu_signal",
                        "type": "normfactor",
                        "parameters": ["mu_signal"],
                    }
                ],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Check that the distribution can be created
        assert dist.name == "test_channel"
        assert len(dist.samples[0].modifiers) == 1
        assert dist.samples[0].modifiers[0].type == "normfactor"

    def test_normsys_modifier(self):
        """Test HistFactoryDist with normsys modifier."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "background",
                "data": {"contents": [10.0, 8.0], "errors": [2.0, 2.0]},
                "modifiers": [
                    {
                        "name": "bkg_norm_sys",
                        "type": "normsys",
                        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                        "parameters": ["bkg_norm_sys"],
                        "data": {"hi": 1.1, "lo": 0.9},
                    }
                ],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Check that the distribution can be created
        assert dist.name == "test_channel"
        modifier = dist.samples[0].modifiers[0]
        assert modifier.type == "normsys"
        assert modifier.data.hi == 1.1
        assert modifier.data.lo == 0.9

    def test_histosys_modifier(self):
        """Test HistFactoryDist with histosys modifier."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [5.0, 3.0], "errors": [1.0, 1.0]},
                "modifiers": [
                    {
                        "name": "signal_shape_sys",
                        "type": "histosys",
                        "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
                        "parameters": ["signal_shape_sys"],
                        "data": {
                            "hi": {"contents": [0.5, 0.3]},
                            "lo": {"contents": [-0.4, -0.2]},
                        },
                    }
                ],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Check that the distribution can be created
        assert dist.name == "test_channel"
        modifier = dist.samples[0].modifiers[0]
        assert modifier.type == "histosys"
        assert len(modifier.data.hi.contents) == 2
        assert len(modifier.data.lo.contents) == 2

    def test_multiple_modifiers(self):
        """Test HistFactoryDist with multiple modifiers on one sample."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [5.0, 3.0], "errors": [1.0, 1.0]},
                "modifiers": [
                    {
                        "name": "mu_signal",
                        "type": "normfactor",
                        "parameters": ["mu_signal"],
                    },
                    {
                        "name": "lumi_sys",
                        "type": "normsys",
                        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                        "parameters": ["lumi_sys"],
                        "data": {"hi": 1.05, "lo": 0.95},
                    },
                ],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Check that the distribution can be created
        assert dist.name == "test_channel"
        assert len(dist.samples[0].modifiers) == 2
        assert dist.samples[0].modifiers[0].type == "normfactor"
        assert dist.samples[0].modifiers[1].type == "normsys"

    def test_multiple_samples(self):
        """Test HistFactoryDist with multiple samples."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [5.0, 3.0], "errors": [1.0, 1.0]},
                "modifiers": [
                    {
                        "name": "mu_signal",
                        "type": "normfactor",
                        "parameters": ["mu_signal"],
                    }
                ],
            },
            {
                "name": "background",
                "data": {"contents": [10.0, 8.0], "errors": [2.0, 2.0]},
                "modifiers": [
                    {
                        "name": "bkg_norm_sys",
                        "type": "normsys",
                        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                        "parameters": ["bkg_norm_sys"],
                        "data": {"hi": 1.1, "lo": 0.9},
                    }
                ],
            },
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Check that the distribution can be created
        assert dist.name == "test_channel"
        assert len(dist.samples) == 2
        assert dist.samples[0].name == "signal"
        assert dist.samples[1].name == "background"

    def test_bin_count_calculation(self):
        """Test calculation of total bins from axes."""
        # Single axis
        dist1 = HistFactoryDistChannel(
            name="test1",
            axes=[{"name": "x", "min": 0.0, "max": 10.0, "nbins": 5}],
            samples=[
                {
                    "name": "s1",
                    "data": {"contents": [1, 2, 3, 4, 5], "errors": [1, 1, 1, 1, 1]},
                    "modifiers": [],
                }
            ],
        )
        assert dist1._get_total_bins() == 5

        # Multiple axes (should multiply)
        dist2 = HistFactoryDistChannel(
            name="test2",
            axes=[
                {"name": "x", "min": 0.0, "max": 10.0, "nbins": 3},
                {"name": "y", "min": 0.0, "max": 5.0, "nbins": 2},
            ],
            samples=[
                {
                    "name": "s1",
                    "data": {
                        "contents": [1, 2, 3, 4, 5, 6],
                        "errors": [1, 1, 1, 1, 1, 1],
                    },
                    "modifiers": [],
                }
            ],
        )
        assert dist2._get_total_bins() == 6  # 3 * 2

    def test_invalid_bin_count(self):
        """Test error handling for mismatched bin counts."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {
                    "contents": [5.0, 3.0, 2.0],
                    "errors": [1.0, 1.0, 1.0],
                },  # 3 bins instead of 2
                "modifiers": [],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # This should raise an error when trying to process the sample

        context = Context({})  # Empty context for testing

        with pytest.raises(ValueError, match="Sample 'signal' has 3 bins, expected 2"):
            dist._process_sample(context, dist.samples[0], "signal", 2)


class TestHistFactoryExpression:
    """Test HistFactory distribution expression evaluation."""

    def test_simple_expression_evaluation(self):
        """Test that we can evaluate a simple HistFactory expression."""

        # Create a simple 2-bin HistFactory model
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [5.0, 3.0], "errors": [1.0, 1.0]},
                "modifiers": [
                    {
                        "name": "mu_signal",
                        "type": "normfactor",
                        "parameters": ["mu_signal"],
                    }
                ],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Create context with parameters
        mu_signal = pt.dscalar("mu_signal")
        observed_data = pt.dvector("observed_data")

        context = Context(
            {"mu_signal": mu_signal, "test_channel_observed": observed_data}
        )

        # Get the expression
        expr = dist.expression(context)

        # Compile function
        f = function([mu_signal, observed_data], expr)

        # Test evaluation with some values
        mu_val = 1.2  # Signal strength
        obs_val = np.array([6.0, 4.0])  # Observed counts

        result = f(mu_val, obs_val)

        # Should return a finite log probability
        assert np.isfinite(result)
        assert isinstance(result, (float, np.floating, np.ndarray))


class TestNormSysNonPositiveLo:
    """A ``normsys`` with ``lo <= 0`` gives a finite channel log-probability.

    The HS3 v0.3 ``{mult, poly6, exp}`` response takes ``log t := 0`` for
    ``t <= 0``, so the interior of ``|alpha| < 1`` is finite and the yield is
    the nominal at ``alpha = 0``.
    """

    @pytest.mark.parametrize("lo", [0.0, -0.2], ids=["lo_zero", "lo_negative"])
    def test_log_prob_and_gradient_are_finite(self, lo):
        samples = [
            {
                "name": "background",
                "data": {"contents": [20.0, 30.0], "errors": [1.0, 1.0]},
                "modifiers": [
                    {
                        "name": "bkg_norm",
                        "type": "normsys",
                        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                        "parameters": ["bkg_norm"],
                        "data": {"hi": 1.1, "lo": lo},
                    }
                ],
            },
        ]
        dist = HistFactoryDistChannel(
            name="SR",
            axes=[{"name": "x", "min": 0.0, "max": 2.0, "nbins": 2}],
            samples=samples,
        )

        bkg_norm = pt.dscalar("bkg_norm")
        observed = pt.dvector("SR_observed")
        context = Context({"bkg_norm": bkg_norm, "SR_observed": observed})
        log_prob = dist.log_expression(context)
        evaluate = function(
            [bkg_norm, observed],
            [dist.expected_rates(context), log_prob, pt.grad(log_prob, bkg_norm)],
        )

        rates, _, _ = evaluate(0.0, np.asarray([21.0, 29.0]))
        np.testing.assert_allclose(rates, [20.0, 30.0], rtol=1e-15)
        for alpha in (-0.5, 0.0, 0.5):
            _, value, gradient = evaluate(alpha, np.asarray([21.0, 29.0]))
            assert np.isfinite(value)
            assert np.isfinite(gradient)


@pytest.mark.skipif(not HAS_PYHF, reason="pyhf not available")
class TestPyhfPrecisionValidation:
    """Test precision validation against pyhf to prevent regressions.

    A channel holds its Poisson term only, so its log-probability matches
    pyhf's main-model logpdf; ``tests/test_hifa_pyhf.py`` compares the full
    likelihood, constraint terms included.
    """

    def test_normsys_precision_vs_pyhf(self):
        """Test that normsys achieves perfect precision vs pyhf."""

        # Test parameters that previously achieved 0.0 difference
        mu = 1.0
        bkg_norm = 0.5
        observed = 15.0

        # pyhf model
        pyhf_spec = {
            "channels": [
                {
                    "name": "singlechannel",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [10],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "background",
                            "data": [20],
                            "modifiers": [
                                {
                                    "name": "bkg_norm",
                                    "type": "normsys",
                                    "data": {"hi": 1.1, "lo": 0.9},
                                }
                            ],
                        },
                    ],
                }
            ]
        }

        pyhf_model = pyhf.Model(pyhf_spec)
        pyhf_params = [mu, bkg_norm]
        pyhf_expected = pyhf_model.expected_actualdata(pyhf_params)
        pyhf_logpdf = pyhf_model.mainlogpdf(
            np.array([observed]), np.asarray(pyhf_params, dtype=float)
        ).item()

        # pyhs3 model
        axes = [{"name": "observable", "min": 0.0, "max": 1.0, "nbins": 1}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [10.0], "errors": [1.0]},
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
                ],
            },
            {
                "name": "background",
                "data": {"contents": [20.0], "errors": [1.0]},
                "modifiers": [
                    {
                        "name": "bkg_norm",
                        "type": "normsys",
                        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                        "parameters": ["bkg_norm"],
                        "data": {"hi": 1.1, "lo": 0.9},
                    }
                ],
            },
        ]

        dist = HistFactoryDistChannel(name="singlechannel", axes=axes, samples=samples)

        # Create context
        mu_var = pt.dscalar("mu")
        bkg_norm_var = pt.dscalar("bkg_norm")
        observed_data_var = pt.dvector("singlechannel_observed")

        context = Context(
            {
                "mu": mu_var,
                "bkg_norm": bkg_norm_var,
                "singlechannel_observed": observed_data_var,
            }
        )

        # Get pyhs3 results
        expected_rates = dist._compute_expected_rates(context, 1)
        total_expr = dist.log_expression(context)

        rates_func = function([mu_var, bkg_norm_var], expected_rates)
        total_func = function([mu_var, bkg_norm_var, observed_data_var], total_expr)

        pyhs3_expected = rates_func(mu, bkg_norm)
        pyhs3_logpdf = total_func(mu, bkg_norm, np.array([observed]))

        precision = 1e-10 if platform.system() == "Windows" else 1e-14

        # Validate precision (use tight tolerances to prevent regression)
        assert pyhs3_expected[0] == pytest.approx(pyhf_expected[0], abs=precision), (
            f"Expected rates differ: pyhf={pyhf_expected[0]}, pyhs3={pyhs3_expected[0]}"
        )
        assert float(pyhs3_logpdf) == pytest.approx(pyhf_logpdf, abs=precision), (
            f"Log PDF differs: pyhf={pyhf_logpdf}, pyhs3={float(pyhs3_logpdf)}"
        )

    def test_histosys_precision_vs_pyhf(self):
        """Test that histosys constraint achieves perfect precision vs pyhf."""

        # Test parameters that should achieve high precision
        mu = 1.0
        alpha = 0.5
        observed = 12.0

        # pyhf model with histosys
        pyhf_spec = {
            "channels": [
                {
                    "name": "singlechannel",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [10],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "background",
                            "data": [20],
                            "modifiers": [
                                {
                                    "name": "alpha",
                                    "type": "histosys",
                                    "data": {"hi_data": [25], "lo_data": [15]},
                                }
                            ],
                        },
                    ],
                }
            ]
        }

        pyhf_model = pyhf.Model(pyhf_spec)
        # pyhf parameter order is ['alpha', 'mu'], not ['mu', 'alpha']
        pyhf_params = [alpha, mu]  # Correct order: [alpha, mu]
        pyhf_expected = pyhf_model.expected_actualdata(pyhf_params)
        pyhf_logpdf = pyhf_model.mainlogpdf(
            np.array([observed]), np.asarray(pyhf_params, dtype=float)
        ).item()

        # pyhs3 model with histosys
        axes = [{"name": "observable", "min": 0.0, "max": 1.0, "nbins": 1}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [10.0], "errors": [1.0]},
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
                ],
            },
            {
                "name": "background",
                "data": {"contents": [20.0], "errors": [1.0]},
                "modifiers": [
                    {
                        "name": "alpha",
                        "type": "histosys",
                        "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
                        "parameters": ["alpha"],
                        "data": {
                            "hi": {"contents": [25.0]},
                            "lo": {"contents": [15.0]},
                        },
                    }
                ],
            },
        ]

        dist = HistFactoryDistChannel(name="singlechannel", axes=axes, samples=samples)

        # Create context
        mu_var = pt.dscalar("mu")
        alpha_var = pt.dscalar("alpha")
        observed_data_var = pt.dvector("singlechannel_observed")

        context = Context(
            {
                "mu": mu_var,
                "alpha": alpha_var,
                "singlechannel_observed": observed_data_var,
            }
        )

        # Get pyhs3 results
        expected_rates = dist._compute_expected_rates(context, 1)
        total_expr = dist.log_expression(context)

        rates_func = function([mu_var, alpha_var], expected_rates)
        total_func = function([mu_var, alpha_var, observed_data_var], total_expr)

        pyhs3_expected = rates_func(mu, alpha)
        pyhs3_logpdf = total_func(mu, alpha, np.array([observed]))

        # Validate precision (use tight tolerances to prevent regression)
        assert pyhs3_expected[0] == pytest.approx(pyhf_expected[0], abs=1e-12), (
            f"Expected rates differ: pyhf={pyhf_expected[0]}, pyhs3={pyhs3_expected[0]}"
        )
        assert float(pyhs3_logpdf) == pytest.approx(pyhf_logpdf, abs=1e-12), (
            f"Log PDF differs: pyhf={pyhf_logpdf}, pyhs3={float(pyhs3_logpdf)}"
        )

    def test_staterror_precision_vs_pyhf(self):
        """Test that staterror achieves perfect precision vs pyhf."""

        # Test parameters that should achieve high precision (use less extreme values)
        mu = 1.0
        staterror_bin_0 = 1.0  # Use nominal value to avoid extreme constraint
        observed = 30.0  # Use expected value to avoid extreme Poisson

        # pyhf model with staterror
        pyhf_spec = {
            "channels": [
                {
                    "name": "singlechannel",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [10],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "background",
                            "data": [20],
                            "modifiers": [
                                {
                                    "name": "staterror_bin_0",
                                    "type": "staterror",
                                    "data": [0.1],
                                }
                            ],
                        },
                    ],
                }
            ]
        }

        pyhf_model = pyhf.Model(pyhf_spec)
        pyhf_params = [mu, staterror_bin_0]
        pyhf_expected = pyhf_model.expected_actualdata(pyhf_params)
        pyhf_logpdf = pyhf_model.mainlogpdf(
            np.array([observed]), np.asarray(pyhf_params, dtype=float)
        ).item()

        # pyhs3 model with staterror
        axes = [{"name": "observable", "min": 0.0, "max": 1.0, "nbins": 1}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [10.0], "errors": [1.0]},
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
                ],
            },
            {
                "name": "background",
                "data": {"contents": [20.0], "errors": [2.0]},
                "modifiers": [
                    {
                        "name": "staterror_bin_0",
                        "type": "staterror",
                        "parameters": ["staterror_bin_0"],
                    }
                ],
            },
        ]

        dist = HistFactoryDistChannel(
            name="singlechannel",
            axes=axes,
            samples=samples,
        )

        # Create context
        mu_var = pt.dscalar("mu")
        staterror_bin_0_var = pt.dscalar("staterror_bin_0")
        observed_data_var = pt.dvector("singlechannel_observed")

        context = Context(
            {
                "mu": mu_var,
                "staterror_bin_0": staterror_bin_0_var,
                "singlechannel_observed": observed_data_var,
            }
        )

        # Get pyhs3 results
        expected_rates = dist._compute_expected_rates(context, 1)
        total_expr = dist.log_expression(context)

        rates_func = function([mu_var, staterror_bin_0_var], expected_rates)
        total_func = function(
            [mu_var, staterror_bin_0_var, observed_data_var], total_expr
        )

        pyhs3_expected = rates_func(mu, staterror_bin_0)
        pyhs3_logpdf = total_func(mu, staterror_bin_0, np.array([observed]))

        # Validate precision (use reasonable tolerances for staterror)
        assert pyhs3_expected[0] == pytest.approx(pyhf_expected[0], abs=1e-12), (
            f"Expected rates differ: pyhf={pyhf_expected[0]}, pyhs3={pyhs3_expected[0]}"
        )
        assert float(pyhs3_logpdf) == pytest.approx(pyhf_logpdf, abs=1e-12), (
            f"Log PDF differs: pyhf={pyhf_logpdf}, pyhs3={float(pyhs3_logpdf)}"
        )

    def test_staterror_lite_precision_vs_pyhf(self):
        """Test that a staterror shared by two samples (one gamma) achieves perfect
        precision vs pyhf.

        pyhf scales every sample carrying a staterror of one name by the same
        gamma; pyhs3 must produce identical expected rates and Poisson term.
        """
        mu = 1.0
        gamma = 1.0  # staterror gamma at nominal
        observed = 30.0  # signal(10) + bkg1(15) + bkg2(5) = 30

        # pyhf: two backgrounds with the same staterror name
        # pyhf combines sigma_total = sqrt(3^2 + 4^2) = 5 over nu_total = 15+5 = 20
        pyhf_spec = {
            "channels": [
                {
                    "name": "singlechannel",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [10],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "background1",
                            "data": [15],
                            "modifiers": [
                                {
                                    "name": "stat_error",
                                    "type": "staterror",
                                    "data": [3.0],
                                }
                            ],
                        },
                        {
                            "name": "background2",
                            "data": [5],
                            "modifiers": [
                                {
                                    "name": "stat_error",
                                    "type": "staterror",
                                    "data": [4.0],
                                }
                            ],
                        },
                    ],
                }
            ]
        }

        pyhf_model = pyhf.Model(pyhf_spec)
        pyhf_params = [mu, gamma]
        pyhf_expected = pyhf_model.expected_actualdata(pyhf_params)
        pyhf_logpdf = pyhf_model.mainlogpdf(
            np.array([observed]), np.asarray(pyhf_params, dtype=float)
        ).item()

        # pyhs3 lite mode: signal + 2 backgrounds with shared staterror parameters
        # errors match pyhf staterror data so sigma_combined = sqrt(3^2+4^2) = 5
        axes = [{"name": "observable", "min": 0.0, "max": 1.0, "nbins": 1}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [10.0], "errors": [1.0]},
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
                ],
            },
            {
                "name": "background1",
                "data": {"contents": [15.0], "errors": [3.0]},
                "modifiers": [
                    {
                        "name": "stat_error",
                        "type": "staterror",
                        "parameters": ["stat_error"],
                    }
                ],
            },
            {
                "name": "background2",
                "data": {"contents": [5.0], "errors": [4.0]},
                "modifiers": [
                    {
                        "name": "stat_error",
                        "type": "staterror",
                        "parameters": ["stat_error"],
                    }
                ],
            },
        ]

        dist = HistFactoryDistChannel(
            name="singlechannel",
            axes=axes,
            samples=samples,
        )

        # Create symbolic context
        mu_var = pt.dscalar("mu")
        gamma_var = pt.dscalar("stat_error")
        observed_data_var = pt.dvector("singlechannel_observed")

        context = Context(
            {
                "mu": mu_var,
                "stat_error": gamma_var,
                "singlechannel_observed": observed_data_var,
            }
        )

        expected_rates = dist._compute_expected_rates(context, 1)
        total_expr = dist.log_expression(context)

        rates_func = function([mu_var, gamma_var], expected_rates)
        total_func = function([mu_var, gamma_var, observed_data_var], total_expr)

        pyhs3_expected = rates_func(mu, gamma)
        pyhs3_logpdf = total_func(mu, gamma, np.array([observed]))

        assert pyhs3_expected[0] == pytest.approx(pyhf_expected[0], abs=1e-12), (
            f"Expected rates differ: pyhf={pyhf_expected[0]}, pyhs3={pyhs3_expected[0]}"
        )
        assert float(pyhs3_logpdf) == pytest.approx(pyhf_logpdf, abs=1e-12), (
            f"Log PDF differs: pyhf={pyhf_logpdf}, pyhs3={float(pyhs3_logpdf)}"
        )

    def test_shapesys_precision_vs_pyhf(self):
        """Test that a shapefactor matches pyhf's shapesys yields and Poisson term."""

        # Test parameters that should achieve high precision
        mu = 1.0
        gamma_0 = 0.9
        observed = 16.0

        # pyhf model with shapesys
        pyhf_spec = {
            "channels": [
                {
                    "name": "singlechannel",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [10],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "background",
                            "data": [20],
                            "modifiers": [
                                {"name": "shape_bkg", "type": "shapesys", "data": [25]}
                            ],
                        },
                    ],
                }
            ]
        }

        pyhf_model = pyhf.Model(pyhf_spec)
        pyhf_params = [mu, gamma_0]
        pyhf_expected = pyhf_model.expected_actualdata(pyhf_params)
        pyhf_logpdf = pyhf_model.mainlogpdf(
            np.array([observed]), np.asarray(pyhf_params, dtype=float)
        ).item()

        # pyhs3 model with shapesys
        axes = [{"name": "observable", "min": 0.0, "max": 1.0, "nbins": 1}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [10.0], "errors": [1.0]},
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
                ],
            },
            {
                "name": "background",
                "data": {"contents": [20.0], "errors": [1.0]},
                "modifiers": [
                    {
                        "name": "shape_bkg",
                        "type": "shapefactor",
                        "parameters": ["gamma_0"],
                    }
                ],
            },
        ]

        dist = HistFactoryDistChannel(name="singlechannel", axes=axes, samples=samples)

        # Create context
        mu_var = pt.dscalar("mu")
        gamma_0_var = pt.dscalar("gamma_0")
        observed_data_var = pt.dvector("singlechannel_observed")

        context = Context(
            {
                "mu": mu_var,
                "gamma_0": gamma_0_var,
                "singlechannel_observed": observed_data_var,
            }
        )

        # Get pyhs3 results
        expected_rates = dist._compute_expected_rates(context, 1)
        total_expr = dist.log_expression(context)

        rates_func = function([mu_var, gamma_0_var], expected_rates)
        total_func = function([mu_var, gamma_0_var, observed_data_var], total_expr)

        pyhs3_expected = rates_func(mu, gamma_0)
        pyhs3_logpdf = total_func(mu, gamma_0, np.array([observed]))

        # Validate precision (use reasonable tolerances for shapesys)
        assert pyhs3_expected[0] == pytest.approx(pyhf_expected[0], abs=1e-12), (
            f"Expected rates differ: pyhf={pyhf_expected[0]}, pyhs3={pyhs3_expected[0]}"
        )
        assert float(pyhs3_logpdf) == pytest.approx(pyhf_logpdf, abs=1e-12), (
            f"Log PDF differs: pyhf={pyhf_logpdf}, pyhs3={float(pyhs3_logpdf)}"
        )

    def test_multiple_samples_expression(self):
        """Test HistFactory with multiple samples."""

        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [2.0, 1.5], "errors": [0.5, 0.5]},
                "modifiers": [
                    {
                        "name": "mu_signal",
                        "type": "normfactor",
                        "parameters": ["mu_signal"],
                    }
                ],
            },
            {
                "name": "background",
                "data": {"contents": [8.0, 6.5], "errors": [1.5, 1.5]},
                "modifiers": [],
            },
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Create context
        mu_signal = pt.dscalar("mu_signal")
        observed_data = pt.dvector("observed_data")

        context = Context(
            {"mu_signal": mu_signal, "test_channel_observed": observed_data}
        )

        # Get the expression
        expr = dist.expression(context)

        # Compile function
        f = function([mu_signal, observed_data], expr)

        # Test evaluation
        mu_val = 1.0
        obs_val = np.array([10.0, 8.0])  # Total expected: [10.0, 8.0] with mu=1

        result = f(mu_val, obs_val)
        assert np.isfinite(result)


@pytest.mark.parametrize(
    ("pars"),
    [[i, j, k] for i in [0.1, 1.0] for j in [0.1, 1.0] for k in [0.1, 1.0]],
)
def test_simplemodel_uncorrelated_pyhf(pars, datadir):
    """
    To convert the pyhf simplemodel in HiFa JSON to HS3 JSON:

        $ pyhf xml2json <hifa.json> --output-dir hs3
        $ cd hs3
        $ hist2workspace FitConfig.xml
        $ root -b config/FitConfig_combined_measurement_model.root
        root [1] combined
        (RooWorkspace *) 0x1362aac00
        root [2] auto mytool = RooJSONFactoryWSTool(*combined);
        root [3] mytool.exportJSON("<hs3.json>")
        (bool) true
    """
    ws_pyhf = pyhf.Workspace(
        json.loads(
            datadir.joinpath(
                "simplemodel_uncorrelated-background_hifa.json"
            ).read_text()
        )
    )
    model_pyhf = ws_pyhf.model()
    data_pyhf = ws_pyhf.data(model_pyhf)

    ws_pyhs3 = pyhs3.Workspace(
        **json.loads(
            datadir.joinpath("simplemodel_uncorrelated-background_hs3.json").read_text()
        )
    )
    model_pyhs3 = ws_pyhs3.model(domain="simPdf_asimovData_nuisance_parameters")

    # Get observed data
    obs_data = None
    for data_item in ws_pyhs3.data.root:
        if data_item.name == "obsData_singlechannel":
            obs_data = data_item.contents
            break

    # Map pyhf parameters to pyhs3 parameters
    # pyhf_params = model_pyhf.config.par_names
    # ['mu', 'uncorr_bkguncrt[0]', 'uncorr_bkguncrt[1]']

    # Get default parameter values from workspace
    default_values = {}
    if ws_pyhs3.parameter_points:
        for param_obj in ws_pyhs3.parameter_points[0].parameters:
            default_values[param_obj.name] = param_obj.value

    # Create parameter dictionary for pyhs3
    pyhs3_params = {
        "model_singlechannel_observed": np.array(obs_data),
        "mu": np.array(pars[0]),  # pyhf: 'mu' -> pyhs3: 'mu'
        "uncorr_bkguncrt_0": np.array(
            pars[1]
        ),  # pyhf: 'uncorr_bkguncrt[0]' -> pyhs3: 'uncorr_bkguncrt_0'
        "uncorr_bkguncrt_1": np.array(
            pars[2]
        ),  # pyhf: 'uncorr_bkguncrt[1]' -> pyhs3: 'uncorr_bkguncrt_1'
        "Lumi": np.array(1.0),
    }

    # The channel holds the Poisson term only: pyhf's main model.
    main_pyhf = np.asarray(data_pyhf[: model_pyhf.config.nmaindata])
    pyhf_result = np.exp(model_pyhf.mainlogpdf(main_pyhf, np.asarray(pars)))
    pyhs3_result = model_pyhs3.pdf("model_singlechannel", **pyhs3_params)

    # Compare PDF values - extract scalar from arrays if needed
    pyhf_scalar = (
        pyhf_result[0]
        if hasattr(pyhf_result, "__len__") and len(pyhf_result) == 1
        else pyhf_result
    )
    pyhs3_scalar = (
        float(pyhs3_result)
        if hasattr(pyhs3_result, "shape") and pyhs3_result.shape == ()
        else pyhs3_result
    )

    assert pyhs3_scalar == pytest.approx(pyhf_scalar)

    # Test logpdf (suppress warnings for log(0) = -inf)
    pyhf_logresult = model_pyhf.mainlogpdf(main_pyhf, np.asarray(pars))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pyhs3_logresult = model_pyhs3.logpdf("model_singlechannel", **pyhs3_params)

    # Compare logpdf values - extract scalar from arrays if needed
    pyhf_log_scalar = (
        pyhf_logresult[0]
        if hasattr(pyhf_logresult, "__len__") and len(pyhf_logresult) == 1
        else pyhf_logresult
    )
    pyhs3_log_scalar = (
        float(pyhs3_logresult)
        if hasattr(pyhs3_logresult, "shape") and pyhs3_logresult.shape == ()
        else pyhs3_logresult
    )

    assert pyhs3_log_scalar == pytest.approx(pyhf_log_scalar)


@pytest.mark.parametrize(
    ("pars"),
    [[i, j] for i in [0.1, 1.0] for j in [-1.0, 0.0, 1.0]],
)
def test_simplemodel_correlated_pyhf(pars, datadir):
    """
    Test correlated background model with histosys modifier.

    This covers the additive modifier path in HistFactoryDistChannel._process_sample.
    """
    ws_pyhf = pyhf.Workspace(
        json.loads(
            datadir.joinpath("simplemodel_correlated-background_hifa.json").read_text()
        )
    )
    model_pyhf = ws_pyhf.model()
    data_pyhf = ws_pyhf.data(model_pyhf)

    ws_pyhs3 = pyhs3.Workspace(
        **json.loads(
            datadir.joinpath("simplemodel_correlated-background_hs3.json").read_text()
        )
    )
    model_pyhs3 = ws_pyhs3.model(domain="simPdf_asimovData_nuisance_parameters")

    # Get observed data
    obs_data = None
    for data_item in ws_pyhs3.data.root:
        if data_item.name == "obsData_singlechannel":
            obs_data = data_item.contents
            break

    # Map pyhf parameters to pyhs3 parameters
    # pyhf_params = model_pyhf.config.par_names
    # ['correlated_bkg_uncertainty', 'mu']

    # Get default parameter values from workspace
    default_values = {}
    if ws_pyhs3.parameter_points:
        for param_obj in ws_pyhs3.parameter_points[0].parameters:
            default_values[param_obj.name] = param_obj.value

    # Create parameter dictionary for pyhs3
    pyhs3_params = {
        "model_singlechannel_observed": np.array(obs_data),
        "alpha_correlated_bkg_uncertainty": np.array(pars[1]),  # histosys parameter
        "mu": np.array(pars[0]),  # signal strength
        "Lumi": np.array(1.0),
    }

    # pyhf expects parameters in a specific order
    pyhf_pars = [pars[1], pars[0]]  # [correlated_bkg_uncertainty, mu]
    # The channel holds the Poisson term only: pyhf's main model.
    main_pyhf = np.asarray(data_pyhf[: model_pyhf.config.nmaindata])
    pyhf_result = np.exp(model_pyhf.mainlogpdf(main_pyhf, np.asarray(pyhf_pars)))
    pyhs3_result = model_pyhs3.pdf("model_singlechannel", **pyhs3_params)

    # Compare PDF values - extract scalar from arrays if needed
    pyhf_scalar = (
        pyhf_result[0]
        if hasattr(pyhf_result, "__len__") and len(pyhf_result) == 1
        else pyhf_result
    )
    pyhs3_scalar = (
        float(pyhs3_result)
        if hasattr(pyhs3_result, "shape") and pyhs3_result.shape == ()
        else pyhs3_result
    )

    assert pyhs3_scalar == pytest.approx(pyhf_scalar)

    # Test logpdf (suppress warnings for log(0) = -inf)
    pyhf_logresult = model_pyhf.mainlogpdf(main_pyhf, np.asarray(pyhf_pars))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pyhs3_logresult = model_pyhs3.logpdf("model_singlechannel", **pyhs3_params)

    # Compare logpdf values - extract scalar from arrays if needed
    pyhf_log_scalar = (
        pyhf_logresult[0]
        if hasattr(pyhf_logresult, "__len__") and len(pyhf_logresult) == 1
        else pyhf_logresult
    )
    pyhs3_log_scalar = (
        float(pyhs3_logresult)
        if hasattr(pyhs3_logresult, "shape") and pyhs3_logresult.shape == ()
        else pyhs3_logresult
    )

    assert pyhs3_log_scalar == pytest.approx(pyhf_log_scalar)


class TestHistFactoryAdditiveModifierPath:
    """Test the additive modifier path in HistFactoryDistChannel._process_sample."""

    def test_additive_modifier_from_context(self):
        """Test that additive modifiers are correctly applied when pre-computed in context."""
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "background",
                "data": {"contents": [50.0, 52.0], "errors": [1.0, 1.0]},
                "modifiers": [
                    {
                        "name": "shape_sys",
                        "type": "histosys",
                        "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
                        "parameters": ["alpha_shape"],
                        "data": {
                            "hi": {"contents": [55.0, 45.0]},
                            "lo": {"contents": [45.0, 55.0]},
                        },
                    }
                ],
            }
        ]

        dist = HistFactoryDistChannel(name="test_channel", axes=axes, samples=samples)

        # Create context with pre-computed modifier result
        # This simulates the dependency graph having already computed the modifier's contribution
        modifier_graph_name = "test_channel/0/0/histosys"
        observed_data = pt.dvector("test_channel_observed")

        # Pre-compute the additive variation (this would normally be done by the dependency graph)
        # At alpha=0.5, interpolation gives halfway between nominal and hi
        additive_variation = pt.constant([2.5, -3.5])  # (55-50)/2, (45-52)/2

        context = Context(
            {
                "test_channel_observed": observed_data,
                "alpha_shape": pt.constant(0.5),
                modifier_graph_name: additive_variation,  # Pre-computed result in context
            }
        )

        # Get the expression - this should use the pre-computed value from context
        expr = dist.log_expression(context)

        # Compile function
        f = function([observed_data], expr)

        # Test evaluation
        obs_val = np.array([53.0, 49.0])  # Close to expected [52.5, 48.5]
        result = f(obs_val)

        # Should return a finite log probability
        assert np.isfinite(result)


class TestModifierExpressions:
    """Test modifier expression methods for dependency graph evaluation."""

    def test_normsys_expression(self):
        """Test NormSysModifier.expression() method."""

        modifier = NormSysModifier(
            name="test_normsys",
            parameters=["alpha_test"],
            data={"hi": 1.1, "lo": 0.9},
            interpolation={"type": "mult", "in": "poly6", "out": "exp"},
        )

        # Create context with parameter
        alpha_test = pt.dscalar("alpha_test")
        context = Context({"alpha_test": alpha_test})

        # Get expression
        expr = modifier.expression(context)

        # Compile and test
        f = function([alpha_test], expr)

        # Test at different parameter values
        assert f(0.0) == pytest.approx(1.0)  # nominal
        assert f(1.0) == pytest.approx(1.1)  # +1 sigma
        assert f(-1.0) == pytest.approx(0.9)  # -1 sigma

    def test_histosys_expression(self):
        """Test HistoSysModifier.expression() method."""

        modifier = HistoSysModifier(
            name="test_histosys",
            parameters=["alpha_shape"],
            data={
                "hi": {"contents": [6.0, 4.0]},
                "lo": {"contents": [4.0, 6.0]},
            },
        )

        # Create context with parameter
        alpha_shape = pt.dscalar("alpha_shape")
        context = Context({"alpha_shape": alpha_shape})

        # Get expression (should return parameter value for dependency tracking)
        expr = modifier.expression(context)

        # Compile and test
        f = function([alpha_shape], expr)

        # HistoSys expression returns the parameter value for dependency tracking
        assert f(0.0) == pytest.approx(0.0)
        assert f(0.5) == pytest.approx(0.5)
        assert f(1.0) == pytest.approx(1.0)

    def test_shapefactor_expression(self):
        """Test ShapeFactorModifier.expression() method."""

        modifier = ShapeFactorModifier(
            name="test_shapefactor",
            parameters=["gamma_0", "gamma_1"],
        )

        # Create context with parameters
        gamma_0 = pt.dscalar("gamma_0")
        gamma_1 = pt.dscalar("gamma_1")
        context = Context({"gamma_0": gamma_0, "gamma_1": gamma_1})

        # Get expression
        expr = modifier.expression(context)

        # Compile and test
        f = function([gamma_0, gamma_1], expr)

        # Test with various values
        result = f(1.0, 1.0)
        assert len(result) == 2
        assert result[0] == pytest.approx(1.0)
        assert result[1] == pytest.approx(1.0)

        result = f(0.8, 1.2)
        assert result[0] == pytest.approx(0.8)
        assert result[1] == pytest.approx(1.2)

    def test_staterror_expression(self):
        """Test StatErrorModifier.expression() method."""

        modifier = StatErrorModifier(
            name="test_staterror",
            parameters=["staterror_bin_0", "staterror_bin_1"],
        )

        # Create context with parameters
        staterror_bin_0 = pt.dscalar("staterror_bin_0")
        staterror_bin_1 = pt.dscalar("staterror_bin_1")
        context = Context(
            {
                "staterror_bin_0": staterror_bin_0,
                "staterror_bin_1": staterror_bin_1,
            }
        )

        # Get expression
        expr = modifier.expression(context)

        # Compile and test
        f = function([staterror_bin_0, staterror_bin_1], expr)

        # Test with various values
        result = f(1.0, 1.0)
        assert len(result) == 2
        assert result[0] == pytest.approx(1.0)
        assert result[1] == pytest.approx(1.0)

        result = f(0.95, 1.05)
        assert result[0] == pytest.approx(0.95)
        assert result[1] == pytest.approx(1.05)

    def test_normfactor_apply_equals_rates_times_expression(self):
        """apply(ctx, rates) must equal rates * expression(ctx) for NormFactorModifier."""
        modifier = NormFactorModifier(name="mu", parameters=["mu"])

        mu_var = pt.dscalar("mu")
        rates_var = pt.dvector("rates")
        context = Context({"mu": mu_var})

        expr_apply = modifier.apply(context, rates_var)
        expr_product = rates_var * modifier.expression(context)

        f_apply = function([mu_var, rates_var], expr_apply)
        f_product = function([mu_var, rates_var], expr_product)

        np.testing.assert_allclose(
            f_apply(2.0, [10.0, 20.0]), f_product(2.0, [10.0, 20.0])
        )
        np.testing.assert_allclose(
            f_apply(0.5, [10.0, 20.0]), f_product(0.5, [10.0, 20.0])
        )

    def test_normsys_apply_equals_rates_times_expression(self):
        """apply(ctx, rates) must equal rates * expression(ctx) for NormSysModifier."""
        modifier = NormSysModifier(
            name="alpha",
            parameters=["alpha"],
            data={"hi": 1.2, "lo": 0.8},
            interpolation={"type": "mult", "in": "poly6", "out": "exp"},
        )

        alpha_var = pt.dscalar("alpha")
        rates_var = pt.dvector("rates")
        context = Context({"alpha": alpha_var})

        expr_apply = modifier.apply(context, rates_var)
        expr_product = rates_var * modifier.expression(context)

        f_apply = function([alpha_var, rates_var], expr_apply)
        f_product = function([alpha_var, rates_var], expr_product)

        np.testing.assert_allclose(
            f_apply(0.5, [10.0, 20.0]), f_product(0.5, [10.0, 20.0])
        )
        np.testing.assert_allclose(
            f_apply(-0.5, [10.0, 20.0]), f_product(-0.5, [10.0, 20.0])
        )
        np.testing.assert_allclose(
            f_apply(0.0, [10.0, 20.0]), f_product(0.0, [10.0, 20.0])
        )

    def test_shapefactor_apply_equals_rates_times_expression(self):
        """apply(ctx, rates) must equal rates * expression(ctx) for ShapeFactorModifier."""
        modifier = ShapeFactorModifier(name="gamma", parameters=["gamma_0", "gamma_1"])

        g0 = pt.dscalar("gamma_0")
        g1 = pt.dscalar("gamma_1")
        rates_var = pt.dvector("rates")
        context = Context({"gamma_0": g0, "gamma_1": g1})

        expr_apply = modifier.apply(context, rates_var)
        expr_product = rates_var * modifier.expression(context)

        f_apply = function([g0, g1, rates_var], expr_apply)
        f_product = function([g0, g1, rates_var], expr_product)

        np.testing.assert_allclose(
            f_apply(1.2, 0.8, [10.0, 20.0]), f_product(1.2, 0.8, [10.0, 20.0])
        )


class TestHistFactoryChannelHistConversion:
    """Tests for HistFactoryDistChannel.to_hist() method."""

    def test_to_hist_single_sample_1d(self):
        """Test HistFactoryDistChannel.to_hist() with single sample and 1D binning."""
        axes = [{"name": "mass", "min": 100.0, "max": 150.0, "nbins": 5}]
        samples = [
            {
                "name": "signal",
                "data": {
                    "contents": [10.0, 20.0, 15.0, 25.0, 18.0],
                    "errors": [3.0, 4.0, 3.5, 4.5, 4.0],
                },
                "modifiers": [],
            }
        ]

        channel = HistFactoryDistChannel(name="SR", axes=axes, samples=samples)
        h = channel.to_hist()

        # Check that we have 2 axes: categorical sample + mass
        assert len(h.axes) == 2

        # Check first axis is categorical with sample names (labeled "process")
        assert h.axes[0].name == "process"
        assert list(h.axes[0]) == ["signal"]

        # Check second axis is the mass axis
        assert h.axes[1].name == "mass"
        assert h.axes[1].size == 5

        # Check values for the single sample
        assert np.array_equal(h["signal", :].values(), [10.0, 20.0, 15.0, 25.0, 18.0])

        # Check variances
        expected_variances = np.square([3.0, 4.0, 3.5, 4.5, 4.0])
        assert np.allclose(h["signal", :].variances(), expected_variances)

    def test_to_hist_multiple_samples_1d(self):
        """Test HistFactoryDistChannel.to_hist() with multiple samples and 1D binning."""
        axes = [{"name": "observable", "min": 0.0, "max": 4.0, "nbins": 4}]
        samples = [
            {
                "name": "signal",
                "data": {
                    "contents": [5.0, 8.0, 12.0, 7.0],
                    "errors": [2.0, 2.5, 3.0, 2.3],
                },
                "modifiers": [],
            },
            {
                "name": "background",
                "data": {
                    "contents": [15.0, 18.0, 14.0, 16.0],
                    "errors": [3.5, 4.0, 3.7, 3.9],
                },
                "modifiers": [],
            },
        ]

        channel = HistFactoryDistChannel(name="channel1", axes=axes, samples=samples)
        h = channel.to_hist()

        # Check axes
        assert len(h.axes) == 2
        assert h.axes[0].name == "process"
        assert list(h.axes[0]) == ["signal", "background"]
        assert h.axes[1].name == "observable"

        # Check values for both samples
        assert np.array_equal(h["signal", :].values(), [5.0, 8.0, 12.0, 7.0])
        assert np.array_equal(h["background", :].values(), [15.0, 18.0, 14.0, 16.0])

        # Check variances for both samples
        assert np.allclose(h["signal", :].variances(), np.square([2.0, 2.5, 3.0, 2.3]))
        assert np.allclose(
            h["background", :].variances(), np.square([3.5, 4.0, 3.7, 3.9])
        )

    def test_to_hist_multiple_samples_2d(self):
        """Test HistFactoryDistChannel.to_hist() with multiple samples and 2D binning."""
        # 2x3 = 6 bins
        axes = [
            {"name": "mass", "min": 100.0, "max": 150.0, "nbins": 2},
            {"name": "pt", "min": 0.0, "max": 300.0, "nbins": 3},
        ]
        samples = [
            {
                "name": "signal",
                "data": {
                    "contents": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    "errors": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                },
                "modifiers": [],
            },
            {
                "name": "background",
                "data": {
                    "contents": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
                    "errors": [2.0, 2.1, 2.2, 2.3, 2.4, 2.5],
                },
                "modifiers": [],
            },
        ]

        channel = HistFactoryDistChannel(name="SR_2D", axes=axes, samples=samples)
        h = channel.to_hist()

        # Check we have 3 axes: process + mass + pt
        assert len(h.axes) == 3
        assert h.axes[0].name == "process"
        assert h.axes[1].name == "mass"
        assert h.axes[2].name == "pt"

        # Check shape: (2 samples, 2 mass bins, 3 pt bins)
        assert h.values().shape == (2, 2, 3)

        # Check signal sample values (reshape to 2x3)
        expected_signal = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert np.array_equal(h["signal", :, :].values(), expected_signal)

        # Check background sample values
        expected_background = np.array([[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]])
        assert np.array_equal(h["background", :, :].values(), expected_background)

    def test_to_hist_irregular_binning(self):
        """Test HistFactoryDistChannel.to_hist() with irregular (variable-width) binning."""
        axes = [{"name": "pt", "edges": [0.0, 10.0, 50.0, 100.0, 200.0]}]
        samples = [
            {
                "name": "signal",
                "data": {
                    "contents": [5.0, 15.0, 25.0, 10.0],
                    "errors": [2.0, 3.0, 4.0, 2.5],
                },
                "modifiers": [],
            },
            {
                "name": "background",
                "data": {
                    "contents": [50.0, 60.0, 40.0, 30.0],
                    "errors": [7.0, 8.0, 6.0, 5.0],
                },
                "modifiers": [],
            },
        ]

        channel = HistFactoryDistChannel(name="VarWidth", axes=axes, samples=samples)
        h = channel.to_hist()

        # Check axes
        assert len(h.axes) == 2
        assert h.axes[0].name == "process"
        assert h.axes[1].name == "pt"

        # Check that pt axis has the correct edges
        expected_edges = [0.0, 10.0, 50.0, 100.0, 200.0]
        assert np.array_equal(h.axes[1].edges, expected_edges)

        # Check values
        assert np.array_equal(h["signal", :].values(), [5.0, 15.0, 25.0, 10.0])
        assert np.array_equal(h["background", :].values(), [50.0, 60.0, 40.0, 30.0])

    def test_to_hist_sample_axis_is_first(self):
        """Test that the process axis is the first axis (for intuitive slicing)."""
        axes = [{"name": "x", "min": 0.0, "max": 5.0, "nbins": 5}]
        samples = [
            {
                "name": "A",
                "data": {
                    "contents": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "errors": [0.5, 0.5, 0.5, 0.5, 0.5],
                },
                "modifiers": [],
            },
            {
                "name": "B",
                "data": {
                    "contents": [10.0, 20.0, 30.0, 40.0, 50.0],
                    "errors": [1.0, 1.0, 1.0, 1.0, 1.0],
                },
                "modifiers": [],
            },
        ]

        channel = HistFactoryDistChannel(name="test", axes=axes, samples=samples)
        h = channel.to_hist()

        # Verify that axis 0 is the categorical process axis
        assert h.axes[0].name == "process"

        # Verify we can slice by sample name as first index
        sample_a_hist = h["A", :]
        assert np.array_equal(sample_a_hist.values(), [1.0, 2.0, 3.0, 4.0, 5.0])

        sample_b_hist = h["B", :]
        assert np.array_equal(sample_b_hist.values(), [10.0, 20.0, 30.0, 40.0, 50.0])

    def test_to_hist_values_match_samples(self):
        """Test that histogram values match individual Sample.to_hist() results."""
        axes_def = [{"name": "mass", "min": 100.0, "max": 140.0, "nbins": 4}]
        samples = [
            {
                "name": "signal",
                "data": {
                    "contents": [10.0, 20.0, 15.0, 25.0],
                    "errors": [3.0, 4.0, 3.5, 4.5],
                },
                "modifiers": [],
            },
            {
                "name": "background",
                "data": {
                    "contents": [50.0, 60.0, 55.0, 65.0],
                    "errors": [7.0, 8.0, 7.5, 8.5],
                },
                "modifiers": [],
            },
        ]

        channel = HistFactoryDistChannel(name="channel", axes=axes_def, samples=samples)
        h_channel = channel.to_hist()

        axes_obj = BinnedAxes(axes_def)

        # Convert each sample individually and compare
        for sample in channel.samples:
            h_sample = sample.to_hist(axes_obj)

            # Check that channel histogram slice matches individual sample histogram
            assert np.array_equal(h_channel[sample.name, :].values(), h_sample.values())
            assert np.allclose(
                h_channel[sample.name, :].variances(), h_sample.variances()
            )

    def test_to_hist_variances_preserved(self):
        """Test that error uncertainties are properly preserved as variances."""
        axes = [{"name": "x", "min": 0.0, "max": 3.0, "nbins": 3}]
        samples = [
            {
                "name": "data",
                "data": {
                    "contents": [100.0, 150.0, 120.0],
                    "errors": [10.0, 12.0, 11.0],
                },
                "modifiers": [],
            }
        ]

        channel = HistFactoryDistChannel(name="channel", axes=axes, samples=samples)
        h = channel.to_hist()

        # Errors should be stored as variances (errors squared)
        expected_variances = np.square([10.0, 12.0, 11.0])
        assert np.allclose(h["data", :].variances(), expected_variances)

        # We should be able to recover the errors by taking sqrt of variances
        recovered_errors = np.sqrt(h["data", :].variances())
        assert np.allclose(recovered_errors, [10.0, 12.0, 11.0])


class TestHistoSysNominalRates:
    """Tests for issue #219: histosys variations must be computed against sample nominal.

    The HistFactory formula is lambda = (N + sum(delta_histosys(N))) * prod(kappa_multiplicative).
    Each histosys variation is relative to the sample nominal N, not to the
    incrementally-modified rates. When a multiplicative modifier (normfactor,
    normsys) runs before histosys in the modifier list, the buggy sequential
    application computes δ against the already-scaled rates instead of N.
    """

    def _make_channel(self, modifiers: list[dict]) -> HistFactoryDistChannel:
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 2}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [10.0, 20.0], "errors": [1.0, 1.0]},
                "modifiers": modifiers,
            }
        ]
        return HistFactoryDistChannel(name="ch", axes=axes, samples=samples)

    def test_histosys_with_normfactor_uses_nominal(self):
        """Histosys variation must be against nominal, not normfactor-scaled rates.

        nominal=[10, 20], histosys hi=[15, 25] lo=[5, 15], normfactor mu=2, alpha=0.5.
        Correct: (N + variation_against_N) * mu = [12.5, 22.5] * 2 = [25.0, 45.0].
        Buggy (normfactor first): rates=[20, 40], variation computed against [20, 40].
        """
        # normfactor listed first — this is the ordering that exposes the bug
        dist = self._make_channel(
            [
                {"name": "mu", "type": "normfactor", "parameters": ["mu"]},
                {
                    "name": "alpha",
                    "type": "histosys",
                    "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
                    "parameters": ["alpha"],
                    "data": {
                        "hi": {"contents": [15.0, 25.0]},
                        "lo": {"contents": [5.0, 15.0]},
                    },
                },
            ]
        )

        mu_var = pt.dscalar("mu")
        alpha_var = pt.dscalar("alpha")
        context = Context({"mu": mu_var, "alpha": alpha_var})

        expr = dist._compute_expected_rates(context, 2)
        f = function([mu_var, alpha_var], expr)
        result = f(2.0, 0.5)

        # hi/lo are symmetric around nominal ([15-10]==[10-5]==5), so at alpha=0.5
        # the variation equals 0.5*(hi-N)=[2.5, 2.5] for all interpolation methods.
        # Correct: (N + [2.5, 2.5]) * 2 = [12.5, 22.5] * 2 = [25, 45].
        np.testing.assert_allclose(result, [25.0, 45.0], rtol=1e-12)

    def test_two_histosys_variations_sum_against_nominal(self):
        """Two histosys modifiers on the same sample must both compute against the nominal.

        If variations chain against each other's output, the second modifier
        uses a different 'nominal' than intended.
        nominal=[10.0], histosys1 hi=[15] lo=[5], histosys2 hi=[12] lo=[8], both alpha=0.5.
        Correct: 10 + 0.5*(15-10) + 0.5*(12-10) = 10 + 2.5 + 1.0 = 13.5.
        """
        axes = [{"name": "x", "min": 0.0, "max": 10.0, "nbins": 1}]
        samples = [
            {
                "name": "signal",
                "data": {"contents": [10.0], "errors": [1.0]},
                "modifiers": [
                    {
                        "name": "alpha1",
                        "type": "histosys",
                        "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
                        "parameters": ["alpha1"],
                        "data": {
                            "hi": {"contents": [15.0]},
                            "lo": {"contents": [5.0]},
                        },
                    },
                    {
                        "name": "alpha2",
                        "type": "histosys",
                        "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
                        "parameters": ["alpha2"],
                        "data": {
                            "hi": {"contents": [12.0]},
                            "lo": {"contents": [8.0]},
                        },
                    },
                ],
            }
        ]
        dist = HistFactoryDistChannel(name="ch", axes=axes, samples=samples)

        alpha1_var = pt.dscalar("alpha1")
        alpha2_var = pt.dscalar("alpha2")
        context = Context({"alpha1": alpha1_var, "alpha2": alpha2_var})

        expr = dist._compute_expected_rates(context, 1)
        f = function([alpha1_var, alpha2_var], expr)
        result = f(0.5, 0.5)

        np.testing.assert_allclose(result, [13.5], rtol=1e-12)

    def test_modifier_order_invariant(self):
        """Expected rates are the same regardless of histosys/normfactor ordering.

        normfactor * (N + histosys_variation) must equal (N + histosys_variation) * normfactor.
        The current sequential approach makes order matter, which is wrong.
        Also verifies the same invariance holds for normsys (also multiplicative).
        """
        histosys_spec = {
            "name": "alpha",
            "type": "histosys",
            "interpolation": {"type": "add", "in": "poly6", "out": "poly1"},
            "parameters": ["alpha"],
            "data": {
                "hi": {"contents": [15.0, 25.0]},
                "lo": {"contents": [5.0, 15.0]},
            },
        }
        normfactor_spec = {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
        normsys_spec = {
            "name": "mu",
            "type": "normsys",
            "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
            "parameters": ["mu"],
            "data": {"hi": 1.2, "lo": 0.8},
        }

        dist_hf_first = self._make_channel([histosys_spec, normfactor_spec])
        dist_nf_first = self._make_channel([normfactor_spec, histosys_spec])

        mu_var = pt.dscalar("mu")
        alpha_var = pt.dscalar("alpha")
        context = Context({"mu": mu_var, "alpha": alpha_var})

        expr_hf = dist_hf_first._compute_expected_rates(context, 2)
        expr_nf = dist_nf_first._compute_expected_rates(context, 2)

        f_hf = function([mu_var, alpha_var], expr_hf)
        f_nf = function([mu_var, alpha_var], expr_nf)

        result_hf = f_hf(2.0, 0.5)
        result_nf = f_nf(2.0, 0.5)

        np.testing.assert_allclose(result_hf, result_nf, rtol=1e-12)

        # Same invariance for normsys (multiplicative, like normfactor, but with
        # hi/lo interpolation rather than direct scaling).
        dist_ns_first = self._make_channel([normsys_spec, histosys_spec])
        dist_sn_first = self._make_channel([histosys_spec, normsys_spec])

        expr_ns = dist_ns_first._compute_expected_rates(context, 2)
        expr_sn = dist_sn_first._compute_expected_rates(context, 2)

        f_ns = function([mu_var, alpha_var], expr_ns)
        f_sn = function([mu_var, alpha_var], expr_sn)

        result_ns = f_ns(0.5, 0.5)
        result_sn = f_sn(0.5, 0.5)

        np.testing.assert_allclose(result_ns, result_sn, rtol=1e-12)


MULT_POLY6_EXP = {"type": "mult", "in": "poly6", "out": "exp"}
ADD_POLY6_POLY1 = {"type": "add", "in": "poly6", "out": "poly1"}
ADD_POLY1 = {"type": "add", "in": "poly1", "out": None}


class TestChannelDefaultInterpolation:
    """A channel's ``default_interpolation`` serves modifiers without their own (HS3 v0.3)."""

    @staticmethod
    def _channel(normsys_interpolation=None, histosys_interpolation=None, default=None):
        normsys = {
            "name": "ns",
            "type": "normsys",
            "parameters": ["alpha_ns"],
            "data": {"hi": 1.2, "lo": 0.7},
        }
        histosys = {
            "name": "hs",
            "type": "histosys",
            "parameters": ["alpha_hs"],
            "data": {
                "hi": {"contents": [12.0, 21.0]},
                "lo": {"contents": [9.0, 18.5]},
            },
        }
        if normsys_interpolation is not None:
            normsys["interpolation"] = normsys_interpolation
        if histosys_interpolation is not None:
            histosys["interpolation"] = histosys_interpolation
        config = {
            "name": "SR",
            "axes": [{"name": "x", "min": 0.0, "max": 2.0, "nbins": 2}],
            "samples": [
                {
                    "name": "bkg",
                    "data": {"contents": [10.0, 20.0], "errors": [1.0, 1.0]},
                    "modifiers": [normsys, histosys],
                }
            ],
        }
        if default is not None:
            config["default_interpolation"] = default
        return HistFactoryDistChannel(**config)

    @staticmethod
    def _rates(channel, alpha_ns, alpha_hs):
        context = Context(
            {
                "alpha_ns": pt.constant(np.float64(alpha_ns)),
                "alpha_hs": pt.constant(np.float64(alpha_hs)),
            }
        )
        return channel.expected_rates(context).eval()

    def test_missing_interpolation_and_default_is_rejected(self):
        """The spec gives no default: such a document must be rejected."""
        with pytest.raises(ValidationError, match="default_interpolation"):
            self._channel()

    def test_partial_interpolations_without_default_are_rejected(self):
        """One modifier without its own and no default is enough to reject."""
        with pytest.raises(ValidationError, match="normsys modifier 'ns'"):
            self._channel(histosys_interpolation=ADD_POLY6_POLY1)

    def test_default_serves_both_modifier_kinds(self):
        """One additive default serves a normsys (1 + I) and a histosys (+ I)."""
        channel = self._channel(default=ADD_POLY1)
        rates = self._rates(channel, alpha_ns=2.0, alpha_hs=-0.5)
        normsys = 1 + 2.0 * (1.2 - 1.0)
        histosys = np.array([10.0, 20.0]) + -0.5 * (
            np.array([10.0, 20.0]) - np.array([9.0, 18.5])
        )
        np.testing.assert_allclose(rates, histosys * normsys, rtol=1e-12)

    def test_own_interpolation_overrides_default(self):
        """The HWW pattern: histosys {add, poly6, poly1}, channel default {mult, poly6, exp}."""
        channel = self._channel(
            histosys_interpolation=ADD_POLY6_POLY1, default=MULT_POLY6_EXP
        )
        normsys, histosys = channel.samples[0].modifiers
        assert normsys.effective_interpolation.model_dump() == MULT_POLY6_EXP
        assert histosys.effective_interpolation.model_dump() == ADD_POLY6_POLY1
        rates = self._rates(channel, alpha_ns=1.5, alpha_hs=1.5)
        # Outside |alpha| < 1: exponential normsys, linear histosys.
        expected = (np.array([10.0, 20.0]) + 1.5 * np.array([2.0, 1.0])) * 1.2**1.5
        np.testing.assert_allclose(rates, expected, rtol=1e-12)

    def test_default_changes_the_prediction(self):
        """The channel default is used, not a pyhs3 choice."""
        exp = self._rates(
            self._channel(histosys_interpolation=ADD_POLY1, default=MULT_POLY6_EXP),
            alpha_ns=2.0,
            alpha_hs=0.0,
        )
        lin = self._rates(
            self._channel(histosys_interpolation=ADD_POLY1, default=ADD_POLY1),
            alpha_ns=2.0,
            alpha_hs=0.0,
        )
        np.testing.assert_allclose(exp, np.array([10.0, 20.0]) * 1.2**2, rtol=1e-12)
        np.testing.assert_allclose(lin, np.array([10.0, 20.0]) * 1.4, rtol=1e-12)

    def test_own_mult_interpolation_on_histosys(self):
        """A histosys with its own mult interpolation is multiplicative, kappa = I."""
        channel = self._channel(
            histosys_interpolation=MULT_POLY6_EXP, default=ADD_POLY1
        )
        _, histosys = channel.samples[0].modifiers
        assert histosys.is_multiplicative
        rates = self._rates(channel, alpha_ns=2.0, alpha_hs=1.5)
        # Outside |alpha| < 1: exponential kappa = (hi / nominal)**alpha.
        nominal = np.array([10.0, 20.0])
        kappa = (np.array([12.0, 21.0]) / nominal) ** 1.5
        np.testing.assert_allclose(rates, nominal * kappa * (1 + 2.0 * 0.2), rtol=1e-12)

    def test_mult_default_on_histosys_without_own(self):
        """A mult default makes a histosys without its own multiplicative."""
        channel = self._channel(default=MULT_POLY6_EXP)
        _, histosys = channel.samples[0].modifiers
        assert histosys.is_multiplicative
        rates = self._rates(channel, alpha_ns=-1.5, alpha_hs=-1.5)
        nominal = np.array([10.0, 20.0])
        kappa = (np.array([9.0, 18.5]) / nominal) ** 1.5
        np.testing.assert_allclose(rates, nominal * kappa * 0.7**1.5, rtol=1e-12)

    def test_default_interpolation_round_trips(self):
        """``default_interpolation`` is written back with the ``in`` key."""
        channel = self._channel(
            histosys_interpolation=ADD_POLY6_POLY1, default=MULT_POLY6_EXP
        )
        dumped = channel.model_dump()
        assert dumped["default_interpolation"] == MULT_POLY6_EXP
        assert "interpolation" not in dumped["samples"][0]["modifiers"][0]
        assert dumped["samples"][0]["modifiers"][1]["interpolation"] == ADD_POLY6_POLY1
        assert HistFactoryDistChannel(**dumped).model_dump() == dumped


class TestMultiplicativeHistoSys:
    """A histosys of type ``mult`` scales its sample, kappa = I (issue #491).

    HS3 v0.3, HistFactory
    (https://hep-statistics-serialization-standard.github.io/chapters/3.3_histfactory/#sec:histfactory):
    lambda = sum_s (d_s + sum delta) * prod kappa, where a histosys response
    for (lo_i, y_i, hi_i) "with the type ``mult``" is "a multiplicative
    modifier kappa = I". Both the vectorised and the per-entry path are
    checked against a closed form for code 0 and code 1 responses. Bin 0 has
    a zero nominal, where kappa_hs = 1 and the additive variation remains.
    """

    NOMINAL = np.array([0.0, 10.0, 20.0])
    ADD_HI = np.array([1.0, 11.0, 23.0])
    ADD_LO = np.array([0.5, 9.5, 18.0])
    MULT_HI = np.array([2.0, 12.0, 21.0])
    MULT_LO = np.array([0.0, 9.0, 18.5])

    @classmethod
    def _channel(cls):
        """One sample: additive histosys, multiplicative histosys, normsys."""
        return HistFactoryDistChannel(
            name="SR",
            axes=[{"name": "x", "min": 0.0, "max": 3.0, "nbins": 3}],
            samples=[
                {
                    "name": "bkg",
                    "data": {"contents": list(cls.NOMINAL)},
                    "modifiers": [
                        {
                            "name": "hs_mult",
                            "type": "histosys",
                            "parameters": ["alpha_mult"],
                            "interpolation": {"type": "mult", "in": "exp", "out": None},
                            "data": {
                                "hi": {"contents": list(cls.MULT_HI)},
                                "lo": {"contents": list(cls.MULT_LO)},
                            },
                        },
                        {
                            "name": "hs_add",
                            "type": "histosys",
                            "parameters": ["alpha_add"],
                            "interpolation": ADD_POLY1,
                            "data": {
                                "hi": {"contents": list(cls.ADD_HI)},
                                "lo": {"contents": list(cls.ADD_LO)},
                            },
                        },
                        {
                            "name": "ns",
                            "type": "normsys",
                            "parameters": ["alpha_ns"],
                            "interpolation": {"type": "mult", "in": "exp", "out": None},
                            "data": {"hi": 1.2, "lo": 0.7},
                        },
                    ],
                }
            ],
        )

    @classmethod
    def _expected(cls, alpha_add, alpha_mult, alpha_ns):
        """(y + delta) * kappa_hs * kappa_ns, with kappa_hs = 1 where y = 0."""
        add_target = cls.ADD_HI if alpha_add >= 0 else cls.ADD_LO
        delta = abs(alpha_add) * (add_target - cls.NOMINAL)
        mult_target = cls.MULT_HI if alpha_mult >= 0 else cls.MULT_LO
        ratio = np.divide(
            mult_target,
            cls.NOMINAL,
            out=np.ones_like(cls.NOMINAL),
            where=cls.NOMINAL != 0,
        )
        kappa_hs = ratio ** abs(alpha_mult)
        kappa_ns = (1.2 if alpha_ns >= 0 else 0.7) ** abs(alpha_ns)
        return (cls.NOMINAL + delta) * kappa_hs * kappa_ns

    @pytest.mark.parametrize("path", ["vectorised", "per_entry"])
    @pytest.mark.parametrize("alpha", [-1.5, -0.5, 0.0, 0.5, 1.5])
    def test_rates_match_closed_form(self, path, alpha):
        channel = self._channel()
        names = ["alpha_add", "alpha_mult", "alpha_ns"]
        inputs = [pt.dscalar(name) for name in names]
        context = Context(dict(zip(names, inputs, strict=True)))
        if path == "vectorised":
            rates = channel._compute_expected_rates_vectorised(context)
        else:
            rates = channel._compute_expected_rates_per_entry(context, 3)
        # (B,) rates and their (B,) gradients, one per parameter.
        outputs = [rates, *(pt.grad(pt.sum(rates), x) for x in inputs)]
        values = function(inputs, outputs)(-0.7 * alpha, alpha, 0.4 * alpha)
        np.testing.assert_allclose(
            values[0],
            self._expected(-0.7 * alpha, alpha, 0.4 * alpha),
            rtol=1e-12,
        )
        assert all(np.all(np.isfinite(v)) for v in values)


#: Parameter values at which TestOptionalNames evaluates its channels.
OPTIONAL_NAMES_VALUES = {"mu": 1.3, "alpha": 0.4, "beta": -0.8}


class TestOptionalNames:
    """Unnamed samples and modifiers, which HS3 v0.3 allows.

    HS3 v0.3, HistFactory
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md):
    a sample's ``name`` is "(optional) custom string, unique within this
    function"; a modifier's is "(optional) custom string, unique within this
    sample".
    """

    @classmethod
    def _channel(cls, named: bool) -> dict:
        """Two samples; the second has two normsys on different parameters."""
        samples = [
            {
                "name": "signal",
                "data": {"contents": [5.0, 10.0]},
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "parameters": ["mu"]}
                ],
            },
            {
                "name": "background",
                "data": {"contents": [50.0, 60.0]},
                "modifiers": [
                    {
                        "name": "norm_a",
                        "type": "normsys",
                        "parameters": ["alpha"],
                        "data": {"hi": 1.1, "lo": 0.9},
                    },
                    {
                        "name": "norm_b",
                        "type": "normsys",
                        "parameters": ["beta"],
                        "data": {"hi": 1.3, "lo": 0.8},
                    },
                ],
            },
        ]
        if not named:
            for sample in samples:
                del sample["name"]
                for modifier in sample["modifiers"]:
                    del modifier["name"]
        return {
            "name": "SR",
            "type": "histfactory_dist",
            "axes": [{"name": "x", "min": 0.0, "max": 2.0, "nbins": 2}],
            "default_interpolation": MULT_POLY6_EXP,
            "samples": samples,
        }

    @classmethod
    def _model(cls, channel: dict) -> pyhs3.Model:
        ws = pyhs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[channel],
            data=[
                {
                    "type": "binned",
                    "name": "obs",
                    "axes": channel["axes"],
                    "contents": [57.0, 71.0],
                }
            ],
            likelihoods=[{"name": "L", "distributions": ["SR"], "data": ["obs"]}],
            parameter_points=[
                {
                    "name": "pp",
                    "parameters": [
                        {"name": k, "value": v}
                        for k, v in OPTIONAL_NAMES_VALUES.items()
                    ],
                }
            ],
            domains=[{"name": "dom", "type": "product_domain", "axes": []}],
        )
        return ws.model(likelihood="L", parameter_set="pp", progress=False)

    def test_unnamed_channel_evaluates_as_the_named_one(self):
        named = self._model(self._channel(named=True))
        unnamed = self._model(self._channel(named=False))
        values = {k: np.array(v) for k, v in OPTIONAL_NAMES_VALUES.items()}
        # Shape (2,): the expected yield of each bin.
        np.testing.assert_allclose(
            unnamed.expected_data(**values)["SR"],
            named.expected_data(**values)["SR"],
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            unnamed.logpdf("SR", **values), named.logpdf("SR", **values), rtol=1e-14
        )

    def test_modifier_graph_nodes_are_named_by_position(self):
        """The nodes use no sample or modifier name, so unnamed ones cannot collide."""
        dist = HistFactoryDistChannel(**self._channel(named=False))
        assert [node.name for node in dist.get_internal_nodes()] == [
            "SR/0/0/normfactor",
            "SR/1/0/normsys",
            "SR/1/1/normsys",
        ]

    def test_one_modifier_name_in_two_samples(self):
        """Uniqueness is per sample: two samples may each have a ``lumi``."""
        channel = self._channel(named=True)
        for sample in channel["samples"]:
            sample["modifiers"].append(
                {"name": "lumi", "type": "normfactor", "parameters": ["lumi"]}
            )
        dist = HistFactoryDistChannel(**channel)
        assert [m.name for s in dist.samples for m in s.modifiers].count("lumi") == 2

    def test_unnamed_channel_round_trips(self):
        spec = self._channel(named=False)
        assert HistFactoryDistChannel(**spec).model_dump() == spec

    def test_messages_name_an_unnamed_sample_by_its_label(self):
        channel = self._channel(named=False)
        channel["samples"][1]["modifiers"][0]["interpolation"] = None
        channel["default_interpolation"] = None
        with pytest.raises(
            ValidationError, match="In sample 'sample_1' of channel 'SR'"
        ):
            HistFactoryDistChannel(**channel)

    def test_to_hist_names_unnamed_samples_by_position(self):
        h = HistFactoryDistChannel(**self._channel(named=False)).to_hist()
        assert list(h.axes[0]) == ["sample_0", "sample_1"]

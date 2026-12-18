from __future__ import annotations

import json
import math

import numpy as np
import pytensor.tensor as pt
import pytest
from pytensor import function
from scipy import stats

from pyhs3 import Workspace
from pyhs3.exceptions import WorkspaceValidationError
from pyhs3.tensorutils import create_bounded_tensor


def test_workspace_load_from_file(datadir):
    """Test Workspace.load() method loads JSON files correctly."""
    workspace_path = datadir.joinpath("nondefault_points_domains.json")
    workspace = Workspace.load(workspace_path)

    # Verify the workspace loaded correctly
    assert workspace is not None
    assert workspace.metadata.hs3_version == "0.2"
    assert len(workspace.domains) == 2
    assert len(workspace.parameter_points) == 2

    # Compare with direct JSON loading to ensure equivalence
    workspace_from_dict = Workspace(**json.loads(workspace_path.read_text()))

    # Should have same structure
    assert len(workspace.domains) == len(workspace_from_dict.domains)
    assert len(workspace.parameter_points) == len(workspace_from_dict.parameter_points)


def test_nondefault_points_domains_access(datadir):
    workspace = Workspace(
        **json.loads(datadir.joinpath("nondefault_points_domains.json").read_text())
    )

    assert workspace.parameter_points[0].name == "default_values"
    assert workspace.parameter_points[1].name == "nondefault_values"
    assert workspace.parameter_points["default_values"].name == "default_values"
    assert workspace.parameter_points["nondefault_values"].name == "nondefault_values"

    assert workspace.domains[0].name == "default_domain"
    assert workspace.domains[1].name == "nondefault_domain"
    assert workspace.domains["default_domain"].name == "default_domain"
    assert workspace.domains["nondefault_domain"].name == "nondefault_domain"


def test_rf501_simultaneouspdf(datadir):
    workspace = Workspace(
        **json.loads(datadir.joinpath("rf501_simultaneouspdf.json").read_text())
    )

    model = workspace.model(
        0,
        parameter_set=workspace.parameter_points["default_values"],
        domain=workspace.domains["default_domain"],
    )

    physicspdfval = model.pdf(
        "model",
        x=np.array(model.context.values["x"]),
        f=np.array(model.context.values["f"]),
        mean=np.array(model.context.values["mean"]),
        sigma=np.array(model.context.values["sigma"]),
        mean2=np.array(model.context.values["mean2"]),
        sigma2=np.array(model.context.values["sigma2"]),
    )
    physicspdfvalctl = model.pdf(
        "model_ctl",
        x=np.array(model.context.values["x"]),
        f_ctl=np.array(model.context.values["f_ctl"]),
        mean_ctl=np.array(model.context.values["mean_ctl"]),
        mean2_ctl=np.array(model.context.values["mean2_ctl"]),
        sigma=np.array(model.context.values["sigma"]),
    )

    assert np.allclose(physicspdfval, 1.3298076)
    assert np.allclose(physicspdfvalctl, 2.56486621e-22)


def test_rf501_manual(datadir):
    workspace = Workspace(
        **json.loads(datadir.joinpath("rf501_simultaneouspdf.json").read_text())
    )

    model = workspace.model(
        0,
        parameter_set=workspace.parameter_points["default_values"],
        domain=workspace.domains["default_domain"],
    )

    scalarranges = workspace.domains["default_domain"]

    f = create_bounded_tensor("f", scalarranges["f"])
    f_ctl = create_bounded_tensor("f_ctl", scalarranges["f_ctl"])
    mean = create_bounded_tensor("mean", scalarranges["mean"])
    mean2 = create_bounded_tensor("mean2", scalarranges["mean2"])
    sigma = create_bounded_tensor("sigma", scalarranges["sigma"])
    sigma2 = create_bounded_tensor("sigma2", scalarranges["sigma2"])
    mean_ctl = create_bounded_tensor("mean_ctl", scalarranges["mean_ctl"])
    mean2_ctl = create_bounded_tensor("mean2_ctl", scalarranges["mean2_ctl"])
    x = create_bounded_tensor("x", scalarranges["x"])

    def gaussian_pdf(x, mu, sigma):
        norm_const = 1.0 / (pt.sqrt(2 * math.pi) * sigma)
        exponent = pt.exp(-0.5 * ((x - mu) / sigma) ** 2)
        return norm_const * exponent

    def mixture_pdf(coeff, pdf1, pdf2):
        return coeff * pdf1 + (1.0 - coeff) * pdf2

    gx = gaussian_pdf(x, mean, sigma)
    px = gaussian_pdf(x, mean2, sigma2)
    f_model = mixture_pdf(f, gx, px)

    gx_ctl = gaussian_pdf(x, mean_ctl, sigma)
    px_ctl = gaussian_pdf(x, mean2_ctl, sigma)
    f_model_ctl = mixture_pdf(f_ctl, gx_ctl, px_ctl)

    sample = pt.scalar("sample", dtype="int32")

    simPdf = pt.switch(pt.eq(sample, 0), f_model, f_model_ctl)

    pdf_physics = function(
        [x, f, mean, sigma, mean2, sigma2], f_model, name="pdf_physics"
    )

    pdf_control = function(
        [x, f_ctl, mean_ctl, mean2_ctl, sigma], f_model_ctl, name="pdf_control"
    )

    pdf_combined = function(
        [sample, x, f, mean, sigma, mean2, sigma2, f_ctl, mean_ctl, mean2_ctl],
        simPdf,
        name="pdf_combined",
    )

    val_physics = pdf_physics(
        model.context.values["x"],
        model.context.values["f"],
        model.context.values["mean"],
        model.context.values["sigma"],
        model.context.values["mean2"],
        model.context.values["sigma2"],
    )

    val_control = pdf_control(
        model.context.values["x"],
        model.context.values["f_ctl"],
        model.context.values["mean_ctl"],
        model.context.values["mean2_ctl"],
        model.context.values["sigma"],
    )

    val_combined_physics = pdf_combined(
        0,  # sample
        model.context.values["x"],
        model.context.values["f"],
        model.context.values["mean"],
        model.context.values["sigma"],
        model.context.values["mean2"],
        model.context.values["sigma2"],
        model.context.values["f_ctl"],
        model.context.values["mean_ctl"],
        model.context.values["mean2_ctl"],
    )

    val_combined_control = pdf_combined(
        1,  # sample
        model.context.values["x"],
        model.context.values["f"],
        model.context.values["mean"],
        model.context.values["sigma"],
        model.context.values["mean2"],
        model.context.values["sigma2"],
        model.context.values["f_ctl"],
        model.context.values["mean_ctl"],
        model.context.values["mean2_ctl"],
    )

    assert np.allclose(val_physics, 1.3298076)
    assert np.allclose(val_control, 2.56486621e-22)
    assert np.allclose(val_combined_physics, 1.3298076)
    assert np.allclose(val_combined_control, 2.56486621e-22)


def test_combine_long_exercise_logpdf_evaluation(datadir):
    """Test logPDF evaluation for pdf_binsignal_region from combine long exercise."""
    workspace = Workspace(
        **json.loads(
            datadir.joinpath("combine_long_exercise_part1_nosys.json").read_text()
        )
    )

    model = workspace.model(
        0,
        parameter_set=workspace.parameter_points["default_values"],
        domain=workspace.domains["default_domain"],
    )

    # Get default parameter values
    default_params = {
        name: np.array(value) for name, value in model.context.values.items()
    }

    # Test logPDF evaluation at default parameter values
    default_logpdf_val = model.logpdf("pdf_binsignal_region", **default_params)

    # Verify logPDF is finite
    assert np.isfinite(default_logpdf_val)

    # The domain bounds n_obs below only, at 0, so the sum over the integers
    # of the domain is 1 and the value is the plain Poisson log-pmf.
    expected_rate = 4.43803 + 3.18309 + 3.7804 + 1.63396 + 0.711064
    np.testing.assert_allclose(
        default_logpdf_val, stats.poisson.logpmf(10, expected_rate), rtol=1e-10
    )

    # Test logPDF evaluation with different r values (parameter of interest)
    params_r05 = default_params.copy()
    params_r05["r"] = np.array(0.5)  # Signal strength = 0.5
    logpdf_val_r05 = model.logpdf("pdf_binsignal_region", **params_r05)

    params_r20 = default_params.copy()
    params_r20["r"] = np.array(2.0)  # Signal strength = 2.0
    logpdf_val_r20 = model.logpdf("pdf_binsignal_region", **params_r20)

    # Verify logPDFs are finite
    assert np.isfinite(logpdf_val_r05)
    assert np.isfinite(logpdf_val_r20)

    # LogPDFs should be different for different r values
    assert not np.allclose(logpdf_val_r05, default_logpdf_val)
    assert not np.allclose(logpdf_val_r20, default_logpdf_val)
    assert not np.allclose(logpdf_val_r05, logpdf_val_r20)

    # Test that the distribution follows expected Poisson behavior
    # With observed count = 10 and varying expected counts through r parameter
    # Expected count = sum of backgrounds + r * signal = (4.43803 + 3.18309 + 3.7804 + 1.63396) + r * 0.711064
    # Background total ≈ 13.0355, signal contribution = 0.711064

    # At r=1, expected ≈ 13.747
    # At r=0.5, expected ≈ 13.391
    # At r=2, expected ≈ 14.458

    # Since observed = 10 and all expected values > 10, smaller r values should give higher logPDF
    assert logpdf_val_r05 > default_logpdf_val  # r=0.5 closer to optimum than r=1.0
    assert default_logpdf_val > logpdf_val_r20  # r=1.0 closer to optimum than r=2.0


def test_workspace_validation_error(tmp_path):
    """Test that WorkspaceValidationError is raised for invalid workspace JSON."""
    # Create an invalid workspace JSON that will trigger validation errors
    invalid_workspace = {
        # Missing required 'metadata' field
        "distributions": [
            {
                "name": "gauss",
                "type": "invalid_distribution_type",  # Invalid type
                "x": "x",
                "mean": "mu",
                # Missing required 'sigma' field for gaussian_dist
            }
        ],
        "parameter_points": [
            {
                "name": "test_params",
                "parameters": [
                    {
                        # Missing required 'name' field
                        "value": 1.0
                    }
                ],
            }
        ],
    }

    # Write invalid JSON to temp file
    invalid_json_path = tmp_path / "invalid_workspace.json"
    with invalid_json_path.open("w") as f:
        json.dump(invalid_workspace, f)

    # Test with default suppress_traceback=True
    with pytest.raises(WorkspaceValidationError, match="Workspace validation failed"):
        Workspace.load(invalid_json_path)

    # Test with suppress_traceback=False to cover that branch
    with pytest.raises(WorkspaceValidationError, match="Workspace validation failed"):
        Workspace.load(invalid_json_path, suppress_traceback=False)


def test_workspace_validation_error_with_named_fields(tmp_path):
    """Test WorkspaceValidationError with named fields to cover readable_loc conditional."""
    # Create invalid workspace with named distributions to trigger the readable_loc branch
    invalid_workspace = {
        "metadata": {"hs3_version": "0.2"},  # Valid metadata to get to distributions
        "distributions": [
            {
                "name": "named_dist",  # This name should appear in error formatting
                "type": "gaussian_dist",
                "x": "x",
                "mean": "mu",
                # Missing required 'sigma' field - this should trigger validation error with name
            }
        ],
    }

    # Write invalid JSON to temp file
    invalid_json_path = tmp_path / "invalid_named_workspace.json"
    with invalid_json_path.open("w") as f:
        json.dump(invalid_workspace, f)

    # Verify that loading raises WorkspaceValidationError
    with pytest.raises(WorkspaceValidationError, match="Workspace validation failed"):
        Workspace.load(invalid_json_path)


def test_format_validation_error_handles_empty_loc(tmp_path):
    class DummyValidationError:
        def __init__(self, errors):
            self._errors = errors

        def errors(self):
            return self._errors

    dummy_errors = [
        {
            "loc": [],  # 👈 forces loc_parts = []
            "msg": "Something broke",
            "type": "value_error",
            "input": {},
        }
    ]

    dummy_ve = DummyValidationError(dummy_errors)

    result = Workspace.format_validation_error(
        validation_error=dummy_ve,
        path=tmp_path / "config.yaml",
        verbose=True,
    )

    # Location should be blank before the colon
    assert "1. : Something broke" in result

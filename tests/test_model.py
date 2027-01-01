from __future__ import annotations

import inspect
import logging
import re
import warnings
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.compile.mode import get_mode
from pytensor.graph.traversal import ancestors, explicit_graph_inputs
from pytensor.link.numba.linker import NumbaLinker
from pytensor.tensor.basic import TensorConstant
from scipy.stats import norm

import pyhs3 as hs3
from pyhs3.distributions import Distributions
from pyhs3.distributions.basic import UniformDist
from pyhs3.distributions.histfactory.interpolations import (
    _code4_coefficient_tensor,
    _code4_exponent_tensor,
)
from pyhs3.distributions.mathematical import GenericDist
from pyhs3.domains import ProductDomain
from pyhs3.exceptions import MissingInitialValueError
from pyhs3.functions import Functions
from pyhs3.model.core import DEFAULT_MODE
from pyhs3.parameter_context import ParameterContext
from pyhs3.parameter_points import ParameterPoint, ParameterSet


@pytest.fixture
def simple_workspace():
    """Create a simple workspace for testing Model functionality."""
    workspace_data = {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "gauss",
                "type": "gaussian_dist",
                "x": "x",
                "mean": "mu",
                "sigma": "sigma",
            }
        ],
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": [
                    {"name": "x", "value": 0.0},
                    {"name": "mu", "value": 0.0},
                    {"name": "sigma", "value": 1.0},
                ],
            }
        ],
        "domains": [
            {
                "name": "default_domain",
                "type": "product_domain",
                "axes": [
                    {"name": "x", "min": -5.0, "max": 5.0},
                    {"name": "mu", "min": -2.0, "max": 2.0},
                    {"name": "sigma", "min": 0.1, "max": 3.0},
                ],
            }
        ],
    }
    return hs3.Workspace(**workspace_data)


class TestSharedTensorRenaming:
    """Regression tests for single-element functions renaming shared tensors.

    A single-summand ``sum`` (or single-factor ``product``) function returns the
    referenced parameter tensor directly from ``_expression``.  ``expression()``
    must not rename that shared tensor in place, otherwise ``model.parameters``
    is corrupted and the compiled PDF can no longer be evaluated by parameter
    name.  See base.py ``Evaluable.expression``.
    """

    @staticmethod
    def _build_workspace(func_def: dict, *, bounded: bool) -> hs3.Workspace:
        """Build a workspace with a Gaussian whose mean is supplied by ``func_def``."""
        axes = [{"name": "x", "min": -5.0, "max": 5.0}]
        if bounded:
            axes.append({"name": "mu", "min": -2.0, "max": 2.0})
        workspace_data = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "f",
                    "sigma": "sigma",
                }
            ],
            "functions": [func_def],
            "parameter_points": [
                {
                    "name": "p",
                    "parameters": [
                        {"name": "mu", "value": 0.0},
                        {"name": "sigma", "value": 1.0},
                    ],
                }
            ],
            "domains": [
                {"name": "d", "type": "product_domain", "axes": axes},
            ],
        }
        return hs3.Workspace(**workspace_data)

    @pytest.mark.parametrize("bounded", [False, True])
    @pytest.mark.parametrize(
        "func_def",
        [
            {"name": "f", "type": "sum", "summands": ["mu"]},
            {"name": "f", "type": "product", "factors": ["mu"]},
        ],
        ids=["sum", "product"],
    )
    def test_single_element_function_preserves_parameter_name(
        self, func_def: dict, bounded: bool
    ) -> None:
        """Single-element sum/product must not rename the shared 'mu' tensor."""
        ws = self._build_workspace(func_def, bounded=bounded)
        model = ws.model(domain="d", parameter_set="p", progress=False)

        # The shared parameter tensor must keep its own name.
        assert model.parameters["mu"].name == "mu"

        # The compiled interface must report 'mu', not the function name 'f'.
        assert "mu" in model.pars("gauss")
        assert "f" not in model.pars("gauss")

        # And the PDF must actually evaluate by parameter name.
        result = model.pdf_unsafe("gauss", x=0.0, mu=0.0, sigma=1.0)
        npt.assert_allclose(result, 1.0 / np.sqrt(2.0 * np.pi), rtol=1e-6)


class TestModelModes:
    """Test Model compilation modes and behavior."""

    @pytest.mark.parametrize("mode", ["FAST_RUN", "FAST_COMPILE"])
    def test_model_compilation_modes(self, simple_workspace, mode):
        """Test that models work correctly with different compilation modes."""
        model = simple_workspace.model(domain="default_domain", mode=mode)

        # Verify the mode is set correctly
        assert model.mode == mode

        # Test that we can evaluate PDF with both modes
        result = model.pdf(
            "gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )

        # Should get a reasonable Gaussian PDF value at x=0, mu=0, sigma=1
        # This should be approximately 1/sqrt(2*pi) ≈ 0.3989
        assert 0.35 < result < 0.45

    def test_mode_compilation_differences(self, simple_workspace):
        """Test that both modes produce equivalent results."""
        model_fast_run = simple_workspace.model(
            domain="default_domain", mode="FAST_RUN"
        )
        model_fast_compile = simple_workspace.model(
            domain="default_domain", mode="FAST_COMPILE"
        )

        # Both should produce the same result for the same inputs
        result_fast_run = model_fast_run.pdf(
            "gauss", x=np.array(1.0), mu=np.array(0.5), sigma=np.array(1.2)
        )
        result_fast_compile = model_fast_compile.pdf(
            "gauss", x=np.array(1.0), mu=np.array(0.5), sigma=np.array(1.2)
        )

        # Results should be very close (within numerical precision)
        assert abs(result_fast_run - result_fast_compile) < 1e-10


class TestDefaultCompileMode:
    """The default mode compiles with the C virtual machine, not Numba.

    With PyTensor's default ``config.linker="auto"``, ``"FAST_RUN"``
    resolves to its Numba linker, which does not finish compiling large
    workspaces
    (https://github.com/scipp-atlas/pyhs3/issues/367).
    """

    def test_model_default_mode(self, simple_workspace):
        model = simple_workspace.model(domain="default_domain")
        assert model.mode == "CVM"
        assert not isinstance(get_mode(model.mode).linker, NumbaLinker)

    def test_workspace_and_model_share_default_mode(self):
        assert DEFAULT_MODE == "CVM"
        for method in (hs3.Model.__init__, hs3.Workspace.model):
            assert inspect.signature(method).parameters["mode"].default == (
                DEFAULT_MODE
            )

    def test_model_default_mode_evaluates(self, simple_workspace):
        model = simple_workspace.model(domain="default_domain")
        value = model.pdf(
            "gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )
        assert np.all(np.isfinite(value))


class TestInputShapeValidation:
    """pdf/logpdf reject arrays whose ndim differs from the compiled input.

    The compiled functions skip PyTensor's input checks (trust_input), and the
    C backend would otherwise read only the first element of an array passed
    for a scalar parameter.
    """

    @pytest.mark.parametrize("method", ["pdf", "logpdf"])
    def test_vector_for_a_scalar_parameter_raises(self, simple_workspace, method):
        model = simple_workspace.model(domain="default_domain")
        with pytest.raises(ValueError, match=r"'x'.*0-dimensional.*\(3,\)"):
            getattr(model, method)(
                "gauss",
                x=np.array([0.0, 1.0, 2.0]),
                mu=np.array(0.0),
                sigma=np.array(1.0),
            )

    @pytest.mark.parametrize("method", ["pdf_unsafe", "logpdf_unsafe"])
    def test_unsafe_variants_skip_the_check(self, simple_workspace, method):
        """The _unsafe variants skip the check; the C backend reads the first element."""
        model = simple_workspace.model(domain="default_domain")
        safe = getattr(model, method.removesuffix("_unsafe"))
        expected = safe("gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0))

        value = getattr(model, method)("gauss", x=[0.0, 1.0, 2.0], mu=0.0, sigma=1.0)

        assert value == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("method", ["pdf_unsafe", "logpdf_unsafe"])
    def test_unsafe_variants_promote_a_float_for_a_vector_parameter(
        self, simple_workspace, method
    ):
        """A float for a vector input evaluates as a length-1 vector.

        Passing a 0-d array to the vector input of a ``trust_input`` function
        made the C backend read a 0-d buffer as a vector and crash the
        interpreter (https://github.com/scipp-atlas/pyhs3/issues/445).
        """
        model = simple_workspace.model(domain="default_domain", vectorize=["x"])
        unsafe = getattr(model, method)

        value = unsafe("gauss", x=1.5, mu=0.0, sigma=1.0)

        np.testing.assert_allclose(
            value, unsafe("gauss", x=[1.5], mu=0.0, sigma=1.0), rtol=1e-12
        )

    def test_scalar_for_a_vector_parameter_raises(self, simple_workspace):
        model = simple_workspace.model(domain="default_domain", vectorize=["x"])
        with pytest.raises(ValueError, match=r"'x'.*1-dimensional.*\(\)"):
            model.pdf("gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0))

    @pytest.mark.parametrize(
        "x",
        [
            pytest.param(0.0, id="float"),
            pytest.param([0.0], id="list"),
            pytest.param(np.array(0), id="int_array"),
            pytest.param(np.array(0.0, dtype=np.float32), id="float32_array"),
        ],
    )
    @pytest.mark.parametrize("method", ["pdf", "logpdf"])
    def test_non_float64_array_raises_type_error(self, simple_workspace, method, x):
        model = simple_workspace.model(domain="default_domain")
        with pytest.raises(TypeError, match=r"Parameter 'x' of 'gauss'.*float64"):
            getattr(model, method)("gauss", x=x, mu=np.array(0.0), sigma=np.array(1.0))

    def test_matching_shapes_evaluate(self, simple_workspace):
        model = simple_workspace.model(domain="default_domain")
        value = model.pdf(
            "gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )
        assert value == pytest.approx(1.0 / np.sqrt(2.0 * np.pi), rel=1e-6)


class TestModelRepr:
    """Test Model.__repr__ method."""

    def test_repr_basic_structure(self, simple_workspace):
        """Test that __repr__ returns expected format."""
        model = simple_workspace.model(domain="default_domain")
        repr_str = repr(model)

        # Should start with "Model(" and end with ")"
        assert repr_str.startswith("Model(")
        assert repr_str.endswith(")")

        # Should contain mode information
        assert "mode: CVM" in repr_str

        # Should contain parameter, distribution, and function counts
        assert "parameters:" in repr_str
        assert "distributions:" in repr_str
        assert "functions:" in repr_str

    def test_repr_shows_correct_counts(self, simple_workspace):
        """Test that __repr__ shows correct entity counts."""
        model = simple_workspace.model(domain="default_domain")
        repr_str = repr(model)

        # Should show 3 parameters (x, mu, sigma)
        assert "parameters: 3" in repr_str

        # Should show 1 distribution (gauss)
        assert "distributions: 1" in repr_str

        # Should show 0 functions (none in simple workspace)
        assert "functions: 0" in repr_str

    def test_repr_shows_entity_names(self, simple_workspace):
        """Test that __repr__ includes entity names."""
        model = simple_workspace.model(domain="default_domain")
        repr_str = repr(model)

        # Should contain parameter names
        assert "x" in repr_str
        assert "mu" in repr_str
        assert "sigma" in repr_str

        # Should contain distribution name
        assert "gauss" in repr_str

    def test_repr_with_custom_mode(self, simple_workspace):
        """Test __repr__ with different compilation mode."""
        model = simple_workspace.model(domain="default_domain", mode="FAST_COMPILE")
        repr_str = repr(model)

        assert "mode: FAST_COMPILE" in repr_str


class TestModelGraphSummary:
    """Test Model.graph_summary() method."""

    def test_graph_summary_basic_structure(self, simple_workspace):
        """Test that graph_summary returns expected format."""
        model = simple_workspace.model(domain="default_domain")
        summary = model.graph_summary("gauss")

        # Should start with distribution name
        assert summary.startswith("Distribution 'gauss':")

        # Should contain input variables count
        assert "Input variables:" in summary

        # Should contain graph operations count
        assert "Graph operations:" in summary

        # Should contain operation types
        assert "Operation types:" in summary

        # Should contain mode and compilation info
        assert "Mode:" in summary
        assert "Compiled:" in summary

    def test_graph_summary_input_variables(self, simple_workspace):
        """Test that graph_summary shows input variable count."""
        model = simple_workspace.model(domain="default_domain")
        summary = model.graph_summary("gauss")

        # Should show some input variables (exact number depends on implementation)
        assert "Input variables:" in summary
        # The actual number may be higher than 3 due to intermediate computations
        match = re.search(r"Input variables: (\d+)", summary)
        assert match is not None
        var_count = int(match.group(1))
        assert var_count >= 3  # At least x, mu, sigma

    def test_graph_summary_compilation_info(self, simple_workspace):
        """Test that graph_summary shows compilation information."""
        model_fast_run = simple_workspace.model(
            domain="default_domain", mode="FAST_RUN"
        )
        model_fast_compile = simple_workspace.model(
            domain="default_domain", mode="FAST_COMPILE"
        )

        # FAST_RUN should not show as compiled initially (until function is called)
        summary_fast_run = model_fast_run.graph_summary("gauss")
        assert "Mode: FAST_RUN" in summary_fast_run
        assert "Compiled: No" in summary_fast_run

        # FAST_COMPILE should show compiled status
        summary_fast_compile = model_fast_compile.graph_summary("gauss")
        assert "Mode: FAST_COMPILE" in summary_fast_compile

    def test_graph_summary_after_compilation(self, simple_workspace):
        """Test graph_summary shows compilation status after function is called."""
        model = simple_workspace.model(domain="default_domain", mode="FAST_RUN")

        # Before calling pdf, should not be compiled
        summary_before = model.graph_summary("gauss")
        assert "Compiled: No" in summary_before

        # Call pdf to trigger compilation
        model.pdf("gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0))

        # After calling pdf, should be compiled
        summary_after = model.graph_summary("gauss")
        assert "Compiled: Yes" in summary_after

    def test_graph_summary_nonexistent_distribution(self, simple_workspace):
        """Test that graph_summary raises error for nonexistent distribution."""
        model = simple_workspace.model(domain="default_domain")

        with pytest.raises(ValueError, match="Distribution 'nonexistent' not found"):
            model.graph_summary("nonexistent")

    def test_graph_summary_operation_types(self, simple_workspace):
        """Test that graph_summary includes operation type information."""
        model = simple_workspace.model(domain="default_domain")
        summary = model.graph_summary("gauss")

        # Should contain operation types in a dict-like format
        # The exact operations depend on the Gaussian implementation
        assert "Operation types: {" in summary
        assert "}" in summary


class TestModelGraphVisualization:
    """Test Model.visualize_graph() method."""

    @pytest.mark.pydot
    def test_visualize_graph_basic_functionality(self, simple_workspace, tmp_path):
        """Test that visualize_graph creates output file."""
        model = simple_workspace.model(domain="default_domain")

        # Test with default parameters (svg format) in tmp_path
        output_file = model.visualize_graph("gauss", path=tmp_path)

        # Should return a file path
        assert isinstance(output_file, str)
        assert output_file.endswith(".svg")
        assert "gauss_graph.svg" in output_file

        # File should exist in tmp_path
        expected_path = tmp_path / "gauss_graph.svg"
        assert expected_path.exists()

    @pytest.mark.pydot
    @pytest.mark.parametrize("fmt", ["svg", "png", "pdf"])
    def test_visualize_graph_different_formats(self, simple_workspace, tmp_path, fmt):
        """Test visualize_graph with different output formats."""
        model = simple_workspace.model(domain="default_domain")

        output_file = model.visualize_graph("gauss", fmt=fmt, path=tmp_path)

        # Should have correct extension
        assert output_file.endswith(f".{fmt}")
        assert f"gauss_graph.{fmt}" in output_file

        # File should exist in tmp_path
        expected_path = tmp_path / f"gauss_graph.{fmt}"
        assert expected_path.exists()

    @pytest.mark.pydot
    def test_visualize_graph_custom_output_file(self, simple_workspace, tmp_path):
        """Test visualize_graph with custom output filename."""
        model = simple_workspace.model(domain="default_domain")

        custom_file = tmp_path / "my_custom_graph.svg"
        output_file = model.visualize_graph("gauss", outfile=str(custom_file))

        # Should return the custom file path
        assert output_file == str(custom_file)

        # File should exist at the specified location
        assert custom_file.exists()

    @pytest.mark.pydot
    def test_visualize_graph_nonexistent_distribution(self, simple_workspace):
        """Test that visualize_graph raises error for nonexistent distribution."""
        model = simple_workspace.model(domain="default_domain")

        with pytest.raises(ValueError, match="Distribution 'nonexistent' not found"):
            model.visualize_graph("nonexistent")

    @pytest.mark.pydot
    def test_visualize_graph_no_path_parameter(self, simple_workspace):
        """Test visualize_graph without path parameter (uses current directory)."""
        model = simple_workspace.model(domain="default_domain")

        # Call without path parameter - should use current working directory
        output_file = model.visualize_graph("gauss")

        # Should return just the base filename (no path prefix)
        assert output_file == "gauss_graph.svg"

        # Clean up the generated file in current directory
        output_path = Path(output_file)
        if output_path.exists():
            output_path.unlink()

    def test_visualize_graph_import_error_handling(self, simple_workspace, monkeypatch):
        """Test that visualize_graph handles ImportError appropriately."""
        model = simple_workspace.model(domain="default_domain")

        # graph_viz holds None for pydot when its import failed.
        monkeypatch.setattr("pyhs3.graph_viz.pydot", None)

        with pytest.raises(ImportError, match="Graph visualization requires pydot"):
            model.visualize_graph("gauss")


class TestModelGraphVisualizationOptions:
    """Test Model.visualize_graph()'s paper-rendering kwargs, end-to-end.

    Uses a normalized distribution (an observable triggers Gauss-Legendre
    integration) so the compiled graph actually contains the ExpandDims
    plumbing and the large quadrature-node constant these options target -
    the plain "gauss" distribution in ``simple_workspace`` has neither.
    """

    @pytest.fixture
    def normalized_model(self):
        """A Model whose one distribution is normalized over an observable."""
        generic_dist = GenericDist(name="test_dist", expression="exp(-x)")
        parameterset = ParameterSet(name="default", parameters=[])
        distributions = Distributions([generic_dist])
        domain = ProductDomain(name="default")
        functions = Functions([])

        return hs3.Model(
            context=ParameterContext(parameter_set=parameterset, domain=domain),
            distributions=distributions,
            functions=functions,
            progress=False,
            observables={"x": (0.0, 10.0)},
        )

    @pytest.mark.pydot
    def test_default_elides_expand_dims_and_drops_dtype_shape_and_id(
        self, normalized_model, tmp_path
    ):
        output_file = normalized_model.visualize_graph("test_dist", path=tmp_path)
        svg = Path(output_file).read_text()

        assert "ExpandDims" not in svg
        assert "shape=" not in svg
        assert not re.search(r"id=\d", svg)

    @pytest.mark.pydot
    def test_op_params_orig_keeps_expand_dims(self, normalized_model, tmp_path):
        output_file = normalized_model.visualize_graph(
            "test_dist", path=tmp_path, op_params="orig"
        )
        svg = Path(output_file).read_text()

        assert "ExpandDims" in svg

    @pytest.mark.pydot
    def test_show_id_true_keeps_toposort_index(self, normalized_model, tmp_path):
        output_file = normalized_model.visualize_graph(
            "test_dist", path=tmp_path, show_id=True
        )
        svg = Path(output_file).read_text()

        assert re.search(r"id=\d", svg)

    @pytest.mark.pydot
    def test_show_dtype_and_show_shape_restore_type_annotations(
        self, normalized_model, tmp_path
    ):
        output_file = normalized_model.visualize_graph(
            "test_dist", path=tmp_path, show_dtype=True, show_shape=True
        )
        svg = Path(output_file).read_text()

        assert "float" in svg
        assert "shape=" in svg

    @pytest.mark.pydot
    def test_const_arrays_elide_collapses_quadrature_nodes(
        self, normalized_model, tmp_path
    ):
        output_file = normalized_model.visualize_graph(
            "test_dist", path=tmp_path, const_arrays="elide"
        )
        svg = Path(output_file).read_text()

        assert "const[64]" in svg

    @pytest.mark.pydot
    def test_const_arrays_orig_leaves_quadrature_nodes_unrenamed(
        self, normalized_model, tmp_path
    ):
        output_file = normalized_model.visualize_graph(
            "test_dist", path=tmp_path, const_arrays="orig"
        )
        svg = Path(output_file).read_text()

        assert "const[64]" not in svg


class TestModelWithoutParameterPoints:
    """Test Model creation and functionality without parameter_points defined."""

    @pytest.fixture
    def workspace_no_params(self):
        """Create a workspace without parameter_points for testing parameter discovery."""
        workspace_data = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            "domains": [
                {
                    "name": "default_domain",
                    "type": "product_domain",
                    "axes": [
                        {"name": "x", "min": -5.0, "max": 5.0},
                        {"name": "mu", "min": -2.0, "max": 2.0},
                        {"name": "sigma", "min": 0.1, "max": 3.0},
                    ],
                }
            ],
            # Note: no parameter_points defined
        }
        return hs3.Workspace(**workspace_data)

    def test_model_creation_without_parameter_points(self, workspace_no_params):
        """Test that a model can be created successfully without parameter_points."""
        # This should not raise an error
        model = workspace_no_params.model(domain="default_domain")

        # Verify model was created successfully
        assert model is not None
        assert hasattr(model, "parameters")
        assert hasattr(model, "distributions")

        # Should discover parameters from the distribution
        assert "x" in model.parameters
        assert "mu" in model.parameters
        assert "sigma" in model.parameters

        # Should have the distribution
        assert "gauss" in model.distributions

    def test_parameters_use_domain_bounds(self, workspace_no_params):
        """Test that discovered parameters use domain bounds when available."""
        model = workspace_no_params.model(domain="default_domain")

        # We can't directly inspect bounds, but we can verify the parameters exist
        # and that the model can evaluate successfully
        result = model.pdf(
            "gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )

        # Should get a reasonable Gaussian PDF value
        assert 0.35 < result < 0.45

    def test_parameters_default_to_scalar_kind(self, workspace_no_params):
        """Test that discovered parameters default to scalar kind when no parameterset provided."""
        model = workspace_no_params.model(domain="default_domain")

        # All discovered parameters should be scalars (pt.scalar)
        # We can verify this by checking they accept scalar values in pdf evaluation
        result = model.pdf(
            "gauss", x=np.array(1.5), mu=np.array(-0.5), sigma=np.array(2.0)
        )

        # Should compute successfully with scalar inputs
        assert isinstance(result, int | float | np.ndarray)
        assert float(result) > 0  # PDF should be positive

    def test_observable_parameter_defaults_to_vector_kind(self):
        """Test that observable parameters are vectors without being named in vectorize."""
        workspace_data = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "signal",
                    "type": "gaussian_dist",
                    "x": "obs_x",
                    "mean": 0.0,
                    "sigma": 1.0,
                }
            ],
            "domains": [
                {"name": "default_domain", "type": "product_domain", "axes": []}
            ],
            "parameter_points": [
                {
                    "name": "default",
                    "parameters": [{"name": "obs_x", "value": 0.0}],
                }
            ],
            "data": [
                {
                    "name": "data1",
                    "type": "point",
                    "value": 1.5,
                    "axes": [{"name": "obs_x", "min": -5.0, "max": 5.0}],
                }
            ],
            "likelihoods": [
                {
                    "name": "likelihood1",
                    "distributions": ["signal"],
                    "data": ["data1"],
                }
            ],
        }
        workspace = hs3.Workspace(**workspace_data)
        model = workspace.model(domain="default_domain")

        # obs_x is an observable: stored as the 1-D leaf, ndim == 1
        assert model.parameters["obs_x"].type.ndim == 1

    def test_non_observable_parameter_stays_scalar(self):
        """Test that non-observable parameters stay scalar unless named in vectorize."""
        workspace_data = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": 1.0,
                }
            ],
            "domains": [
                {"name": "default_domain", "type": "product_domain", "axes": []}
            ],
            "parameter_points": [
                {
                    "name": "default",
                    "parameters": [
                        {"name": "x", "value": 0.0},
                        {"name": "mu", "value": 0.0},
                    ],
                }
            ],
        }
        workspace = hs3.Workspace(**workspace_data)
        model = workspace.model(domain="default_domain")

        # mu should be scalar (not an observable)
        assert model.parameters["mu"].type.ndim == 0

    def test_repr_shows_discovered_parameters(self, workspace_no_params):
        """Test that __repr__ correctly shows discovered parameters."""
        model = workspace_no_params.model(domain="default_domain")
        repr_str = repr(model)

        # Should show 3 discovered parameters
        assert "parameters: 3" in repr_str

        # Should contain discovered parameter names
        assert "x" in repr_str
        assert "mu" in repr_str
        assert "sigma" in repr_str

    def test_mixed_parameter_sources(self):
        """Test model with some parameters in parameterset and others discovered."""
        workspace_data = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            "parameter_points": [
                {
                    "name": "partial_params",
                    "parameters": [
                        # Only define mu and sigma, let x be discovered
                        {"name": "mu", "value": 0.0},
                        {"name": "sigma", "value": 1.0},
                    ],
                }
            ],
            "domains": [
                {
                    "name": "default_domain",
                    "type": "product_domain",
                    "axes": [
                        {"name": "x", "min": -5.0, "max": 5.0},
                        {"name": "mu", "min": -2.0, "max": 2.0},
                        {"name": "sigma", "min": 0.1, "max": 3.0},
                    ],
                }
            ],
        }
        workspace = hs3.Workspace(**workspace_data)

        # Should successfully create model with mixed parameter sources
        model = workspace.model(domain="default_domain")

        # All parameters should be available
        assert "x" in model.parameters
        assert "mu" in model.parameters  # from parameterset
        assert "sigma" in model.parameters  # from parameterset

        # Should evaluate successfully
        result = model.pdf(
            "gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0)
        )
        assert 0.35 < result < 0.45


class TestWorkspaceWithLikelihoodsAndAnalyses:
    """Test Workspace functionality with likelihoods and analyses components."""

    @pytest.fixture
    def workspace_with_likelihoods_analyses(self):
        """Create a workspace with likelihoods and analyses for testing."""
        workspace_data = {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "signal_dist",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                },
                {
                    "name": "background_dist",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": 0.0,
                    "sigma": 2.0,
                },
            ],
            "parameter_points": [
                {
                    "name": "nominal_values",
                    "parameters": [
                        {"name": "x", "value": 1.0},
                        {"name": "mu", "value": 1.0},
                        {"name": "sigma", "value": 0.5},
                    ],
                }
            ],
            "domains": [
                {
                    "name": "poi_domain",
                    "type": "product_domain",
                    "axes": [
                        {"name": "x", "min": -10.0, "max": 10.0},
                        {"name": "mu", "min": 0.0, "max": 2.0},
                        {"name": "sigma", "min": 0.1, "max": 1.0},
                    ],
                }
            ],
            "data": [{"name": "observed_data", "type": "point", "value": 1.2}],
            "likelihoods": [
                {
                    "name": "signal_likelihood",
                    "distributions": ["signal_dist"],
                    "data": ["observed_data"],
                },
                {
                    "name": "combined_likelihood",
                    "distributions": ["signal_dist", "background_dist"],
                    "data": ["observed_data", "observed_data"],
                    "aux_distributions": ["background_dist"],
                },
            ],
            "analyses": [
                {
                    "name": "signal_analysis",
                    "likelihood": "signal_likelihood",
                    "parameters_of_interest": ["mu"],
                    "domains": ["poi_domain"],
                    "init": "nominal_values",
                },
                {
                    "name": "combined_analysis",
                    "likelihood": "combined_likelihood",
                    "parameters_of_interest": ["mu", "sigma"],
                    "domains": ["poi_domain"],
                    "init": "nominal_values",
                },
            ],
        }
        return hs3.Workspace(**workspace_data)

    def test_workspace_loads_likelihoods_correctly(
        self, workspace_with_likelihoods_analyses
    ):
        """Test that workspace correctly loads and parses likelihood specifications."""
        workspace = workspace_with_likelihoods_analyses

        # Should have likelihoods attribute
        assert hasattr(workspace, "likelihoods")
        assert workspace.likelihoods is not None
        assert len(workspace.likelihoods) == 2

        # Check first likelihood (FK references are resolved to objects)
        signal_likelihood = workspace.likelihoods["signal_likelihood"]
        assert signal_likelihood.name == "signal_likelihood"
        assert len(signal_likelihood.distributions) == 1
        assert signal_likelihood.distributions[0].name == "signal_dist"
        assert len(signal_likelihood.data) == 1
        assert signal_likelihood.data[0].name == "observed_data"
        assert signal_likelihood.aux_distributions is None

        # Check second likelihood with aux_distributions
        combined_likelihood = workspace.likelihoods["combined_likelihood"]
        assert combined_likelihood.name == "combined_likelihood"
        assert len(combined_likelihood.distributions) == 2
        assert combined_likelihood.distributions[0].name == "signal_dist"
        assert combined_likelihood.distributions[1].name == "background_dist"
        assert len(combined_likelihood.data) == 2
        assert combined_likelihood.data[0].name == "observed_data"
        assert combined_likelihood.data[1].name == "observed_data"
        assert len(combined_likelihood.aux_distributions) == 1
        assert combined_likelihood.aux_distributions[0].name == "background_dist"

    def test_workspace_loads_analyses_correctly(
        self, workspace_with_likelihoods_analyses
    ):
        """Test that workspace correctly loads and parses analysis specifications."""
        workspace = workspace_with_likelihoods_analyses

        # Should have analyses attribute
        assert hasattr(workspace, "analyses")
        assert workspace.analyses is not None
        assert len(workspace.analyses) == 2

        # Check first analysis (FK references are resolved to objects)
        signal_analysis = workspace.analyses["signal_analysis"]
        assert signal_analysis.name == "signal_analysis"
        assert signal_analysis.likelihood.name == "signal_likelihood"
        assert signal_analysis.parameters_of_interest == ["mu"]
        assert len(signal_analysis.domains) == 1
        assert signal_analysis.domains[0].name == "poi_domain"
        assert signal_analysis.init == "nominal_values"
        assert signal_analysis.prior is None

        # Check second analysis
        combined_analysis = workspace.analyses["combined_analysis"]
        assert combined_analysis.name == "combined_analysis"
        assert combined_analysis.likelihood.name == "combined_likelihood"
        assert combined_analysis.parameters_of_interest == ["mu", "sigma"]
        assert len(combined_analysis.domains) == 1
        assert combined_analysis.domains[0].name == "poi_domain"
        assert combined_analysis.init == "nominal_values"
        assert combined_analysis.prior is None

    def test_workspace_model_creation_still_works(
        self, workspace_with_likelihoods_analyses
    ):
        """Test that model creation still works with the extended workspace."""
        workspace = workspace_with_likelihoods_analyses

        # Should successfully create model
        model = workspace.model(domain="poi_domain")

        # Should have distributions
        assert "signal_dist" in model.distributions
        assert "background_dist" in model.distributions

        # Should have parameters
        assert "x" in model.parameters
        assert "mu" in model.parameters
        assert "sigma" in model.parameters

        # Should be able to evaluate PDFs
        signal_result = model.pdf(
            "signal_dist", x=np.array(1.0), mu=np.array(1.0), sigma=np.array(0.5)
        )
        assert signal_result > 0

        background_result = model.pdf(
            "background_dist", x=np.array(1.0), mu=np.array(1.0), sigma=np.array(0.5)
        )
        assert background_result > 0

    def test_workspace_json_roundtrip_with_likelihoods_analyses(
        self, workspace_with_likelihoods_analyses, tmp_path
    ):
        """Test that workspace with likelihoods and analyses can roundtrip through JSON."""
        workspace = workspace_with_likelihoods_analyses

        # Save to JSON
        json_path = tmp_path / "test_workspace.json"
        with json_path.open("w") as f:
            f.write(workspace.model_dump_json(indent=2))

        # Load from JSON
        loaded_workspace = hs3.Workspace.load(json_path)

        # Verify likelihoods are preserved
        assert len(loaded_workspace.likelihoods) == 2
        assert "signal_likelihood" in loaded_workspace.likelihoods
        assert "combined_likelihood" in loaded_workspace.likelihoods

        # Verify analyses are preserved
        assert len(loaded_workspace.analyses) == 2
        assert "signal_analysis" in loaded_workspace.analyses
        assert "combined_analysis" in loaded_workspace.analyses

        # Verify model creation still works
        model = loaded_workspace.model(domain="poi_domain")
        assert "signal_dist" in model.distributions
        assert "background_dist" in model.distributions


class TestModelParameterOrdering:
    """Test Model.pars() and Model.parsort() methods for parameter ordering."""

    def test_pars_returns_parameter_list(self, simple_workspace):
        """Test that pars() returns a list of parameter names."""
        model = simple_workspace.model(domain="default_domain")
        param_list = model.pars("gauss")

        # Should return a list
        assert isinstance(param_list, list)

        # Should contain parameter names as strings
        assert all(isinstance(p, str) for p in param_list)

        # Should have parameters for the Gaussian distribution
        assert len(param_list) >= 3  # At least x, mu, sigma

    def test_pars_includes_all_distribution_parameters(self, simple_workspace):
        """Test that pars() includes all parameters used by the distribution."""
        model = simple_workspace.model(domain="default_domain")
        param_list = model.pars("gauss")

        # Should include the Gaussian parameters
        assert "x" in param_list
        assert "mu" in param_list
        assert "sigma" in param_list

    def test_pars_returns_consistent_order(self, simple_workspace):
        """Test that pars() returns the same order on multiple calls."""
        model = simple_workspace.model(domain="default_domain")

        # Call pars() multiple times
        param_list_1 = model.pars("gauss")
        param_list_2 = model.pars("gauss")
        param_list_3 = model.pars("gauss")

        # Should return identical lists
        assert param_list_1 == param_list_2
        assert param_list_2 == param_list_3

    def test_pars_triggers_compilation(self, simple_workspace):
        """Test that pars() triggers compilation if not already compiled."""
        model = simple_workspace.model(domain="default_domain", mode="FAST_RUN")

        # Before calling pars, distribution should not be compiled
        assert "gauss" not in model._compiled_functions

        # Call pars - should trigger compilation
        param_list = model.pars("gauss")

        # After calling pars, distribution should be compiled
        assert "gauss" in model._compiled_functions
        assert "gauss" in model._compiled_inputs

        # Should return valid parameter list
        assert isinstance(param_list, list)
        assert len(param_list) > 0

    def test_logpdf_populates_shared_pars_cache(self, simple_workspace):
        """Compiling the log-space function alone (without ever calling pdf())
        must populate the same shared input-name cache that pars() reads,
        since the probability- and log-space expressions share identical free
        inputs by construction (pdf() evaluates pt.exp() of exactly what
        logpdf() evaluates)."""
        model = simple_workspace.model(domain="default_domain", mode="FAST_RUN")

        # Before calling logpdf, neither compiled-function cache is populated.
        assert "gauss" not in model._compiled_functions
        assert "gauss" not in model._compiled_log_functions
        assert "gauss" not in model._compiled_input_names

        model.logpdf_unsafe("gauss", x=0.0, mu=0.0, sigma=1.0)

        # logpdf() compiled only the log-space function...
        assert "gauss" in model._compiled_log_functions
        assert "gauss" not in model._compiled_functions
        # ...but the shared pars() cache is already populated from it.
        assert "gauss" in model._compiled_input_names
        param_list = model.pars("gauss")
        assert "x" in param_list
        assert "mu" in param_list
        assert "sigma" in param_list
        # pars() must not have triggered a redundant probability-space compile.
        assert "gauss" not in model._compiled_functions

    def test_pars_ordering_identical_for_pdf_and_logpdf(self, simple_workspace):
        """pars(name) must return the same ordering whether the probability-
        space or the log-space compiled function is built first (issue #276
        acceptance criterion: a single shared ordering is valid for both
        pdf() and logpdf())."""
        model_pdf_first = simple_workspace.model(
            domain="default_domain", mode="FAST_RUN"
        )
        model_pdf_first.pdf_unsafe("gauss", x=0.0, mu=0.0, sigma=1.0)
        pars_from_pdf = model_pdf_first.pars("gauss")

        model_logpdf_first = simple_workspace.model(
            domain="default_domain", mode="FAST_RUN"
        )
        model_logpdf_first.logpdf_unsafe("gauss", x=0.0, mu=0.0, sigma=1.0)
        pars_from_logpdf = model_logpdf_first.pars("gauss")

        assert pars_from_pdf == pars_from_logpdf

    def test_pars_order_matches_pdf_inputs(self, simple_workspace):
        """Test that pars() order matches what pdf() expects."""
        model = simple_workspace.model(domain="default_domain")
        param_list = model.pars("gauss")

        # Create parameter dictionary in the order returned by pars()
        params = {param: np.array(1.0 if param != "x" else 0.0) for param in param_list}

        # pdf() should accept these parameters successfully
        result = model.pdf("gauss", **params)
        assert isinstance(result, int | float | np.ndarray)
        assert float(result) > 0

    def test_parsort_returns_index_list(self, simple_workspace):
        """Test that parsort() returns a list of indices."""
        model = simple_workspace.model(domain="default_domain")
        param_names = ["mu", "x", "sigma"]

        indices = model.parsort("gauss", param_names)

        # Should return a list
        assert isinstance(indices, list)

        # Should contain integers
        assert all(isinstance(i, int) for i in indices)

        # Should have same length as input
        assert len(indices) == len(param_names)

    def test_parsort_returns_valid_indices(self, simple_workspace):
        """Test that parsort() returns valid indices into the input list."""
        model = simple_workspace.model(domain="default_domain")
        param_names = ["sigma", "mu", "x"]

        indices = model.parsort("gauss", param_names)

        # All indices should be valid for the input list
        assert all(0 <= idx < len(param_names) for idx in indices)

        # All indices should be unique
        assert len(set(indices)) == len(indices)

    def test_parsort_reorders_to_match_pars(self, simple_workspace):
        """Test that parsort() indices reorder params to match pars()."""
        model = simple_workspace.model(domain="default_domain")

        # Get the expected order from pars()
        expected_order = model.pars("gauss")

        # Create a shuffled list of parameters
        param_names = ["sigma", "x", "mu"]

        # Get the indices that would sort param_names to match expected_order
        indices = model.parsort("gauss", param_names)

        # Apply the indices to reorder param_names
        reordered = [param_names[i] for i in indices]

        # The reordered list should match the parameters that are in both lists
        # (pars() might have additional parameters)
        for param in param_names:
            if param in expected_order:
                reordered_idx = reordered.index(param)
                expected_idx = expected_order.index(param)
                # The relative order should be preserved
                for other_param in param_names:
                    if other_param in expected_order and other_param != param:
                        other_reordered_idx = reordered.index(other_param)
                        other_expected_idx = expected_order.index(other_param)
                        # If param comes before other_param in expected_order,
                        # it should also come before in reordered
                        if expected_idx < other_expected_idx:
                            assert reordered_idx < other_reordered_idx

    def test_parsort_example_from_docstring(self, simple_workspace):
        """Test the example from the parsort() docstring."""
        model = simple_workspace.model(domain="default_domain")

        # Get expected parameter order
        pars_order = model.pars("gauss")

        # Create input list with specific order
        input_names = ["mu", "x", "sigma"]

        # Get indices
        indices = model.parsort("gauss", input_names)

        # Verify that applying indices reorders correctly
        # The indices should tell us where each element of pars_order can be found in input_names
        for i, par in enumerate(pars_order):
            if par in input_names:
                # indices[i] should point to where par is in input_names
                assert input_names[indices[i]] == par

    def test_pars_and_parsort_work_together(self, simple_workspace):
        """Test that pars() and parsort() work together correctly."""
        model = simple_workspace.model(domain="default_domain")

        # Get the canonical parameter order
        expected_order = model.pars("gauss")

        # Create values in arbitrary order
        arbitrary_order = ["sigma", "mu", "x"]
        values = [
            np.array(2.0),
            np.array(0.5),
            np.array(1.0),
        ]  # Corresponding to sigma=2.0, mu=0.5, x=1.0

        # Use parsort to get indices
        indices = model.parsort("gauss", arbitrary_order)

        # Reorder values using the indices
        reordered_values = [values[i] for i in indices]

        # Create parameter dict using expected order and reordered values
        param_dict = dict(zip(expected_order, reordered_values, strict=False))

        # This should work correctly with pdf()
        result = model.pdf("gauss", **param_dict)
        assert float(result) > 0

    def test_pars_nonexistent_distribution_raises_error(self, simple_workspace):
        """Test that pars() raises error for nonexistent distribution."""
        model = simple_workspace.model(domain="default_domain")

        # Should raise an error when distribution doesn't exist
        with pytest.raises(KeyError):
            model.pars("nonexistent_dist")

    def test_parsort_nonexistent_distribution_raises_error(self, simple_workspace):
        """Test that parsort() raises error for nonexistent distribution."""
        model = simple_workspace.model(domain="default_domain")

        # Should raise an error when distribution doesn't exist
        with pytest.raises(KeyError):
            model.parsort("nonexistent_dist", ["x", "mu"])

    def test_compile_expression_raises_on_input_mismatch(
        self, simple_workspace, monkeypatch
    ):
        """_compile_expression() must raise RuntimeError if the second compile
        path (pdf or logpdf, whichever runs second) ever finds different free
        inputs than the first -- this would violate the invariant that the
        probability- and log-space expressions share identical free inputs by
        construction (one is pt.exp() of the other)."""
        model = simple_workspace.model(domain="default_domain", mode="FAST_RUN")

        # Compile the log-space function first to populate the shared cache.
        model._get_compiled_log_function("gauss")
        assert "gauss" in model._compiled_input_names

        # Simulate a divergent input list for the probability-space compile.
        original = hs3.model.evaluate.explicit_graph_inputs

        def fake_explicit_graph_inputs(exprs):
            return [var for var in original(exprs) if var.name != "sigma"]

        monkeypatch.setattr(
            hs3.model.evaluate, "explicit_graph_inputs", fake_explicit_graph_inputs
        )

        with pytest.raises(RuntimeError, match="input mismatch"):
            model._get_compiled_function("gauss")


class TestConstParameters:
    """Test that parameters with const=True are baked as pt.constant in the model."""

    @pytest.fixture
    def workspace_with_const(self):
        return hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            parameter_points=[
                {
                    "name": "defaults",
                    "parameters": [
                        {"name": "mu", "value": 0.0},
                        {"name": "sigma", "value": 1.0, "const": True},
                    ],
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                }
            ],
        )

    def test_const_parameter_is_tensor_constant(self, workspace_with_const):
        """const=True parameters must be baked as TensorConstant."""
        model = workspace_with_const.model(domain="d")
        assert isinstance(model.parameters["sigma"], TensorConstant), (
            "sigma has const=True but was not baked as a TensorConstant"
        )

    def test_const_parameter_value_matches(self, workspace_with_const):
        """TensorConstant value must match the ParameterPoint value."""
        model = workspace_with_const.model(domain="d")
        npt.assert_allclose(model.parameters["sigma"].data, 1.0)

    def test_free_parameter_is_not_constant(self, workspace_with_const):
        """mu has const=False (default) and must remain a free symbolic variable."""
        model = workspace_with_const.model(domain="d")
        assert not isinstance(model.parameters["mu"], TensorConstant)

    def test_const_parameter_absent_from_graph_inputs(self, workspace_with_const):
        """explicit_graph_inputs must not include const parameters."""
        model = workspace_with_const.model(domain="d")
        dist_expr = model.distributions["gauss"]
        free_names = {v.name for v in explicit_graph_inputs([dist_expr])}
        assert "sigma" not in free_names, (
            "sigma (const=True) must not appear as a free graph input"
        )
        assert "mu" in free_names

    def test_pdf_with_const_sigma_matches_explicit_sigma(self, workspace_with_const):
        """Forward-pass result must match whether sigma is baked or passed explicitly."""
        model_const = workspace_with_const.model(domain="d")

        workspace_free = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            parameter_points=[
                {
                    "name": "defaults",
                    "parameters": [
                        {"name": "mu", "value": 0.0},
                        {"name": "sigma", "value": 1.0},  # free, not const
                    ],
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                }
            ],
        )
        model_free = workspace_free.model(domain="d")

        x_val, mu_val = np.array(1.5), np.array(0.5)

        result_const = model_const.pdf("gauss", x=x_val, mu=mu_val)
        result_free = model_free.pdf("gauss", x=x_val, mu=mu_val, sigma=np.array(1.0))

        npt.assert_allclose(result_const, result_free)

    def test_const_outside_domain_warns(self):
        """const value outside domain emits a warning; the stored value is unchanged."""
        ws = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            parameter_points=[
                {
                    "name": "defaults",
                    "parameters": [
                        {"name": "mu", "value": 0.0},
                        # sigma=5.0 but domain cap is 2.0
                        {"name": "sigma", "value": 5.0, "const": True},
                    ],
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": [
                        {"name": "x", "min": -5.0, "max": 5.0},
                        {"name": "sigma", "min": 0.1, "max": 2.0},
                    ],
                }
            ],
        )
        with pytest.warns(UserWarning, match="outside domain"):
            model = ws.model(domain="d")

        # Value must NOT be clipped — use exactly what const said.
        npt.assert_allclose(model.parameters["sigma"].data, 5.0)

    def test_const_no_declared_domain_no_warning(self, workspace_with_const):
        """const value with no declared domain must not produce any warning."""
        # workspace_with_const has sigma=1.0; the domain only declares x, not sigma
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            workspace_with_const.model(domain="d")  # must not raise


class TestWorkspaceModelDispatch:
    """Tests for workspace.model() dispatch across all target types and branches."""

    @pytest.fixture
    def ws(self):
        """Workspace with one analysis, one likelihood, one param set, two domains."""
        return hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "sig",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            parameter_points=[
                {
                    "name": "nominal",
                    "parameters": [
                        {"name": "x", "value": 0.0},
                        {"name": "mu", "value": 0.0},
                        {"name": "sigma", "value": 1.0},
                    ],
                },
                {
                    "name": "alt",
                    "parameters": [
                        {"name": "x", "value": 1.0},
                        {"name": "mu", "value": 1.0},
                        {"name": "sigma", "value": 2.0},
                    ],
                },
            ],
            domains=[
                {
                    "name": "first_domain",
                    "type": "product_domain",
                    "axes": [
                        {"name": "x", "min": -5.0, "max": 5.0},
                        {"name": "mu", "min": -10.0, "max": 10.0},
                        {"name": "sigma", "min": 0.1, "max": 10.0},
                    ],
                },
                {
                    "name": "second_domain",
                    "type": "product_domain",
                    "axes": [{"name": "x", "min": 0.0, "max": 10.0}],
                },
            ],
            data=[{"name": "obs", "type": "point", "value": 0.5}],
            likelihoods=[
                {
                    "name": "sig_likelihood",
                    "distributions": ["sig"],
                    "data": ["obs"],
                }
            ],
            analyses=[
                {
                    "name": "sig_analysis",
                    "likelihood": "sig_likelihood",
                    "parameters_of_interest": ["mu"],
                    "domains": ["first_domain"],
                    "init": "nominal",
                }
            ],
        )

    # ------------------------------------------------------------------ #
    # Analysis target — parameter_set branches                            #
    # ------------------------------------------------------------------ #

    def test_analysis_parameterset_instance_rejected(self, ws):
        """parameter_set=ParameterSet(...) is rejected: it takes a name only."""
        custom = ParameterSet(
            name="custom",
            parameters=[
                ParameterPoint(name="mu", value=99.0),
                ParameterPoint(name="sigma", value=0.5),
                ParameterPoint(name="x", value=0.0),
            ],
        )
        with pytest.raises(ValueError, match="no parameter point named"):
            ws.model("sig_analysis", parameter_set=custom, progress=False)

    def test_analysis_parameterset_string_lookup(self, ws):
        """parameter_set='alt' looks up the named set in workspace.parameter_points."""
        model = ws.model("sig_analysis", parameter_set="alt", progress=False)
        assert model.context.name == "alt"
        assert model.context.values["mu"] == pytest.approx(1.0)

    def test_analysis_parameterset_int_rejected(self, ws):
        """parameter_set=1 is rejected: it takes a name, not an index."""
        with pytest.raises(ValueError, match="no parameter point named 1"):
            ws.model("sig_analysis", parameter_set=1, progress=False)

    def test_analysis_parameterset_from_init(self, ws):
        """No parameter_set override → analysis.init ('nominal') is used."""
        model = ws.model("sig_analysis", progress=False)
        assert model.context.name == "nominal"
        assert model.context.values["mu"] == pytest.approx(0.0)

    def test_analysis_no_init_no_override_uses_empty_default(self):
        """Analysis without init + no parameter_set override → empty ParameterSet, so free parameters lack values."""
        ws_no_init = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "sig",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": [
                        {"name": "x", "min": -5.0, "max": 5.0},
                        {"name": "mu", "min": -10.0, "max": 10.0},
                        {"name": "sigma", "min": 0.1, "max": 10.0},
                    ],
                }
            ],
            data=[{"name": "obs", "type": "point", "value": 0.0}],
            likelihoods=[{"name": "lh", "distributions": ["sig"], "data": ["obs"]}],
            analyses=[
                {
                    "name": "a",
                    "likelihood": "lh",
                    "parameters_of_interest": ["mu"],
                    "domains": ["d"],
                    # no "init" key → init=None
                }
            ],
        )
        with pytest.raises(MissingInitialValueError, match="mu, sigma, x"):
            ws_no_init.model("a", progress=False)

    def test_analysis_parameterset_missing_no_parameter_points_raises(self):
        """parameter_set given but workspace has no parameter_points → ValueError."""

        ws_no_params = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "sig",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                }
            ],
            data=[{"name": "obs", "type": "point", "value": 0.0}],
            likelihoods=[
                {
                    "name": "lh",
                    "distributions": ["sig"],
                    "data": ["obs"],
                }
            ],
            analyses=[
                {
                    "name": "a",
                    "likelihood": "lh",
                    "parameters_of_interest": ["mu"],
                    "domains": ["d"],
                    "init": None,
                }
            ],
        )
        with pytest.raises(ValueError, match="no parameter point named 'nominal'"):
            ws_no_params.model("a", parameter_set="nominal", progress=False)

    # ------------------------------------------------------------------ #
    # Target names                                                        #
    # ------------------------------------------------------------------ #

    def test_str_is_an_analysis(self, ws):
        """workspace.model('sig_analysis') builds the analysis."""
        model = ws.model("sig_analysis", progress=False)
        # The analysis path uses analysis.init → 'nominal'
        assert model is not None
        assert model.context.name == "nominal"

    def test_likelihood_keyword(self, ws):
        """workspace.model(likelihood='sig_likelihood') builds the likelihood."""
        model = ws.model(likelihood="sig_likelihood", progress=False)
        assert model is not None
        assert "sig" in model.distributions

    def test_analysis_domain_override_raises(self, ws):
        """domain= is not allowed with an analysis."""
        with pytest.raises(
            ValueError, match="domain= cannot be given with an analysis"
        ):
            ws.model("sig_analysis", domain="second_domain", progress=False)

    def test_domain_keyword_builds_full_graph(self, ws):
        """domain= alone builds the full workspace graph with that domain."""
        model = ws.model(domain="first_domain", progress=False)
        assert model is not None

    def test_domain_parameterset_instance_rejected(self, ws):
        """parameter_set=ParameterSet(...) is rejected on the domain path."""
        custom = ParameterSet(
            name="custom",
            parameters=[
                ParameterPoint(name="mu", value=77.0),
                ParameterPoint(name="sigma", value=5.0),
            ],
        )
        with pytest.raises(ValueError, match="no parameter point named"):
            ws.model(domain="first_domain", parameter_set=custom, progress=False)

    def test_domain_parameterset_string_lookup(self, ws):
        """parameter_set='alt' looks up the named set in workspace.parameter_points on the domain path."""
        model = ws.model(domain="first_domain", parameter_set="alt", progress=False)
        assert model.context.name == "alt"
        assert model.context.values["mu"] == pytest.approx(1.0)

    # ------------------------------------------------------------------ #
    # Likelihood target — parameter_set branches                          #
    # ------------------------------------------------------------------ #

    def test_likelihood_parameterset_instance_rejected(self, ws):
        """parameter_set=ParameterSet(...) is rejected on the likelihood path."""
        custom = ParameterSet(
            name="custom",
            parameters=[
                ParameterPoint(name="mu", value=42.0),
                ParameterPoint(name="sigma", value=3.0),
            ],
        )
        with pytest.raises(ValueError, match="no parameter point named"):
            ws.model(likelihood="sig_likelihood", parameter_set=custom, progress=False)

    def test_likelihood_parameterset_string_lookup(self, ws):
        """parameter_set='alt' looks up the named set in workspace.parameter_points on Likelihood path."""
        model = ws.model(
            likelihood="sig_likelihood", parameter_set="alt", progress=False
        )
        assert model.context.name == "alt"
        assert model.context.values["mu"] == pytest.approx(1.0)

    # ------------------------------------------------------------------ #
    # parameterset fallback — ValueError when not resolvable             #
    # (domain and likelihood paths)                                      #
    # ------------------------------------------------------------------ #

    def test_domain_target_parameterset_unresolvable_raises(self):
        """domain path: parameter_set given but no parameter_points → ValueError."""
        ws_no_params = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "g",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                }
            ],
        )
        with pytest.raises(ValueError, match=r"\(parameter points: none\)"):
            ws_no_params.model(domain="d", parameter_set="nominal", progress=False)

    def test_likelihood_target_parameterset_unresolvable_raises(self):
        """Likelihood path: parameter_set given but no parameter_points → ValueError."""
        ws_no_params = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "sig",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                }
            ],
            data=[{"name": "obs", "type": "point", "value": 0.0}],
            likelihoods=[{"name": "lh", "distributions": ["sig"], "data": ["obs"]}],
        )
        with pytest.raises(ValueError, match=r"\(parameter points: none\)"):
            ws_no_params.model(likelihood="lh", parameter_set="nominal", progress=False)

    # ------------------------------------------------------------------ #
    # domain= takes a name                                               #
    # ------------------------------------------------------------------ #

    def test_domain_index_rejected(self, ws):
        """domain=0 is rejected: domain= takes a name, not an index."""
        with pytest.raises(ValueError, match="no domain named 0"):
            ws.model(domain=0, progress=False)


class TestObservableBoundsPrecision:
    """Observable bounds keep float64 precision when float32 represents them exactly."""

    def test_uniform_log_density_over_float32_exact_bounds(self):
        """``-log(upper - lower)`` depends on the bounds alone, so float32 bounds
        would compute it in float32."""
        model = hs3.Model(
            context=ParameterContext(
                parameter_set=ParameterSet(name="default", parameters=[]),
                domain=ProductDomain(name="default"),
            ),
            distributions=Distributions([UniformDist(name="u", x="x")]),
            functions=Functions([]),
            progress=False,
            observables={"x": (0.0, 3.0)},
        )

        # x has shape (1,): one event; the density does not depend on its value.
        result = model.logpdf("u", x=np.array([1.0]))

        assert result.dtype == np.float64
        npt.assert_allclose(result, -np.log(3.0), rtol=1e-14)


class TestObservedSuffixHeuristic:
    """Regression tests for the _observed suffix heuristic (bug: substring vs suffix)."""

    def test_param_containing_observed_is_scalar(self):
        """A parameter whose name *contains* but does not *end with* _observed is a scalar.

        Before the fix, 'n_observed_total' was misclassified as a vector observable
        because '_observed' appeared as a substring, producing wrong tensor shapes.
        """
        ws = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "n_observed_total",
                    "sigma": "sigma",
                }
            ],
            parameter_points=[
                {
                    "name": "default",
                    "parameters": [
                        {"name": "x", "value": 0.0},
                        {"name": "n_observed_total", "value": 0.0},
                        {"name": "sigma", "value": 1.0},
                    ],
                }
            ],
            domains=[
                {
                    "name": "default_domain",
                    "type": "product_domain",
                    "axes": [
                        {"name": "x", "min": -5.0, "max": 5.0},
                        {"name": "n_observed_total", "min": -5.0, "max": 5.0},
                        {"name": "sigma", "min": 0.1, "max": 3.0},
                    ],
                }
            ],
        )
        model = ws.model(domain="default_domain", progress=False)

        # n_observed_total should be a scalar, not a vector
        tensor = model.parameters["n_observed_total"]
        assert tensor.ndim == 0, (
            f"Expected scalar (ndim=0), got ndim={tensor.ndim}; "
            "n_observed_total was misclassified as an observable vector"
        )

        # The model should evaluate correctly with scalar inputs
        result = model.pdf(
            "gauss",
            x=np.array(0.0),
            n_observed_total=np.array(0.0),
            sigma=np.array(1.0),
        )
        assert np.isfinite(float(result))
        assert float(result) > 0

    def test_explicit_domain_without_domain_collection_raises(self):
        """An explicit domain name on a workspace with no domains raises ValueError.

        _select_domain must raise when an explicit domain is requested but the
        workspace has no domain collection, matching the analogous behaviour of
        _select_parameterset.
        """
        ws_no_domains = hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "g",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            parameter_points=[
                {
                    "name": "nominal",
                    "parameters": [
                        {"name": "x", "value": 0.0},
                        {"name": "mu", "value": 0.0},
                        {"name": "sigma", "value": 1.0},
                    ],
                }
            ],
        )
        with pytest.raises(ValueError, match=r"no domain named 'd'.*domains: none"):
            ws_no_domains.model(domain="d", progress=False)


class TestGraphSummaryCompilationStatus:
    """Regression tests for graph_summary misreporting compilation status under FAST_COMPILE."""

    def test_graph_summary_compiled_yes_after_fast_compile(self, simple_workspace):
        """After calling pdf with FAST_COMPILE, graph_summary should report Compiled: Yes."""
        model = simple_workspace.model(domain="default_domain", mode="FAST_COMPILE")

        # Trigger compilation by calling pdf
        model.pdf("gauss", x=np.array(0.0), mu=np.array(0.0), sigma=np.array(1.0))

        summary = model.graph_summary("gauss")
        # Under the old code, the mode guard prevented this from ever being 'Yes'
        assert "Compiled: Yes" in summary

    def test_graph_summary_compiled_no_before_any_call(self, simple_workspace):
        """Before any call, graph_summary should report Compiled: No regardless of mode."""
        for mode in ("FAST_RUN", "FAST_COMPILE"):
            model = simple_workspace.model(domain="default_domain", mode=mode)
            summary = model.graph_summary("gauss")
            assert "Compiled: No" in summary, f"Expected 'Compiled: No' for mode={mode}"


class TestModelParameterContext:
    """A Model is built from a ParameterContext; domain bounds are not clipped in the graph."""

    @pytest.fixture
    def context(self):
        return ParameterContext(
            parameter_set=ParameterSet(
                name="init",
                parameters=[
                    ParameterPoint(name="mu", value=1.0),
                    ParameterPoint(name="sigma", value=1.5),
                ],
            ),
            domain=ProductDomain(
                name="d",
                axes=[
                    {"name": "mu", "min": 0.0, "max": 5.0},
                    {"name": "sigma", "min": 0.1, "max": 3.0},
                ],
            ),
        )

    @pytest.fixture
    def model(self, context):
        return hs3.Model(
            context=context,
            distributions=Distributions(
                [
                    {
                        "name": "g",
                        "type": "gaussian_dist",
                        "x": "x",
                        "mean": "mu",
                        "sigma": "sigma",
                    }
                ]
            ),
            functions=Functions([]),
            progress=False,
        )

    def test_context_attribute(self, model, context):
        assert model.context is context

    def test_nominal_and_free_params_read_context(self, model):
        assert model.nominal_params == {"mu": 1.0, "sigma": 1.5}
        assert model.free_params == {"mu": 1.0, "sigma": 1.5}

    def test_no_clip_in_graph(self, model):
        """Bounded free parameters are plain graph inputs, not clipped views."""
        assert model.parameters["mu"].owner is None
        assert model.parameters["sigma"].owner is None

    def test_value_outside_bounds_is_not_clipped(self, model):
        """mu=-1 is below the domain's lower bound 0 and is evaluated as given."""
        result = model.logpdf(
            "g", x=np.array(0.5), mu=np.array(-1.0), sigma=np.array(1.5)
        )
        npt.assert_allclose(result, norm.logpdf(0.5, loc=-1.0, scale=1.5))

    @staticmethod
    def _workspace(axes):
        """Workspace of one Gaussian in ``x`` with free ``mu`` and ``sigma`` and domain ``axes``."""
        return hs3.Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "g",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mu",
                    "sigma": "sigma",
                }
            ],
            parameter_points=[
                {
                    "name": "init",
                    "parameters": [
                        {"name": "mu", "value": 1.0},
                        {"name": "sigma", "value": 1.5},
                    ],
                }
            ],
            domains=[
                {
                    "name": "d",
                    "type": "product_domain",
                    "axes": axes,
                }
            ],
            data=[
                {
                    "name": "obs",
                    "type": "unbinned",
                    "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
                    "entries": [[0.5], [1.0], [2.5]],
                }
            ],
            likelihoods=[{"name": "L", "distributions": ["g"], "data": ["obs"]}],
            analyses=[
                {"name": "A", "likelihood": "L", "domains": ["d"], "init": "init"}
            ],
        )

    def test_compile_nll_bounds_from_context(self):
        ws = self._workspace(
            [
                {"name": "mu", "min": 0.0, "max": 5.0},
                {"name": "sigma", "min": 0.1, "max": 3.0},
            ]
        )
        model = ws.model("A", progress=False)
        nll = model.compile_nll()
        bounds = dict(zip(nll.parameter_names, nll.bounds, strict=True))
        assert bounds == {"mu": (0.0, 5.0), "sigma": (0.1, 3.0)}

        # Outside the bounds the NLL and its gradient are those of the
        # unclipped likelihood, -sum(log N(x | mu, sigma)), here at mu=-1.
        # The data are normalized over the observable's axis [-5, 5].
        x = np.array([0.5, 1.0, 2.5])  # shape (3,)
        mu, sigma = -1.0, 1.5
        point = nll.to_vector({"mu": mu, "sigma": sigma})
        value, grad = nll.value_and_grad(point)
        norm_const = norm.cdf(5.0, mu, sigma) - norm.cdf(-5.0, mu, sigma)
        expected = -(norm.logpdf(x, mu, sigma) - np.log(norm_const)).sum()
        assert value == pytest.approx(expected)
        assert np.all(np.isfinite(grad))
        assert grad[nll.parameter_names.index("mu")] != 0.0

    def test_compile_nll_missing_bounds_are_infinite(self):
        """An open side of a domain axis, or a parameter outside the domain, is +-inf."""
        ws = self._workspace([{"name": "mu", "min": 0.0}])
        # Built from the likelihood: HS3 section 2.7 requires an analysis to
        # list every parameter in its domains, but a likelihood does not.
        nll = ws.model(likelihood="L", progress=False).compile_nll()
        bounds = dict(zip(nll.parameter_names, nll.bounds, strict=True))
        assert bounds == {"mu": (0.0, np.inf), "sigma": (-np.inf, np.inf)}
        assert all(isinstance(bound, float) for pair in nll.bounds for bound in pair)


@pytest.fixture
def vectorize_workspace():
    """A Gaussian paired with unbinned data of ``x``, and one more Gaussian of ``nu``.

    ``other`` is not in the likelihood, so a likelihood-rooted model prunes
    ``nu``; ``sigma`` is const in ``const_sigma`` and fixed in ``fixed_dom``.
    """
    return hs3.Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            {
                "name": "gauss",
                "type": "gaussian_dist",
                "x": "x",
                "mean": "mu",
                "sigma": "sigma",
            },
            {
                "name": "other",
                "type": "gaussian_dist",
                "x": "y",
                "mean": "nu",
                "sigma": 1.0,
            },
        ],
        parameter_points=[
            {
                "name": "init",
                "parameters": [
                    {"name": "mu", "value": 0.0},
                    {"name": "sigma", "value": 1.0},
                    {"name": "nu", "value": 0.0},
                    {"name": "y", "value": 0.0},
                ],
            },
            {
                "name": "const_sigma",
                "parameters": [
                    {"name": "mu", "value": 0.0},
                    {"name": "sigma", "value": 1.0, "const": True},
                ],
            },
        ],
        domains=[
            {
                "name": "dom",
                "type": "product_domain",
                "axes": [
                    {"name": "mu", "min": -5.0, "max": 5.0},
                    {"name": "sigma", "min": 0.1, "max": 10.0},
                ],
            },
            {
                "name": "fixed_dom",
                "type": "product_domain",
                "axes": [
                    {"name": "mu", "min": -5.0, "max": 5.0},
                    {"name": "sigma", "value": 1.0},
                ],
            },
        ],
        data=[
            {
                "name": "observed_x",
                "type": "unbinned",
                "entries": [[0.4], [-0.2], [0.1], [1.0]],
                "axes": [{"name": "x", "min": -5.0, "max": 5.0}],
            }
        ],
        likelihoods=[{"name": "L", "distributions": ["gauss"], "data": ["observed_x"]}],
    )


class TestVectorize:
    """``vectorize=`` builds the named free parameters as vectors on the parameter-batch axis."""

    def test_named_parameter_is_a_vector_on_the_batch_axis(self, vectorize_workspace):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = vectorize_workspace.model(
                likelihood="L", domain="dom", vectorize=["mu"], progress=False
            )

        assert model.vectorize == frozenset({"mu"})
        assert model.parameters["mu"].type.ndim == 1
        assert model.parameters["sigma"].type.ndim == 0
        assert model.parameters["x"].type.ndim == 1

        x = np.array([0.4, -0.2, 0.1, 1.0])  # N = 4 events, axis 0
        mu = np.array([-1.0, 0.0, 1.0])  # M = 3 parameter points, axis 1
        # The density is normalized over the data axis [-5, 5]; the (N, 1)
        # observable against the (1, M) parameter broadcasts to (N, M).
        truncated = norm(loc=mu[None, :])
        expected = truncated.pdf(x[:, None]) / (
            truncated.cdf(5.0) - truncated.cdf(-5.0)
        )
        npt.assert_allclose(
            model.pdf("gauss", x=x, mu=mu, sigma=np.array(1.0)), expected, rtol=1e-10
        )
        inputs = [model.parameters[name] for name in ("x", "mu", "sigma")]
        log_prob = pytensor.function(inputs, model.log_prob)
        npt.assert_allclose(
            log_prob(x, mu, 1.0), np.log(expected).sum(axis=0), rtol=1e-10
        )

    def test_default_builds_every_free_parameter_as_a_scalar(self, vectorize_workspace):
        model = vectorize_workspace.model(likelihood="L", progress=False)

        assert model.vectorize == frozenset()
        assert model.parameters["mu"].type.ndim == 0

    def test_does_not_carry_over_to_later_models(self, vectorize_workspace):
        before = vectorize_workspace.model_dump()
        vectorize_workspace.model(likelihood="L", vectorize=["mu"], progress=False)

        model = vectorize_workspace.model(likelihood="L", progress=False)

        assert model.parameters["mu"].type.ndim == 0
        assert vectorize_workspace.model_dump() == before

    def test_model_constructor_takes_vectorize(self):
        gauss = hs3.distributions.GaussianDist(
            name="gauss", x="x", mean="mu", sigma=1.0
        )
        model = hs3.Model(
            context=ParameterContext(
                parameter_set=ParameterSet(
                    name="p",
                    parameters=[
                        ParameterPoint(name="x", value=0.0),
                        ParameterPoint(name="mu", value=0.0),
                    ],
                )
            ),
            distributions=Distributions([gauss]),
            functions=Functions([]),
            vectorize=("x",),
            progress=False,
        )

        x = np.linspace(-3.0, 3.0, 5)  # M = 5 parameter points
        # Without an observable, the vector sits on axis 1: shape (1, M).
        npt.assert_allclose(
            model.pdf("gauss", x=x, mu=np.array(0.0)), norm.pdf(x)[None, :], rtol=1e-10
        )

    @pytest.mark.parametrize(
        ("name", "kwargs", "match"),
        [
            pytest.param(
                "sigma",
                {"likelihood": "L", "parameter_set": "const_sigma"},
                r"Cannot vectorize parameters\['sigma'\]: it is const",
                id="const",
            ),
            pytest.param(
                "sigma",
                {"likelihood": "L", "domain": "fixed_dom", "parameter_set": "init"},
                r"Cannot vectorize parameters\['sigma'\]: it is const",
                id="fixed_axis",
            ),
            pytest.param(
                "x",
                {"likelihood": "L"},
                r"Cannot vectorize parameters\['x'\]: it is an observable",
                id="observable",
            ),
            pytest.param(
                "nu",
                {"likelihood": "L"},
                r"Cannot vectorize parameters\['nu'\]: not a parameter of the model",
                id="pruned",
            ),
            pytest.param(
                "gauss",
                {"domain": "dom"},
                r"Cannot vectorize parameters\['gauss'\]: not a parameter of the model",
                id="distribution",
            ),
        ],
    )
    def test_rejects_a_name_that_is_not_a_free_parameter(
        self, vectorize_workspace, name, kwargs, match
    ):
        with pytest.raises(ValueError, match=match):
            vectorize_workspace.model(vectorize=[name], progress=False, **kwargs)

    def test_rejects_an_observable_named_by_its_suffix(self):
        gauss = hs3.distributions.GaussianDist(
            name="gauss", x="n_observed", mean="mu", sigma=1.0
        )
        with pytest.raises(
            ValueError,
            match=r"Cannot vectorize parameters\['n_observed'\]: it is an observable",
        ):
            hs3.Model(
                context=ParameterContext(
                    parameter_set=ParameterSet(
                        name="p", parameters=[ParameterPoint(name="mu", value=0.0)]
                    )
                ),
                distributions=Distributions([gauss]),
                functions=Functions([]),
                vectorize=["n_observed"],
                progress=False,
            )

    def test_rejects_a_bare_string(self, vectorize_workspace):
        with pytest.raises(TypeError, match=r"vectorize takes an iterable of names"):
            vectorize_workspace.model(likelihood="L", vectorize="mu", progress=False)


class TestNormsysHessianAtNominal:
    """The NLL Hessian of a normsys model is finite at the nominal point.

    The nominal point (normsys alpha = 0) is where every fit starts and where
    an Asimov fit ends, so minimizers and uncertainty estimates evaluate the
    Hessian there.
    """

    @pytest.fixture
    def model(self):
        spec = {
            "channels": [
                {
                    "name": "SR",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [5.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "background",
                            "data": [50.0],
                            "modifiers": [
                                {
                                    "name": "bkg_norm",
                                    "type": "normsys",
                                    "data": {"hi": 1.1, "lo": 0.9},
                                },
                            ],
                        },
                    ],
                }
            ],
            "observations": [{"name": "SR", "data": [55.0]}],
            "measurements": [
                {"name": "meas", "config": {"poi": "mu", "parameters": []}}
            ],
            "version": "1.0.0",
        }
        ws = hs3.from_hifa(spec)
        return ws.model("meas", progress=False)

    @pytest.mark.parametrize("mode", ["FAST_RUN", "JAX"])
    def test_hessian_is_finite_at_nominal(self, model, mode):
        if mode == "JAX":
            jax = pytest.importorskip("jax")
            jax.config.update("jax_enable_x64", True)
        inputs = [var for var in explicit_graph_inputs([model.log_prob]) if var.name]
        free = [var for var in inputs if var.name not in model.data]
        givens = [
            (var, pt.constant(model.data[var.name], dtype=var.dtype))
            for var in inputs
            if var.name in model.data
        ]
        nll = -pt.sum(model.log_prob)
        gradient = pt.grad(nll, free)
        # (P, P): row i is the gradient of dNLL/dx_i over the free parameters.
        hessian = pt.stack([pt.stack(pt.grad(g, free)) for g in gradient])
        evaluate = pytensor.function(free, hessian, givens=givens, mode=mode)

        point = model.free_params
        assert point["bkg_norm"] == 0.0
        values = np.asarray(evaluate(*(point[var.name] for var in free)))

        assert {var.name for var in free} == {"mu", "bkg_norm"}
        assert values.shape == (2, 2)
        assert np.all(np.isfinite(values))


class TestGraphCreationTracebacks:
    """The model's graph carries no PyTensor creation tracebacks.

    PyTensor's rewrites concatenate the tracebacks of a node's inputs onto
    the variable that replaces it, without deduplication, so on a graph with many
    shared subexpressions the lists grow without bound during compilation.
    """

    @pytest.fixture
    def model(self):
        spec = {
            "channels": [
                {
                    "name": "SR",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [5.0, 10.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "background",
                            "data": [50.0, 60.0],
                            "modifiers": [
                                {
                                    "name": "bkg_norm",
                                    "type": "normsys",
                                    "data": {"hi": 1.1, "lo": 0.9},
                                },
                                {
                                    "name": "bkg_shape",
                                    "type": "histosys",
                                    "data": {
                                        "hi_data": [52.0, 63.0],
                                        "lo_data": [48.0, 58.0],
                                    },
                                },
                            ],
                        },
                    ],
                }
            ],
            "observations": [{"name": "SR", "data": [55.0, 70.0]}],
            "measurements": [
                {"name": "meas", "config": {"poi": "mu", "parameters": []}}
            ],
            "version": "1.0.0",
        }
        ws = hs3.from_hifa(spec)
        return ws.model("meas", progress=False)

    def test_log_prob_graph_has_no_tracebacks(self, model):
        traced = [
            var for var in ancestors([model.log_prob]) if getattr(var.tag, "trace", [])
        ]
        assert traced == []

    def test_aux_distribution_constants_have_no_tracebacks(self):
        """The numbers of an auxiliary distribution (the lumi Gaussian here)."""
        spec = {
            "channels": [
                {
                    "name": "SR",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [5.0, 10.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None},
                                {"name": "lumi", "type": "lumi", "data": None},
                            ],
                        }
                    ],
                }
            ],
            "observations": [{"name": "SR", "data": [55.0, 70.0]}],
            "measurements": [
                {
                    "name": "meas",
                    "config": {
                        "poi": "mu",
                        "parameters": [
                            {
                                "name": "lumi",
                                "auxdata": [1.0],
                                "sigmas": [0.02],
                                "bounds": [[0.5, 1.5]],
                                "inits": [1.0],
                            }
                        ],
                    },
                }
            ],
            "version": "1.0.0",
        }
        ws = hs3.from_hifa(spec)
        lumi_model = ws.model("meas", progress=False)
        traced = [
            var
            for var in ancestors([lumi_model.log_prob])
            if getattr(var.tag, "trace", [])
        ]
        assert traced == []

    def test_shared_code4_constants_have_no_tracebacks(self):
        # Cached for the whole process, so they must be traceback-free even
        # when first built outside a Model.
        _code4_coefficient_tensor.cache_clear()
        _code4_exponent_tensor.cache_clear()
        shared = [
            _code4_coefficient_tensor(1.0, "float64"),
            _code4_exponent_tensor("float64", 1),
        ]
        traced = [var for var in ancestors(shared) if getattr(var.tag, "trace", [])]
        assert traced == []


@pytest.mark.slow
def test_compile_many_constraints_without_rewrite_failures(caplog):
    """Compiling a model with more than 32 constraint terms logs no rewrite failure.

    PyTensor folds the constant part of each Gaussian constraint into one
    Add with an input per constraint; before PyTensor 3.1.3 constant folding
    of an Elemwise with more than 32 operands failed and logged an error.
    """
    background_modifiers = [
        {"name": f"np_{i}", "type": "normsys", "data": {"hi": 1.1, "lo": 0.9}}
        for i in range(40)
    ]
    spec = {
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "signal",
                        "data": [5.0, 10.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None}
                        ],
                    },
                    {
                        "name": "background",
                        "data": [50.0, 60.0],
                        "modifiers": background_modifiers,
                    },
                ],
            }
        ],
        "observations": [{"name": "SR", "data": [55.0, 70.0]}],
        "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    }
    ws = hs3.from_hifa(spec)
    model = ws.model("meas", progress=False)
    with caplog.at_level(logging.ERROR, logger="pytensor.graph.rewriting.basic"):
        model.compile_nll(gradient=False)
    assert "Rewrite failure" not in caplog.text

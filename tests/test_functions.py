"""
Unit tests for the functions module.

Tests for ProductFunction, GenericFunction, InterpolationFunction,
and Functions implementations.
"""

from __future__ import annotations

import logging
import re
from typing import Any, ClassVar

import numpy as np
import pytensor.tensor as pt
import pytest
import scipy.stats
from pydantic import ValidationError
from pytensor import function
from pytensor.graph.traversal import io_toposort
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.rewriting.elemwise import (
    local_upcast_elemwise_constant_inputs,
)
from scipy import stats

from pyhs3 import Workspace
from pyhs3.base import balanced_product
from pyhs3.context import Context
from pyhs3.domains import ProductDomain
from pyhs3.exceptions import WorkspaceValidationError
from pyhs3.functions import (
    DerivativeFunction,
    Function,
    Functions,
    GenericFunction,
    HistogramFunction,
    IntegralFunction,
    InterpolationFunction,
    PolynomialFunction,
    ProcessNormalizationFunction,
    ProductFunction,
    SumFunction,
    registered_functions,
)
from pyhs3.functions.standard import (
    CMSAsymPowFunction,
    RooRecursiveFractionFunction,
    _asym_interpolation,
)

#: HS3 v0.3 interpolation descriptors keyed by the ROOT interpolation code each
#: reproduces; the numpy references below are written in ROOT's codes.
ROOT_CODE_DESCRIPTORS = {
    0: {"type": "add", "in": "poly1", "out": None},
    1: {"type": "mult", "in": "exp", "out": None},
    2: {"type": "add", "in": "poly2", "out": "poly1"},
    4: {"type": "add", "in": "poly6", "out": "poly1"},
    5: {"type": "mult", "in": "poly6", "out": "exp"},
    6: {"type": "mult", "in": "poly6", "out": "poly1"},
}


def descriptors(codes):
    """The descriptors reproducing ROOT interpolation ``codes``, in order."""
    return [ROOT_CODE_DESCRIPTORS[code] for code in codes]


class TestFunction:
    """Test the base Function class."""

    def test_function_base_class_is_abstract(self):
        """Test that Function base class cannot be instantiated directly."""
        # Function is now abstract with _expression() as abstract method
        with pytest.raises(
            TypeError,
            match=r"Can't instantiate abstract class Function.*_expression",
        ):
            Function(
                name="test_func",
                type="test",
            )


class TestBalancedProduct:
    """``balanced_product``, the multiplicative sibling of ``balanced_sum``."""

    def test_empty_returns_default(self):
        default = pt.constant(1.0, dtype="float64")
        assert balanced_product([], default) is default

    def test_single_factor_is_returned_unwrapped(self):
        x = pt.dscalar("x")
        assert balanced_product([x], pt.constant(1.0)) is x

    def test_many_factors_share_one_mul_with_a_hessian(self):
        """All factors are direct inputs of one Mul, and, unlike ``pt.prod``,
        the product has a second derivative."""
        x = pt.dvector("x")
        factors = [x[i] for i in range(4)]
        result = balanced_product(factors, pt.constant(1.0))

        assert result.owner is not None
        assert len(result.owner.inputs) == len(factors)
        hess = function([x], pt.hessian(result, x))
        values = np.array([2.0, 3.0, 5.0, 7.0])
        # d^2/dx_i dx_j prod(x) = prod(x) / (x_i x_j) off the diagonal, 0 on it.
        expected = np.prod(values) / np.outer(values, values)
        np.fill_diagonal(expected, 0.0)
        np.testing.assert_allclose(hess(values), expected, rtol=1e-14)


class TestProductFunction:
    """Test ProductFunction implementation."""

    def test_product_function_creation(self):
        """Test ProductFunction can be created and configured."""
        func = ProductFunction(name="test_product", factors=["factor1", "factor2"])
        assert func.name == "test_product"
        assert func.type == "product"
        assert func.factors == ["factor1", "factor2"]
        assert func.parameters == {"factor1", "factor2"}

    def test_product_function_from_dict(self):
        """Test ProductFunction can be created from dictionary."""
        config = {"name": "test_product", "factors": ["f1", "f2", "f3"]}
        func = ProductFunction(**config)
        assert func.name == "test_product"
        assert func.factors == ["f1", "f2", "f3"]
        assert func.parameters == {"f1", "f2", "f3"}

    def test_product_function_expression_empty_factors(self):
        """Test ProductFunction with empty factors returns 1.0."""
        func = ProductFunction(name="test_product", factors=[])
        context = {}
        result = func.expression(context)

        # Compile and evaluate
        f = function([], result)
        assert np.isclose(f(), 1.0)

    def test_product_function_integer_factors_do_not_overflow(self):
        """Integer factors multiply as float64, not as int8 that wraps around."""
        func = ProductFunction(name="int_product", factors=[100, 100])

        result = func.expression(func.constants)

        assert function([], result)() == pytest.approx(10000.0)

    def test_product_function_skips_same_dtype_scalar_identities(self):
        """Scalar ones should not create redundant multiplication nodes."""
        func = ProductFunction(
            name="test_product",
            factors=["one_before", "value", "one_after"],
        )
        value = pt.dscalar("value")
        context = {
            "one_before": pt.constant(1.0, dtype="float64"),
            "value": value,
            "one_after": pt.constant(1.0, dtype="float64"),
        }

        result = func.expression(context)
        mul_nodes = [
            node
            for node in io_toposort([], [result])
            if isinstance(node.op, Elemwise)
            and type(node.op.scalar_op).__name__ == "Mul"
        ]

        assert result.dtype == "float64"
        assert result.ndim == 0
        assert mul_nodes == []

        f = function([value], result)
        assert f(3.5) == pytest.approx(3.5)

    def test_product_function_preserves_identity_dtype_promotion(self):
        """An identity with a wider dtype must retain dtype promotion."""
        func = ProductFunction(
            name="test_product",
            factors=["one", "value"],
        )
        value = pt.fscalar("value")
        context = {
            "one": pt.constant(1.0, dtype="float64"),
            "value": value,
        }

        result = func.expression(context)
        mul_nodes = [
            node
            for node in io_toposort([], [result])
            if isinstance(node.op, Elemwise)
            and type(node.op.scalar_op).__name__ == "Mul"
        ]

        assert result.dtype == "float64"
        assert result.ndim == 0
        assert len(mul_nodes) == 1

        f = function([value], result)
        assert f(np.float32(2.5)) == pytest.approx(2.5)

    def test_product_function_uses_balanced_nary_mul(self):
        """ProductFunction builds one n-ary Mul over all factors, not a
        left-deep chain of binary multiplications (``((a*b)*c)*d`` has a
        Mul node with only 2 inputs at its root).
        """
        factors = [f"factor_{i}" for i in range(5)]
        func = ProductFunction(name="balanced_product", factors=factors)
        context = {name: pt.dscalar(name) for name in factors}
        result = func.expression(context)

        assert result.owner is not None
        assert len(result.owner.inputs) == len(factors)
        values = [2.0, 3.0, 0.5, 1.5, -4.0]
        f = function([context[name] for name in factors], result)
        assert f(*values) == pytest.approx(np.prod(values), rel=1e-15)

    @pytest.mark.parametrize(
        ("factors", "values", "expected"),
        [
            pytest.param(["factor1"], [5.0], 5.0, id="single_factor"),
            pytest.param(["f1", "f2"], [2.0, 3.0], 6.0, id="two_factors"),
            pytest.param(["f1", "f2", "f3"], [2.0, 3.0, 4.0], 24.0, id="three_factors"),
            pytest.param(
                ["a", "b", "c", "d"], [1.0, 2.0, 3.0, 4.0], 24.0, id="four_factors"
            ),
        ],
    )
    def test_product_function_expression_multiple_factors(
        self, factors, values, expected
    ):
        """Test ProductFunction with different numbers of factors."""
        func = ProductFunction(name="test_product", factors=factors)
        context = {
            factor: pt.constant(value)
            for factor, value in zip(factors, values, strict=False)
        }
        result = func.expression(context)

        # Compile and evaluate
        f = function([], result)
        assert np.isclose(f(), expected)

    @pytest.mark.parametrize(
        ("x_val", "y_val", "expected"),
        [
            pytest.param(3.0, 7.0, 21.0, id="positive_values"),
            pytest.param(-2.0, 4.0, -8.0, id="negative_positive"),
            pytest.param(0.0, 5.0, 0.0, id="zero_factor"),
            pytest.param(1.5, 2.5, 3.75, id="decimal_values"),
        ],
    )
    def test_product_function_expression_with_variables(self, x_val, y_val, expected):
        """Test ProductFunction with variable factors."""
        func = ProductFunction(name="test_product", factors=["x", "y"])
        x = pt.scalar("x")
        y = pt.scalar("y")
        context = {"x": x, "y": y}
        result = func.expression(context)

        # Compile and evaluate
        f = function([x, y], result)
        assert np.isclose(f(x_val, y_val), expected)


class TestSumFunction:
    """Test SumFunction implementation."""

    def test_sum_function_creation(self):
        """Test SumFunction can be created and configured."""
        func = SumFunction(name="test_sum", summands=["term1", "term2"])
        assert func.name == "test_sum"
        assert func.type == "sum"
        assert func.summands == ["term1", "term2"]
        assert func.parameters == {"term1", "term2"}

    def test_sum_function_from_dict(self):
        """Test SumFunction can be created from dictionary."""
        config = {"name": "test_sum", "summands": ["a", "b", "c"]}
        func = SumFunction(**config)
        assert func.name == "test_sum"
        assert func.summands == ["a", "b", "c"]
        assert func.parameters == {"a", "b", "c"}

    def test_sum_function_numeric_and_named_summands(self):
        """Test SumFunction accepts numbers and names mixed in summands."""
        func = SumFunction(name="test_sum", summands=["a", 2.5, "b", 1])
        assert len(func.parameters) == 4
        context = {"a": pt.constant(3.0), "b": pt.constant(4.0), **func.constants}
        f = function([], func.expression(context))
        assert np.isclose(f(), 10.5)

    def test_sum_function_expression_empty_summands(self):
        """Test SumFunction with empty summands returns 0.0."""
        func = SumFunction(name="test_sum", summands=[])
        context = {}
        result = func.expression(context)

        # Compile and evaluate
        f = function([], result)
        assert np.isclose(f(), 0.0)

    @pytest.mark.parametrize(
        ("summands", "values", "expected"),
        [
            pytest.param(["term1"], [5.0], 5.0, id="single_summand"),
            pytest.param(["a", "b"], [2.0, 3.0], 5.0, id="two_summands"),
            pytest.param(["x", "y", "z"], [1.0, 2.0, 3.0], 6.0, id="three_summands"),
            pytest.param(
                ["a", "b", "c", "d"], [1.5, 2.5, 3.5, 4.5], 12.0, id="four_summands"
            ),
        ],
    )
    def test_sum_function_expression_multiple_summands(
        self, summands, values, expected
    ):
        """Test SumFunction with different numbers of summands."""
        func = SumFunction(name="test_sum", summands=summands)
        context = {
            summand: pt.constant(value)
            for summand, value in zip(summands, values, strict=False)
        }
        result = func.expression(context)

        # Compile and evaluate
        f = function([], result)
        assert np.isclose(f(), expected)

    @pytest.mark.parametrize(
        ("x_val", "y_val", "expected"),
        [
            pytest.param(3.0, 7.0, 10.0, id="positive_values"),
            pytest.param(-2.0, 4.0, 2.0, id="negative_positive"),
            pytest.param(0.0, 5.0, 5.0, id="zero_summand"),
            pytest.param(1.5, 2.5, 4.0, id="decimal_values"),
            pytest.param(-3.0, -2.0, -5.0, id="negative_values"),
        ],
    )
    def test_sum_function_expression_with_variables(self, x_val, y_val, expected):
        """Test SumFunction with variable summands."""
        func = SumFunction(name="test_sum", summands=["x", "y"])
        x = pt.scalar("x")
        y = pt.scalar("y")
        context = {"x": x, "y": y}
        result = func.expression(context)

        # Compile and evaluate
        f = function([x, y], result)
        assert np.isclose(f(x_val, y_val), expected)

    def test_sum_function_single_summand(self):
        """Test SumFunction with single summand returns that value."""
        func = SumFunction(name="test_sum", summands=["single"])

        test_value = 42.0
        context = {"single": pt.constant(test_value)}
        result = func.expression(context)

        f = function([], result)
        assert np.isclose(f(), test_value)

    def test_sum_function_with_many_terms(self):
        """Test SumFunction with many summands."""
        # Create function with 10 summands
        summands = [f"term_{i}" for i in range(10)]
        func = SumFunction(name="many_sum", summands=summands)

        # All terms equal to 1.0, so sum should be 10.0
        context = {term: pt.constant(1.0) for term in summands}
        result = func.expression(context)

        f = function([], result)
        assert np.isclose(f(), 10.0)

    def test_sum_function_uses_balanced_nary_add(self):
        """SumFunction must build a single balanced n-ary Add over all
        summands, not a left-deep chain of binary additions
        (``((a+b)+c)+d`` has an Add node with only 2 inputs at its root;
        ``pt.add(a,b,c,d)`` has one Add node with all 4 as direct inputs).
        """
        summands = [f"term_{i}" for i in range(5)]
        func = SumFunction(name="balanced_sum", summands=summands)
        context = {
            summand: pt.constant(float(i), name=summand)
            for i, summand in enumerate(summands)
        }
        result = func.expression(context)

        assert result.owner is not None
        assert len(result.owner.inputs) == len(summands)

    def test_sum_function_integration_with_workspace(self):
        """Test SumFunction integration in full Workspace workflow."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "param1", "value": 2.0},
                        {"name": "param2", "value": 3.0},
                        {"name": "param3", "value": 5.0},
                    ],
                }
            ],
            "functions": [
                {
                    "type": "sum",
                    "name": "total_sum",
                    "summands": ["param1", "param2", "param3"],
                }
            ],
            "distributions": [],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the function was created
        assert "total_sum" in model.functions
        assert "param1" in model.parameters
        assert "param2" in model.parameters
        assert "param3" in model.parameters

        # Evaluate function - should be 2.0 + 3.0 + 5.0 = 10.0
        # Get the function expression and compile with parameter values
        param_values = {"param1": 2.0, "param2": 3.0, "param3": 5.0}

        # Use model's evaluation with parameter values
        func_expr = model.functions["total_sum"]
        param_tensors = [
            model.parameters[name] for name in ["param1", "param2", "param3"]
        ]
        param_vals = [param_values[name] for name in ["param1", "param2", "param3"]]

        f = function(param_tensors, func_expr)
        result = f(*param_vals)
        assert np.isclose(result, 10.0)


class TestGenericFunction:
    """Test GenericFunction implementation."""

    def test_generic_function_creation(self):
        """Test GenericFunction can be created and configured."""
        func = GenericFunction(name="test_generic", expression="x + y")
        assert func.name == "test_generic"
        assert func.type == "generic"
        assert func.expression_str == "x + y"
        assert func.parameters == {"x", "y"}

    def test_generic_function_from_dict(self):
        """Test GenericFunction can be created from dictionary."""
        config = {"name": "test_generic", "expression": "sin(x) * cos(y)"}
        func = GenericFunction(**config)
        assert func.name == "test_generic"
        assert func.expression_str == "sin(x) * cos(y)"
        assert set(func.parameters) == {"x", "y"}

    def test_generic_function_literals_are_not_parameters(self):
        """The literals of an expression are not parameters of the function."""
        func = GenericFunction(name="test_generic", expression="2.5 * x + 0.1 / y - 3")
        assert func.parameters == {"x", "y"}

    @pytest.mark.parametrize(
        ("expression", "x_val", "expected"),
        [
            pytest.param("x^2 + 1", 3.0, 10.0, id="polynomial"),
            pytest.param("2*x", 5.0, 10.0, id="linear"),
            pytest.param("exp(x)", 0.0, 1.0, id="exponential_zero"),
            pytest.param("exp(x)", 1.0, np.e, id="exponential_one"),
            pytest.param("sin(x)", 0.0, 0.0, id="sine_zero"),
            pytest.param("cos(x)", 0.0, 1.0, id="cosine_zero"),
            pytest.param("sqrt(x)", 4.0, 2.0, id="square_root"),
            pytest.param("abs(x)", -5.0, 5.0, id="absolute_value"),
        ],
    )
    def test_generic_function_single_variable_expressions(
        self, expression, x_val, expected
    ):
        """Test GenericFunction with various single-variable expressions."""
        func = GenericFunction(name="test_generic", expression=expression)
        x = pt.scalar("x")
        context = {"x": x}
        result = func.expression(context)

        # Compile and evaluate
        f = function([x], result)
        assert np.isclose(f(x_val), expected, atol=1e-10)

    @pytest.mark.parametrize(
        ("expression", "inputs", "expected"),
        [
            pytest.param(
                "x * y + z",
                {"x": 2.0, "y": 3.0, "z": 1.0},
                7.0,
                id="linear_combination",
            ),
            pytest.param("x^2 + y^2", {"x": 3.0, "y": 4.0}, 25.0, id="sum_of_squares"),
            pytest.param(
                "sin(x) + cos(y)", {"x": 0.0, "y": 0.0}, 1.0, id="trig_combination"
            ),
            pytest.param(
                "exp(x) * log(y)", {"x": 1.0, "y": np.e}, np.e, id="exp_log_product"
            ),
            pytest.param(
                "(x + y) / z", {"x": 6.0, "y": 3.0, "z": 3.0}, 3.0, id="division"
            ),
        ],
    )
    def test_generic_function_multi_variable_expressions(
        self, expression, inputs, expected
    ):
        """Test GenericFunction with multi-variable expressions."""
        func = GenericFunction(name="test_generic", expression=expression)

        # Create PyTensor variables for all parameters
        variables = {}
        var_list = []
        for param in func.parameters:
            var = pt.scalar(param)
            variables[param] = var
            var_list.append(var)

        result = func.expression(variables)

        # Compile and evaluate
        f = function(var_list, result)
        input_values = [inputs[param] for param in func.parameters]
        assert np.isclose(f(*input_values), expected, atol=1e-10)

    @pytest.mark.parametrize(
        ("expression", "expected_params"),
        [
            pytest.param("x^2", ["x"], id="single_variable"),
            pytest.param(
                "a*x + b*y + c", ["a", "b", "c", "x", "y"], id="multiple_variables"
            ),
            pytest.param("42", [], id="constants_only"),
            pytest.param("sin(theta) + cos(phi)", ["phi", "theta"], id="greek_letters"),
            pytest.param(
                "x_1 + x_2 + x_3", ["x_1", "x_2", "x_3"], id="numbered_variables"
            ),
        ],
    )
    def test_generic_function_parameter_detection(self, expression, expected_params):
        """Test that GenericFunction correctly detects parameters."""
        func = GenericFunction(name="test", expression=expression)
        assert set(func.parameters) == set(expected_params)


class TestInterpolationFunction:
    """Test InterpolationFunction implementation."""

    def test_multiplicative_mode_avoids_implicit_add_constant_upcast(self):
        """Multiplicative interpolation should use a dtype-matched one."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high"],
            low=["low"],
            nom="nominal",
            interpolations=descriptors([1]),
            positiveDefinite=False,
            vars=["nuisance"],
        )
        context = {
            "nominal": pt.dscalar("nominal"),
            "high": pt.dscalar("high"),
            "low": pt.dscalar("low"),
            "nuisance": pt.dscalar("nuisance"),
        }

        result = func.expression(context)

        candidates = [
            node
            for node in io_toposort([], [result])
            if isinstance(node.op, Elemwise)
            and type(node.op.scalar_op).__name__ == "Add"
            and local_upcast_elemwise_constant_inputs.transform(None, node)
        ]

        assert candidates == []

    def test_interpolation_function_creation(self):
        """Test InterpolationFunction can be created and configured."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high1", "high2"],
            low=["low1", "low2"],
            nom="nominal",
            interpolations=descriptors([0, 1]),
            positiveDefinite=True,
            vars=["var1", "var2"],
        )
        assert func.name == "test_interp"
        assert func.type == "interpolation"
        assert func.high == ["high1", "high2"]
        assert func.low == ["low1", "low2"]
        assert func.nom == "nominal"
        assert [i.model_dump() for i in func.interpolations] == descriptors([0, 1])
        assert func.positiveDefinite is True
        expected_params = ["high1", "high2", "low1", "low2", "nominal", "var1", "var2"]
        assert func.parameters == set(expected_params)

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(
                {
                    "name": "test_interp",
                    "high": ["h1"],
                    "low": ["l1"],
                    "nom": "n1",
                    "interpolations": descriptors([0]),
                    "positiveDefinite": False,
                    "vars": ["x"],
                },
                id="single_variable",
            ),
            pytest.param(
                {
                    "name": "multi_interp",
                    "high": ["h1", "h2", "h3"],
                    "low": ["l1", "l2", "l3"],
                    "nom": "nominal",
                    "interpolations": descriptors([0, 1, 2]),
                    "positiveDefinite": True,
                    "vars": ["x", "y", "z"],
                },
                id="multiple_variables",
            ),
            pytest.param(
                {
                    "name": "empty_interp",
                    "high": [],
                    "low": [],
                    "nom": "nominal",
                    "interpolations": [],
                    "positiveDefinite": False,
                    "vars": [],
                },
                id="empty_lists",
            ),
        ],
    )
    def test_interpolation_function_from_dict(self, config):
        """Test InterpolationFunction can be created from various dictionaries."""
        func = InterpolationFunction(**config)
        assert func.name == config["name"]
        assert func.high == config["high"]
        assert func.low == config["low"]
        assert func.nom == config["nom"]
        assert [i.model_dump() for i in func.interpolations] == config["interpolations"]
        assert func.positiveDefinite == config["positiveDefinite"]
        # Parameters include all dependencies: high, low, nom, and vars
        expected_params = (
            config["high"] + config["low"] + [config["nom"]] + config["vars"]
        )
        assert func.parameters == set(expected_params)

    def test_interpolation_function_expression_nominal_only(self):
        """Test InterpolationFunction returns nominal value when no parameters."""
        func = InterpolationFunction(
            name="test_interp",
            high=[],
            low=[],
            nom="nominal",
            interpolations=[],
            positiveDefinite=True,
            vars=[],
        )
        context = {"nominal": pt.constant(5.0)}

        result = func.expression(context)
        f = function([], result)
        assert np.isclose(f(), 5.0)

    def test_interpolation_function_linear_interpolation(self):
        """Test InterpolationFunction with linear interpolation (code 0)."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high_var"],
            low=["low_var"],
            nom="nominal",
            interpolations=descriptors([0]),
            positiveDefinite=False,
            vars=["nuisance_param"],
        )

        # Test with positive parameter value
        context = {
            "nominal": pt.constant(10.0),
            "high_var": pt.constant(12.0),
            "low_var": pt.constant(8.0),
            "nuisance_param": pt.constant(0.5),
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 10.0 + 0.5 * (12.0 - 10.0) = 11.0
        np.testing.assert_allclose(result_val, 11.0, rtol=1e-10)

    def test_interpolation_function_exponential_interpolation(self):
        """Test InterpolationFunction with exponential interpolation (code 1)."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high_var"],
            low=["low_var"],
            nom="nominal",
            interpolations=descriptors([1]),
            positiveDefinite=False,
            vars=["nuisance_param"],
        )

        # Test with positive parameter value
        context = {
            "nominal": pt.constant(10.0),
            "high_var": pt.constant(20.0),  # ratio = 2.0
            "low_var": pt.constant(5.0),  # ratio = 0.5
            "nuisance_param": pt.constant(0.5),
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 10.0 * (1 + (2.0^0.5 - 1)) = 10.0 * sqrt(2) ≈ 14.14
        expected = 10.0 * np.sqrt(2.0)
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_interpolation_function_positive_definite(self):
        """Test InterpolationFunction with positive definite constraint."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high_var"],
            low=["low_var"],
            nom="nominal",
            interpolations=descriptors([0]),
            positiveDefinite=True,
            vars=["nuisance_param"],
        )

        # Create context that would give negative result without constraint
        context = {
            "nominal": pt.constant(5.0),
            "high_var": pt.constant(2.0),
            "low_var": pt.constant(8.0),
            "nuisance_param": pt.constant(2.0),  # Large positive value
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Without constraint: 5.0 + 2.0 * (2.0 - 5.0) = 5.0 - 6.0 = -1.0
        # With constraint: max(-1.0, 0.0) = 0.0
        np.testing.assert_allclose(result_val, 0.0, rtol=1e-10)

    @pytest.mark.parametrize("interp_code", sorted(ROOT_CODE_DESCRIPTORS))
    def test_interpolation_function_all_codes_at_zero(self, interp_code):
        """Test InterpolationFunction with all interpolation codes at theta=0."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high_var"],
            low=["low_var"],
            nom="nominal",
            interpolations=descriptors([interp_code]),
            positiveDefinite=False,
            vars=["nuisance_param"],
        )

        context = {
            "nominal": pt.constant(10.0),
            "high_var": pt.constant(12.0),
            "low_var": pt.constant(8.0),
            "nuisance_param": pt.constant(0.0),  # At nominal
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # At theta=0, all codes should return nominal value
        np.testing.assert_allclose(result_val, 10.0, rtol=1e-10)

    def test_interpolation_function_code_6_polynomial_multiplicative(self):
        """Test InterpolationFunction with code 6 (polynomial + linear multiplicative)."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high_var"],
            low=["low_var"],
            nom="nominal",
            interpolations=descriptors([6]),
            positiveDefinite=False,
            vars=["nuisance_param"],
        )

        # Test with positive parameter value in polynomial region (|theta| < 1)
        context = {
            "nominal": pt.constant(10.0),
            "high_var": pt.constant(20.0),  # ratio = 2.0
            "low_var": pt.constant(5.0),  # ratio = 0.5
            "nuisance_param": pt.constant(0.5),  # |0.5| < 1, polynomial region
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Code 6 (ROOT): 6th-degree polynomial in ratio space with linear
        # extrapolation. In ratio space nom=1, hi=2.0, lo=0.5, alpha=0.5.
        #   S = 0.5 * (hi - lo) = 0.75
        #   A = (1/16) * (hi + lo - 2) = 0.03125
        #   poly = S + alpha * A * (15 + alpha^2 * (3*alpha^2 - 10))
        #   ratio = 1 + alpha * poly
        # result = nom * ratio = 10.0 * ratio
        alpha = 0.5
        s = 0.5 * (2.0 - 0.5)
        a_coef = (1.0 / 16.0) * (2.0 + 0.5 - 2.0)
        poly = s + alpha * a_coef * (15 + alpha**2 * (3 * alpha**2 - 10))
        expected = 10.0 * (1 + alpha * poly)
        np.testing.assert_allclose(result_val, expected, rtol=1e-5)

    def test_interpolation_function_parameter_index_warning(self, caplog):
        """Test InterpolationFunction logs warning when parameter index exceeds lists."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high_var"],  # Only one element
            low=["low_var"],  # Only one element
            nom="nominal",
            interpolations=descriptors([0]),  # Only one element
            positiveDefinite=False,
            vars=["param1", "param2"],  # Two parameters - exceeds lists!
        )

        context = {
            "nominal": pt.constant(10.0),
            "high_var": pt.constant(12.0),
            "low_var": pt.constant(8.0),
            "param1": pt.constant(0.5),
            "param2": pt.constant(0.3),  # This will trigger the warning
        }

        with caplog.at_level(logging.WARNING):
            result = func.expression(context)
            f = function([], result)
            result_val = f()

        # Should log warning about parameter index exceeding lists
        assert (
            "Parameter index 1 exceeds variation lists for function test_interp"
            in caplog.text
        )

        # Result should still be computed (only first parameter processed)
        # Expected: 10.0 + 0.5 * (12.0 - 10.0) = 11.0
        np.testing.assert_allclose(result_val, 11.0, rtol=1e-10)

    def test_interpolation_function_rejects_integer_codes(self):
        """ROOT's integer interpolation codes are not HS3 v0.3 descriptors."""
        with pytest.raises(ValidationError, match="interpolations"):
            InterpolationFunction(
                name="bad_interp",
                high=["high_var"],
                low=["low_var"],
                nom="nominal",
                interpolations=[0],
                positiveDefinite=False,
                vars=["param"],
            )

    def test_interpolation_function_rejects_v02_key(self):
        """The HS3 v0.2 key ``interpolationCodes`` is not read."""
        with pytest.raises(ValidationError, match="interpolations\n  Field required"):
            InterpolationFunction(
                name="bad_interp",
                high=["high_var"],
                low=["low_var"],
                nom="nominal",
                interpolationCodes=[0],
                positiveDefinite=False,
                vars=["param"],
            )

    def test_interpolation_function_undefined_descriptor(self):
        """A descriptor the spec leaves undefined fails validation."""
        with pytest.raises(ValidationError, match="not supported"):
            InterpolationFunction(
                name="bad_interp",
                high=["high1", "high2"],
                low=["low1", "low2"],
                nom="nominal",
                interpolations=[
                    ROOT_CODE_DESCRIPTORS[0],
                    {"type": "add", "in": "exp", "out": None},
                ],
                positiveDefinite=False,
                vars=["param1", "param2"],
            )

    def test_interpolation_function_unimplemented_descriptor(self):
        """A valid descriptor pyhs3 cannot evaluate fails validation."""
        with pytest.raises(ValidationError, match="not supported"):
            InterpolationFunction(
                name="bad_interp",
                high=["high_var"],
                low=["low_var"],
                nom="nominal",
                interpolations=[{"type": "mult", "in": "poly1", "out": None}],
                positiveDefinite=False,
                vars=["param"],
            )

    def test_interpolation_function_integration(self):
        """Test InterpolationFunction integration with Functions."""

        # Create function configuration matching your example structure
        functions_config = [
            {
                "type": "interpolation",
                "name": "test_shape_interp",
                "high": ["high_variation"],
                "low": ["low_variation"],
                "nom": "nominal_shape",
                "interpolations": descriptors([0]),
                "positiveDefinite": False,
                "vars": ["shape_param"],
            }
        ]

        function_set = Functions(functions_config)
        assert len(function_set) == 1

        interp_func = function_set["test_shape_interp"]
        assert isinstance(interp_func, InterpolationFunction)
        assert interp_func.nom == "nominal_shape"
        assert interp_func.high == ["high_variation"]
        assert interp_func.low == ["low_variation"]
        assert [i.model_dump() for i in interp_func.interpolations] == descriptors([0])
        # parameters is now a dict containing all dependencies
        expected_params = {
            "high_variation",
            "low_variation",
            "nominal_shape",
            "shape_param",
        }
        assert interp_func.parameters == expected_params

        # Test evaluation
        context = {
            "nominal_shape": pt.constant(100.0),
            "high_variation": pt.constant(110.0),
            "low_variation": pt.constant(90.0),
            "shape_param": pt.constant(0.2),
        }

        result = interp_func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 100.0 + 0.2 * (110.0 - 100.0) = 102.0
        np.testing.assert_allclose(result_val, 102.0, rtol=1e-10)

    @pytest.mark.parametrize("code", sorted(ROOT_CODE_DESCRIPTORS))
    def test_second_derivative_finite_at_zero(self, code):
        """d2/dtheta2 is finite at the nominal point theta = 0 for every code."""
        func = InterpolationFunction(
            name="test_interp",
            high=["high"],
            low=["low"],
            nom="nominal",
            interpolations=descriptors([code]),
            positiveDefinite=False,
            vars=["theta"],
        )
        theta = pt.dscalar("theta")
        context = {
            "nominal": pt.constant(100.0, dtype="float64"),
            "high": pt.constant(120.0, dtype="float64"),
            "low": pt.constant(80.0, dtype="float64"),
            "theta": theta,
        }

        result = func.expression(context)
        second = pt.grad(pt.grad(result, theta), theta)

        assert np.isfinite(function([theta], second)(0.0))


class TestProcessNormalizationFunction:
    """Test ProcessNormalizationFunction implementation."""

    def test_process_normalization_creation(self):
        """Test ProcessNormalizationFunction can be created and configured."""
        func = ProcessNormalizationFunction(
            name="test_norm",
            thetaList=["theta1", "theta2"],
            logKappa=[0.1, 0.2],
            asymmThetaList=["asym1"],
            logAsymmKappa=[[0.05, 0.15]],
            otherFactorList=["factor1"],
        )
        assert func.name == "test_norm"
        assert func.thetaList == ["theta1", "theta2"]
        assert func.logKappa == [0.1, 0.2]
        assert func.asymmThetaList == ["asym1"]
        assert func.logAsymmKappa == [[0.05, 0.15]]
        assert func.otherFactorList == ["factor1"]
        assert set(func.parameters) == {"theta1", "theta2", "asym1", "factor1"}

    def test_process_normalization_from_dict(self):
        """Test ProcessNormalizationFunction can be created from dictionary."""
        config = {
            "name": "test_norm",
            "thetaList": ["sym1", "sym2"],
            "logKappa": [0.1, -0.05],
            "asymmThetaList": ["asym1", "asym2"],
            "logAsymmKappa": [[0.02, 0.08], [-0.03, 0.07]],
            "otherFactorList": ["other1", "other2"],
        }
        func = ProcessNormalizationFunction(**config)
        assert func.name == "test_norm"
        assert func.thetaList == ["sym1", "sym2"]
        assert func.logKappa == [0.1, -0.05]
        assert func.asymmThetaList == ["asym1", "asym2"]
        assert func.logAsymmKappa == [[0.02, 0.08], [-0.03, 0.07]]
        assert func.otherFactorList == ["other1", "other2"]

    def test_process_normalization_nominal_only(self):
        """Test ProcessNormalizationFunction with no variations."""
        func = ProcessNormalizationFunction(
            name="nominal_only",
            thetaList=[],
            asymmThetaList=[],
            otherFactorList=[],
        )

        context = {}
        result = func.expression(context)
        f = function([], result)

        # Should return 1.0 (baseline in simplified implementation)
        assert np.isclose(f(), 1.0)

    def test_process_normalization_other_factors_share_one_mul(self):
        """The nominal, the exponential and every other factor are direct
        inputs of one n-ary Mul rather than a left-deep chain."""
        func = ProcessNormalizationFunction(
            name="norm",
            nominalValue=2.0,
            thetaList=["theta"],
            logKappa=[0.1],
            otherFactorList=["f1", "f2", "f3"],
        )
        context = {name: pt.dscalar(name) for name in ["theta", "f1", "f2", "f3"]}
        result = func.expression(context)

        assert result.owner is not None
        assert len(result.owner.inputs) == 5
        f = function([context[name] for name in ["theta", "f1", "f2", "f3"]], result)
        expected = 2.0 * np.exp(0.1 * 0.5) * 1.5 * 3.0 * 0.25
        assert f(0.5, 1.5, 3.0, 0.25) == pytest.approx(expected, rel=1e-15)

    def test_process_normalization_float32_exact_nominal_keeps_float64(self):
        """A float32-exact nominalValue alone still yields a float64 result.

        With no variations the result is the constant alone, so a float32
        constant would carry float32 precision into whatever consumes it.
        """
        func = ProcessNormalizationFunction(name="exact_nominal", nominalValue=1.5)

        result = func.expression({})

        assert result.dtype == "float64"
        np.testing.assert_allclose(
            function([], pt.log(result))(), np.log(1.5), rtol=1e-15
        )

    def test_process_normalization_symmetric_variations(self):
        """Test ProcessNormalizationFunction with symmetric variations only."""
        func = ProcessNormalizationFunction(
            name="sym_test",
            nominalValue=2.0,
            thetaList=["theta1", "theta2"],
            logKappa=[0.1, -0.05],  # Provide actual kappa values
            asymmThetaList=[],
            otherFactorList=[],
        )

        # Test with specific theta values
        context = {
            "theta1": pt.constant(1.0),  # +1 sigma
            "theta2": pt.constant(-0.5),  # -0.5 sigma
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 2.0 * exp(0.1 * 1.0 + (-0.05) * (-0.5)) = 2.0 * exp(0.1 + 0.025) = 2.0 * exp(0.125)
        expected = 2.0 * np.exp(0.1 * 1.0 + (-0.05) * (-0.5))
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_process_normalization_asymmetric_interpolation_at_zero(self):
        """Test ProcessNormalizationFunction asymmetric variations at theta=0."""
        func = ProcessNormalizationFunction(
            name="asym_test",
            thetaList=[],
            logKappa=[],
            asymmThetaList=["asym_theta"],
            logAsymmKappa=[[-0.1, 0.2]],
            otherFactorList=[],
        )

        # Test at theta=0 (should return nominal)
        context = {"asym_theta": pt.constant(0.0)}

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # For asymmetric interpolation at theta=0 (CMS smooth-step convention):
        # kappa_sum = 0.2 + (-0.1) = 0.1, kappa_diff = 0.2 - (-0.1) = 0.3
        # The factor multiplying kappa_sum is theta * smoothStep(theta), which is
        # 0 at theta=0. Hence asymShift = 0.5 * (0.3 * 0 + 0.1 * 0) = 0.
        # Expected: 1.0 * exp(0) = 1.0
        np.testing.assert_allclose(result_val, 1.0, rtol=1e-10)

    def test_process_normalization_asymmetric_interpolation_positive(self):
        """Test ProcessNormalizationFunction asymmetric variations with positive theta."""
        func = ProcessNormalizationFunction(
            name="asym_test",
            nominalValue=1.0,
            thetaList=[],
            logKappa=[],
            asymmThetaList=["asym_theta"],
            logAsymmKappa=[[-0.1, 0.2]],  # logKappaLo=-0.1, logKappaHi=0.2
            otherFactorList=[],
        )

        # Test with theta=0.5
        theta_val = 0.5
        context = {"asym_theta": pt.constant(theta_val)}

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # The asymmetric interpolation uses the _asym_interpolation function
        # kappa_sum = 0.2 + (-0.1) = 0.1, kappa_diff = 0.2 - (-0.1) = 0.3
        # Expected: 1.0 * exp(asymShift) where asymShift comes from _asym_interpolation
        assert result_val > 0.0  # Should be positive
        assert np.isfinite(result_val)  # Should be finite
        # This is a complex mathematical function, so we just check basic properties

    def test_process_normalization_asymmetric_interpolation_extrapolation(self):
        """Test ProcessNormalizationFunction asymmetric interpolation in extrapolation region."""
        func = ProcessNormalizationFunction(
            name="asym_test",
            nominalValue=1.0,
            thetaList=[],
            logKappa=[],
            asymmThetaList=["asym_theta"],
            logAsymmKappa=[[-0.1, 0.2]],  # logKappaLo=-0.1, logKappaHi=0.2
            otherFactorList=[],
        )

        # Test with theta=2.0 (extrapolation region: |theta| > 1)
        theta_val = 2.0
        context = {"asym_theta": pt.constant(theta_val)}

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # The asymmetric interpolation uses linear extrapolation for |theta| >= 1
        # kappa_sum = 0.2 + (-0.1) = 0.1, kappa_diff = 0.2 - (-0.1) = 0.3
        # Expected: 1.0 * exp(asymShift) where asymShift uses linear extrapolation
        assert result_val > 0.0  # Should be positive
        assert np.isfinite(result_val)  # Should be finite

    def test_process_normalization_other_factors(self):
        """Test ProcessNormalizationFunction with additional multiplicative factors."""
        func = ProcessNormalizationFunction(
            name="factor_test",
            thetaList=[],
            asymmThetaList=[],
            otherFactorList=["factor1", "factor2"],
        )

        context = {
            "factor1": pt.constant(1.5),
            "factor2": pt.constant(3.0),
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 1.0 * 1.5 * 3.0 = 4.5 (starts with 1.0 in simplified implementation)
        expected = 1.0 * 1.5 * 3.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_process_normalization_combined_all_features(self):
        """Test ProcessNormalizationFunction with all features combined."""
        func = ProcessNormalizationFunction(
            name="combined_test",
            nominalValue=1.5,
            thetaList=["sym1"],
            logKappa=[0.1],
            asymmThetaList=["asym1"],
            logAsymmKappa=[[-0.05, 0.15]],
            otherFactorList=["factor1"],
        )

        context = {
            "sym1": pt.constant(0.5),  # Symmetric variation
            "asym1": pt.constant(0.3),  # Asymmetric variation (polynomial region)
            "factor1": pt.constant(2.0),  # Additional factor
        }

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 1.5 * exp(symShift + asymShift) * 2.0
        # where symShift = 0.1 * 0.5 = 0.05
        # and asymShift comes from _asym_interpolation function with the given kappa values
        assert result_val > 0.0  # Should be positive
        assert np.isfinite(result_val)  # Should be finite
        # The exact calculation involves complex asymmetric interpolation math

    def test_process_normalization_negative_theta_asymmetric(self):
        """Test ProcessNormalizationFunction with negative theta for asymmetric interpolation."""
        func = ProcessNormalizationFunction(
            name="neg_asym_test",
            expression="test",
            nominalValue=1.0,
            thetaList=[],
            logKappa=[],
            asymmThetaList=["asym_theta"],
            logAsymmKappa=[[0.1, 0.3]],
            otherFactorList=[],
        )

        # Test with negative theta in polynomial region
        theta_val = -0.7
        context = {"asym_theta": pt.constant(theta_val)}

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # The asymmetric interpolation should handle negative values correctly
        # The smooth function uses abs(theta) for the polynomial, but theta itself for the difference term
        assert result_val > 0.0  # Should be positive
        assert np.isfinite(result_val)  # Should be finite

    def test_process_normalization_sym_shift_uses_balanced_nary_add(self):
        """symShift must be built as a single balanced n-ary Add over all
        symmetric theta terms, not a left-deep chain of binary additions.
        """
        func = ProcessNormalizationFunction(
            name="sym_test",
            nominalValue=1.0,
            thetaList=["t0", "t1", "t2"],
            logKappa=[0.1, 0.2, 0.3],
            asymmThetaList=[],
            otherFactorList=[],
        )
        context = {f"t{i}": pt.constant(float(i), name=f"t{i}") for i in range(3)}
        result = func.expression(context)

        # result = nominalValue * exp(symShift + asymShift)
        exp_node = next(i for i in result.owner.inputs if i.owner is not None)
        total_shift = exp_node.owner.inputs[0]
        sym_shift = total_shift.owner.inputs[0]

        assert sym_shift.owner is not None
        assert len(sym_shift.owner.inputs) == len(func.thetaList)

    def test_process_normalization_asym_shift_uses_balanced_nary_add(self):
        """asymShift must be built as a single balanced n-ary Add over all
        asymmetric interpolation terms, not a left-deep chain of binary
        additions.
        """
        func = ProcessNormalizationFunction(
            name="asym_test",
            nominalValue=1.0,
            thetaList=[],
            asymmThetaList=["a0", "a1", "a2"],
            logAsymmKappa=[[-0.1, 0.2], [-0.05, 0.1], [-0.2, 0.3]],
            otherFactorList=[],
        )
        context = {f"a{i}": pt.constant(0.5 + i * 0.1, name=f"a{i}") for i in range(3)}
        result = func.expression(context)

        # result = nominalValue * exp(symShift + asymShift)
        exp_node = next(i for i in result.owner.inputs if i.owner is not None)
        total_shift = exp_node.owner.inputs[0]
        asym_shift = total_shift.owner.inputs[1]

        assert asym_shift.owner is not None
        assert len(asym_shift.owner.inputs) == len(func.asymmThetaList)

    def test_process_normalization_integration_with_workspace(self):
        """Test ProcessNormalizationFunction integration in full Workspace workflow."""
        test_data = {
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "sym_nuisance", "value": 0.5},
                        {"name": "asym_nuisance", "value": 0.3},
                        {"name": "other_factor", "value": 1.2},
                    ],
                }
            ],
            "functions": [
                {
                    "type": "CMS::process_normalization",
                    "name": "process_norm",
                    "nominalValue": 1.0,
                    "thetaList": ["sym_nuisance"],
                    "logKappa": [0.1],
                    "asymmThetaList": ["asym_nuisance"],
                    "logAsymmKappa": [[-0.05, 0.15]],
                    "otherFactorList": ["other_factor"],
                }
            ],
            "distributions": [],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
            "metadata": {"hs3_version": "0.3"},
        }

        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify the function was created
        assert "process_norm" in model.functions
        assert "sym_nuisance" in model.parameters
        assert "asym_nuisance" in model.parameters
        assert "other_factor" in model.parameters

        # Evaluate function with parameter values
        param_values = {"sym_nuisance": 0.5, "asym_nuisance": 0.3, "other_factor": 1.2}

        func_expr = model.functions["process_norm"]
        param_tensors = [model.parameters[name] for name in param_values]
        param_vals = [param_values[name] for name in param_values]

        f = function(param_tensors, func_expr)
        result = f(*param_vals)

        # Should be positive and finite - exact value depends on complex asymmetric interpolation
        assert result > 0.0
        assert np.isfinite(result)


class TestRegisteredFunctions:
    """Test the registered_functions registry."""

    def test_registry_is_not_empty(self):
        """Test that registry contains function types."""
        assert len(registered_functions) > 0
        # Verify some key functions are present
        assert "product" in registered_functions
        assert "sum" in registered_functions

    @pytest.mark.parametrize(
        ("func_type", "expected_class"),
        [
            pytest.param("product", ProductFunction, id="product_function"),
            pytest.param("sum", SumFunction, id="sum_function"),
            pytest.param("generic", GenericFunction, id="generic_function"),
            pytest.param(
                "interpolation", InterpolationFunction, id="interpolation_function"
            ),
            pytest.param(
                "CMS::process_normalization",
                ProcessNormalizationFunction,
                id="process_normalization_function",
            ),
            pytest.param("polynomial", PolynomialFunction, id="polynomial_function"),
        ],
    )
    def test_registry_maps_to_correct_classes(self, func_type, expected_class):
        """Test that registry maps to correct function classes."""
        assert registered_functions[func_type] is expected_class


class TestPolynomialFunction:
    """Test PolynomialFunction, the HS3 v0.3 ``polynomial`` function."""

    def test_round_trip(self):
        """A function exported by ROOT dumps back to its input."""
        config = {
            "name": "fy",
            "type": "polynomial",
            "x": "y",
            "coefficients": ["a0", "a1"],
        }
        func = Functions([config])["fy"]
        assert isinstance(func, PolynomialFunction)
        assert func.model_dump() == config
        assert func.parameters == {"y", "a0", "a1"}

    def test_spec_metadata(self):
        """The type links to its section of the HS3 v0.3 standard."""
        assert PolynomialFunction.hs3_since == "0.3"
        assert PolynomialFunction.hs3_ref == "hs3.polynomial-function"

    def test_matches_numpy_polyval(self):
        """The value is sum_i a_i x^i, coefficients from a_0, without normalization."""
        func = PolynomialFunction(
            name="poly", x="x", coefficients=["a0", "a1", "a2", "a3"]
        )
        coefficients = np.array([0.5, -1.25, 2.0, 0.75])
        # x has shape (5,); the coefficients are scalars broadcast over it.
        x_values = np.array([-2.0, -0.5, 0.0, 1.0, 3.0])
        x = pt.vector("x")
        context = {"x": x} | {
            f"a{i}": pt.constant(c) for i, c in enumerate(coefficients)
        }
        f = function([x], func.expression(context))
        np.testing.assert_allclose(
            f(x_values), np.polynomial.polynomial.polyval(x_values, coefficients)
        )

    def test_terms_share_one_add(self):
        """The terms a_i x^i are direct inputs of one n-ary Add rather than a
        left-deep chain."""
        func = PolynomialFunction(
            name="poly", x="x", coefficients=["a0", "a1", "a2", "a3"]
        )
        context = {"x": pt.dvector("x")} | {
            f"a{i}": pt.dscalar(f"a{i}") for i in range(4)
        }
        result = func.expression(context)

        assert result.owner is not None
        assert len(result.owner.inputs) == 4

    def test_numeric_coefficients(self):
        """Coefficients may be numbers as well as names."""
        config = {
            "name": "poly",
            "type": "polynomial",
            "x": "x",
            "coefficients": [1.0, "a1", 3],
        }
        func = Functions([config])["poly"]
        assert func.model_dump() == config
        context = {"x": pt.constant(2.0), "a1": pt.constant(-0.5)} | func.constants
        # 1 - 0.5 * 2 + 3 * 2**2 = 12
        np.testing.assert_allclose(function([], func.expression(context))(), 12.0)


class TestFunctions:
    """Test Functions collection."""

    def test_function_set_empty(self):
        """Test Functions with empty function list."""
        function_set = Functions([])
        assert len(function_set) == 0

    def test_function_set_product_functions(self):
        """Test Functions with product functions."""
        functions_config = [
            {"name": "prod1", "type": "product", "factors": ["a", "b"]},
            {"name": "prod2", "type": "product", "factors": ["x", "y", "z"]},
        ]
        function_set = Functions(functions_config)
        assert len(function_set) == 2
        assert "prod1" in function_set
        assert "prod2" in function_set

        func1 = function_set["prod1"]
        assert isinstance(func1, ProductFunction)
        assert func1.factors == ["a", "b"]

        func2 = function_set["prod2"]
        assert isinstance(func2, ProductFunction)
        assert func2.factors == ["x", "y", "z"]

    def test_function_set_generic_functions(self):
        """Test Functions with generic functions."""
        functions_config = [
            {"name": "gen1", "type": "generic", "expression": "x + y"},
            {"name": "gen2", "type": "generic", "expression": "sin(t)"},
        ]
        function_set = Functions(functions_config)
        assert len(function_set) == 2

        func1 = function_set["gen1"]
        assert isinstance(func1, GenericFunction)
        assert func1.expression_str == "x + y"

        func2 = function_set["gen2"]
        assert isinstance(func2, GenericFunction)
        assert func2.expression_str == "sin(t)"

    def test_function_set_interpolation_functions(self):
        """Test Functions with interpolation functions."""
        functions_config = [
            {
                "name": "interp1",
                "type": "interpolation",
                "high": ["h1"],
                "low": ["l1"],
                "nom": "n1",
                "interpolations": descriptors([0]),
                "positiveDefinite": True,
                "vars": ["x"],
            }
        ]
        function_set = Functions(functions_config)
        assert len(function_set) == 1

        func = function_set["interp1"]
        assert isinstance(func, InterpolationFunction)
        assert func.high == ["h1"]
        # parameters is now a dict containing all dependencies
        expected_params = {"h1", "l1", "n1", "x"}
        assert func.parameters == expected_params

    def test_function_set_mixed_types(self):
        """Test Functions with mixed function types."""
        functions_config = [
            {"name": "prod", "type": "product", "factors": ["a", "b"]},
            {"name": "gen", "type": "generic", "expression": "x^2"},
            {
                "name": "interp",
                "type": "interpolation",
                "high": [],
                "low": [],
                "nom": "nominal_param",
                "interpolations": [],
                "positiveDefinite": False,
                "vars": [],
            },
        ]
        function_set = Functions(functions_config)
        assert len(function_set) == 3

        assert isinstance(function_set["prod"], ProductFunction)
        assert isinstance(function_set["gen"], GenericFunction)
        assert isinstance(function_set["interp"], InterpolationFunction)

    def test_function_set_unknown_type(self):
        """Test Functions raises error for unknown function types."""
        functions_config = [
            {"name": "good", "type": "product", "factors": ["a"]},
            {"name": "bad", "type": "unknown_type", "param": "value"},
            {"name": "good2", "type": "generic", "expression": "x"},
        ]

        with pytest.raises(
            ValidationError, match="Unknown function type 'unknown_type'"
        ):
            Functions(functions_config)

    def test_function_set_rejects_generic_function_type(self):
        """HS3 v0.3 names the generic function ``generic``; ``generic_function`` is unknown.

        See https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.2_functions.md
        """
        functions_config = [
            {"name": "gen", "type": "generic_function", "expression": "x"},
        ]

        with pytest.raises(
            ValidationError, match="Unknown function type 'generic_function'"
        ):
            Functions(functions_config)

    def test_function_set_malformed_config(self):
        """Test Functions raises error for malformed function configs."""
        functions_config = [
            {"name": "good", "type": "product", "factors": ["a"]},
            {"name": "bad", "type": "product"},  # Missing factors
            {"name": "good2", "type": "generic", "expression": "x"},
        ]

        with pytest.raises(ValidationError):
            Functions(functions_config)

    def test_function_set_getitem_keyerror(self):
        """Test Functions raises KeyError for missing functions."""
        function_set = Functions([])
        with pytest.raises(KeyError):
            _ = function_set["nonexistent"]

    def test_function_set_contains(self):
        """Test Functions __contains__ method."""
        functions_config = [
            {"name": "test_func", "type": "product", "factors": ["a"]},
        ]
        function_set = Functions(functions_config)

        assert "test_func" in function_set
        assert "nonexistent" not in function_set


class TestFunctionIntegration:
    """Test integration between different function types."""

    def test_product_of_generic_functions(self):
        """Test ProductFunction that depends on GenericFunction results."""
        # Create a generic function that computes x^2
        generic_func = GenericFunction(name="square", expression="x^2")

        # Create a product function that multiplies two results
        product_func = ProductFunction(name="product", factors=["val1", "val2"])

        # Set up context
        x = pt.scalar("x")
        context = {"x": x}

        # Evaluate generic function
        square_result = generic_func.expression(context)

        # Use results in product
        product_context = {"val1": square_result, "val2": pt.constant(3.0)}
        product_result = product_func.expression(product_context)

        # Compile and test
        f = function([x], product_result)
        # x=4: 4^2 * 3 = 16 * 3 = 48
        assert np.isclose(f(4.0), 48.0)

    def test_function_parameter_dependencies(self):
        """Test that function parameters are correctly identified."""
        # Product function depends on two factors
        prod_func = ProductFunction(name="prod", factors=["a", "b"])
        assert set(prod_func.parameters) == {"a", "b"}

        # Generic function depends on variables in expression
        gen_func = GenericFunction(name="gen", expression="x * y + z")
        assert set(gen_func.parameters) == {"x", "y", "z"}

        # Interpolation function depends on vars
        interp_func = InterpolationFunction(
            name="interp",
            high=[],
            low=[],
            nom="nominal",
            interpolations=[],
            positiveDefinite=True,
            vars=["param1", "param2"],
        )
        # InterpolationFunction with empty high/low lists but vars should depend on nominal + vars
        assert set(interp_func.parameters) == {"nominal", "param1", "param2"}

    def test_function_referencing_function_in_workspace(self):
        """Test function referencing another function in workspace (issue #41).

        Regression test for issue #41 where a function referencing another
        function by name would fail during model building.
        """
        test_data = {
            "metadata": {"hs3_version": "0.3"},
            "parameter_points": [
                {
                    "name": "test_params",
                    "parameters": [
                        {"name": "x", "value": 2.0},
                        {"name": "y", "value": 3.0},
                    ],
                }
            ],
            "functions": [
                {
                    "type": "generic",
                    "name": "func1",
                    "expression": "x + y",
                },
                {
                    "type": "generic",
                    "name": "func2",
                    "expression": "func1 + 5",
                },
            ],
            "distributions": [],
            "domains": [{"name": "test_domain", "type": "product_domain", "axes": []}],
        }

        # This should not raise an error
        ws = Workspace(**test_data)
        model = ws.model(domain="test_domain", parameter_set="test_params")

        # Verify both functions exist in the model
        assert "func1" in model.functions
        assert "func2" in model.functions

        # Verify evaluation works correctly
        # func1 should evaluate to x + y = 2 + 3 = 5
        # func2 should evaluate to func1 + 5 = 5 + 5 = 10
        param_tensors = [model.parameters["x"], model.parameters["y"]]
        param_vals = [2.0, 3.0]

        # Test func1
        f1 = function(param_tensors, model.functions["func1"])
        result1 = f1(*param_vals)
        assert np.isclose(result1, 5.0), f"func1 should be 5.0, got {result1}"

        # Test func2 - this is the key test from issue #41
        f2 = function(param_tensors, model.functions["func2"])
        result2 = f2(*param_vals)
        assert np.isclose(result2, 10.0), f"func2 should be 10.0, got {result2}"


class TestCMSAsymPowFunction:
    """Test CMSAsymPowFunction implementation."""

    def test_cmsasymmow_function_creation(self):
        """Test CMSAsymPowFunction can be created and configured."""
        func = CMSAsymPowFunction(
            name="test_asymm",
            kappaLow=0.8,
            kappaHigh=1.2,
            theta="theta_param",
        )
        assert func.name == "test_asymm"
        assert func.kappaLow == 0.8
        assert func.kappaHigh == 1.2
        assert func.theta == "theta_param"
        assert set(func.parameters) == {
            "constant_test_asymm_kappaLow",
            "constant_test_asymm_kappaHigh",
            "theta_param",
        }

    def test_cmsasymmow_function_with_string_parameters(self):
        """Test CMSAsymPowFunction with string kappa parameters."""
        func = CMSAsymPowFunction(
            name="test_asymm_str",
            kappaLow="kappa_low_param",
            kappaHigh="kappa_high_param",
            theta="theta_param",
        )
        assert func.kappaLow == "kappa_low_param"
        assert func.kappaHigh == "kappa_high_param"
        assert func.theta == "theta_param"
        assert set(func.parameters) == {
            "kappa_low_param",
            "kappa_high_param",
            "theta_param",
        }

    def test_cmsasymmow_function_expression_positive_theta(self):
        """Test CMSAsymPowFunction evaluation with positive theta."""
        func = CMSAsymPowFunction(
            name="test_asymm",
            kappaLow=0.8,
            kappaHigh=1.2,
            theta="theta",
        )

        # Test with positive theta: should use kappaHigh^theta
        context = {
            "constant_test_asymm_kappaLow": pt.constant(0.8),
            "constant_test_asymm_kappaHigh": pt.constant(1.2),
            "theta": pt.constant(0.5),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 1.2^0.5 = sqrt(1.2) ≈ 1.095445
        expected = 1.2**0.5
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_cmsasymmow_function_expression_negative_theta(self):
        """Test CMSAsymPowFunction evaluation with negative theta."""
        func = CMSAsymPowFunction(
            name="test_asymm",
            kappaLow=0.8,
            kappaHigh=1.2,
            theta="theta",
        )

        # Test with negative theta: should use kappaLow^(-theta)
        context = {
            "constant_test_asymm_kappaLow": pt.constant(0.8),
            "constant_test_asymm_kappaHigh": pt.constant(1.2),
            "theta": pt.constant(-0.3),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: 0.8^(-(-0.3)) = 0.8^0.3 ≈ 0.9330329
        expected = 0.8**0.3
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_cmsasymmow_function_expression_zero_theta(self):
        """Test CMSAsymPowFunction evaluation at theta=0."""
        func = CMSAsymPowFunction(
            name="test_asymm",
            kappaLow=0.5,
            kappaHigh=2.0,
            theta="theta",
        )

        # Test with theta=0: should return 1.0 regardless of kappa values
        context = {
            "constant_test_asymm_kappaLow": pt.constant(0.5),
            "constant_test_asymm_kappaHigh": pt.constant(2.0),
            "theta": pt.constant(0.0),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: any_value^0 = 1.0
        expected = 1.0
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_cmsasymmow_function_expression_string_parameters(self):
        """Test CMSAsymPowFunction evaluation with string parameters."""
        func = CMSAsymPowFunction(
            name="test_asymm_str",
            kappaLow="kappa_low",
            kappaHigh="kappa_high",
            theta="theta_param",
        )

        context = {
            "kappa_low": pt.constant(0.9),
            "kappa_high": pt.constant(1.1),
            "theta_param": pt.constant(1.0),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Expected: since theta=1.0 > 0, use kappa_high^theta = 1.1^1.0 = 1.1
        expected = 1.1
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)

    def test_cmsasymmow_function_boundary_behavior(self):
        """Test CMSAsymPowFunction behavior at theta boundaries."""
        func = CMSAsymPowFunction(
            name="test_boundary",
            kappaLow=0.5,
            kappaHigh=1.5,
            theta="theta",
        )

        # Test just above zero
        context = {
            "constant_test_boundary_kappaLow": pt.constant(0.5),
            "constant_test_boundary_kappaHigh": pt.constant(1.5),
            "theta": pt.constant(1e-10),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Should use kappaHigh^(small positive) ≈ 1.0
        assert result_val > 0.99
        assert result_val < 1.01

        # Test just below zero
        context = {
            "constant_test_boundary_kappaLow": pt.constant(0.5),
            "constant_test_boundary_kappaHigh": pt.constant(1.5),
            "theta": pt.constant(-1e-10),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Should use kappaLow^(small positive) ≈ 1.0
        assert result_val > 0.99
        assert result_val < 1.01


class TestRooRecursiveFractionFunction:
    """Test RooRecursiveFractionFunction implementation."""

    def test_recursive_fraction_creation(self):
        """Test RooRecursiveFractionFunction can be created and configured."""
        func = RooRecursiveFractionFunction(
            name="test_recursive",
            list=["coeff1", "coeff2", "coeff3"],
            recursive=True,
        )
        assert func.name == "test_recursive"
        assert func.coefficients == ["coeff1", "coeff2", "coeff3"]
        assert func.recursive is True
        assert set(func.parameters) == {"coeff1", "coeff2", "coeff3"}

    def test_recursive_fraction_non_recursive(self):
        """Test RooRecursiveFractionFunction with recursive=False."""
        func = RooRecursiveFractionFunction(
            name="non_recursive",
            list=["a", "b"],
            recursive=False,
        )
        assert func.recursive is False

    def test_recursive_fraction_empty_coefficients(self):
        """Test RooRecursiveFractionFunction with empty coefficient list."""
        func = RooRecursiveFractionFunction(
            name="empty_test",
            list=[],
            recursive=True,
        )

        context = {}
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Should return 0.0 for empty coefficients
        np.testing.assert_allclose(result_val, 0.0, rtol=1e-10)

    def test_recursive_fraction_single_coefficient(self):
        """Test RooRecursiveFractionFunction with single coefficient."""
        func = RooRecursiveFractionFunction(
            name="single_test",
            list=["coeff"],
            recursive=True,
        )

        context = {"coeff": pt.constant(5.0)}
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # For a single coefficient in recursive mode, ROOT returns a_0 itself
        # (empty product).
        np.testing.assert_allclose(result_val, 5.0, rtol=1e-10)

    def test_recursive_fraction_single_coefficient_non_recursive(self):
        """Test RooRecursiveFractionFunction with single coefficient, non-recursive."""
        func = RooRecursiveFractionFunction(
            name="single_nr_test",
            list=["coeff"],
            recursive=False,
        )

        context = {"coeff": pt.constant(4.0)}
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # For single coefficient in non-recursive mode: coeff / total = 4.0 / 4.0 = 1.0
        np.testing.assert_allclose(result_val, 1.0, rtol=1e-10)

    def test_recursive_fraction_multiple_coefficients_recursive(self):
        """Test RooRecursiveFractionFunction with multiple coefficients in recursive mode."""
        func = RooRecursiveFractionFunction(
            name="multi_recursive",
            list=["a", "b", "c"],
            recursive=True,
        )

        context = {
            "a": pt.constant(0.2),
            "b": pt.constant(0.5),
            "c": pt.constant(0.5),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # ROOT RooRecursiveFraction: a * (1 - b) * (1 - c)
        # = 0.2 * 0.5 * 0.5 = 0.05
        expected = 0.2 * (1.0 - 0.5) * (1.0 - 0.5)
        np.testing.assert_allclose(result_val, expected, rtol=1e-10)
        np.testing.assert_allclose(result_val, 0.05, rtol=1e-10)

    def test_recursive_fraction_multiple_coefficients_non_recursive(self):
        """Test RooRecursiveFractionFunction with multiple coefficients in non-recursive mode."""
        func = RooRecursiveFractionFunction(
            name="multi_nr",
            list=["x", "y", "z"],
            recursive=False,
        )

        context = {
            "x": pt.constant(4.0),
            "y": pt.constant(6.0),
            "z": pt.constant(2.0),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # For non-recursive: simple normalization x / (x + y + z) = 4.0 / 12.0 = 1/3
        expected = 4.0 / (4.0 + 6.0 + 2.0)  # = 1/3
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)

    def test_recursive_fraction_with_numeric_coefficients(self):
        """Test RooRecursiveFractionFunction with numeric coefficients."""
        func = RooRecursiveFractionFunction(
            name="numeric_test",
            list=[1.5, 2.0, 0.5],
            recursive=True,
        )

        # Check that numeric coefficients get processed into constants
        assert len(func.parameters) == 3
        # Parameters will be constant names generated by auto-processing

        # Create appropriate context with constant names
        expected_params = func.parameters
        context = {
            param: pt.constant(1.0) for param in expected_params
        }  # Will use actual coefficient values

        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Should return some finite value
        assert np.isfinite(result_val)
        assert result_val >= 0.0

    @pytest.mark.parametrize("recursive", [True, False])
    def test_recursive_fraction_is_not_a_left_deep_chain(self, recursive):
        """The recursive product a_0 prod(1 - a_i) is one n-ary Mul and the
        non-recursive denominator sum(a_i) one n-ary Add."""
        names = ["a", "b", "c", "d"]
        func = RooRecursiveFractionFunction(
            name="fraction", list=names, recursive=recursive
        )
        context = {name: pt.dscalar(name) for name in names}
        result = func.expression(context)

        # Non-recursive: a / sum, so the n-ary node is the denominator.
        node = result if recursive else result.owner.inputs[1]
        assert node.owner is not None
        assert len(node.owner.inputs) == len(names)

    def test_recursive_fraction_zero_coefficients(self):
        """Test RooRecursiveFractionFunction with zero values."""
        func = RooRecursiveFractionFunction(
            name="zero_test",
            list=["a", "b"],
            recursive=False,
        )

        context = {
            "a": pt.constant(0.0),
            "b": pt.constant(5.0),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Should be 0.0 / 5.0 = 0.0
        np.testing.assert_allclose(result_val, 0.0, rtol=1e-10)

    def test_recursive_fraction_all_zero_coefficients(self):
        """Test RooRecursiveFractionFunction when all coefficients are zero."""
        func = RooRecursiveFractionFunction(
            name="all_zero_test",
            list=["a", "b"],
            recursive=False,
        )

        context = {
            "a": pt.constant(0.0),
            "b": pt.constant(0.0),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # Should handle division by zero gracefully (0/0 case)
        # In practice this would be NaN, but we just test that it doesn't crash
        assert np.isfinite(result_val) or np.isnan(result_val)

    def test_recursive_fraction_four_coefficients(self):
        """Test ROOT recursive product a_0 * prod(1 - a_i) for >2 coefficients."""
        func = RooRecursiveFractionFunction(
            name="four_recursive",
            list=["a", "b", "c", "d"],
            recursive=True,
        )

        context = {
            "a": pt.constant(0.4),
            "b": pt.constant(0.25),
            "c": pt.constant(0.5),
            "d": pt.constant(0.1),
        }
        result = func.expression(context)
        f = function([], result)
        result_val = f()

        # a * (1 - b) * (1 - c) * (1 - d)
        expected = 0.4 * (1.0 - 0.25) * (1.0 - 0.5) * (1.0 - 0.1)
        np.testing.assert_allclose(result_val, expected, rtol=1e-6)


class TestAsymInterpolation:
    """Test the CMS ProcessNormalization asymmetric smooth-step interpolation."""

    @staticmethod
    def _evaluate(theta_val, kappa_sum, kappa_diff):
        """Evaluate _asym_interpolation at a single theta value."""
        result = _asym_interpolation(pt.constant(theta_val), kappa_sum, kappa_diff)
        return float(function([], result)())

    @staticmethod
    def _reference(theta, kappa_sum, kappa_diff):
        """Reference CMS smooth-step interpolation in plain numpy."""
        if abs(theta) < 1.0:
            smooth = theta * (3.0 * theta**4 - 10.0 * theta**2 + 15.0) / 8.0
        else:
            smooth = np.sign(theta)
        return 0.5 * (kappa_diff * theta + kappa_sum * theta * smooth)

    def test_shift_is_zero_at_origin(self):
        """At theta=0 the shift must vanish (smoothStep contribution is 0)."""
        assert self._evaluate(0.0, 0.1, 0.3) == pytest.approx(0.0, abs=1e-12)

    def test_continuity_at_boundary(self):
        """Value is continuous across |theta|=1."""
        ks, kd = 0.1, 0.3
        for sign in (1.0, -1.0):
            below = self._evaluate(sign * (1.0 - 1e-5), ks, kd)
            above = self._evaluate(sign * (1.0 + 1e-5), ks, kd)
            np.testing.assert_allclose(below, above, atol=1e-4)

    def test_first_derivative_continuity_at_boundary(self):
        """First derivative is continuous across |theta|=1."""
        ks, kd = 0.1, 0.3
        eps = 1e-4
        for center in (1.0, -1.0):
            # finite-difference derivative just below and just above the boundary
            d_below = (
                self._evaluate(center - eps, ks, kd)
                - self._evaluate(center - 3 * eps, ks, kd)
            ) / (2 * eps)
            d_above = (
                self._evaluate(center + 3 * eps, ks, kd)
                - self._evaluate(center + eps, ks, kd)
            ) / (2 * eps)
            np.testing.assert_allclose(d_below, d_above, atol=1e-3)

    def test_large_theta_is_linear(self):
        """For |theta| >> 1 the shift is linear: 0.5*(kd + ks*sign)*theta."""
        ks, kd = 0.1, 0.3
        for theta in (5.0, -5.0, 12.0):
            expected = 0.5 * (kd * theta + ks * abs(theta))
            np.testing.assert_allclose(
                self._evaluate(theta, ks, kd), expected, rtol=1e-6
            )

    @pytest.mark.parametrize("theta", [-0.9, -0.3, 0.25, 0.6, 0.9])
    def test_interior_matches_reference(self, theta):
        """Interior points match the analytic smooth-step formula."""
        ks, kd = 0.1, 0.3
        np.testing.assert_allclose(
            self._evaluate(theta, ks, kd),
            self._reference(theta, ks, kd),
            rtol=1e-5,
        )

    def test_boundary_value_equals_abs(self):
        """At |theta|=1 the smoothStep factor equals 1, giving |theta| behaviour."""
        ks, kd = 0.1, 0.3
        # at theta=1: 0.5*(kd*1 + ks*1*1) ; at theta=-1: 0.5*(kd*-1 + ks*1)
        np.testing.assert_allclose(
            self._evaluate(1.0, ks, kd), 0.5 * (kd + ks), rtol=1e-6
        )
        np.testing.assert_allclose(
            self._evaluate(-1.0, ks, kd), 0.5 * (-kd + ks), rtol=1e-6
        )


class TestInterpolationFunctionCodes:
    """Continuity and reference-value tests for the descriptors of ROOT codes 0-6."""

    @staticmethod
    def _evaluate(interp_code, nom, hi, lo, theta):
        """Evaluate a single-parameter InterpolationFunction at theta."""
        func = InterpolationFunction(
            name="interp",
            high=["hi"],
            low=["lo"],
            nom="nom",
            interpolations=descriptors([interp_code]),
            positiveDefinite=False,
            vars=["theta"],
        )
        context = {
            "nom": pt.constant(nom),
            "hi": pt.constant(hi),
            "lo": pt.constant(lo),
            "theta": pt.constant(theta),
        }
        return float(function([], func.expression(context))())

    @pytest.mark.parametrize("interp_code", sorted(ROOT_CODE_DESCRIPTORS))
    def test_continuity_at_boundaries(self, interp_code):
        """Every code is continuous across alpha=+1 and alpha=-1."""
        nom, hi, lo = 10.0, 13.0, 8.0
        for center in (1.0, -1.0):
            below = self._evaluate(interp_code, nom, hi, lo, center - 1e-4)
            above = self._evaluate(interp_code, nom, hi, lo, center + 1e-4)
            # discontinuity in the old code was ~delta/8 ~= 0.3; require << that
            np.testing.assert_allclose(below, above, atol=2e-3)

    def test_code4_symmetric_variation_is_linear(self):
        """Code 4 with a symmetric variation reduces to exact linear interpolation."""
        # hi - nom == nom - lo  =>  A == 0, so poly6 collapses to nom + alpha*S
        nom, hi, lo = 10.0, 12.0, 8.0
        for theta in (-0.9, -0.5, 0.0, 0.3, 0.75, 0.99):
            expected = nom + theta * (hi - nom)
            np.testing.assert_allclose(
                self._evaluate(4, nom, hi, lo, theta), expected, rtol=1e-5
            )

    def test_code2_matches_root_parabola(self):
        """Code 2 central region matches ROOT's a*theta^2 + b*theta parabola."""
        nom, hi, lo = 10.0, 13.0, 8.0
        a = 0.5 * ((hi - nom) + (lo - nom))
        b = 0.5 * ((hi - nom) - (lo - nom))
        theta = 0.5
        expected = nom + a * theta**2 + b * theta
        np.testing.assert_allclose(
            self._evaluate(2, nom, hi, lo, theta), expected, rtol=1e-5
        )

    def test_code4_matches_root_poly6(self):
        """Code 4 central region matches ROOT's 6th-degree polynomial."""
        nom, hi, lo = 10.0, 13.0, 8.0
        theta = 0.5
        eps_plus = hi - nom
        eps_minus = nom - lo
        s = 0.5 * (eps_plus + eps_minus)
        a = 0.0625 * (eps_plus - eps_minus)
        mod = theta * (s + theta * a * (15 + theta * theta * (-10 + theta * theta * 3)))
        expected = nom + mod
        np.testing.assert_allclose(
            self._evaluate(4, nom, hi, lo, theta), expected, rtol=1e-5
        )

    def test_code2_linear_extrapolation(self):
        """Code 2 extrapolates linearly beyond |alpha|=1 (matching slope at boundary)."""
        nom, hi, lo = 10.0, 13.0, 8.0
        # ROOT: a = 0.5*(hi+lo) - nom ; b = 0.5*(hi-lo)
        # high ext: nom + (2a + b)*(alpha - 1) + (hi - nom)
        a = 0.5 * (hi + lo) - nom
        b = 0.5 * (hi - lo)
        theta = 2.0
        expected = nom + (2 * a + b) * (theta - 1) + (hi - nom)
        np.testing.assert_allclose(
            self._evaluate(2, nom, hi, lo, theta), expected, rtol=1e-5
        )

    def test_code5_exponential_extrapolation(self):
        """Code 5 extrapolates exponentially (multiplicative) beyond |alpha|=1."""
        nom, hi, lo = 10.0, 13.0, 8.0
        theta = 2.0
        expected = nom * (hi / nom) ** theta
        np.testing.assert_allclose(
            self._evaluate(5, nom, hi, lo, theta), expected, rtol=1e-5
        )

    def test_code6_linear_extrapolation_in_ratio_space(self):
        """Code 6 extrapolates linearly in ratio space beyond |alpha|=1."""
        nom, hi, lo = 10.0, 13.0, 8.0
        theta = 2.0
        # multiplicative: nom * (1 + alpha * (hi/nom - 1))
        expected = nom * (1 + theta * (hi / nom - 1))
        np.testing.assert_allclose(
            self._evaluate(6, nom, hi, lo, theta), expected, rtol=1e-5
        )


def _reference_code5_factor(theta, hi_r, lo_r):
    """ROOT/pyhf code 5 multiplicative factor, coefficients solved with numpy.

    Solves the six boundary conditions on r(a) = 1 + sum_i c_i a**i at a = +-1
    (value, first and second derivative matching the exponential extrapolation)
    instead of reusing pyhs3's precomputed inverse matrix.
    """
    if theta >= 1.0:
        return hi_r**theta
    if theta <= -1.0:
        return lo_r ** (-theta)
    powers = np.arange(1, 7)
    rows = []
    for a in (1.0, -1.0):
        rows.append(a**powers)
    for a in (1.0, -1.0):
        rows.append(powers * a ** (powers - 1))
    for a in (1.0, -1.0):
        rows.append(powers * (powers - 1) * a ** (powers - 2.0))
    log_hi, log_lo = np.log(hi_r), np.log(lo_r)
    rhs = [
        hi_r - 1.0,
        lo_r - 1.0,
        hi_r * log_hi,
        -lo_r * log_lo,
        hi_r * log_hi**2,
        lo_r * log_lo**2,
    ]
    coeffs = np.linalg.solve(np.array(rows), np.array(rhs))
    return 1.0 + float(np.sum(coeffs * theta**powers))


def _reference_flexible_interp(codes, nom, his, los, thetas, positive_definite):
    """Sequential numpy reference for ROOT's FlexibleInterpVar/PiecewiseInterpolation.

    Applies each entry in order: additive codes (0, 2, 4) add a delta to the
    running total, multiplicative codes (1, 5, 6) multiply it by a factor.
    """
    total = nom
    for code, hi, lo, theta in zip(codes, his, los, thetas, strict=True):
        if code == 0:
            total += theta * (hi - nom) if theta >= 0 else theta * (nom - lo)
        elif code == 1:
            total *= (hi / nom) ** theta if theta >= 0 else (lo / nom) ** (-theta)
        elif code == 2:
            s = 0.5 * (hi + lo) - nom
            d = 0.5 * (hi - lo)
            if theta > 1:
                total += (2 * s + d) * (theta - 1) + (hi - nom)
            elif theta < -1:
                total += -(2 * s - d) * (theta + 1) + (lo - nom)
            else:
                total += s * theta**2 + d * theta
        elif code == 4:
            if theta > 1:
                total += theta * (hi - nom)
            elif theta < -1:
                total += theta * (nom - lo)
            else:
                s = 0.5 * (hi - lo)
                a = (hi + lo - 2 * nom) / 16.0
                total += theta * (s + theta * a * (15 + theta**2 * (3 * theta**2 - 10)))
        elif code == 5:
            total *= _reference_code5_factor(theta, hi / nom, lo / nom)
        else:  # code 6: poly6 in ratio space
            hi_r, lo_r = hi / nom, lo / nom
            if theta > 1:
                factor = 1 + theta * (hi_r - 1)
            elif theta < -1:
                factor = 1 + theta * (1 - lo_r)
            else:
                s = 0.5 * (hi_r - lo_r)
                a = (hi_r + lo_r - 2) / 16.0
                factor = 1 + theta * (
                    s + theta * a * (15 + theta**2 * (3 * theta**2 - 10))
                )
            total *= factor
    if positive_definite:
        total = max(total, 0.0)
    return total


class TestInterpolationFunctionVectorized:
    """InterpolationFunction evaluates all entries with a fixed-size graph."""

    @staticmethod
    def _build(codes, positive_definite=False):
        n = len(codes)
        return InterpolationFunction(
            name="interp",
            high=[f"hi_{i}" for i in range(n)],
            low=[f"lo_{i}" for i in range(n)],
            nom="nom",
            interpolations=descriptors(codes),
            positiveDefinite=positive_definite,
            vars=[f"theta_{i}" for i in range(n)],
        )

    @staticmethod
    def _random_entries(n, seed):
        rng = np.random.default_rng(seed)
        nom = 10.0
        his = nom * (1.0 + rng.uniform(0.01, 0.3, n))
        los = nom * (1.0 - rng.uniform(0.01, 0.3, n))
        return nom, his, los

    @staticmethod
    def _constant_context(nom, his, los):
        context = {"nom": pt.constant(nom)}
        for i, (hi, lo) in enumerate(zip(his, los, strict=True)):
            context[f"hi_{i}"] = pt.constant(hi)
            context[f"lo_{i}"] = pt.constant(lo)
        return context

    def _graph_size(self, n_entries):
        nom, his, los = self._random_entries(n_entries, seed=1)
        context = self._constant_context(nom, his, los)
        for i in range(n_entries):
            context[f"theta_{i}"] = pt.dscalar(f"theta_{i}")
        result = self._build([5] * n_entries).expression(context)
        return len(io_toposort([], [result]))

    def test_graph_size_does_not_grow_per_entry_formula(self):
        """Each extra entry adds O(1) gather nodes, not a copy of the formula."""
        small, large = self._graph_size(5), self._graph_size(50)
        # The per-entry formula costs ~34 nodes; stacking costs at most a couple.
        assert (large - small) / 45 <= 3

    @pytest.mark.parametrize(
        "codes",
        [
            [5] * 8,
            [1] * 8,
            [0] * 8,
            [0, 1, 2, 4, 5, 6],
            # interleaved additive/multiplicative entries are order dependent
            [0, 5, 0, 1, 4, 6, 2, 5],
        ],
    )
    @pytest.mark.parametrize("positive_definite", [False, True])
    def test_matches_sequential_reference(self, codes, positive_definite):
        """Vectorised evaluation equals ROOT's sequential entry-by-entry result."""
        nom, his, los = self._random_entries(len(codes), seed=2)
        context = self._constant_context(nom, his, los)
        thetas = [pt.dscalar(f"theta_{i}") for i in range(len(codes))]
        for i, theta in enumerate(thetas):
            context[f"theta_{i}"] = theta
        func = self._build(codes, positive_definite)
        fn = function(thetas, func.expression(context))
        rng = np.random.default_rng(3)
        for _ in range(20):
            values = rng.uniform(-2.5, 2.5, len(codes))
            np.testing.assert_allclose(
                fn(*values),
                _reference_flexible_interp(
                    codes, nom, his, los, values, positive_definite
                ),
                rtol=1e-10,
            )

    def test_batched_parameter_broadcasts(self):
        """A vector-valued parameter of shape (M,) gives a result of shape (M,)."""
        codes = [5, 1, 0]
        nom, his, los = self._random_entries(len(codes), seed=4)
        context = self._constant_context(nom, his, los)
        scan = pt.dvector("theta_0")
        context["theta_0"] = scan
        context["theta_1"] = pt.constant(0.4)
        context["theta_2"] = pt.constant(-0.7)
        fn = function([scan], self._build(codes).expression(context))
        points = np.linspace(-2.0, 2.0, 7)
        result = fn(points)
        assert result.shape == (7,)
        expected = [
            _reference_flexible_interp(codes, nom, his, los, [p, 0.4, -0.7], False)
            for p in points
        ]
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_gradient_graph_has_no_per_entry_scatter(self):
        """The gradient of many multiplicative entries has no IncSubtensor.

        Splitting the stacked factors into one row per entry makes autodiff
        scatter each row's gradient back with an IncSubtensor; with
        thousands of entries that graph is very slow to compile.  Reducing
        over the entry axis keeps the gradient elementwise.
        """
        n_entries = 50
        nom, his, los = self._random_entries(n_entries, seed=6)
        context = self._constant_context(nom, his, los)
        thetas = [pt.dscalar(f"theta_{i}") for i in range(n_entries)]
        for i, theta in enumerate(thetas):
            context[f"theta_{i}"] = theta
        result = self._build([5] * n_entries).expression(context)

        grads = pt.grad(result, thetas)

        scatter = [
            node
            for node in io_toposort([], grads)
            if type(node.op).__name__ in {"IncSubtensor", "AdvancedIncSubtensor"}
        ]
        assert scatter == []

    def test_gradient_matches_finite_differences(self):
        """Gradient with respect to every parameter matches central differences."""
        codes = [0, 5, 0, 1, 4, 6, 2, 5]
        nom, his, los = self._random_entries(len(codes), seed=5)
        context = self._constant_context(nom, his, los)
        thetas = [pt.dscalar(f"theta_{i}") for i in range(len(codes))]
        for i, theta in enumerate(thetas):
            context[f"theta_{i}"] = theta
        result = self._build(codes).expression(context)
        grad_fn = function(thetas, pt.grad(result, thetas))
        values = np.array([0.3, -0.6, 1.4, -1.2, 0.8, -0.2, 0.5, 2.1])
        step = 1e-6
        for i in range(len(codes)):
            up, down = values.copy(), values.copy()
            up[i] += step
            down[i] -= step
            expected = (
                _reference_flexible_interp(codes, nom, his, los, up, False)
                - _reference_flexible_interp(codes, nom, his, los, down, False)
            ) / (2 * step)
            np.testing.assert_allclose(
                grad_fn(*values)[i], expected, rtol=1e-6, atol=1e-8
            )


class TestHistogramFunction:
    """Test HistogramFunction implementation."""

    def test_histogram_function_direct_construction_raises_typeerror(self):
        """Direct instantiation of the abstract HistogramFunction raises TypeError."""
        with pytest.raises(TypeError):
            HistogramFunction(name="test_histogram", data={"axes": [], "contents": []})


class TestFunctionsUniqueness:
    """Test that the Functions collection rejects duplicate names."""

    def test_duplicate_function_names_raise(self):
        """Two functions with the same name fail at validation time."""
        with pytest.raises(ValidationError, match="duplicate item name"):
            Functions(
                [
                    SumFunction(name="f", summands=["a"]),
                    SumFunction(name="f", summands=["b"]),
                ]
            )

    def test_unique_function_names_ok(self):
        """Distinct function names build without error."""
        funcs = Functions(
            [
                SumFunction(name="f1", summands=["a"]),
                SumFunction(name="f2", summands=["b"]),
            ]
        )
        assert [f.name for f in funcs] == ["f1", "f2"]

    def test_histogram_function_in_workspace_raises_clean_validation_error(self):
        """A workspace using 'histogram' function type should get a clean unknown-type ValidationError."""
        ws_json = {
            "metadata": {"hs3_version": "0.3"},
            "functions": [
                {
                    "name": "my_hist",
                    "type": "histogram",
                    "data": {"axes": [], "contents": []},
                }
            ],
        }
        with pytest.raises(ValidationError, match="histogram"):
            Workspace(**ws_json)


def _gaussian_density(x, mean, sigma):
    """The normalized Gaussian density of ``x``, broadcasting its arguments."""
    return pt.exp(-0.5 * ((x - mean) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


def _observable_context(lower, upper, **parameters):
    """A context with the observable ``x`` on [lower, upper], as the model builds it.

    ``x`` is a (N,) leaf with an (N, 1) view; the keyword arguments are added
    as parameters.
    """
    x = pt.vector("x")
    return Context(
        parameters={"x": x, **parameters},
        observables={"x": (pt.constant(lower), pt.constant(upper))},
        views={"x": x[:, None]},
    )


class TestIntegralFunction:
    """IntegralFunction: a definite integral of another entity over one variable."""

    #: As ROOT exports them in the HS3TestSuite fixture ``rf110_normintegration``.
    FULL_RANGE: ClassVar[dict[str, Any]] = {
        "name": "gx_Int_x",
        "type": "integral",
        "integrand": "gx",
        "variables": ["x"],
    }
    SUBRANGE_NORMALIZED: ClassVar[dict[str, Any]] = {
        "name": "gx_Int_x_signal_Norm_x",
        "type": "integral",
        "integrand": "gx",
        "variables": ["x"],
        "domain": "signal",
        "normalization": ["x"],
    }

    #: The domain ``signal`` of the fixture, restricting x to [-5, 5].
    SIGNAL = ProductDomain(name="signal", axes=[{"name": "x", "edges": [-5.0, 5.0]}])

    def test_registered(self):
        assert registered_functions["integral"] is IntegralFunction

    def test_depends_on_integrand_and_variables(self):
        """The domain and the normalization set are not parameters."""
        func = IntegralFunction(**self.SUBRANGE_NORMALIZED)
        assert func.parameters == {"gx", "x"}
        assert func.constants == {}

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(FULL_RANGE, id="full_range"),
            pytest.param(SUBRANGE_NORMALIZED, id="subrange_normalized"),
        ],
    )
    def test_round_trip(self, config):
        assert IntegralFunction(**config).model_dump() == config

    def test_round_trip_of_a_resolved_domain(self):
        """A domain given as an object is written back as its name."""
        func = IntegralFunction(**{**self.SUBRANGE_NORMALIZED, "domain": self.SIGNAL})
        assert func.model_dump() == self.SUBRANGE_NORMALIZED

    def test_observable_over_its_bounds(self):
        """Without a domain, an observable is integrated over its bounds."""
        mean = pt.scalar("mean")
        context = _observable_context(-1.0, 2.0, mean=mean)
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 1.5))
        func = IntegralFunction(**self.FULL_RANGE)
        result = func.expression(context)
        # The (N, 1) density loses its event axis: (1,), the parameter-batch
        # axis of an unbatched model.
        assert result.type.shape == (1,)

        expected = stats.norm.cdf(2.0, 0.5, 1.5) - stats.norm.cdf(-1.0, 0.5, 1.5)
        np.testing.assert_allclose(function([mean], result)(0.5), [expected])

    def test_observable_without_a_built_leaf_is_ignored(self):
        """An observable of data the graph never builds has no leaf to check."""
        mean = pt.scalar("mean")
        x = pt.vector("x")
        context = Context(
            parameters={"x": x, "mean": mean},
            observables={
                "x": (pt.constant(-1.0), pt.constant(2.0)),
                "y": (pt.constant(0.0), pt.constant(1.0)),
            },
            views={"x": x[:, None]},
        )
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 1.5))
        result = IntegralFunction(**self.FULL_RANGE).expression(context)
        expected = stats.norm.cdf(2.0, 0.5, 1.5) - stats.norm.cdf(-1.0, 0.5, 1.5)
        np.testing.assert_allclose(function([mean], result)(0.5), [expected])

    def test_observable_batched_over_parameter_points(self):
        """A (N, M) integrand of M parameter points gives M integrals."""
        means = pt.vector("mean")
        context = _observable_context(-1.0, 2.0, mean=means)
        # (N, M): N events against the (1, M) row of means
        context.add_parameter(
            "gx", _gaussian_density(context["x"], means[None, :], 1.5)
        )
        result = IntegralFunction(**self.FULL_RANGE).expression(context)
        assert result.ndim == 1

        values = np.array([-0.5, 0.5, 1.5])
        expected = stats.norm.cdf(2.0, values, 1.5) - stats.norm.cdf(-1.0, values, 1.5)
        np.testing.assert_allclose(function([means], result)(values), expected)

    def test_domain_sets_the_range(self):
        """The axis of the named domain is the range: here [-5, 5] of [-10, 10]."""
        mean = pt.scalar("mean")
        context = _observable_context(-10.0, 10.0, mean=mean)
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 3.0))
        func = IntegralFunction(**{**self.FULL_RANGE, "domain": self.SIGNAL})
        result = func.expression(context)
        expected = stats.norm.cdf(5.0, -2.0, 3.0) - stats.norm.cdf(-5.0, -2.0, 3.0)
        np.testing.assert_allclose(function([mean], result)(-2.0), [expected])

    def test_normalization_divides_by_the_full_range(self):
        """∫ over the domain of f, divided by ∫ of f over the variable's full range.

        The integrand is unnormalized, so the normalization set alone gives
        the fraction of the Gaussian on [-5, 5] out of [-10, 10].
        """
        mean = pt.scalar("mean")
        context = _observable_context(-10.0, 10.0, mean=mean)
        context.add_parameter("gx", pt.exp(-0.5 * ((context["x"] - mean) / 3.0) ** 2))
        func = IntegralFunction(**{**self.SUBRANGE_NORMALIZED, "domain": self.SIGNAL})
        result = func.expression(context)

        cdf = stats.norm(-2.0, 3.0).cdf
        expected = (cdf(5.0) - cdf(-5.0)) / (cdf(10.0) - cdf(-10.0))
        np.testing.assert_allclose(function([mean], result)(-2.0), [expected])

    def test_scalar_parameter_over_a_domain(self):
        """A scalar variable, e.g. a CDF in x_prime up to 0 over [-10, 0]."""
        x_prime = pt.scalar("x_prime")
        mean = pt.scalar("mean")
        context = Context(parameters={"x_prime": x_prime, "mean": mean})
        context.add_parameter("gx_cdf", _gaussian_density(x_prime, mean, 3.0))
        cdf_domain = ProductDomain(
            name="CDF", axes=[{"name": "x_prime", "min": -10.0, "max": 0.0}]
        )
        func = IntegralFunction(
            name="gx_cdf_Int",
            integrand="gx_cdf",
            variables=["x_prime"],
            domain=cdf_domain,
        )
        result = func.expression(context)
        assert result.ndim == 0

        cdf = stats.norm(-2.0, 3.0).cdf
        np.testing.assert_allclose(
            function([mean], result)(-2.0), cdf(0.0) - cdf(-10.0)
        )

    def test_scalar_parameter_over_its_normalization_range(self):
        """Without a domain, a non-observable takes the analysis domain's range.

        ``Context.normalization_ranges`` carries the axis of x_prime in the
        analysis domain, here [-10, 0].
        """
        x_prime = pt.scalar("x_prime")
        mean = pt.scalar("mean")
        context = Context(
            parameters={"x_prime": x_prime, "mean": mean},
            normalization_ranges={
                "x_prime": (pt.constant(-10.0), pt.constant(0.0)),
            },
        )
        context.add_parameter("gx_cdf", _gaussian_density(x_prime, mean, 3.0))
        func = IntegralFunction(
            name="gx_cdf_Int", integrand="gx_cdf", variables=["x_prime"]
        )
        result = func.expression(context)
        assert result.ndim == 0

        cdf = stats.norm(-2.0, 3.0).cdf
        np.testing.assert_allclose(
            function([mean], result)(-2.0), cdf(0.0) - cdf(-10.0)
        )

    def test_observable_bounds_take_precedence(self):
        """A data axis wins over a normalization range for the same name.

        A workspace cannot express this: the analysis rejects a domain axis
        that disagrees with a data axis.
        """
        mean = pt.scalar("mean")
        x = pt.vector("x")
        context = Context(
            parameters={"x": x, "mean": mean},
            observables={"x": (pt.constant(-1.0), pt.constant(2.0))},
            views={"x": x[:, None]},
            normalization_ranges={"x": (pt.constant(-5.0), pt.constant(5.0))},
        )
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 1.5))
        result = IntegralFunction(**self.FULL_RANGE).expression(context)
        expected = stats.norm.cdf(2.0, 0.5, 1.5) - stats.norm.cdf(-1.0, 0.5, 1.5)
        np.testing.assert_allclose(function([mean], result)(0.5), [expected])

    def test_normalization_of_a_parameter_over_its_normalization_range(self):
        """The full range of a non-observable is its normalization range."""
        s = pt.scalar("s")
        context = Context(
            parameters={"s": s},
            normalization_ranges={"s": (pt.constant(0.0), pt.constant(2.0))},
        )
        context.add_parameter("f", s**2)
        domain = ProductDomain(name="d", axes=[{"name": "s", "min": 0.0, "max": 1.0}])
        func = IntegralFunction(
            name="f_Int_s",
            integrand="f",
            variables=["s"],
            domain=domain,
            normalization=["s"],
        )
        # (1/3) / (8/3)
        np.testing.assert_allclose(function([], func.expression(context))(), 1 / 8)

    def test_open_normalization_range_raises(self):
        """Quadrature needs a finite range, so a half-open domain axis raises."""
        s = pt.scalar("s")
        context = Context(
            parameters={"s": s},
            normalization_ranges={"s": (pt.constant(0.0), pt.constant(np.inf))},
        )
        context.add_parameter("f", s**2)
        func = IntegralFunction(name="f_Int_s", integrand="f", variables=["s"])
        with pytest.raises(ValueError, match=r"f_Int_s.*no finite range.*'s'"):
            func.expression(context)

    def test_scalar_parameter_without_a_range_raises(self):
        """A non-observable without a domain axis has no range."""
        s = pt.scalar("s")
        context = Context(parameters={"s": s})
        context.add_parameter("f", s**2)
        func = IntegralFunction(name="f_Int_s", integrand="f", variables=["s"])
        with pytest.raises(ValueError, match=r"f_Int_s.*'s'.*no data axis.*domain"):
            func.expression(context)

    def test_normalization_of_a_parameter_without_a_range_raises(self):
        """The full range of a non-observable without a domain axis is unknown."""
        s = pt.scalar("s")
        context = Context(parameters={"s": s})
        context.add_parameter("f", s**2)
        domain = ProductDomain(name="d", axes=[{"name": "s", "min": 0.0, "max": 1.0}])
        func = IntegralFunction(
            name="f_Int_s",
            integrand="f",
            variables=["s"],
            domain=domain,
            normalization=["s"],
        )
        with pytest.raises(ValueError, match=r"f_Int_s.*'s'.*no data axis.*domain"):
            func.expression(context)

    def test_batched_parameter_raises(self):
        """A (M,) parameter of M scan points is not a variable to integrate over."""
        s = pt.vector("s")
        context = Context(parameters={"s": s})
        context.add_parameter("f", s**2)
        domain = ProductDomain(name="d", axes=[{"name": "s", "min": 0.0, "max": 1.0}])
        func = IntegralFunction(
            name="f_Int_s", integrand="f", variables=["s"], domain=domain
        )
        with pytest.raises(NotImplementedError, match=r"f_Int_s.*'s'.*batched"):
            func.expression(context)

    def test_observable_without_finite_bounds_raises(self):
        """Quadrature needs a finite range, so open observable bounds raise."""
        mean = pt.scalar("mean")
        context = _observable_context(-np.inf, np.inf, mean=mean)
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 1.5))
        func = IntegralFunction(**self.FULL_RANGE)
        with pytest.raises(ValueError, match=r"gx_Int_x.*no finite range.*'x'"):
            func.expression(context)

    def test_integrand_reading_another_observable_raises(self):
        """Integrating over x an integrand that also reads the observable y raises."""
        x, y = pt.vector("x"), pt.vector("y")
        context = Context(
            parameters={"x": x, "y": y},
            observables={
                "x": (pt.constant(0.0), pt.constant(1.0)),
                "y": (pt.constant(0.0), pt.constant(1.0)),
            },
            views={"x": x[:, None], "y": y[:, None]},
        )
        context.add_parameter("gx", context["x"] + context["y"])
        func = IntegralFunction(**self.FULL_RANGE)
        with pytest.raises(NotImplementedError, match=r"gx_Int_x.*'y'"):
            func.expression(context)

    def test_variable_missing_from_domain_raises(self):
        mean = pt.scalar("mean")
        context = _observable_context(-10.0, 10.0, mean=mean)
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 3.0))
        other = ProductDomain(
            name="other", axes=[{"name": "y", "min": 0.0, "max": 1.0}]
        )
        func = IntegralFunction(**{**self.FULL_RANGE, "domain": other})
        with pytest.raises(ValueError, match=r"gx_Int_x.*'other'.*'x'"):
            func.expression(context)

    def test_unresolved_domain_raises(self):
        """A domain named by a string is resolved by the workspace, not here."""
        mean = pt.scalar("mean")
        context = _observable_context(-10.0, 10.0, mean=mean)
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 3.0))
        func = IntegralFunction(**self.SUBRANGE_NORMALIZED)
        with pytest.raises(TypeError, match=r"gx_Int_x_signal_Norm_x.*'signal'"):
            func.expression(context)

    def test_normalization_other_than_the_variables_raises(self):
        mean = pt.scalar("mean")
        context = _observable_context(-10.0, 10.0, mean=mean)
        context.add_parameter("gx", _gaussian_density(context["x"], mean, 3.0))
        func = IntegralFunction(**{**self.FULL_RANGE, "normalization": ["y"]})
        with pytest.raises(NotImplementedError, match="normalization"):
            func.expression(context)

    def test_several_variables_raise(self):
        """Integrals over more than one variable need N-D quadrature (#214)."""
        func = IntegralFunction(
            name="gxy_Int_x_y", integrand="gxy", variables=["y", "x"]
        )
        with pytest.raises(NotImplementedError, match="issues/214"):
            func.expression(Context(parameters={}))


class TestIntegralFunctionWorkspace:
    """IntegralFunction in a workspace modeled on the fixture ``rf110_normintegration``."""

    @staticmethod
    def document() -> dict[str, Any]:
        """Gaussian ``gx`` in ``x`` and its integrals, with x on [-10, 10]."""
        return {
            "metadata": {"hs3_version": "0.3"},
            "distributions": [
                {
                    "name": "gx",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mean",
                    "sigma": "sigma",
                }
            ],
            "functions": [
                {
                    "name": "gx_Int_x_signal_Norm_x",
                    "type": "integral",
                    "integrand": "gx",
                    "variables": ["x"],
                    "domain": "signal",
                    "normalization": ["x"],
                }
            ],
            "data": [
                {
                    "name": "gxData",
                    "type": "unbinned",
                    "axes": [{"name": "x", "min": -10.0, "max": 10.0}],
                    "entries": [[-1.0], [0.5], [2.0]],
                }
            ],
            "likelihoods": [{"name": "L", "distributions": ["gx"], "data": ["gxData"]}],
            "domains": [
                {
                    "name": "default_domain",
                    "type": "product_domain",
                    "axes": [
                        {"name": "mean", "min": -10.0, "max": 10.0},
                        {"name": "sigma", "min": 0.1, "max": 10.0},
                    ],
                },
                {
                    "name": "signal",
                    "type": "product_domain",
                    "axes": [{"name": "x", "edges": [-5.0, 5.0]}],
                },
            ],
            "parameter_points": [
                {
                    "name": "default_values",
                    "parameters": [
                        {"name": "mean", "value": -2.0},
                        {"name": "sigma", "value": 3.0},
                    ],
                }
            ],
        }

    def test_workspace_resolves_the_domain(self):
        ws = Workspace(**self.document())
        func = ws.functions["gx_Int_x_signal_Norm_x"]
        assert func.domain is ws.domains["signal"]

    def test_workspace_leaves_the_callers_function_unresolved(self):
        func = IntegralFunction(**self.document()["functions"][0])
        Workspace(**{**self.document(), "functions": [func]})
        assert func.domain == "signal"

    def test_unknown_domain_is_an_unresolved_reference(self):
        document = self.document()
        document["functions"][0]["domain"] = "nowhere"
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "functions['gx_Int_x_signal_Norm_x'] (integral): references "
                "unknown domain 'nowhere'"
            ),
        ):
            Workspace(**document)

    def test_workspace_round_trip(self):
        ws = Workspace(**self.document())
        dumped = ws.model_dump(mode="json", exclude_none=True)
        assert dumped["functions"] == self.document()["functions"]

    def test_fraction_of_the_density_in_the_signal_domain(self):
        """The model evaluates the fraction of gx on [-5, 5] at each mean.

        A likelihood's model builds only what its terms reference, so the
        complete workspace graph is built, with x an observable of gxData.
        """
        ws = Workspace(**self.document())
        model = ws.model(domain="default_domain", progress=False, mode="FAST_COMPILE")
        integral = model.functions["gx_Int_x_signal_Norm_x"]
        inputs = [model.parameters["mean"], model.parameters["sigma"]]
        evaluate = function(inputs, integral, on_unused_input="ignore")
        for mean in (-4.0, -2.0, 1.0):
            cdf = stats.norm(mean, 3.0).cdf
            expected = (cdf(5.0) - cdf(-5.0)) / (cdf(10.0) - cdf(-10.0))
            np.testing.assert_allclose(evaluate(mean, 3.0), [expected], rtol=1e-12)


class TestIntegralFunctionAnalysisRangeIssue556:
    """An integral over a non-observable takes its full range from the analysis domain.

    The channel's mean is ``I``, the integral of ``s**2`` over ``s``, which has
    no data axis; the analysis domain gives ``s`` the range [1, 2].
    """

    @staticmethod
    def workspace(s_axis: dict[str, Any] | None) -> Workspace:
        """The analysis ``A``, with the axis ``s_axis`` of ``s`` in its domain.

        Without an axis, ``s`` is const, which satisfies HS3 section 2.7.
        """
        axes = [{"name": "sigma", "min": 0.1, "max": 10.0}]
        if s_axis is not None:
            axes.append({"name": "s", **s_axis})
        return Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "g",
                    "type": "gaussian_dist",
                    "x": "x_obs",
                    "mean": "I",
                    "sigma": "sigma",
                }
            ],
            functions=[
                {"name": "f", "type": "generic", "expression": "s*s"},
                {"name": "I", "type": "integral", "integrand": "f", "variables": ["s"]},
            ],
            domains=[{"name": "main", "type": "product_domain", "axes": axes}],
            data=[
                {
                    "name": "data1",
                    "type": "unbinned",
                    "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                    "entries": [[1.0], [2.0]],
                }
            ],
            likelihoods=[{"name": "L", "distributions": ["g"], "data": ["data1"]}],
            analyses=[
                {"name": "A", "likelihood": "L", "domains": ["main"], "init": "p"}
            ],
            parameter_points=[
                {
                    "name": "p",
                    "parameters": [
                        {"name": "sigma", "value": 1.0},
                        {"name": "s", "value": 1.5, "const": s_axis is None},
                    ],
                }
            ],
        )

    def test_range_from_the_analysis_domain(self):
        model = self.workspace({"min": 1.0, "max": 2.0}).model(
            "A", progress=False, mode="FAST_COMPILE"
        )
        integral = model.functions["I"]
        evaluate = function([model.parameters["s"]], integral, on_unused_input="ignore")
        # The integral does not depend on the value of s, only on its range.
        np.testing.assert_allclose(evaluate(1.5), 7.0 / 3.0, rtol=1e-12)
        np.testing.assert_allclose(evaluate(0.0), 7.0 / 3.0, rtol=1e-12)

    def test_no_domain_axis_raises(self):
        ws = self.workspace(None)
        with pytest.raises(ValueError, match=r"Integral 'I'.*'s'.*no data axis"):
            ws.model("A", progress=False, mode="FAST_COMPILE")


class TestDerivativeFunction:
    """DerivativeFunction: the exact n-th derivative of another entity."""

    #: As ROOT exports it in the HS3TestSuite fixture ``rf111_derivatives``.
    CONFIG: ClassVar[dict[str, Any]] = {
        "name": "gauss_DERIV_1sigma",
        "type": "derivative",
        "function": "gauss",
        "x": "sigma",
        "order": 1,
        "eps": 0.001,
    }

    def test_registered(self):
        assert registered_functions["derivative"] is DerivativeFunction

    def test_depends_on_function_and_variable(self):
        func = DerivativeFunction(**self.CONFIG)
        assert func.parameters == {"gauss", "sigma"}
        assert func.constants == {}

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(CONFIG, id="without_normalization"),
            pytest.param({**CONFIG, "normalization": ["x"]}, id="with_normalization"),
        ],
    )
    def test_round_trip(self, config):
        assert DerivativeFunction(**config).model_dump() == config

    def test_order_must_be_positive(self):
        with pytest.raises(ValidationError, match="order"):
            DerivativeFunction(**{**self.CONFIG, "order": 0})

    @pytest.mark.parametrize("order", [1, 2, 3])
    def test_scalar_of_scalar(self, order):
        """d^n/ds^n s^4 = 4!/(4-n)! s^(4-n)."""
        s = pt.scalar("s")
        func = DerivativeFunction(**{**self.CONFIG, "x": "s", "order": order})
        result = func.expression({"gauss": s**4, "s": s})
        assert result.ndim == 0
        expected = {1: 4 * 2.0**3, 2: 12 * 2.0**2, 3: 24 * 2.0}[order]
        np.testing.assert_allclose(function([s], result)(2.0), expected)

    @pytest.mark.parametrize("order", [1, 2, 3])
    def test_events_with_respect_to_observable(self, order):
        """Each event's derivative of a Gaussian density in its own ``x``."""
        x = pt.vector("x")
        mean, sigma = 0.5, 1.5
        density = pt.exp(-0.5 * ((x - mean) / sigma) ** 2) / (
            np.sqrt(2 * np.pi) * sigma
        )
        func = DerivativeFunction(**{**self.CONFIG, "x": "x", "order": order})
        result = func.expression({"gauss": density, "x": x})

        events = np.array([-2.0, 0.0, 0.5, 1.0, 3.0])
        u = events - mean
        pdf = scipy.stats.norm.pdf(events, loc=mean, scale=sigma)
        expected = {
            1: -u / sigma**2 * pdf,
            2: (u**2 / sigma**4 - 1 / sigma**2) * pdf,
            3: (3 * u / sigma**4 - u**3 / sigma**6) * pdf,
        }[order]
        np.testing.assert_allclose(function([x], result)(events), expected)

    def test_events_with_respect_to_scalar_parameter(self):
        """Each event's derivative of a Gaussian density in its ``sigma``."""
        x = pt.vector("x")
        sigma = pt.scalar("sigma")
        density = pt.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        func = DerivativeFunction(**self.CONFIG)
        result = func.expression({"gauss": density, "sigma": sigma})
        assert result.ndim == 1

        events = np.array([-2.0, 0.0, 1.0, 3.0])
        pdf = scipy.stats.norm.pdf(events, scale=1.5)
        expected = (events**2 / 1.5**3 - 1 / 1.5) * pdf
        np.testing.assert_allclose(function([x, sigma], result)(events, 1.5), expected)

    def test_independent_of_variable_is_zero(self):
        a = pt.scalar("a")
        s = pt.scalar("s")
        func = DerivativeFunction(**{**self.CONFIG, "x": "s", "order": 2})
        result = func.expression({"gauss": 3.0 * a, "s": s})
        value = function([a, s], result, on_unused_input="ignore")(1.0, 2.0)
        np.testing.assert_allclose(value, 0.0)

    def test_vector_variable_of_scalar_raises(self):
        x = pt.vector("x")
        func = DerivativeFunction(**{**self.CONFIG, "x": "x"})
        with pytest.raises(ValueError, match="gauss_DERIV_1sigma"):
            func.expression({"gauss": pt.sum(x), "x": x})

    def test_normalization_set_not_implemented(self):
        s = pt.scalar("s")
        func = DerivativeFunction(**{**self.CONFIG, "x": "s", "normalization": ["s"]})
        with pytest.raises(NotImplementedError, match="normalization"):
            func.expression({"gauss": s**2, "s": s})

    def test_derivative_of_distribution_in_workspace(self):
        """A derivative of a distribution, built by the model from a workspace."""
        ws = Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                {
                    "name": "gauss",
                    "type": "gaussian_dist",
                    "x": "x",
                    "mean": "mean",
                    "sigma": "sigma",
                }
            ],
            functions=[
                self.CONFIG,
                {**self.CONFIG, "name": "d2x", "x": "x", "order": 2},
            ],
            parameter_points=[
                {
                    "name": "default_values",
                    "parameters": [
                        {"name": "mean", "value": 1.0},
                        {"name": "sigma", "value": 1.0},
                        {"name": "x", "value": 0.0},
                    ],
                }
            ],
            domains=[{"name": "default_domain", "type": "product_domain", "axes": []}],
        )
        model = ws.model(domain="default_domain", parameter_set="default_values")
        inputs = [model.parameters[name] for name in ("x", "mean", "sigma")]
        values = (0.5, 1.0, 2.0)
        d_sigma = function(
            inputs, model.functions["gauss_DERIV_1sigma"], on_unused_input="ignore"
        )(*values)
        d2_x = function(inputs, model.functions["d2x"], on_unused_input="ignore")(
            *values
        )
        u, sigma = -0.5, 2.0
        pdf = scipy.stats.norm.pdf(0.5, loc=1.0, scale=sigma)
        np.testing.assert_allclose(d_sigma, (u**2 / sigma**3 - 1 / sigma) * pdf)
        np.testing.assert_allclose(d2_x, (u**2 / sigma**4 - 1 / sigma**2) * pdf)

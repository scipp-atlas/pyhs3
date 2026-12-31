"""
Unit tests for the generic_parse module.

Tests for SymPy expression parsing and conversion to PyTensor operations.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pytensor.tensor as pt
import pytest
import sympy as sp
from pydantic import ValidationError
from pytensor import function
from pytensor.graph.basic import equal_computations

from pyhs3 import Workspace
from pyhs3.exceptions import ExpressionEvaluationError, ExpressionParseError
from pyhs3.generic_parse import (
    _FUNCTIONS,
    RESERVED_NAMES,
    analyze_sympy_expr,
    parse_expression,
    sympy_to_pytensor,
)


class TestAnalyzeSymPyExpr:
    """Test the analyze_sympy_expr function."""

    def test_simple_expression_analysis(self):
        """Test analysis of a simple polynomial expression."""
        expr = sp.parse_expr("x**2 + 2*x + 1")
        result = analyze_sympy_expr(expr)

        assert result["expression"] == expr
        assert result["independent_vars"] == {sp.Symbol("x")}
        assert result["dependent_vars"] == set()

    def test_simple_expression_analysis_with_debug(self, caplog):
        """Test analysis of a simple polynomial expression."""
        expr = sp.parse_expr("x**2 + 2*x + 1")

        with caplog.at_level(logging.DEBUG, logger="pyhs3.generic_parse"):
            analyze_sympy_expr(expr)

    def test_multi_variable_expression(self):
        """Test analysis of expression with multiple variables."""
        expr = sp.parse_expr("x*y + sin(z)")
        result = analyze_sympy_expr(expr)

        expected_vars = {sp.Symbol("x"), sp.Symbol("y"), sp.Symbol("z")}
        assert result["independent_vars"] == expected_vars
        # sin(z) should be detected as a dependent variable
        assert len(result["dependent_vars"]) == 1

    def test_expression_with_functions(self):
        """Test analysis of expression with function calls."""
        expr = sp.parse_expr("exp(x) + log(y) + sqrt(z)")
        result = analyze_sympy_expr(expr)

        expected_vars = {sp.Symbol("x"), sp.Symbol("y"), sp.Symbol("z")}
        assert result["independent_vars"] == expected_vars
        # exp(x) and log(y) should be detected as dependent variables, sqrt is handled differently
        assert len(result["dependent_vars"]) >= 1


class TestSymPyToPyTensor:
    """Test the sympy_to_pytensor function."""

    @pytest.mark.parametrize(
        ("expr_str", "expected"),
        [("1.5", 1.5), ("3", 3.0)],
        ids=["float32-exact-float", "integer"],
    )
    def test_constant_expression_is_float64(self, expr_str, expected):
        """A variable-free expression gives a float64 constant, not float32/int8."""
        result = sympy_to_pytensor(parse_expression(expr_str), [])

        assert result.dtype == "float64"
        np.testing.assert_allclose(
            function([], pt.log(result))(), np.log(expected), rtol=1e-15
        )

    def test_function_of_literal_keeps_float64_precision(self):
        """``sqrt(2)`` evaluates in float64 even though ``2`` fits in int8."""
        x = pt.dscalar("x")

        result = sympy_to_pytensor(parse_expression("x*sqrt(2)"), [x])

        np.testing.assert_allclose(function([x], result)(1.0), np.sqrt(2.0), rtol=1e-15)

    def test_simple_polynomial(self):
        """Test conversion of simple polynomial expression."""
        x = pt.scalar("x")
        variables = [x]

        expr = parse_expression("x^2 + 2*x + 1")
        result = sympy_to_pytensor(expr, variables)

        # Test evaluation
        f = function([x], result)

        # Test specific values
        assert np.isclose(f(0), 1.0)  # 0^2 + 2*0 + 1 = 1
        assert np.isclose(f(1), 4.0)  # 1^2 + 2*1 + 1 = 4
        assert np.isclose(f(2), 9.0)  # 2^2 + 2*2 + 1 = 9

    def test_multi_variable_expression(self):
        """Test conversion of multi-variable expression."""
        x = pt.scalar("x")
        y = pt.scalar("y")
        variables = [x, y]

        expr = parse_expression("x*y + x^2")
        result = sympy_to_pytensor(expr, variables)

        # Test evaluation
        f = function([x, y], result)

        # Test specific values: x*y + x^2
        assert np.isclose(f(2, 3), 10.0)  # 2*3 + 2^2 = 6 + 4 = 10
        assert np.isclose(f(1, 5), 6.0)  # 1*5 + 1^2 = 5 + 1 = 6

    def test_trigonometric_functions(self):
        """Test conversion of expressions with trigonometric functions."""
        x = pt.scalar("x")
        variables = [x]

        expr = parse_expression("sin(x) + cos(x)")
        result = sympy_to_pytensor(expr, variables)

        # Test evaluation
        f = function([x], result)

        # Test at x=0: sin(0) + cos(0) = 0 + 1 = 1
        assert np.isclose(f(0), 1.0)

        # Test at x=π/2: sin(π/2) + cos(π/2) = 1 + 0 = 1
        assert np.isclose(f(np.pi / 2), 1.0, atol=1e-10)

    def test_exponential_and_logarithm(self):
        """Test conversion of expressions with exponential and logarithm."""
        x = pt.scalar("x")
        variables = [x]

        expr = parse_expression("exp(x) + log(x)")
        result = sympy_to_pytensor(expr, variables)

        # Test evaluation
        f = function([x], result)

        # Test at x=1: exp(1) + log(1) = e + 0 = e
        assert np.isclose(f(1), np.e)

        # Test at x=e: exp(e) + log(e) = e^e + 1
        expected = np.exp(np.e) + 1
        assert np.isclose(f(np.e), expected)

    def test_sqrt_and_abs_functions(self):
        """Test conversion of expressions with sqrt and abs functions."""
        x = pt.scalar("x")
        variables = [x]

        expr = parse_expression("sqrt(abs(x))")
        result = sympy_to_pytensor(expr, variables)

        # Test evaluation
        f = function([x], result)

        # Test positive value
        assert np.isclose(f(4), 2.0)  # sqrt(abs(4)) = sqrt(4) = 2

        # Test negative value
        assert np.isclose(f(-9), 3.0)  # sqrt(abs(-9)) = sqrt(9) = 3

    def test_complex_expression(self):
        """Test conversion of a complex mathematical expression."""
        x = pt.scalar("x")
        y = pt.scalar("y")
        variables = [x, y]

        # Complex expression combining multiple operations
        expr_str = "exp(-x^2/2) * cos(y) + sin(x*y)"
        expr = parse_expression(expr_str)
        result = sympy_to_pytensor(expr, variables)

        # Test evaluation
        f = function([x, y], result)

        # Test at x=0, y=0: exp(0) * cos(0) + sin(0) = 1 * 1 + 0 = 1
        assert np.isclose(f(0, 0), 1.0)

    def test_variable_order_independence(self):
        """Test that variable order doesn't affect the result."""
        x = pt.scalar("x")
        y = pt.scalar("y")

        # Test with different variable orders
        expr = parse_expression("x - y")
        result1 = sympy_to_pytensor(expr, [x, y])
        result2 = sympy_to_pytensor(expr, [x, y])  # Same order

        f1 = function([x, y], result1)
        f2 = function([x, y], result2)

        # Results should be identical
        test_values = [(1, 2), (3, 1), (0, 5)]
        for x_val, y_val in test_values:
            assert np.isclose(f1(x_val, y_val), f2(x_val, y_val))

    def test_constants_in_expression(self):
        """Test expressions with numerical constants."""
        x = pt.scalar("x")
        variables = [x]

        expr = parse_expression("3.14159 * x + 2.71828")
        result = sympy_to_pytensor(expr, variables)

        f = function([x], result)

        # Test at x=1: 3.14159 * 1 + 2.71828
        expected = 3.14159 + 2.71828
        assert np.isclose(f(1), expected)

    def test_single_variable_expression(self):
        """Test expressions with just a single variable."""
        x = pt.scalar("x")
        variables = [x]

        expr = parse_expression("x")
        result = sympy_to_pytensor(expr, variables)

        f = function([x], result)

        # Should be identity function
        test_values = [0, 1, -1, 5.5, -3.2]
        for val in test_values:
            assert np.isclose(f(val), val)

    def test_constant_expression(self):
        """Test expressions that are just constants."""
        x = pt.scalar("x")
        variables = [x]

        expr = parse_expression("42")
        result = sympy_to_pytensor(expr, variables)

        # For constant expressions, x is unused, so we need to allow unused inputs
        f = function([x], result, on_unused_input="ignore")

        # Should always return 42 regardless of x
        test_values = [0, 1, -1, 100]
        for val in test_values:
            assert np.isclose(f(val), 42)


class TestLiteralPrecision:
    """Literals evaluate as the IEEE doubles they denote, in float64 at runtime (#498).

    ROOT evaluates a generic expression in C++ double arithmetic; SymPy folding
    or printing a literal with fewer digits gives a different float64.
    """

    @pytest.mark.parametrize(
        ("expr_str", "expected"),
        [
            pytest.param("0.1 + 0.2", 0.1 + 0.2, id="sum"),
            pytest.param("3 * 0.1", 3 * 0.1, id="product"),
            pytest.param("1 / 10 + 2 / 10", 1 / 10 + 2 / 10, id="integer-division"),
            pytest.param("2.0^0.5", np.sqrt(2.0), id="power"),
            pytest.param(
                "1.0000000000000002 - 1", 1.0000000000000002 - 1, id="cancellation"
            ),
            pytest.param("0.12345678901234567", 0.12345678901234567, id="long-literal"),
            pytest.param("1.234E-7", 1.234e-7, id="exponent"),
        ],
    )
    def test_literal_arithmetic_matches_float64(self, expr_str, expected):
        """Literal arithmetic gives exactly the float64 result."""
        result = sympy_to_pytensor(parse_expression(expr_str), [])

        assert function([], result)() == expected

    @pytest.mark.parametrize(
        ("expr_str", "numpy_func"),
        [
            pytest.param("x + 0.1", lambda x: x + 0.1, id="sum"),
            pytest.param(
                "x - 1.0000000000000002",
                lambda x: x - 1.0000000000000002,
                id="difference",
            ),
            pytest.param(
                "x * 0.12345678901234567",
                lambda x: x * 0.12345678901234567,
                id="long-literal",
            ),
            # the mass shift of the bbyy workspace's generic functions
            pytest.param(
                "125.4549269971924-125+x",
                lambda x: 125.4549269971924 - 125 + x,
                id="shift",
            ),
        ],
    )
    def test_literal_operand_is_exact(self, expr_str, numpy_func):
        """One operation on a parameter and a literal is exactly that float64 operation.

        Division is not among them: PyTensor itself rewrites ``x / c`` into
        ``x * (1 / c)`` for a constant ``c``. Nor is a power: ``pow`` is not
        correctly rounded, and PyTensor's C ``pow`` and numpy's can differ by
        one unit in the last place.
        """
        x = pt.dvector("x")
        values = np.random.default_rng(498).uniform(0.0, 10.0, size=100)

        result = sympy_to_pytensor(parse_expression(expr_str), [x])

        np.testing.assert_array_equal(function([x], result)(values), numpy_func(values))

    def test_mixed_expression_matches_numpy(self):
        """Parameters and literals together give numpy's float64 value."""
        x = pt.dvector("x")
        y = pt.dvector("y")
        rng = np.random.default_rng(498)
        x_values = rng.uniform(0.5, 2.0, size=100)
        y_values = rng.uniform(0.5, 2.0, size=100)

        expr = parse_expression("0.1 * x^2.5 - 3.7 / y + exp(-0.25 * x) + 1e-3")
        result = sympy_to_pytensor(expr, [x, y])

        np.testing.assert_allclose(
            function([x, y], result)(x_values, y_values),
            0.1 * x_values**2.5 - 3.7 / y_values + np.exp(-0.25 * x_values) + 1e-3,
            rtol=1e-15,
            atol=0.0,
        )

    def test_literals_are_not_dependencies(self):
        """Dependency detection finds the parameters and none of the literals."""
        expr = parse_expression("2.5 * x + 0.1 / y - 3")

        assert analyze_sympy_expr(expr)["independent_vars"] == {
            sp.Symbol("x"),
            sp.Symbol("y"),
        }

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param("125.44268366875114-125+mH", id="literals"),
            pytest.param("a + b + c", id="parameters"),
        ],
    )
    def test_graph_does_not_depend_on_parse_history(self, expr_str, monkeypatch):
        """The same expression gives the same graph however many Dummies SymPy made before.

        The order of the terms decides the order of the float64 operations.
        ``Dummy._count`` is SymPy's count of the Dummies made so far; crossing
        a power of ten (99 to 100) changes how Dummy names sort as strings.
        """
        expr = parse_expression(expr_str)
        names = sorted(str(s) for s in analyze_sympy_expr(expr)["independent_vars"])
        graphs = []
        for count in (40, 98, 99, 998):
            monkeypatch.setattr(sp.Dummy, "_count", count)
            variables = [pt.dscalar(name) for name in names]
            graphs.append((sympy_to_pytensor(expr, variables), variables))

        first, first_variables = graphs[0]
        for graph, variables in graphs[1:]:
            assert equal_computations([first], [graph], first_variables, variables)


class TestElementwiseMinMax:
    """Tests for elementwise min/max in generic expressions (regression for pt.math.minimum/maximum)."""

    def test_min_elementwise(self):
        """min(x, y) should map to pt.math.minimum (elementwise), not a reduction."""
        x = pt.scalar("x")
        y = pt.scalar("y")
        variables = [x, y]

        expr = parse_expression("min(x, y)")
        result = sympy_to_pytensor(expr, variables)

        f = function([x, y], result)

        assert np.isclose(f(3.0, 5.0), 3.0)
        assert np.isclose(f(5.0, 3.0), 3.0)
        assert np.isclose(f(-1.0, 1.0), -1.0)

    def test_max_elementwise(self):
        """max(x, y) should map to pt.math.maximum (elementwise), not a reduction."""
        x = pt.scalar("x")
        y = pt.scalar("y")
        variables = [x, y]

        expr = parse_expression("max(x, y)")
        result = sympy_to_pytensor(expr, variables)

        f = function([x, y], result)

        assert np.isclose(f(3.0, 5.0), 5.0)
        assert np.isclose(f(5.0, 3.0), 5.0)
        assert np.isclose(f(-1.0, 1.0), 1.0)

    def test_min_max_combined(self):
        """Expressions using both min and max work correctly."""
        x = pt.scalar("x")
        y = pt.scalar("y")
        variables = [x, y]

        # clamp(x, lo=y, hi=y+2) expressed as max(y, min(x, y + 2))
        expr = parse_expression("max(y, min(x, y + 2))")
        result = sympy_to_pytensor(expr, variables)

        f = function([x, y], result)

        # x=1, y=0 → clamp(1, 0, 2) = 1
        assert np.isclose(f(1.0, 0.0), 1.0)
        # x=-1, y=0 → clamp(-1, 0, 2) = 0
        assert np.isclose(f(-1.0, 0.0), 0.0)
        # x=5, y=0 → clamp(5, 0, 2) = 2
        assert np.isclose(f(5.0, 0.0), 2.0)


class TestLambdifyCache:
    """``sympy_to_pytensor`` generates code for an expression once."""

    def test_same_expression_is_lambdified_once(self, monkeypatch):
        """Evaluating one expression twice runs ``sympy.lambdify`` once and
        gives the same values."""
        calls = []
        lambdify = sp.lambdify

        def spy(*args, **kwargs):
            calls.append(args)
            return lambdify(*args, **kwargs)

        monkeypatch.setattr(sp, "lambdify", spy)
        expr = parse_expression("lambdify_cache_a * 2.5 + exp(lambdify_cache_b)")

        values = []
        for _ in range(2):
            a, b = pt.dscalar("lambdify_cache_a"), pt.dscalar("lambdify_cache_b")
            values.append(function([a, b], sympy_to_pytensor(expr, [a, b]))(1.5, 0.25))

        assert len(calls) == 1
        assert values[0] == values[1] == pytest.approx(1.5 * 2.5 + np.exp(0.25))

    def test_variables_of_other_names_are_lambdified_again(self):
        """The generated code binds variables by name, so variables named
        differently are not served code generated for others."""
        expr = parse_expression("lambdify_cache_c + 1")
        x = pt.dscalar("lambdify_cache_c")
        sympy_to_pytensor(expr, [x])

        with pytest.raises(ExpressionEvaluationError):
            sympy_to_pytensor(expr, [pt.dscalar("lambdify_cache_other")])


class TestExceptionHandling:
    """Test exception handling in parse_expression and sympy_to_pytensor."""

    @pytest.mark.parametrize(
        "invalid_expr",
        [
            pytest.param("x +", id="incomplete_expression"),
            pytest.param("2 ^ ^ 3", id="invalid_operator_usage"),
            pytest.param("sin(", id="unmatched_parenthesis"),
            pytest.param("x y", id="missing_operator"),
            pytest.param("2..3", id="invalid_number_format"),
            pytest.param("", id="empty_string"),
        ],
    )
    def test_parse_expression_invalid_syntax(self, invalid_expr):
        """Test that invalid syntax raises ExpressionParseError."""
        with pytest.raises(ExpressionParseError, match="Failed to parse expression"):
            parse_expression(invalid_expr)

    def test_sympy_to_pytensor_mismatched_variables(self):
        """Test that mismatched variables raise ExpressionEvaluationError."""
        # Create expression with variables x and y
        expr = parse_expression("x + y")

        # But only provide variable x
        x = pt.scalar("x")
        variables = [x]  # Missing y

        with pytest.raises(
            ExpressionEvaluationError, match="Failed to convert expression to PyTensor"
        ):
            sympy_to_pytensor(expr, variables)

    def test_sympy_to_pytensor_wrong_variable_names(self):
        """Test that wrong variable names raise ExpressionEvaluationError."""

        # Create expression with variable x
        expr = parse_expression("x^2")

        # But provide variable with different name
        z = pt.scalar("z")  # Wrong name
        variables = [z]

        with pytest.raises(
            ExpressionEvaluationError, match="Failed to convert expression to PyTensor"
        ):
            sympy_to_pytensor(expr, variables)

    def test_sympy_to_pytensor_too_many_variables(self):
        """Test that providing more variables than needed works correctly."""
        # This should work - extra variables should be ignored
        expr = parse_expression("x^2")

        x = pt.scalar("x")
        y = pt.scalar("y")  # Extra variable
        z = pt.scalar("z")  # Another extra variable
        variables = [x, y, z]

        # Should work and only use x
        result = sympy_to_pytensor(expr, variables)

        # Test evaluation (only x should be used)
        f = function([x, y, z], result, on_unused_input="ignore")
        assert np.isclose(f(3, 999, -999), 9.0)  # Only x=3 matters

    def test_sympy_to_pytensor_complex_expression_error(self):
        """Test that complex expressions that can't be converted raise ExpressionEvaluationError."""

        # Create a complex expression that might fail conversion
        # Using a symbolic expression that's hard to convert
        x_sym = sp.Symbol("x")
        complex_expr = sp.gamma(x_sym)  # Gamma function might not be supported

        x = pt.scalar("x")
        variables = [x]

        # This might raise an exception depending on PyTensor support
        try:
            result = sympy_to_pytensor(complex_expr, variables)
            # If it doesn't raise, test that it at least works
            f = function([x], result)
            # Just verify it runs without crashing
            val = f(2.0)
            assert np.isfinite(val)
        except ExpressionEvaluationError:
            # This is expected for unsupported functions
            pass


class TestRealWorldExpressions:
    """Test parsing of real expressions from the DiHiggs workspace."""

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param(
                "exp((atlas_invMass_Run2HM_1-100)*BKG_p0_HM_1/100)", id="run2_HM_1"
            ),
            pytest.param(
                "exp((atlas_invMass_Run2HM_2-100)*BKG_p0_HM_2/100)", id="run2_HM_2"
            ),
            pytest.param(
                "exp((atlas_invMass_Run2LM_1-100)*BKG_p0_LM_1/100)", id="run2_LM_1"
            ),
            pytest.param(
                "exp((atlas_invMass_Run3HM_1-100)*BKG_p0_HM_1/100)", id="run3_HM_1"
            ),
        ],
    )
    def test_diHiggs_background_expressions(self, expr_str):
        """Test parsing of actual DiHiggs background model expressions."""
        # Should parse without error
        expr = parse_expression(expr_str)

        # Should be able to analyze
        analysis = analyze_sympy_expr(expr)

        # Should have 2 independent variables
        assert len(analysis["independent_vars"]) == 2

        # Should be able to convert to PyTensor
        var_names = sorted([str(var) for var in analysis["independent_vars"]])
        variables = [pt.scalar(name) for name in var_names]

        result = sympy_to_pytensor(expr, variables)

        # Should be able to evaluate
        f = function(variables, result)

        # Test with some reasonable values
        if "atlas_invMass" in var_names[0]:
            atlas_val, bkg_val = 125.0, -0.01  # Reasonable physics values
        else:
            bkg_val, atlas_val = -0.01, 125.0

        output = f(atlas_val, bkg_val)
        assert np.isfinite(output)
        assert output > 0  # Should be positive (exponential function)

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param("exp(-(x-mu)^2/(2*sigma^2))", id="gaussian_like"),
            pytest.param("a0 + a1*x + a2*x^2 + a3*x^3", id="polynomial_background"),
            pytest.param("exp(-0.5*((x-mean)/sigma)^2)", id="crystal_ball_core"),
            pytest.param("norm * exp(-x/tau)", id="exponential_decay"),
            pytest.param("exp(p0 + p1*x + p2*x^2)", id="exponential_polynomial"),
            pytest.param("1 + amp*cos(freq*x + phase)", id="trigonometric_modulation"),
        ],
    )
    def test_complex_physics_expressions(self, expr_str):
        """Test more complex expressions that might appear in physics."""
        # Should parse without error
        expr = parse_expression(expr_str)

        # Should be able to analyze
        analysis = analyze_sympy_expr(expr)

        # Should have at least one variable
        assert len(analysis["independent_vars"]) >= 1

        # Should be able to convert to PyTensor
        var_names = sorted([str(var) for var in analysis["independent_vars"]])
        variables = [pt.scalar(name) for name in var_names]

        result = sympy_to_pytensor(expr, variables)

        # Should be able to evaluate (test with unit values)
        f = function(variables, result)
        unit_values = [1.0] * len(variables)

        try:
            output = f(*unit_values)
            assert np.isfinite(output)
        except ZeroDivisionError:
            # Some expressions might have division by zero at unit values
            # Try with different values
            alt_values = [2.0] * len(variables)
            output = f(*alt_values)
            assert np.isfinite(output)

    def test_ratio_expression_division_by_zero(self):
        """Test handling of division by zero in ratio expressions."""
        expr_str = "(a + b*x)/(c + d*x)"
        expr = parse_expression(expr_str)

        var_names = sorted([str(var) for var in expr.free_symbols])
        variables = [pt.scalar(name) for name in var_names]

        result = sympy_to_pytensor(expr, variables)
        f = function(variables, result)

        # Variables are sorted alphabetically: [a, b, c, d, x]
        # Test with values that avoid division by zero
        # a=1, b=1, c=1, d=1, x=1 gives (1+1*1)/(1+1*1) = 2/2 = 1
        assert len(var_names) == 5  # Should have a, b, c, d, x
        output = f(1.0, 1.0, 1.0, 1.0, 1.0)  # [a, b, c, d, x]
        assert np.isclose(output, 1.0)

    def test_variable_order_independence_with_real_expressions(self):
        """Test that variable order doesn't matter for real expressions."""
        expr_str = "exp((atlas_invMass_Run2HM_1-100)*BKG_p0_HM_1/100)"
        expr = parse_expression(expr_str)

        # Create variables in different orders
        var1 = pt.scalar("atlas_invMass_Run2HM_1")
        var2 = pt.scalar("BKG_p0_HM_1")

        result1 = sympy_to_pytensor(expr, [var1, var2])
        result2 = sympy_to_pytensor(expr, [var2, var1])  # Different order

        # Both should evaluate to the same result
        f1 = function([var1, var2], result1)
        f2 = function([var2, var1], result2)

        # Test with physics values
        atlas_val, bkg_val = 125.0, -0.01

        result_val1 = f1(atlas_val, bkg_val)
        result_val2 = f2(
            bkg_val, atlas_val
        )  # Note: swapped order to match function signature

        assert np.isclose(result_val1, result_val2)

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param("sigma_eff_1 * sqrt(2*pi)", id="efficiency_normalization"),
            pytest.param(
                "mu_sig_1p2GeV + delta_mu_sys", id="signal_mean_with_systematic"
            ),
            pytest.param(
                "N_bkg_run2_cat1 * eff_trigger_2018",
                id="background_yield_with_efficiency",
            ),
            pytest.param(
                "alpha_JES_NP_1 * sigma_JES_unc", id="jet_energy_scale_uncertainty"
            ),
        ],
    )
    def test_expression_with_underscores_and_numbers(self, expr_str):
        """Test expressions with variable names containing underscores and numbers."""
        # Should parse correctly
        expr = parse_expression(expr_str)
        analysis = analyze_sympy_expr(expr)

        # Should identify all variables correctly
        assert len(analysis["independent_vars"]) >= 1

        # Variable names should contain underscores
        var_names = [str(var) for var in analysis["independent_vars"]]
        assert any("_" in name for name in var_names)

        # Should convert to PyTensor
        variables = [pt.scalar(name) for name in var_names]
        result = sympy_to_pytensor(expr, variables)

        # Should evaluate
        f = function(variables, result)
        test_vals = [1.0] * len(variables)
        output = f(*test_vals)
        assert np.isfinite(output)


class TestSymPyNamespaceClash:
    """Regression tests for variable names that collide with SymPy builtins.

    SymPy's default parsing namespace pre-binds special functions such as
    ``beta``, ``gamma``, and ``zeta``. Without a controlled namespace those
    names resolve to the built-in ``FunctionClass`` objects instead of becoming
    free symbols, so ``1 + beta`` fails with a ``TypeError``. See issue #117.
    """

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("beta", id="beta"),
            pytest.param("gamma", id="gamma"),
            pytest.param("zeta", id="zeta"),
        ],
    )
    def test_builtin_named_variable_is_free_symbol(self, name):
        """A variable named like a SymPy special function parses as a symbol."""
        expr = parse_expression(f"1 + {name}")

        # The colliding name must become a free symbol, not a bound function.
        assert analyze_sympy_expr(expr)["independent_vars"] == {sp.Symbol(name)}
        assert expr.atoms(sp.Function) == set()

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("beta", id="beta"),
            pytest.param("gamma", id="gamma"),
            pytest.param("zeta", id="zeta"),
        ],
    )
    def test_builtin_named_variable_evaluates(self, name):
        """A colliding-name symbol is usable as a PyTensor parameter."""
        expr = parse_expression(f"1 + {name}")
        var = pt.scalar(name)
        result = sympy_to_pytensor(expr, [var])

        f = function([var], result)
        assert np.isclose(f(2.0), 3.0)  # 1 + 2 = 3

    def test_builtin_name_mixed_with_function_call(self):
        """A colliding name coexists with a genuine function call in one expr."""
        # sin(beta) + gamma: sin is a function of beta, gamma is a free symbol.
        expr = parse_expression("sin(beta) + gamma")

        assert expr.free_symbols == {sp.Symbol("beta"), sp.Symbol("gamma")}
        assert len(expr.atoms(sp.Function)) == 1

        beta = pt.scalar("beta")
        gamma = pt.scalar("gamma")
        result = sympy_to_pytensor(expr, [beta, gamma])
        f = function([beta, gamma], result)
        assert np.isclose(f(0.0, 5.0), 5.0)  # sin(0) + 5 = 5

    @pytest.mark.parametrize(
        ("expr_str", "value", "expected"),
        [
            pytest.param("sin(x)", 0.0, 0.0, id="sin"),
            pytest.param("cos(x)", 0.0, 1.0, id="cos"),
            pytest.param("exp(x)", 0.0, 1.0, id="exp"),
            pytest.param("log(x)", 1.0, 0.0, id="log"),
            pytest.param("sqrt(x)", 4.0, 2.0, id="sqrt"),
            pytest.param("erf(x)", 0.0, 0.0, id="erf"),
            pytest.param("abs(x)", -3.0, 3.0, id="abs"),
        ],
    )
    def test_function_calls_still_resolve(self, expr_str, value, expected):
        """The controlled namespace must not symbolize genuine function calls."""
        expr = parse_expression(expr_str)

        # A real function call stays a function, not a free-symbol name.
        assert sp.Symbol(expr_str.split("(")[0]) not in expr.free_symbols

        x = pt.scalar("x")
        result = sympy_to_pytensor(expr, [x])
        f = function([x], result)
        assert np.isclose(f(value), expected, atol=1e-10)


class TestExpressionCodeInjection:
    """Expressions are data: parsing must never reach Python attributes or builtins (#449).

    The grammar has no attribute access, subscripts, strings, keyword arguments
    or starred arguments, and nothing in an expression runs as Python code, so
    each payload fails to parse.
    """

    @pytest.mark.parametrize(
        "payload",
        [
            # the proof of concept of #449: Symbol's globals lead to the real builtins
            "Symbol.__new__.__globals__['__builtins__']['__import__']('os').getpid()*0 + 2*mu",
            "Function.__call__.__globals__['__builtins__']['eval']('1')",
            "Integer.__class__",
            "Symbol('x').__class__.__mro__",
            "().__class__.__bases__[0].__subclasses__()",
            "(lambda: Symbol)().__init__",
            "Function('f')(_x=1)",
            "(Integer(1), Integer(2))",
            "exp(*x)",
            "[x for x in (1, 2)]",
            "__import__('os')",
            "x\n__import__('os')",
            "x * * 2",
            "x / / 2",
            "x > > 2",
            "x < < 2",
            "\uff45\uff58\uff50(x)",
        ],
    )
    def test_payload_fails_to_parse(self, payload):
        """Attribute access, subscripts, strings, keyword and starred arguments,
        operators that Python would join, and non-ASCII names are syntax errors."""
        with pytest.raises(ExpressionParseError, match="Failed to parse expression"):
            parse_expression(payload)

    def test_builtin_name_is_rejected(self):
        """A builtin's name is not a function of the grammar."""
        with pytest.raises(
            ExpressionParseError, match="'__import__' is not a function"
        ):
            parse_expression("__import__(os)")

    def test_injection_is_not_executed(self, monkeypatch):
        """The payload of #449 is rejected before anything in it runs."""
        calls = []
        monkeypatch.setattr("os.getpid", lambda: calls.append("getpid") or 0)
        with pytest.raises(ExpressionParseError):
            parse_expression(
                "Symbol.__new__.__globals__['__builtins__']['__import__']('os').getpid()*0 + 2*mu"
            )
        assert calls == []

    def test_workspace_with_injection_fails_to_load(self):
        """A generic function carrying the payload fails validation instead of running it."""
        spec = {
            "metadata": {"hs3_version": "0.3"},
            "functions": [
                {
                    "name": "mu2",
                    "type": "generic",
                    "expression": "Symbol.__new__.__globals__['__builtins__']['__import__']('os').getpid()*0 + 2*mu",
                }
            ],
        }
        with pytest.raises((ExpressionParseError, ValidationError)):
            Workspace(**spec)

    @pytest.mark.parametrize(
        "expr_str",
        [
            "2*mu",
            "x^2 + exp(-x)/sqrt(y)",
            "min(a, b) + max(a, b)",
            "beta*gamma",
            "1.5e-3*x",
            "-(a - b)/c",
        ],
    )
    def test_valid_expressions_are_unchanged(self, expr_str):
        """The grammar builds the same expression as SymPy's own parser."""
        expected = sp.parse_expr(
            expr_str.replace("^", "**"),
            local_dict={
                **_FUNCTIONS,
                "beta": sp.Symbol("beta"),
                "gamma": sp.Symbol("gamma"),
            },
        )
        expr = parse_expression(expr_str)
        # Each literal is a Dummy named by its text, which SymPy reads as a number.
        literals = {
            literal: sp.sympify(literal.name) for literal in expr.atoms(sp.Dummy)
        }
        assert expr.xreplace(literals) == expected


def _evaluate(expr_str, **values):
    """Parse ``expr_str``, convert it and evaluate it at ``values`` (float64 scalars)."""
    expr = parse_expression(expr_str)
    variables = [pt.dscalar(name) for name in values]
    result = sympy_to_pytensor(expr, variables)
    return function(variables, result, on_unused_input="ignore")(*values.values())


class TestHS3ExpressionGrammar:
    """The HS3 v0.3 generic-expression grammar (spec section 3.1).

    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.1_generic_expressions.md
    """

    @pytest.mark.parametrize(
        ("expr_str", "expected"),
        [
            pytest.param("1234", 1234.0, id="integer"),
            pytest.param("123.4", 123.4, id="float"),
            pytest.param("1.234e2", 123.4, id="float-exponent"),
            pytest.param("1.234E2", 123.4, id="float-Exponent"),
            pytest.param("1.234e-2", 0.01234, id="float-negative-exponent"),
            pytest.param("PI", math.pi, id="PI"),
            pytest.param("EULER", math.e, id="EULER"),
            pytest.param("ifelse(TRUE, 1, 2)", 1.0, id="TRUE"),
            pytest.param("ifelse(FALSE, 1, 2)", 2.0, id="FALSE"),
            pytest.param("2/3", 2.0 / 3.0, id="floating-point-division"),
            pytest.param("7/2", 3.5, id="integer-operands-divide-as-floats"),
            pytest.param("cos(PI)", -1.0, id="function-of-PI"),
            pytest.param("log(EULER)", 1.0, id="function-of-EULER"),
            pytest.param("EULER^2", math.e**2, id="power-of-EULER"),
        ],
    )
    def test_literals_and_constants(self, expr_str, expected):
        """Literals and the reserved constants evaluate to their values in float64."""
        np.testing.assert_allclose(_evaluate(expr_str), expected, rtol=1e-15)

    @pytest.mark.parametrize(
        ("expr_str", "expected"),
        [
            pytest.param("x + y", 5.0, id="addition"),
            pytest.param("x - y", -1.0, id="subtraction"),
            pytest.param("x * y", 6.0, id="multiplication"),
            pytest.param("x / y", 2.0 / 3.0, id="division"),
            pytest.param("x^y", 8.0, id="exponentiation"),
            pytest.param("x+y*x", 8.0, id="no-spaces"),
        ],
    )
    def test_arithmetic(self, expr_str, expected):
        """The five arithmetic operators, with optional spaces."""
        np.testing.assert_allclose(_evaluate(expr_str, x=2.0, y=3.0), expected)

    @pytest.mark.parametrize(
        ("expr_str", "expected"),
        [
            pytest.param("1 + 2*3", 7.0, id="product-before-sum"),
            pytest.param("2*3^2", 18.0, id="power-before-product"),
            pytest.param("-3^2", -9.0, id="power-before-unary-minus"),
            pytest.param("2^3^2", 512.0, id="power-right-associative"),
            pytest.param("2^-1", 0.5, id="unary-minus-in-exponent"),
            pytest.param("8/4/2", 1.0, id="division-left-associative"),
            pytest.param("10-4-3", 3.0, id="subtraction-left-associative"),
            pytest.param("(1 + 2)*3", 9.0, id="brackets"),
            pytest.param(
                "ifelse(1 + 1 == 2, 1, 0)", 1.0, id="arithmetic-before-comparison"
            ),
            pytest.param(
                "ifelse(TRUE || TRUE && FALSE, 1, 0)", 1.0, id="and-before-or"
            ),
            pytest.param("ifelse(!FALSE && FALSE, 1, 0)", 0.0, id="not-before-and"),
            pytest.param("ifelse(!TRUE || TRUE, 1, 0)", 1.0, id="not-before-or"),
            pytest.param(
                "ifelse(1 < 2 && 2 < 1, 1, 0)", 0.0, id="comparison-before-and"
            ),
            pytest.param("ifelse(!(1 > 2), 1, 0)", 1.0, id="not-of-brackets"),
        ],
    )
    def test_precedence_and_associativity(self, expr_str, expected):
        """Operators follow the common precedence and associativity conventions."""
        np.testing.assert_allclose(_evaluate(expr_str), expected)

    @pytest.mark.parametrize(
        ("operator", "truth"),
        [
            pytest.param("==", [True, False, False], id="approximately-equal"),
            pytest.param("===", [True, False, False], id="exactly-equal"),
            pytest.param("!=", [False, True, True], id="not-approximately-equal"),
            pytest.param("!==", [False, True, True], id="not-exactly-equal"),
            pytest.param("<", [False, True, False], id="less-than"),
            pytest.param("<=", [True, True, False], id="less-or-equal"),
            pytest.param(">", [False, False, True], id="greater-than"),
            pytest.param(">=", [True, False, True], id="greater-or-equal"),
        ],
    )
    def test_comparisons(self, operator, truth):
        """Each comparison operator, for x equal to, less than and greater than y."""
        expr_str = f"ifelse(x {operator} y, 1, 0)"
        results = [
            _evaluate(expr_str, x=x, y=y)
            for x, y in [(2.0, 2.0), (1.0, 2.0), (3.0, 2.0)]
        ]
        np.testing.assert_array_equal(results, np.asarray(truth, dtype=float))

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param("==", 1.0, id="approximately-equal"),
            pytest.param("===", 0.0, id="exactly-equal"),
            pytest.param("!=", 0.0, id="not-approximately-equal"),
            pytest.param("!==", 1.0, id="not-exactly-equal"),
        ],
    )
    def test_approximate_and_exact_equality(self, operator, expected):
        """``==`` tolerates a few units in the last place, ``===`` does not.

        In float64, 0.1 + 0.2 is one unit in the last place above 0.3.
        """
        result = _evaluate(f"ifelse(x + y {operator} z, 1, 0)", x=0.1, y=0.2, z=0.3)
        assert result == expected

    @pytest.mark.parametrize(
        ("expr_str", "truth"),
        [
            pytest.param("!(x > 0)", [False, True, False, True], id="not"),
            pytest.param("x > 0 && y > 0", [True, False, False, False], id="and"),
            pytest.param("x > 0 || y > 0", [True, True, True, False], id="or"),
            pytest.param("!!(x > 0)", [True, False, True, False], id="double-not"),
        ],
    )
    def test_logical_operators(self, expr_str, truth):
        """Truth tables of the logical operators."""
        results = [
            _evaluate(f"ifelse({expr_str}, 1, 0)", x=x, y=y)
            for x, y in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]
        ]
        np.testing.assert_array_equal(results, np.asarray(truth, dtype=float))

    @pytest.mark.parametrize(
        ("x", "expected"),
        [
            pytest.param(3.0, 3.0, id="true-branch"),
            pytest.param(-3.0, 3.0, id="false-branch"),
        ],
    )
    def test_ifelse(self, x, expected):
        """``ifelse(c, a, b)`` selects ``a`` where ``c`` holds and ``b`` elsewhere."""
        assert _evaluate("ifelse(x > 0, x, -x)", x=x) == expected

    def test_nested_ifelse(self):
        """``ifelse`` nests in either branch."""
        expr_str = "ifelse(x < 0, -1, ifelse(x > 0, 1, 0))"
        results = [_evaluate(expr_str, x=x) for x in (-2.0, 0.0, 2.0)]
        np.testing.assert_array_equal(results, [-1.0, 0.0, 1.0])

    def test_ifelse_on_vector_input(self):
        """``ifelse`` is elementwise for a ``(N,)`` input, giving an ``(N,)`` output."""
        x = pt.dvector("x")
        result = sympy_to_pytensor(parse_expression("ifelse(x > 0, x^2, 0)"), [x])
        np.testing.assert_allclose(
            function([x], result)(np.array([-2.0, 0.5, 3.0])), [0.0, 0.25, 9.0]
        )

    @pytest.mark.parametrize(
        ("expr_str", "value", "expected"),
        [
            pytest.param("exp(x)", 0.5, math.exp(0.5), id="exp"),
            pytest.param("log(x)", 0.5, math.log(0.5), id="log"),
            pytest.param("sqrt(x)", 0.5, math.sqrt(0.5), id="sqrt"),
            pytest.param("abs(x)", -0.5, 0.5, id="abs"),
            pytest.param("floor(x)", -1.5, -2.0, id="floor"),
            pytest.param("ceil(x)", -1.5, -1.0, id="ceil"),
            pytest.param("pow(x, 3)", 0.5, 0.125, id="pow"),
            pytest.param("min(x, 0.25)", 0.5, 0.25, id="min"),
            pytest.param("max(x,0.25)", 0.5, 0.5, id="max-no-space-after-comma"),
            pytest.param("sin(x)", 0.5, math.sin(0.5), id="sin"),
            pytest.param("cos(x)", 0.5, math.cos(0.5), id="cos"),
            pytest.param("tan(x)", 0.5, math.tan(0.5), id="tan"),
            pytest.param("asin(x)", 0.5, math.asin(0.5), id="asin"),
            pytest.param("acos(x)", 0.5, math.acos(0.5), id="acos"),
            pytest.param("atan(x)", 0.5, math.atan(0.5), id="atan"),
            pytest.param("erf(x)", 0.5, math.erf(0.5), id="erf"),
        ],
    )
    def test_functions(self, expr_str, value, expected):
        """Every function of the grammar, checked against ``math``."""
        np.testing.assert_allclose(_evaluate(expr_str, x=value), expected, rtol=1e-15)

    def test_gaussian_normalization_with_PI(self):
        """The normalized Gaussian written with ``PI`` (#425)."""
        np.testing.assert_allclose(
            _evaluate("exp(-x^2/2)/sqrt(2*PI)", x=0.5),
            math.exp(-0.125) / math.sqrt(2 * math.pi),
            rtol=1e-15,
        )

    @pytest.mark.parametrize(
        ("expr_str", "values", "expected"),
        [
            pytest.param("pi*x", {"pi": 2.0, "x": 3.0}, 6.0, id="pi"),
            pytest.param("E*x", {"E": 2.0, "x": 3.0}, 6.0, id="E"),
            pytest.param("e*x", {"e": 2.0, "x": 3.0}, 6.0, id="e"),
            pytest.param("PI*pi", {"pi": 2.0}, 2.0 * math.pi, id="PI-and-pi"),
            pytest.param("EULER*e", {"e": 2.0}, 2.0 * math.e, id="EULER-and-e"),
            pytest.param("true*x", {"true": 2.0, "x": 3.0}, 6.0, id="true"),
            pytest.param("x < lt", {"x": 1.0, "lt": 2.0}, 1.0, id="lt"),
            pytest.param("True*x", {"True": 2.0, "x": 3.0}, 6.0, id="python-True"),
            pytest.param(
                "x*lambda", {"x": 2.0, "lambda": 3.0}, 6.0, id="python-lambda"
            ),
        ],
    )
    def test_other_names_are_parameters(self, expr_str, values, expected):
        """Only the reserved spellings are constants; other names refer to parameters."""
        np.testing.assert_allclose(_evaluate(expr_str, **values), expected)

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param("x > 0 ? x : -x", id="v0.2-ternary"),
            pytest.param("x**2", id="python-power"),
            pytest.param("x % 2", id="modulo"),
            pytest.param("x // 2", id="floor-division"),
            pytest.param("x & y", id="bitwise-and"),
            pytest.param("x | y", id="bitwise-or"),
            pytest.param("~x", id="bitwise-not"),
            pytest.param("x = 1", id="assignment"),
            pytest.param(".5", id="float-without-integer-part"),
            pytest.param("1.", id="float-without-fraction"),
            pytest.param("0x10", id="hexadecimal"),
            pytest.param("1_000", id="digit-separator"),
            pytest.param("1j", id="imaginary"),
            pytest.param("x.y", id="attribute"),
            pytest.param("x[0]", id="subscript"),
            pytest.param("'a'", id="string"),
            pytest.param("x!", id="factorial"),
            pytest.param("x if y else z", id="python-conditional"),
            pytest.param("x and y", id="python-and"),
            pytest.param("not x", id="python-not"),
            pytest.param("x is y", id="python-is"),
            pytest.param("lambda: 1", id="lambda"),
            pytest.param("(1, 2)", id="tuple"),
            pytest.param("x < y < z", id="chained-comparison"),
            pytest.param("exp (x)", id="space-before-arguments"),
            pytest.param("foo(x)", id="undefined-function"),
            pytest.param("gamma(x)", id="sympy-function"),
            pytest.param("ceiling(x)", id="sympy-spelling-of-ceil"),
            pytest.param("exp", id="function-name-as-symbol"),
            pytest.param("ifelse", id="ifelse-as-symbol"),
            pytest.param("PI(2)", id="constant-called"),
            pytest.param("exp(x, y)", id="too-many-arguments"),
            pytest.param("ifelse(x > 0, 1)", id="too-few-arguments"),
            pytest.param("TRUE + 1", id="arithmetic-on-boolean"),
            pytest.param("\uff58 + 1", id="non-ascii-name"),
        ],
    )
    def test_outside_the_grammar_is_rejected(self, expr_str):
        """Syntax that the grammar does not define fails to parse."""
        with pytest.raises(ExpressionParseError, match="Failed to parse expression"):
            parse_expression(expr_str)

    @pytest.mark.parametrize(
        ("expr_str", "message"),
        [
            pytest.param(
                "x y",
                r"unexpected 'y' at line 1, column 3, expected .*'\+'",
                id="token",
            ),
            pytest.param(
                "x + $",
                r"unexpected '\$' at line 1, column 5, expected .*NUMBER",
                id="character",
            ),
            pytest.param("x +", "unexpected end of expression", id="end"),
            pytest.param(
                "x\n+ $", "unexpected '\\$' at line 2, column 3", id="second-line"
            ),
            pytest.param(
                "foo(x)",
                "'foo' is not a function of the HS3 expression grammar",
                id="call",
            ),
            pytest.param("exp + 1", "'exp' is a function", id="function-name"),
        ],
    )
    def test_parse_error_message(self, expr_str, message):
        """A parse error says where the expression stops matching and why."""
        with pytest.raises(ExpressionParseError, match=message):
            parse_expression(expr_str)

    def test_reserved_names(self):
        """The constants, ``ifelse`` and the functions of spec section 3.1."""
        assert {
            "PI",
            "EULER",
            "TRUE",
            "FALSE",
            "ifelse",
            "exp",
            "log",
            "sqrt",
            "abs",
            "floor",
            "ceil",
            "pow",
            "min",
            "max",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "erf",
        } == RESERVED_NAMES

    @pytest.mark.parametrize(
        "name", sorted(RESERVED_NAMES - {"PI", "EULER", "TRUE", "FALSE"})
    )
    def test_function_name_is_not_a_parameter(self, name):
        """A function of the grammar can only be called, never used as a name."""
        with pytest.raises(ExpressionParseError, match=f"'{name}' is a function"):
            parse_expression(f"1 + {name}")

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param("!x", id="not-of-number"),
            pytest.param("!x > 0", id="not-binds-tighter-than-comparison"),
            pytest.param("x && TRUE", id="and-of-number"),
            pytest.param("x || TRUE", id="or-of-number"),
        ],
    )
    def test_logical_operator_on_number_is_rejected(self, expr_str):
        """The logical operators take booleans, so a number operand fails to convert."""
        with pytest.raises(ExpressionEvaluationError, match="Failed to convert"):
            _evaluate(expr_str, x=1.0)

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param("!x", id="not"),
            pytest.param("x && TRUE", id="and"),
            pytest.param("x || TRUE", id="or"),
        ],
    )
    def test_logical_operator_on_integer_is_rejected(self, expr_str):
        """PyTensor's bitwise ops accept integers; the grammar's logical operators do not."""
        variable = pt.lscalar("x")
        with pytest.raises(
            ExpressionEvaluationError, match="must be boolean, not int64"
        ):
            sympy_to_pytensor(parse_expression(expr_str), [variable])

    @pytest.mark.parametrize(
        ("expr_str", "expected"), [("TRUE", True), ("FALSE", False)]
    )
    def test_boolean_literal_alone_stays_boolean(self, expr_str, expected):
        """A bare ``TRUE`` stays boolean, so a function defined as ``TRUE`` can be a condition."""
        result = sympy_to_pytensor(parse_expression(expr_str), [])
        assert result.dtype == "bool"
        assert result.eval() == expected

    @pytest.mark.parametrize(
        ("expr_str", "expected"),
        [
            pytest.param("ifelse(x > 0, 1, 2)", 1.0, id="comparison"),
            pytest.param("ifelse(TRUE, 1, 2)", 1.0, id="TRUE"),
            pytest.param("ifelse(x > 0 && x < 2, 1, 2)", 1.0, id="logical"),
            pytest.param("ifelse(!(x > 0), 1, 2)", 2.0, id="not"),
        ],
    )
    def test_ifelse_takes_a_boolean_condition(self, expr_str, expected):
        """The condition of ``ifelse`` is a boolean expression."""
        assert _evaluate(expr_str, x=1.0) == expected

    @pytest.mark.parametrize(
        "expr_str",
        [
            pytest.param("ifelse(x, 1, 2)", id="parameter"),
            pytest.param("ifelse(1, 1, 2)", id="literal"),
            pytest.param("ifelse(x - 1, 1, 2)", id="arithmetic"),
        ],
    )
    def test_ifelse_on_number_is_rejected(self, expr_str):
        """Like ``!``, ``&&`` and ``||``, ``ifelse`` rejects a number condition."""
        with pytest.raises(
            ExpressionEvaluationError, match="condition of ifelse must be boolean"
        ):
            _evaluate(expr_str, x=1.0)

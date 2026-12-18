from __future__ import annotations

import ast
import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import pytensor.tensor as pt
import sympy as sp
from pydantic import ConfigDict, Field, PrivateAttr, model_validator
from pytensor.tensor.type import TensorType
from sympy.parsing import sympy_parser
from sympy.parsing.sympy_parser import (
    auto_number,
    auto_symbol,
    factorial_notation,
    lambda_notation,
    repeated_decimals,
)

from pyhs3.exceptions import ExpressionEvaluationError, ExpressionParseError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyhs3.context import Context
    from pyhs3.typing.aliases import TensorVar

_transformations = (
    auto_symbol,
    lambda_notation,
    repeated_decimals,
    auto_number,
    factorial_notation,
)

log = logging.getLogger(__name__)

# Controlled namespace for parse_expr. SymPy's default global namespace binds
# special functions (``beta``, ``gamma``, ``zeta``, ...) as bare names, so a
# variable sharing one of those names resolves to the function instead of a free
# symbol (issue #117). Restricting the namespace to the constructors the
# transformations emit lets ``auto_symbol`` turn every free name into a Symbol.
# ``Function`` must be present because ``auto_symbol`` emits ``Function('name')``
# for a name followed by ``(``, keeping genuine calls like ``sin(x)`` working.
_global_dict = {
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Function": sp.Function,
}


def analyze_sympy_expr(sympy_expr: sp.Expr) -> dict[str, Any]:
    """
    Analyzes a SymPy expression and logs its independent variables,
    dependent variables, and structure for debugging.

    Args:
        sympy_expr: The SymPy expression to analyze.

    Returns:
        The analysis, keyed by ``'expression'`` (the original expression),
        ``'independent_vars'`` (the set of independent variables, as symbols)
        and ``'dependent_vars'`` (the set of dependent variables, as
        functions).
    """
    # Independent variables (symbols in the expression)
    independent_vars = sympy_expr.free_symbols

    # Dependent variables (functions of symbols)
    dependent_vars = sympy_expr.atoms(sp.Function)

    # Log information for debugging
    log.debug("Expression: %s", sympy_expr)
    log.debug("Independent Variables: %s", independent_vars)
    log.debug("Dependent Variables: %s", dependent_vars)
    if log.isEnabledFor(logging.DEBUG):
        log.debug("Expression Structure:\n%s", sp.pretty(sympy_expr))

    return {
        "expression": sympy_expr,
        "independent_vars": independent_vars,
        "dependent_vars": dependent_vars,
    }


def parse_expression(expr_str: str) -> sp.Expr:
    """
    Parse a mathematical expression string into a SymPy expression.

    Args:
        expr_str: The mathematical expression as a string.

    Returns:
        SymPy expression object.

    Raises:
        ExpressionParseError: If the expression cannot be parsed.
    """

    try:
        return _parse_expr_cached(expr_str)
    except Exception as exc:
        msg = f"Failed to parse expression '{expr_str}': {exc}"
        raise ExpressionParseError(msg) from exc


def _float64_literals(func: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``func`` so each numeric literal argument becomes a float64 constant.

    PyTensor infers int8 or float32 for a number those represent exactly (``2``,
    ``1.5``), so ``sqrt(2)`` would otherwise evaluate in float32.
    """

    def wrapped(*args: Any) -> Any:
        return func(
            *(
                arg
                if isinstance(arg, pt.variable.TensorVariable)
                else pt.constant(arg, dtype="float64")
                for arg in args
            )
        )

    return wrapped


def sympy_to_pytensor(
    sympy_expr: sp.Expr,
    variables: list[pt.variable.TensorVariable[TensorType, Any]],
) -> pt.variable.TensorVariable[TensorType, Any]:
    """
    Converts a SymPy expression into a PyTensor computational graph using lambdify.

    Args:
        sympy_expr: The SymPy expression object.
        variables: List of PyTensor variables.

    Returns:
        PyTensor expression.

    Raises:
        ExpressionEvaluationError: If the expression cannot be converted or contains unsupported operations.
    """
    try:
        # Define the mapping for SymPy functions to PyTensor functions (using pt.math)
        custom_modules = {
            "sin": pt.math.sin,
            "cos": pt.math.cos,
            "tan": pt.math.tan,
            "exp": pt.math.exp,
            "log": pt.math.log,
            "sqrt": pt.math.sqrt,
            "abs": pt.math.abs,
            "erf": pt.math.erf,
            "min": pt.math.minimum,
            "max": pt.math.maximum,
        }

        # Convert variable names to SymPy symbols
        sympy_vars = {var.name: sp.Symbol(var.name) for var in variables}

        # Log the expression for debugging
        analyze_sympy_expr(sympy_expr)

        # Convert SymPy expression to a PyTensor-compatible function
        pytensor_func = sp.lambdify(
            list(sympy_vars.values()),
            sympy_expr,
            modules={
                name: _float64_literals(func) for name, func in custom_modules.items()
            },
        )

        # Apply the function to PyTensor variables
        result = pytensor_func(*variables)

        # Handle case where result is a constant (not a PyTensor variable);
        # float64 explicitly, since PyTensor infers float32 or int8 for a
        # number those represent exactly (1.5, 3)
        if not isinstance(result, pt.variable.TensorVariable):
            result = pt.constant(result, dtype="float64")

        return cast(pt.variable.TensorVariable[TensorType, Any], result)

    except Exception as exc:
        msg = f"Failed to convert expression to PyTensor: {sympy_expr}. {exc}"
        raise ExpressionEvaluationError(msg) from exc


# Syntax-tree nodes allowed in the Python code that SymPy generates from an
# expression before evaluating it. SymPy's parser ends in ``eval``, so the
# transformed code is checked first: arithmetic, comparisons, calls and
# literals pass, while attribute access, subscripts, comprehensions and the
# like, through which an expression could reach Python internals (#449), do not.
_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.keyword,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


def _check_transformed_code(code: str, expr_str: str) -> ast.Expression:
    """Parse the transformed code and reject anything beyond the allowed nodes.

    Returns:
        The checked syntax tree, so that it is compiled without parsing again.

    Raises:
        ExpressionParseError: If the code contains a disallowed construct or a
            name starting with an underscore.
    """
    tree = ast.parse(code, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            msg = f"'{type(node).__name__}' is not allowed in expression '{expr_str}'"
            raise ExpressionParseError(msg)
        name = node.id if isinstance(node, ast.Name) else getattr(node, "arg", None)
        if isinstance(name, str) and name.startswith("_"):
            msg = f"name '{name}' is not allowed in expression '{expr_str}'"
            raise ExpressionParseError(msg)
    return tree


@lru_cache(maxsize=2048)
def _parse_expr_cached(expr_str: str) -> sp.Expr:
    # The two steps of sympy_parser.parse_expr, with a check in between; results
    # are cached to avoid repeated work. Each evaluation gets a fresh namespace
    # with no builtins, so ``eval`` cannot add them to ``_global_dict``.
    code = sympy_parser.stringify_expr(expr_str, {}, _global_dict, _transformations)
    tree = _check_transformed_code(code, expr_str)
    namespace: dict[str, Any] = {"__builtins__": {}, **_global_dict}
    return cast(
        sp.Expr,
        sympy_parser.eval_expr(compile(tree, "<expression>", "eval"), {}, namespace),
    )


class GenericExpressionMixin:
    """
    Mixin for pydantic models that evaluate a user-supplied math expression string.

    Inherit this mixin **before** the pydantic ``BaseModel`` (or subclass such as
    :class:`~pyhs3.base.Evaluable`) in the MRO, e.g.::

        class MyDist(GenericExpressionMixin, Distribution): ...

    The mixin automatically provides:

    - ``model_config`` — allows ``sp.Expr`` private attributes and alias-based
      serialisation.
    - ``expression_str`` — the raw expression string, aliased to ``"expression"``
      in serialised form.
    - ``setup_expression`` — a ``@model_validator(mode="after")`` that parses and
      analyses the expression at construction time.

    Subclasses do **not** need to redeclare any of these.

    Attributes:
        model_config: Pydantic config that permits ``sp.Expr`` private attrs.
        expression_str: The raw mathematical expression string (aliased to
            ``"expression"`` in serialised form).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, serialize_by_alias=True)

    expression_str: str = Field(alias="expression", repr=False)
    _sympy_expr: sp.Expr = PrivateAttr(default=None)

    @model_validator(mode="after")
    def setup_expression(self) -> GenericExpressionMixin:
        """Parse and analyze the expression during initialization."""
        self._sympy_expr = parse_expression(self.expression_str)

        analysis = analyze_sympy_expr(self._sympy_expr)
        independent_vars = [str(symbol) for symbol in analysis["independent_vars"]]

        # _parameters is provided by Evaluable (for distributions/functions)
        self._parameters = {var: var for var in independent_vars}
        return self

    def _eval_expression(self, context: Context) -> TensorVar:
        """Evaluate the parsed expression using variables from *context*."""
        variables = [context[name] for name in self._parameters.values()]
        return cast("TensorVar", sympy_to_pytensor(self._sympy_expr, variables))

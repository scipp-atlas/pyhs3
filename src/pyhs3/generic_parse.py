"""
Parsing of HS3 generic expressions.

The ``expression`` of a ``generic`` function or ``generic_dist`` distribution
follows the :external+hs3:ref:`generic expression <hs3.sec:generic_expression>`
grammar of HS3 v0.3 (spec section 3.1):

- literals: integers (``1234``), floats (``123.4``, ``1.234e2``,
  ``1.234E2``), ``TRUE`` and ``FALSE``;
- the constants ``PI`` and ``EULER``;
- arithmetic ``+ - * /`` and ``^`` for exponentiation, where ``/`` is
  floating-point division and ``^`` is right-associative;
- comparisons ``==`` and ``!=`` (to within four units in the last place),
  ``===`` and ``!==`` (exact), and ``< <= > >=``;
- the logical operators ``!``, ``&&`` and ``||``, which take booleans;
- ``ifelse(condition, result_if_true, result_if_false)``, whose condition is
  a boolean;
- the functions ``exp``, ``log``, ``sqrt``, ``abs``, ``floor``, ``ceil``,
  ``pow``, ``min``, ``max``, ``sin``, ``cos``, ``tan``, ``asin``, ``acos``,
  ``atan`` and ``erf``, with no space between the name and ``(``.

Any other name refers to a parameter or function of the workspace, so ``pi``
and ``e`` are parameters, not constants. Anything outside the grammar fails
to parse with :class:`~pyhs3.exceptions.ExpressionParseError`, including the
Python spellings ``**`` and ``x if c else y`` and the v0.2 ternary ``c ? x : y``.
A comparison chain such as ``a < b < c`` also fails to parse; write
``a < b && b < c``.

>>> from pyhs3.generic_parse import parse_expression
>>> parse_expression("ifelse(x > 0, x^2, 0)")
ifelse(gt(x, 0), x**2, 0)
"""

from __future__ import annotations

import ast
import keyword
import logging
import math
import re
from functools import lru_cache, reduce
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytensor.tensor as pt
import sympy as sp
from pydantic import ConfigDict, Field, PrivateAttr, model_validator
from pytensor.tensor.type import TensorType
from sympy.parsing import sympy_parser
from sympy.parsing.sympy_parser import auto_number, auto_symbol

from pyhs3.exceptions import ExpressionEvaluationError, ExpressionParseError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyhs3.context import Context
    from pyhs3.typing.aliases import TensorVar

_transformations = (auto_symbol, auto_number)

log = logging.getLogger(__name__)

# Controlled namespace for parse_expr. SymPy's default global namespace binds
# special functions (``beta``, ``gamma``, ``zeta``, ...) as bare names, so a
# variable sharing one of those names resolves to the function instead of a free
# symbol (issue #117). Restricting the namespace to the constructors the
# transformations emit, plus the constants and functions of the HS3 grammar
# (spec section 3.1), lets ``auto_symbol`` turn every other name into a Symbol.
# https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.1_generic_expressions.md
#
# The grammar's functions are SymPy functions that stay unevaluated, so that
# ``sympy_to_pytensor`` maps each to PyTensor by name. A fixed arity makes a call
# with the wrong number of arguments fail to parse.
_FUNCTIONS = {
    name: sp.Function(name, nargs=nargs)
    for name, nargs in {
        "exp": 1,
        "log": 1,
        "sqrt": 1,
        "abs": 1,
        "floor": 1,
        "ceil": 1,
        "pow": 2,
        "min": 2,
        "max": 2,
        "sin": 1,
        "cos": 1,
        "tan": 1,
        "asin": 1,
        "acos": 1,
        "atan": 1,
        "erf": 1,
        "ifelse": 3,
    }.items()
}
_global_dict = {
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "PI": sp.pi,
    "EULER": sp.E,
    "TRUE": sp.true,
    "FALSE": sp.false,
    **_FUNCTIONS,
}

# Tokens of the grammar: numbers in the formats 1234, 123.4, 1.234e2 and
# 1.234E2, names, and operators. A name directly followed by ``(`` is a call;
# the spec forbids a space between a function name and its arguments. SymPy
# joins adjacent operator tokens, so ``x * * 2`` would reach Python as the
# power ``x ** 2``; the pairs that join into a Python operator are a token of
# their own, which the grammar does not allow.
_TOKEN = re.compile(
    r"(?P<space>\s+)"
    r"|(?P<number>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    r"|(?P<call>[A-Za-z_][A-Za-z0-9_]*)(?=\()"
    r"|(?P<spaced_call>[A-Za-z_][A-Za-z0-9_]*)(?=\s+\()"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<python_operator>\*\s*\*|/\s*/|<\s*<|>\s*>)"
    r"|(?P<operator>===|!==|==|!=|<=|>=|&&|\|\||[-+*/^(),<>!])"
)

# Grammar operators spelled differently in Python, each by a Python operator
# with its precedence and associativity: ``**`` is right-associative and binds
# tighter than a unary minus on its left, ``~`` is unary like ``!``, ``and``
# binds tighter than ``or``, and comparisons bind tighter than both. ``is`` and
# ``is not`` only stand in for ``===`` and ``!==``, see ``_OPERATORS``.
_PYTHON_SPELLING = {
    "^": "**",
    "===": "is",
    "!==": "is not",
    "&&": "and",
    "||": "or",
    "!": "~",
}

# The comparison and logical operators, and the function that replaces each in
# the syntax tree before SymPy evaluates it. As Python operators they would not
# survive: Python evaluates ``==`` and ``and`` on SymPy objects to a bool at
# parse time and has no approximate equality, and ``lambdify`` prints SymPy's
# relations and logic as Python operators that PyTensor does not overload. A
# named function stays unevaluated and maps to its PyTensor op by name.
_OPERATORS: dict[type[ast.AST], str] = {
    ast.And: "and_",
    ast.Or: "or_",
    ast.Invert: "invert",
    ast.Eq: "isclose",
    ast.NotEq: "notclose",
    ast.Is: "eq",
    ast.IsNot: "neq",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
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
    ``1.5``), so ``sqrt(2)`` would otherwise evaluate in float32. The boolean
    literals ``TRUE`` and ``FALSE`` become bool constants instead, so that the
    logical operators accept them.
    """

    def wrapped(*args: Any) -> Any:
        return func(
            *(
                arg
                if isinstance(arg, pt.variable.TensorVariable)
                else pt.constant(
                    arg, dtype="bool" if isinstance(arg, bool) else "float64"
                )
                for arg in args
            )
        )

    return wrapped


def _isclose(a: Any, b: Any) -> Any:
    """Approximate equality, the grammar's ``==``.

    Spec section 3.1 asks ``==`` to compare to within a small multiple of the
    unit of least precision; this takes four float64 units of ``b``,
    ``|a - b| <= 4 eps |b|``.
    """
    return pt.math.isclose(a, b, rtol=4 * np.finfo(np.float64).eps, atol=0.0)  # type: ignore[no-untyped-call]


def _ifelse(condition: Any, if_true: Any, if_false: Any) -> Any:
    """The grammar's ``ifelse``, elementwise and evaluating both branches.

    The condition must be boolean, as the operands of ``!``, ``&&`` and ``||``
    are; PyTensor's ``switch`` alone would take a nonzero number as true.

    Raises:
        TypeError: If the condition is not boolean.
    """
    if condition.dtype != "bool":
        msg = f"the condition of ifelse must be boolean, not {condition.dtype}"
        raise TypeError(msg)
    return pt.switch(condition, if_true, if_false)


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
            "floor": pt.math.floor,
            "ceil": pt.math.ceil,
            "pow": pt.math.pow,
            "asin": pt.math.arcsin,
            "acos": pt.math.arccos,
            "atan": pt.math.arctan,
            "ifelse": _ifelse,
            "and_": pt.math.and_,
            "or_": pt.math.or_,
            "invert": pt.math.invert,
            "isclose": _isclose,
            "notclose": lambda a, b: pt.math.invert(_isclose(a, b)),
            "eq": pt.math.eq,
            "neq": pt.math.neq,
            "lt": pt.math.lt,
            "le": pt.math.le,
            "gt": pt.math.gt,
            "ge": pt.math.ge,
        }

        # Convert variable names to SymPy symbols
        sympy_vars = {var.name: sp.Symbol(var.name) for var in variables}
        # lambdify binds each symbol of the expression by its name in the
        # namespace of the generated code, where a parameter named like a
        # function or constant there (``lt``, ``pi``) would shadow it; a Dummy
        # stands in for each symbol so that no name clashes.
        dummies = {symbol: sp.Dummy(name) for name, symbol in sympy_vars.items()}

        # Log the expression for debugging
        analyze_sympy_expr(sympy_expr)

        # Convert SymPy expression to a PyTensor-compatible function. SymPy
        # prints its constants pi and E as ``pi`` and ``e``.
        pytensor_func = sp.lambdify(
            list(dummies.values()),
            sympy_expr.xreplace(dummies),
            modules={
                "pi": math.pi,
                "e": math.e,
                **{
                    name: _float64_literals(func)
                    for name, func in custom_modules.items()
                },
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


def _to_python(expr_str: str) -> str:
    """Check ``expr_str`` token by token against the grammar and spell it in Python.

    Returns:
        The expression in Python syntax, with the tokens separated by spaces.

    Raises:
        ExpressionParseError: If a token is not part of the grammar: a character
            outside it, a pair of operators that Python joins into one, a call
            to a function it does not define, a space between a function name
            and its arguments, or a function name or Python keyword used as a
            name.
    """
    python_tokens = []
    position = 0
    while position < len(expr_str):
        match = _TOKEN.match(expr_str, position)
        if match is None:
            msg = f"'{expr_str[position]}' is not allowed"
            raise ExpressionParseError(msg)
        token = match.group()
        if match.lastgroup == "python_operator":
            msg = f"'{token}' is not an operator of the HS3 expression grammar"
            raise ExpressionParseError(msg)
        if match.lastgroup == "spaced_call":
            msg = f"a space between the function name '{token}' and '(' is not allowed"
            raise ExpressionParseError(msg)
        if match.lastgroup == "call" and token not in _FUNCTIONS:
            msg = f"'{token}' is not a function of the HS3 expression grammar"
            raise ExpressionParseError(msg)
        if match.lastgroup == "name" and (
            token in _FUNCTIONS or keyword.iskeyword(token)
        ):
            msg = f"name '{token}' is not allowed"
            raise ExpressionParseError(msg)
        if match.lastgroup != "space":
            python_tokens.append(_PYTHON_SPELLING.get(token, token))
        position = match.end()
    return " ".join(python_tokens)


class _GrammarOperators(ast.NodeTransformer):
    """Replace each Python operator in ``_OPERATORS`` with a call to its function."""

    @staticmethod
    def _call(op: ast.AST, *args: ast.expr) -> ast.Call:
        return ast.Call(
            func=ast.Name(id=_OPERATORS[type(op)], ctx=ast.Load()),
            args=list(args),
            keywords=[],
        )

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        """``a && b && c`` is one node with three values; fold it from the left."""
        self.generic_visit(node)
        return reduce(lambda left, right: self._call(node.op, left, right), node.values)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.expr:
        """Replace ``~``, the Python spelling of ``!``; keep unary plus and minus."""
        self.generic_visit(node)
        if isinstance(node.op, ast.Invert):
            return self._call(node.op, node.operand)
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        """Replace a comparison; reject a chain, which C and Python read differently."""
        self.generic_visit(node)
        if len(node.ops) > 1:
            msg = "chained comparisons such as 'a < b < c' are not allowed"
            raise ExpressionParseError(msg)
        return self._call(node.ops[0], node.left, node.comparators[0])


@lru_cache(maxsize=2048)
def _parse_expr_cached(expr_str: str) -> sp.Expr:
    # The two steps of sympy_parser.parse_expr, with a check in between; results
    # are cached to avoid repeated work. Each evaluation gets a fresh namespace
    # with no builtins, so ``eval`` cannot add them to ``_global_dict``.
    code = sympy_parser.stringify_expr(
        _to_python(expr_str), {}, _global_dict, _transformations
    )
    tree = _check_transformed_code(code, expr_str)
    tree = ast.fix_missing_locations(_GrammarOperators().visit(tree))
    namespace: dict[str, Any] = {
        "__builtins__": {},
        **_global_dict,
        **{name: sp.Function(name) for name in _OPERATORS.values()},
    }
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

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

The grammar is ``generic_expression.lark``, next to this module. Any other
name refers to a parameter or function of the workspace, so ``pi`` and ``e``
are parameters, not constants. Anything outside the grammar fails
to parse with :class:`~pyhs3.exceptions.ExpressionParseError`, including the
Python spellings ``**`` and ``x if c else y`` and the v0.2 ternary ``c ? x : y``.
A comparison chain such as ``a < b < c`` also fails to parse; write
``a < b && b < c``.

Each numeric literal parses to a SymPy ``Dummy`` named by its text, which
SymPy prints with a leading ``_``. :func:`sympy_to_pytensor` evaluates it as
the nearest float64, so that arithmetic on literals happens in float64, as
in ROOT, and not in SymPy.

>>> from pyhs3.generic_parse import parse_expression
>>> parse_expression("ifelse(x > 0, x^2, 0)")
ifelse(gt(x, _0), x**_2, _0)
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytensor.tensor as pt
import sympy as sp
from lark import Lark, Token, Transformer, UnexpectedCharacters, UnexpectedToken, v_args
from lark.lexer import PatternStr
from pydantic import ConfigDict, Field, PrivateAttr, model_validator
from pytensor.tensor.type import TensorType

from pyhs3.exceptions import ExpressionEvaluationError, ExpressionParseError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyhs3.context import Context
    from pyhs3.typing.aliases import TensorVar

log = logging.getLogger(__name__)

# The constants and functions of the HS3 grammar (spec section 3.1); every
# other name is a free symbol.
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
_CONSTANTS = {"PI": sp.pi, "EULER": sp.E, "TRUE": sp.true, "FALSE": sp.false}

#: The names the grammar defines for itself, which are its constants,
#: ``ifelse`` and its functions. An expression cannot refer to an object of
#: the same name, so HS3 v0.3 forbids them as names of parameters, variables,
#: functions and distributions (spec sections 1, "Identifiers", and 3.1).
RESERVED_NAMES = frozenset(_FUNCTIONS) | frozenset(_CONSTANTS)

# The comparison and logical operators, each an unevaluated SymPy function named
# by the alias of its rule in the grammar. As SymPy relations and logic they
# would not survive: SymPy has no approximate equality, and ``lambdify`` prints
# relations and logic as Python operators that PyTensor does not overload. A
# named function maps to its PyTensor op by name.
_OPERATORS = {
    name: sp.Function(name)
    for name in (
        "or_",
        "and_",
        "invert",
        "isclose",
        "notclose",
        "eq",
        "neq",
        "lt",
        "le",
        "gt",
        "ge",
    )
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
    # Independent variables (symbols in the expression); a Dummy is a literal
    independent_vars = {
        symbol for symbol in sympy_expr.free_symbols if not isinstance(symbol, sp.Dummy)
    }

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
    except (UnexpectedCharacters, UnexpectedToken) as exc:
        msg = f"Failed to parse expression '{expr_str}': {_syntax_error(exc)}"
        raise ExpressionParseError(msg) from exc
    except Exception as exc:
        msg = f"Failed to parse expression '{expr_str}': {exc}"
        raise ExpressionParseError(msg) from exc


def _float64_literals(func: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``func`` so each numeric literal argument becomes a float64 constant.

    PyTensor infers int8 or float32 for a number those represent exactly (``2``,
    ``1.5``), so a number SymPy computes itself, such as the ``0`` of
    ``sqrt(x - x)``, would otherwise evaluate in a narrower type. The boolean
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
    return pt.math.isclose(a, b, rtol=4 * np.finfo(np.float64).eps, atol=0.0)


def _require_boolean(what: str, *operands: Any) -> None:
    """Require every operand to be a boolean tensor.

    PyTensor's ``switch`` takes a nonzero number as true, and its ``and_``,
    ``or_`` and ``invert`` are bitwise, so they accept integers too; the
    grammar's ``ifelse``, ``&&``, ``||`` and ``!`` take booleans only.

    Raises:
        TypeError: If an operand is not boolean.
    """
    for operand in operands:
        if operand.dtype != "bool":
            msg = f"{what} must be boolean, not {operand.dtype}"
            raise TypeError(msg)


def _ifelse(condition: Any, if_true: Any, if_false: Any) -> Any:
    """The grammar's ``ifelse``, elementwise and evaluating both branches."""
    _require_boolean("the condition of ifelse", condition)
    return pt.switch(condition, if_true, if_false)


def _logical(symbol: str, op: Callable[..., Any]) -> Callable[..., Any]:
    """The grammar's logical operator ``symbol``, as PyTensor's ``op`` on booleans."""

    def apply(*operands: Any) -> Any:
        _require_boolean(f"the operands of {symbol}", *operands)
        return op(*operands)

    return apply


@lru_cache(maxsize=2048)
def _lambdify(
    sympy_expr: sp.Expr, variable_names: tuple[str, ...]
) -> tuple[Callable[..., Any], tuple[sp.Dummy, ...]]:
    """Generate the function that builds the PyTensor graph of ``sympy_expr``.

    Cached, since ``sp.lambdify`` generates and executes code on each call,
    and the function depends only on the expression and the names of the
    variables it binds by position, not on the PyTensor variables passed to it.

    Args:
        sympy_expr: The SymPy expression object.
        variable_names: Names of the PyTensor variables, in the order the
            function takes them.

    Returns:
        The function, taking the variables and then a float64 constant for
        each literal, and the literals in that order.
    """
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
        "and_": _logical("&&", pt.math.and_),
        "or_": _logical("||", pt.math.or_),
        "invert": _logical("!", pt.math.invert),
        "isclose": _isclose,
        "notclose": lambda a, b: pt.math.invert(_isclose(a, b)),
        "eq": pt.math.eq,
        "neq": pt.math.neq,
        "lt": pt.math.lt,
        "le": pt.math.le,
        "gt": pt.math.gt,
        "ge": pt.math.ge,
    }

    # The literals in the order they were parsed, which is their order
    # in the expression text.
    literals = tuple(
        sorted(sympy_expr.atoms(sp.Dummy), key=lambda literal: literal.dummy_index)
    )
    # lambdify binds each symbol of the expression by its name in the
    # namespace of the generated code, where a parameter named like a
    # function or constant there (``lt``, ``pi``) would shadow it; a symbol
    # named by its position stands in for each parameter and literal so
    # that no name clashes. Not a Dummy: lambdify names a Dummy by SymPy's
    # global count of Dummies and orders the terms of a sum by name, so
    # the order of the float64 operations would depend on how many
    # Dummies SymPy made before.
    arguments = {
        symbol: sp.Symbol(f"_{position}")
        for position, symbol in enumerate(
            [*(sp.Symbol(name) for name in variable_names), *literals]
        )
    }

    # Convert SymPy expression to a PyTensor-compatible function. SymPy
    # prints its constants pi and E as ``pi`` and ``e``.
    pytensor_func = sp.lambdify(
        list(arguments.values()),
        sympy_expr.xreplace(arguments),
        modules={
            "pi": math.pi,
            "e": math.e,
            **{name: _float64_literals(func) for name, func in custom_modules.items()},
        },
    )

    return pytensor_func, literals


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
        # Log the expression for debugging
        analyze_sympy_expr(sympy_expr)

        pytensor_func, literals = _lambdify(
            sympy_expr, tuple(var.name for var in variables)
        )

        # Apply the function to PyTensor variables
        result = pytensor_func(
            *variables,
            *(
                pt.constant(float(literal.name), dtype="float64")
                for literal in literals
            ),
        )

        # Handle case where result is a constant (not a PyTensor variable);
        # float64 explicitly, since PyTensor infers float32 or int8 for a
        # number those represent exactly (1.5, 3). A bare TRUE or FALSE stays
        # boolean, so that a function defined by it can be a condition.
        if not isinstance(result, pt.variable.TensorVariable):
            result = pt.constant(
                result, dtype="bool" if isinstance(result, bool) else "float64"
            )

        return cast(pt.variable.TensorVariable[TensorType, Any], result)

    except Exception as exc:
        msg = f"Failed to convert expression to PyTensor: {sympy_expr}. {exc}"
        raise ExpressionEvaluationError(msg) from exc


@v_args(inline=True)
class _ToSymPy(Transformer[Token, sp.Basic]):
    """Build the SymPy expression of each rule of ``generic_expression.lark``."""

    def number(self, token: Token) -> sp.Basic:
        # A literal is a Dummy named by its text, which ``sympy_to_pytensor``
        # binds to the nearest float64. As a SymPy number it would be folded
        # with other literals in SymPy's arithmetic and printed by ``lambdify``
        # with 15 digits, which can both give a value other than float64
        # arithmetic gives.
        return sp.Dummy(token)

    def name(self, token: Token) -> sp.Basic:
        if token in _FUNCTIONS:
            msg = f"'{token}' is a function and needs its arguments"
            raise ExpressionParseError(msg)
        return _CONSTANTS.get(token, sp.Symbol(token))

    def call(self, token: Token, *args: sp.Basic) -> sp.Basic:
        name = token[:-1]  # the token ends in "("
        if name not in _FUNCTIONS:
            msg = f"'{name}' is not a function of the HS3 expression grammar"
            raise ExpressionParseError(msg)
        return _FUNCTIONS[name](*args)  # ty: ignore[not-callable]

    def add(self, a: sp.Basic, b: sp.Basic) -> sp.Basic:
        return a + b  # ty: ignore[unsupported-operator]

    def sub(self, a: sp.Basic, b: sp.Basic) -> sp.Basic:
        return a - b  # ty: ignore[unsupported-operator]

    def mul(self, a: sp.Basic, b: sp.Basic) -> sp.Basic:
        return a * b  # ty: ignore[unsupported-operator]

    def div(self, a: sp.Basic, b: sp.Basic) -> sp.Basic:
        return a / b  # ty: ignore[unsupported-operator]

    def neg(self, a: sp.Basic) -> sp.Basic:
        return -a  # ty: ignore[unsupported-operator]

    def pow(self, a: sp.Basic, b: sp.Basic) -> sp.Basic:
        return a**b  # ty: ignore[unsupported-operator]

    def __default__(self, data: str, children: list[Any], meta: Any) -> Any:
        """Build a comparison or logical operator; Lark's own helper rules pass through."""
        if data in _OPERATORS:
            return _OPERATORS[data](*children)  # ty: ignore[not-callable]
        return super().__default__(data, children, meta)


# LALR, since the grammar has no conflicts; the transformer runs while parsing,
# so no parse tree is built.
_PARSER = Lark.open(
    "generic_expression.lark",
    rel_to=__file__,
    start="expression",
    parser="lalr",
    transformer=_ToSymPy(),
)


def _syntax_error(exc: UnexpectedCharacters | UnexpectedToken) -> str:
    """Say where the expression stops matching the grammar and what could follow."""
    where = f"at line {exc.line}, column {exc.column}"
    if isinstance(exc, UnexpectedCharacters):
        problem, expected = f"unexpected '{exc.char}' {where}", exc.allowed
    elif exc.token.type == "$END":
        problem, expected = "unexpected end of expression", exc.expected
    else:
        problem, expected = f"unexpected '{exc.token}' {where}", exc.expected
    return f"{problem}, expected one of {', '.join(sorted(map(_describe, expected)))}"


def _describe(terminal: str) -> str:
    """An operator as written, a name or number by the name of its terminal."""
    if terminal == "$END":
        return "the end"
    pattern = _PARSER.get_terminal(terminal).pattern
    return f"'{pattern.value}'" if isinstance(pattern, PatternStr) else terminal


@lru_cache(maxsize=2048)
def _parse_expr_cached(expr_str: str) -> sp.Expr:
    return cast(sp.Expr, _PARSER.parse(expr_str))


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
    _sympy_expr: sp.Expr = PrivateAttr(default=None)  # ty: ignore[invalid-assignment]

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

"""
Mathematical Distribution implementations.

Provides classes for handling mathematical distributions defined by
mathematical formulas, polynomials, and custom expressions. These distributions
allow for flexible modeling using symbolic mathematical expressions.
"""

from __future__ import annotations

import logging
from typing import Literal, cast

import pytensor.tensor as pt
from pydantic import (
    Field,
)

from pyhs3.context import Context
from pyhs3.distributions.core import Distribution
from pyhs3.generic_parse import GenericExpressionMixin
from pyhs3.typing.aliases import TensorVar

log = logging.getLogger(__name__)


class GenericDist(GenericExpressionMixin, Distribution):
    """
    Generic distribution implementation.

    Evaluates a custom mathematical expression, written in the HS3 generic
    expression grammar (see :mod:`pyhs3.generic_parse`), as a PyTensor
    computation graph.

    Parameters:
        name: Name of the distribution
        expression: Mathematical expression string to be evaluated

    Examples:
        Create a quadratic distribution:

        >>> dist = GenericDist(name="quadratic", expression="x^2 + 2*x + 1")

        Create a custom exponential with oscillation:

        >>> dist = GenericDist(name="exp_cos", expression="exp(-x^2/2) * cos(y)")

        Create a complex mathematical function:

        >>> dist = GenericDist(name="complex", expression="sin(x) + log(abs(y) + 1)")

    Log-space drop-down:
        This distribution implements the probability-space :meth:`likelihood`
        as its primary form and inherits the base class's logarithmic
        fallback (``log_likelihood = pt.log(likelihood)``). The expression is
        an arbitrary user-supplied string with no general analytic log form,
        so there is no closed-form ``log_likelihood`` to author here.
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.generic-distribution"

    type: Literal["generic_dist"] = Field(default="generic_dist", repr=False)

    def likelihood(self, context: Context) -> TensorVar:
        """
        Evaluate the generic distribution using expression parsing.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            PyTensor expression representing the parsed mathematical expression

        Raises:
            ValueError: If the expression cannot be parsed or contains undefined variables
        """
        return self._eval_expression(context)


def polynomial(x: TensorVar, coefficients: list[TensorVar]) -> TensorVar:
    r"""
    Build the polynomial :math:`\sum_{i=0}^n a_i x^i` of ``x``.

    Shared by :class:`PolynomialDist` and
    :class:`~pyhs3.functions.standard.PolynomialFunction`, which differ only in
    whether the result is normalized.

    Args:
        x: The variable, of any shape; the scalar coefficients broadcast over it.
        coefficients: The coefficients :math:`a_0, a_1, \ldots`, from :math:`a_0`.

    Returns:
        TensorVar: The polynomial, with the shape of ``x``.
    """
    # Build polynomial: sum(a_i * x^i)
    result = pt.constant(0.0)
    for i, coef in enumerate(coefficients):
        result = result + coef if i == 0 else result + coef * x**i  # a_i * x^i

    return cast(TensorVar, result)


class PolynomialDist(Distribution):
    r"""
    Polynomial probability distribution.

    Implements a polynomial probability density function as defined in ROOT's
    RooPolynomial and the HS3 specification:

    .. math::

        f(x; a_0, a_1, a_2, ...) = \frac{1}{\mathcal{M}} \sum_{i=0}^n a_i x^i = a_0 + a_1 x + a_2 x^2 + ...

    Parameters:
        x (str): Input variable name.
        coefficients (list[str | float]): Coefficients :math:`a_0, a_1, \ldots`,
            each a parameter name or a number.

    Note:
        The degree of the polynomial is determined by the length of the coefficients array.
        ROOT uses a lowestOrder parameter to handle default coefficients, but for simplicity
        we require all coefficients to be explicitly specified.

    ROOT Reference:
        :root:`RooPolynomial`

    Log-space drop-down:
        This distribution implements the probability-space :meth:`likelihood`
        as its primary form and inherits the base class's logarithmic
        fallback (``log_likelihood = pt.log(likelihood)``). The raw
        polynomial value is negative or zero over parts of its domain by
        construction (there is no positivity constraint on the
        coefficients), so its logarithm is undefined/NaN there regardless of
        which form computes it — there is no analytic log-space rewrite that
        avoids this.
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.polynomial-distribution"

    type: Literal["polynomial_dist"] = "polynomial_dist"
    x: str | float | int
    coefficients: list[str | float | int]

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the polynomial PDF.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of polynomial PDF.
        """
        x = context[self._parameters["x"]]
        return polynomial(x, self.get_parameter_list(context, "coefficients"))


class BernsteinPolyDist(Distribution):
    r"""
    Bernstein polynomial probability distribution.

    Implements the Bernstein polynomial as defined in ROOT's RooBernstein.
    Used extensively for non-parametric fits and background modeling.

    .. math::

        f(x; c_0, c_1, ..., c_n) = \frac{1}{\mathcal{M}} \sum_{i=0}^n c_i B_{i,n}(x)

    where $B_{i,n}(x) = \binom{n}{i} x^i (1-x)^{n-i}$ are the Bernstein basis polynomials.

    Parameters:
        x (str): Input variable name (should be normalized to [0,1]).
        coefficients (list[str | float]): Coefficients :math:`a_0, a_1, \ldots`,
            each a parameter name or a number.

    Note:
        The input variable is expected to be normalized to the [0,1] interval.
        The normalization to this interval is typically handled by the domain.

    ROOT Reference:
        :root:`RooBernstein`

    Log-space drop-down:
        This distribution implements the probability-space :meth:`likelihood`
        as its primary form and inherits the base class's logarithmic
        fallback (``log_likelihood = pt.log(likelihood)``). The Bernstein
        basis polynomials are individually non-negative on [0, 1], but the
        coefficients ``c_i`` are unconstrained, so the weighted sum can be
        negative or zero over parts of the domain — its logarithm is
        undefined/NaN there regardless of which form computes it.
    """

    type: Literal["bernstein_poly_dist"] = "bernstein_poly_dist"
    x: str | float | int
    coefficients: list[str | float | int]

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the Bernstein polynomial PDF.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of Bernstein polynomial PDF.
        """
        x = context[self._parameters["x"]]
        n = len(self.coefficients) - 1  # polynomial degree

        result = pt.constant(0.0)
        processed_coefficients = self.get_parameter_list(context, "coefficients")
        for i, coef in enumerate(processed_coefficients):
            # Bernstein basis polynomial: C(n,i) * x^i * (1-x)^(n-i)
            # Use pt.gammaln for log(C(n,i)) = log(Γ(n+1)) - log(Γ(i+1)) - log(Γ(n-i+1))
            log_binomial = pt.gammaln(n + 1) - pt.gammaln(i + 1) - pt.gammaln(n - i + 1)
            binomial = pt.exp(log_binomial)
            basis = binomial * (x**i) * ((1 - x) ** (n - i))
            result = result + coef * basis

        return cast(TensorVar, result)


# Registry of mathematical distributions
distributions: dict[str, type[Distribution]] = {
    "generic_dist": GenericDist,
    "polynomial_dist": PolynomialDist,
    "bernstein_poly_dist": BernsteinPolyDist,
}

# Define what should be exported from this module
__all__ = [
    "BernsteinPolyDist",
    "GenericDist",
    "PolynomialDist",
    "distributions",
]

"""
Mathematical Distribution implementations.

Provides classes for handling mathematical distributions defined by
mathematical formulas, polynomials, and custom expressions. These distributions
allow for flexible modeling using symbolic mathematical expressions.
"""

from __future__ import annotations

import logging
import math
from typing import ClassVar, Literal, cast

import numpy as np
import pytensor.tensor as pt
from pydantic import (
    Field,
)

from pyhs3.base import balanced_sum
from pyhs3.context import Context
from pyhs3.distributions.batching import BatchableDistribution
from pyhs3.distributions.core import Distribution
from pyhs3.generic_parse import GenericExpressionMixin
from pyhs3.normalization import bound_tensors, substitute_variable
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
    terms = [
        coef if i == 0 else cast(TensorVar, coef * x**i)  # a_i * x^i
        for i, coef in enumerate(coefficients)
    ]
    return balanced_sum(terms, cast(TensorVar, pt.constant(0.0)))


class PolynomialDist(BatchableDistribution):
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

    variates: ClassVar[tuple[str, ...]] = ("x",)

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


class ChebychevDist(BatchableDistribution):
    r"""
    Chebychev polynomial probability distribution.

    Implements a series in Chebychev polynomials of the first kind as defined
    in ROOT's RooChebychev and the HS3 specification:

    .. math::

        f(x; a_1, \ldots, a_n) = \frac{1}{\mathcal{M}}
            \left(T_0(z) + \sum_{i=1}^{n} a_i T_i(z)\right),
        \quad z = 2\frac{x - x_{\min}}{x_{\max} - x_{\min}} - 1,

    where :math:`[x_{\min}, x_{\max}]` is the domain of :math:`x`, so that
    :math:`z` spans :math:`[-1, 1]`. The coefficient of :math:`T_0(z) = 1` is
    fixed to one.

    Parameters:
        x (str): Input variable name.
        coefficients (list[str | float]): Coefficients :math:`a_1, a_2, \ldots`
            of :math:`T_1, T_2, \ldots`, each a parameter name or a number.

    Note:
        The mapping onto :math:`[-1, 1]` uses the observable domain of ``x``,
        as RooChebychev uses the range of its variable. An ``x`` without a
        data axis takes its range from the analysis domain (HS3 v0.3 section
        2.1, "Normalization range"). A variable with no
        domain/observable bounds has no such mapping, so :meth:`likelihood`
        raises ``ValueError`` naming that variable.

    ROOT Reference:
        :root:`RooChebychev`

    Log-space drop-down:
        This distribution implements the probability-space :meth:`likelihood`
        as its primary form and inherits the base class's logarithmic
        fallback (``log_likelihood = pt.log(likelihood)``). The coefficients
        are unconstrained, so the series can be negative or zero over parts
        of the domain, where its logarithm is undefined/NaN regardless of
        which form computes it.
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.chebychev-distribution"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["chebychev_dist"] = "chebychev_dist"
    x: str | float | int
    coefficients: list[str | float | int]

    def _mapped(self, context: Context, x: TensorVar) -> TensorVar:
        """``x`` mapped linearly from the domain of ``x`` onto ``[-1, 1]``."""
        lower, upper = self._resolved_bounds(context)
        return cast(TensorVar, 2.0 * (x - lower) / (upper - lower) - 1.0)

    @staticmethod
    def _polynomials(z: TensorVar, degree: int) -> list[TensorVar]:
        r""":math:`T_0(z), \ldots, T_{\text{degree}}(z)` by the recurrence :math:`T_{k+1} = 2 z T_k - T_{k-1}`.

        Each entry has the shape of ``z``.
        """
        polynomials = [cast(TensorVar, pt.ones_like(z)), z]
        while len(polynomials) <= degree:
            polynomials.append(
                cast(TensorVar, 2.0 * z * polynomials[-1] - polynomials[-2])
            )
        return polynomials[: degree + 1]

    def likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the unnormalized Chebychev series.

        Args:
            context: Mapping of names to pytensor variables (includes observables).

        Returns:
            pytensor.tensor.variable.TensorVariable: :math:`T_0(z) + \sum_i a_i T_i(z)`,
            the view of ``x`` broadcast against the coefficients: ``(N, 1)``
            for an ``(N, 1)`` view and scalar coefficients, ``(N, M)`` for
            coefficients batched over ``M`` parameter points as ``(1, M)``.

        Raises:
            ValueError: If ``x`` has no observable/domain bounds.
        """
        z = self._mapped(context, context[self._parameters["x"]])
        coefficients = self.get_parameter_list(context, "coefficients")
        polynomials = self._polynomials(z, len(coefficients))

        return balanced_sum(
            [
                polynomials[0],
                *(
                    cast(TensorVar, coef * t_k)
                    for coef, t_k in zip(coefficients, polynomials[1:], strict=True)
                ),
            ],
            polynomials[0],
        )

    def _normalization_integral(
        self, context: Context, obs_name: str, lower: TensorVar, upper: TensorVar
    ) -> TensorVar | None:
        r"""
        Closed-form integral of :meth:`likelihood` from ``lower`` to ``upper``.

        With :math:`dx = \frac{x_{\max} - x_{\min}}{2}\,dz`, the integral is
        :math:`\frac{x_{\max} - x_{\min}}{2}\,[G(z_\text{upper}) - G(z_\text{lower})]`
        for the antiderivative in :math:`z`

        .. math::

            G(z) = T_1(z) + a_1 \frac{z^2}{2}
                + \sum_{i=2}^{n} a_i \left(\frac{T_{i+1}(z)}{2(i+1)}
                - \frac{T_{i-1}(z)}{2(i-1)}\right),

        from :math:`\int T_0\,dz = T_1`, :math:`\int T_1\,dz = z^2/2` and
        :math:`\int T_i\,dz = T_{i+1}/(2(i+1)) - T_{i-1}/(2(i-1))` for
        :math:`i \ge 2` (Abramowitz and Stegun, 22.13.12 and 22.13.13). Every
        :math:`|T_i| \le 1` on :math:`[-1, 1]`, so neither value of :math:`G`
        is large next to their difference.

        The bounds are substituted into the observable's view, so only the
        event axis is reduced to length 1: the result is ``(1, 1)`` for scalar
        coefficients and ``(1, M)`` for coefficients batched as ``(1, M)``.

        Returns None, deferring to quadrature, when the observable is not this
        distribution's ``x``, and when a coefficient depends on that
        observable, since :math:`G` then is not the antiderivative.

        Args:
            context: Mapping of names to pytensor variables.
            obs_name: Name of the observable to integrate over.
            lower: Lower integration bound.
            upper: Upper integration bound.

        Returns:
            Symbolic integral expression, or None for numerical fallback.
        """
        fields = [f"coefficients[{i}]" for i in range(len(self.coefficients))]
        if obs_name != self._parameters["x"] or self._depends_on_observable(
            context, obs_name, fields
        ):
            return None

        leaf = context.parameters[obs_name]
        view = context[self._parameters["x"]]
        coefficients = self.get_parameter_list(context, "coefficients")
        x_min, x_max = self._resolved_bounds(context)

        lower_t, upper_t = bound_tensors(leaf, lower, upper)

        def antiderivative(bound_t: TensorVar) -> TensorVar:
            # The bound enters in the view's shape, e.g. (1, 1) for an (N, 1)
            # view, and a scalar for a scalar variate.
            z = self._mapped(context, substitute_variable(view, leaf, bound_t))
            polynomials = self._polynomials(z, len(coefficients) + 1)
            terms = [polynomials[1]]
            for i, coef in enumerate(coefficients, start=1):
                if i == 1:
                    terms.append(cast(TensorVar, coef * z**2 / 2.0))
                else:
                    terms.append(
                        cast(
                            TensorVar,
                            coef
                            * (
                                polynomials[i + 1] / (2.0 * (i + 1))
                                - polynomials[i - 1] / (2.0 * (i - 1))
                            ),
                        )
                    )
            return balanced_sum(terms, polynomials[1])

        return cast(
            TensorVar,
            (x_max - x_min) / 2.0 * (antiderivative(upper_t) - antiderivative(lower_t)),
        )


class BernsteinPolyDist(BatchableDistribution):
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

    variates: ClassVar[tuple[str, ...]] = ("x",)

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

        terms = []
        processed_coefficients = self.get_parameter_list(context, "coefficients")
        for i, coef in enumerate(processed_coefficients):
            # Bernstein basis polynomial: C(n,i) * x^i * (1-x)^(n-i)
            # C(n,i) is an exact integer known at build time; embed it as a
            # float64 constant so the graph never derives it at a lower
            # precision (a float32 exp(gammaln(...)) misses C(15,7) = 6435).
            binomial = np.float64(math.comb(n, i))
            basis = binomial * (x**i) * ((1 - x) ** (n - i))
            terms.append(coef * basis)

        return balanced_sum(terms, pt.constant(0.0))


# Registry of mathematical distributions
distributions: dict[str, type[Distribution]] = {
    "generic_dist": GenericDist,
    "polynomial_dist": PolynomialDist,
    "chebychev_dist": ChebychevDist,
    "bernstein_poly_dist": BernsteinPolyDist,
}

# Define what should be exported from this module
__all__ = [
    "BernsteinPolyDist",
    "ChebychevDist",
    "GenericDist",
    "PolynomialDist",
    "distributions",
]

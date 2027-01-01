"""
Composite distribution implementations.

Provides classes for distributions built from other distributions or from
functions: products of distributions, efficiency products, and densities
given by a function or by its logarithm.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, cast

import pytensor.tensor as pt
from pydantic import PrivateAttr

from pyhs3.context import Context
from pyhs3.distributions.core import Distribution, LogProbTerms
from pyhs3.normalization import (
    gauss_legendre_log_integral,
    require_finite_bounds,
)
from pyhs3.typing.aliases import TensorVar

if TYPE_CHECKING:
    from pyhs3.distributions import Distributions


class ProductDist(Distribution):
    r"""
    Product distribution implementation.

    Implements a product of PDFs as defined in ROOT's RooProdPdf.

    The probability density function is defined as:

    .. math::

        f(x, \ldots) = \prod_{i=1}^{N} \text{PDF}_i(x, \ldots)

    where each PDF_i is a component distribution that may share observables.

    Parameters:
        factors: List of component distribution names to multiply together

    Note:
        In the context of pytensor variables/tensors, this is implemented as
        an elementwise product of all factor distributions.
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:product-distribution"

    type: Literal["product_dist"] = "product_dist"
    factors: list[str]
    # Factors are already-normalized densities, each over its own observables.
    _normalizable: bool = PrivateAttr(default=False)

    def likelihood(self, context: Context) -> TensorVar:
        """
        Evaluate the product distribution.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            Symbolic representation of the product PDF
        """
        if not self.factors:
            return cast(TensorVar, pt.constant(1.0))

        vals = [context[factor] for factor in self.factors]
        return cast(TensorVar, pt.mul(*vals))

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        Log-space product density: the sum of the factors' log-densities.

        Sums each factor's log-space tensor (``context.log_density(factor)``)
        rather than taking ``pt.log`` of the probability-space product, so
        the result stays finite where a factor underflows to 0.0.  The
        factors broadcast against each other as in :meth:`likelihood`.

        Args:
            context: Mapping of names to pytensor variables, with the
                factors' log-space tensors registered by the model builder.

        Returns:
            TensorVar: Log of the product PDF.
        """
        if not self.factors:
            return cast(TensorVar, pt.constant(0.0))

        log_vals = [context.log_density(factor) for factor in self.factors]
        return cast(TensorVar, pt.add(*log_vals))

    def log_prob_terms(  # pylint: disable=redefined-outer-name  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        log_expressions: Mapping[str, TensorVar],
        distributions: Distributions,
    ) -> LogProbTerms:
        """
        The factors' contributions, each on every entry of the paired data.

        A product paired with data is a plain product on every entry (HS3
        v0.3, section 2.4,
        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md):
        every factor enters the density of each entry, including a factor of
        parameters alone, which then broadcasts against the event axis.  A
        constraint term enters the likelihood only where the likelihood lists
        it, e.g. in ``aux_distributions``.  Each factor delegates to its own
        :meth:`~pyhs3.distributions.Distribution.log_prob_terms`, so e.g. an
        extended mixture inside a product contributes its yield term once per
        channel.
        """
        terms = LogProbTerms()
        for factor_name in self.factors:
            factor_terms = distributions[factor_name].log_prob_terms(
                log_expressions, distributions
            )
            terms.per_event.extend(factor_terms.per_event)
            terms.channel.extend(factor_terms.channel)
        return terms


class EfficiencyProductDist(Distribution):
    r"""
    Efficiency product distribution implementation.

    Multiplies a PDF by an efficiency function and normalizes the product over
    the observable:

    .. math::

        f(x) = \frac{1}{\mathcal{M}} \, \text{PDF}(x) \, \epsilon(x),
        \qquad \mathcal{M} = \int \text{PDF}(x) \, \epsilon(x) \, dx

    The PDF enters normalized, as HS3 defines it; any constant factor in it
    divides out of the ratio, so the density is the same as with the PDF's
    raw shape. The efficiency is expected to be non-negative over the domain.

    Parameters:
        pdf: Name of the input distribution.
        eff: Name of the efficiency function.

    ROOT Reference:
        :root:`RooEffProd`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.efficiency-product-distribution"

    type: Literal["efficiency_product_pdf_dist"] = "efficiency_product_pdf_dist"
    pdf: str
    eff: str

    def likelihood(self, context: Context) -> TensorVar:
        """
        The unnormalized product of the PDF and the efficiency.

        The base class divides it by its integral over the observables it
        depends on.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            Symbolic product PDF(x)·eff(x), with the PDF's shape
        """
        return cast(TensorVar, context[self.pdf] * context[self.eff])

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        Log of the unnormalized product, from the PDF's log-density.

        Adds log eff(x) to the PDF's log-space tensor
        (``context.log_density(pdf)``) rather than taking ``pt.log`` of the
        probability-space product, so the result stays finite where the PDF
        underflows to 0.0.

        Args:
            context: Mapping of names to pytensor variables, with the PDF's
                log-space tensor registered by the model builder.

        Returns:
            TensorVar: log PDF(x) + log eff(x).
        """
        return cast(
            TensorVar, context.log_density(self.pdf) + pt.log(context[self.eff])
        )


class DensityFunctionDist(Distribution):
    r"""
    Density function distribution implementation.

    Turns a non-negative function :math:`f` of the observable into a
    distribution by normalizing it over the observable:

    .. math::

        p(x) = \frac{f(x)}{\mathcal{M}}, \qquad \mathcal{M} = \int f(x) \, dx

    The integral is the base class's normalization over the observable's
    range, by Gauss-Legendre quadrature.  Without an observable range in the
    model, the function enters unnormalized.

    Parameters:
        function: Name of the non-normalized density function :math:`f`.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#density-function-distribution

    ROOT Reference:
        :root:`RooWrapperPdf`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.density-function-distribution"

    type: Literal["density_function_dist"] = "density_function_dist"
    function: str

    def likelihood(self, context: Context) -> TensorVar:
        """
        The non-normalized density f(x).

        The base class divides it by its integral over the observables it
        depends on.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: f(x), of the shape of the function's tensor.
        """
        return context[self.function]

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        Log of the non-normalized density, from ``context.log_density``.

        A log-space tensor registered for the function is used as it is;
        otherwise ``context.log_density`` takes ``pt.log`` of f(x), which is
        ``-inf`` where f(x) underflows to 0.0.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: log f(x).
        """
        return context.log_density(self.function)


class LogDensityFunctionDist(Distribution):
    r"""
    Log density function distribution implementation.

    A :class:`DensityFunctionDist` given by the logarithm :math:`g = \log f`
    of its non-normalized density:

    .. math::

        \log p(x) = g(x) - \log \mathcal{M},
        \qquad \mathcal{M} = \int e^{g(x)} \, dx

    The log density is computed in log space throughout.  The log of the
    normalization integral comes from
    :func:`~pyhs3.normalization.gauss_legendre_log_integral`, which shifts
    :math:`g` by its largest value at the quadrature nodes before
    exponentiating, so it stays finite where :math:`e^{g}` overflows or
    underflows everywhere on the range.  The density is
    :math:`\exp(\log p)`, never :math:`e^{g}` divided by
    :math:`\mathcal{M}`.  Without an observable range in the model, the
    density is :math:`e^{g}`, unnormalized.

    Parameters:
        function: Name of the function :math:`g`, the logarithm of the
            non-normalized density.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#density-function-distribution
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.density-function-distribution"

    type: Literal["log_density_function_dist"] = "log_density_function_dist"
    function: str

    def likelihood(self, context: Context) -> TensorVar:
        """
        The non-normalized density exp(g(x)).

        Overflows to ``inf`` for g(x) above about 709; :meth:`log_likelihood`
        and the log-space normalization avoid it.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: exp(g(x)), of the shape of the function's tensor.
        """
        return cast(TensorVar, pt.exp(context[self.function]))

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        The function's value g(x), the log of the non-normalized density.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: g(x).
        """
        return context[self.function]

    def _expression(self, context: Context) -> TensorVar:
        """
        The density as exp of :meth:`log_expression`.

        Dividing exp(g) by its integral would give inf / inf or 0 / 0 where
        exp(g) overflows or underflows; exp of the normalized log density does
        not.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: The normalized density.
        """
        return cast(TensorVar, pt.exp(self.log_expression(context)))

    def _log_normalization_integral_for(
        self,
        context: Context,
        matching: list[tuple[str, TensorVar, TensorVar]],
    ) -> TensorVar:
        """
        Log of the integral of exp(g), integrated in log space.

        A single observable uses
        :func:`~pyhs3.normalization.gauss_legendre_log_integral`; several
        defer to the base class, which raises for multi-dimensional
        normalization.

        Args:
            context: Mapping of names to pytensor variables (includes observables)
            matching: Non-empty list of (name, lower, upper), as returned by
                _matching_observables().

        Returns:
            Symbolic log of the normalization integral.
        """
        if len(matching) > 1:
            return super()._log_normalization_integral_for(context, matching)
        obs_name, lower, upper = matching[0]
        require_finite_bounds(self.name, obs_name, lower, upper)
        # Pass the leaf (not the view) so graph_replace substitutes through
        # every ExpandDims(leaf) view inside g.
        return gauss_legendre_log_integral(
            context[self.function], context.parameters[obs_name], lower, upper
        )


# Registry of composite distributions
distributions: dict[str, type[Distribution]] = {
    "product_dist": ProductDist,
    "efficiency_product_pdf_dist": EfficiencyProductDist,
    "density_function_dist": DensityFunctionDist,
    "log_density_function_dist": LogDensityFunctionDist,
}

# Define what should be exported from this module
__all__ = [
    "DensityFunctionDist",
    "EfficiencyProductDist",
    "LogDensityFunctionDist",
    "ProductDist",
    "distributions",
]

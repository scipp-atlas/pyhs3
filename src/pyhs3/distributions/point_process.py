"""
Poisson point process distribution implementations.

Provides the ``rate_extended_dist`` and ``rate_density_dist`` of HS3 v0.3.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import pytensor.tensor as pt
from pydantic import PrivateAttr

from pyhs3.context import Context
from pyhs3.distributions.core import Distribution, LogProbTerms
from pyhs3.typing.aliases import TensorVar

if TYPE_CHECKING:
    from pyhs3.distributions import Distributions


class RateExtendedDist(Distribution):
    r"""
    Poisson point process with a global rate and an underlying distribution.

    The ``rate_extended_dist`` of HS3: the outcomes :math:`x` (a vector of
    length :math:`n`) of a Poisson point process with global rate
    :math:`\lambda` and underlying distribution :math:`m`,

    .. math::

        \text{PDF}(x) = \text{PoissonPdf}(n, \lambda) \prod_{i=1}^{n} \text{PDF}(m, x_i).

    The variable is that of the underlying distribution, which enters
    normalized over the range of its observable, as the model builds every
    distribution.  Its density per entry is that of :math:`m`; the Poisson
    term enters the likelihood through :meth:`log_prob_terms`.  HS3 requires
    that no other component of the model refers to the underlying
    distribution; :class:`~pyhs3.Workspace` rejects a document where one
    does.

    Parameters:
        rate: The global rate :math:`\lambda`.
        dist: Name of the underlying distribution :math:`m`.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#dist:poisson-point-process
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.dist:poisson-point-process"

    type: Literal["rate_extended_dist"] = "rate_extended_dist"
    rate: str | float | int
    dist: str

    # The underlying distribution is a normalized density already.
    _normalizable: bool = PrivateAttr(default=False)
    # The rate tensor of the most recent log_likelihood() call, read by
    # log_prob_terms(), which is not given the context.
    _cached_rate: TensorVar | None = PrivateAttr(default=None)

    # The cache above is set by this object's own build; an alias sharing
    # another distribution's expression would never set it.
    share_identical_expressions: ClassVar[bool] = False

    def likelihood(self, context: Context) -> TensorVar:
        """
        The density of the underlying distribution.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: PDF(m, x), of the shape of the underlying distribution's tensor.
        """
        return context[self.dist]

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        The log-density of the underlying distribution, from ``context.log_density``.

        Also records the rate tensor for :meth:`log_prob_terms`.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: log PDF(m, x).
        """
        self._cached_rate = context[self._parameters["rate"]]
        return context.log_density(self.dist)

    def log_prob_terms(
        self,
        log_expressions: Mapping[str, TensorVar],
        _distributions: Distributions,
    ) -> LogProbTerms:
        r"""
        The Poisson point process's contribution to the log-likelihood.

        HS3 v0.3, section 2.4 ("Contribution of a pairing") gives an
        extended distribution paired with unbinned data, entries :math:`x_k`
        with weights :math:`w_k` (all 1 without weights) and
        :math:`W = \sum_k w_k`, the log-likelihood

        .. math::

            \sum_k w_k \ln \text{PDF}(m, x_k) + W \ln \lambda - \lambda - \ln \Gamma(W + 1).

        The per-entry term is :math:`\ln \text{PDF}(m, x_k) + \ln \lambda`,
        which the model sums over the entries with their weights to give the
        first two terms; the once-per-data-set term is :math:`-\lambda`.  A
        zero rate gives :math:`-\infty` with entries, a negative rate NaN;
        neither is masked.  The parameter-independent
        :math:`-\ln \Gamma(W + 1)` (:math:`-\ln N!` without weights) is
        omitted, as the spec allows if documented (see
        :doc:`/explanation/comparing_nll_with_roofit`).

        HS3 Reference:
            https://hep-statistics-serialization-standard.github.io/chapters/2.4_likelihoods/#sec:likelihood-pairings

        Raises:
            RuntimeError: If :meth:`log_expression` has not been built.
        """
        if self._cached_rate is None:
            msg = (
                f"log_prob_terms for '{self.name}' requires log_expression() to "
                f"have been built (the model graph build does this) so the "
                f"rate node exists."
            )
            raise RuntimeError(msg)
        rate = self._cached_rate
        return LogProbTerms(
            per_event=[log_expressions[self.name], cast(TensorVar, pt.log(rate))],
            channel=[cast(TensorVar, -rate)],
        )


class RateDensityDist(Distribution):
    r"""
    Poisson point process of a rate density.

    The ``rate_density_dist`` of HS3: the Poisson point process of the
    non-normalized rate density :math:`f(x)`, whose global rate and
    underlying distribution are

    .. math::

        \lambda = \int f(y) \, dy, \qquad \text{PDF}(m, x) = \frac{f(x)}{\lambda}.

    The integral is the base class's normalization over the range of
    ``x``: the axis of the data paired with the distribution or the
    analysis domains (see :attr:`~pyhs3.context.Context.normalization_ranges`),
    by Gauss-Legendre quadrature.  The density per entry is :math:`m`; the
    Poisson term enters the likelihood through :meth:`log_prob_terms`, which
    needs that range.

    Parameters:
        x: Name of the variable :math:`x`.
        density: Name of the rate density function :math:`f`.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#dist:poisson-point-process
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.dist:poisson-point-process"

    type: Literal["rate_density_dist"] = "rate_density_dist"
    x: str
    density: str

    variates: ClassVar[tuple[str, ...]] = ("x",)

    # Tensors of the most recent log_expression() build, read by
    # log_prob_terms(), which is not given the context: log f(x) and its
    # integral lambda over the range of x (None without a range).
    _cached_log_density: TensorVar | None = PrivateAttr(default=None)
    _cached_rate: TensorVar | None = PrivateAttr(default=None)

    # The caches above are set by this object's own build; an alias sharing
    # another distribution's expression would never set them.
    share_identical_expressions: ClassVar[bool] = False

    def likelihood(self, context: Context) -> TensorVar:
        """
        The rate density f(x).

        The base class divides it by its integral over the range of ``x``.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: f(x), of the shape of the function's tensor.
        """
        return context[self.density]

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        Log of the rate density, from ``context.log_density``.

        Also records it for :meth:`log_prob_terms`, and forgets the rate of
        an earlier build, which the normalization records again when ``x``
        has a range.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: log f(x).
        """
        self._cached_rate = None
        self._cached_log_density = context.log_density(self.density)
        return self._cached_log_density

    def _log_normalization_integral_for(
        self,
        context: Context,
        matching: list[tuple[str, TensorVar, TensorVar]],
    ) -> TensorVar:
        """
        Log of the global rate, the integral of f over the range of ``x``.

        Records the rate for :meth:`log_prob_terms`.

        Args:
            context: Mapping of names to pytensor variables (includes observables)
            matching: Non-empty list of (name, lower, upper), as returned by
                _matching_observables().

        Returns:
            Symbolic log of the global rate.
        """
        rate = self._normalization_integral_for(
            self.likelihood(context), context, matching
        )
        self._cached_rate = rate
        return cast(TensorVar, pt.log(rate))

    def log_prob_terms(
        self,
        log_expressions: Mapping[str, TensorVar],
        _distributions: Distributions,
    ) -> LogProbTerms:
        r"""
        The Poisson point process's contribution to the log-likelihood.

        The contribution of HS3 v0.3, section 2.4 ("Contribution of a
        pairing") for an extended distribution, with :math:`m = f/\lambda`
        and :math:`W = \sum_k w_k`,

        .. math::

            \sum_k w_k \ln \frac{f(x_k)}{\lambda} + W \ln \lambda - \lambda
            = \sum_k w_k \ln f(x_k) - \lambda,

        up to the parameter-independent :math:`-\ln \Gamma(W + 1)`
        (:math:`-\ln N!` without weights), which is omitted, as the spec
        allows if documented (see
        :doc:`/explanation/comparing_nll_with_roofit`).  The per-entry term
        is :math:`\ln f(x_k)`, which the model sums over the entries with
        their weights, and the once-per-data-set term is :math:`-\lambda`;
        :math:`\ln \lambda` does not enter the graph.

        HS3 Reference:
            https://hep-statistics-serialization-standard.github.io/chapters/2.4_likelihoods/#sec:likelihood-pairings

        Raises:
            RuntimeError: If :meth:`log_expression` has not been built.
            ValueError: If ``x`` had no range when it was built, so the global
                rate is not defined.
        """
        # The per-entry term is log f(x), recorded by the build; log m(x) in
        # log_expressions would bring ln(lambda) into the graph.
        del log_expressions
        if self._cached_log_density is None:
            msg = (
                f"log_prob_terms for '{self.name}' requires log_expression() to "
                f"have been built (the model graph build does this) so the "
                f"rate density node exists."
            )
            raise RuntimeError(msg)
        if self._cached_rate is None:
            msg = (
                f"Distribution '{self.name}' has no range for its variable "
                f"'{self.x}', so its global rate, the integral of its rate "
                f"density, is not defined; give '{self.x}' a range through a "
                f"data axis or the analysis domains."
            )
            raise ValueError(msg)
        return LogProbTerms(
            per_event=[self._cached_log_density],
            channel=[cast(TensorVar, -self._cached_rate)],
        )


# Registry of Poisson point process distributions
distributions: dict[str, type[Distribution]] = {
    "rate_extended_dist": RateExtendedDist,
    "rate_density_dist": RateDensityDist,
}

# Define what should be exported from this module
__all__ = [
    "RateDensityDist",
    "RateExtendedDist",
    "distributions",
]

# pylint: disable=too-many-lines
"""
Basic HS3 Distribution implementations.

Provides classes for handling basic probability distributions including
Gaussian, Uniform, Poisson, Exponential, Log-Normal, and Landau distributions
as defined in the HS3 specification.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import ClassVar, Literal, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
import pytensor_distributions.lognormal as LogNormal
import pytensor_distributions.normal as Normal
import pytensor_distributions.poisson as Poisson
import pytensor_distributions.uniform as Uniform
from pydantic import Field, PrivateAttr, model_validator
from pytensor.tensor import linalg
from pytensor.tensor.variable import TensorConstant

from pyhs3.context import Context
from pyhs3.distributions.batching import BatchableDistribution
from pyhs3.distributions.core import (
    Distribution,
    SampleableDistribution,
)
from pyhs3.normalization import (
    bound_tensors,
    multidimensional_normalization_error,
    substitute_variable,
)
from pyhs3.typing.aliases import TensorVar


def _standard_normal_window(z_lower: TensorVar, z_upper: TensorVar) -> TensorVar:
    r"""
    Normal probability between two bounds given in units of :math:`\sigma\sqrt{2}`.

    Computes :math:`\frac{1}{2}[\operatorname{erf}(z_\text{upper}) -
    \operatorname{erf}(z_\text{lower})]` as a difference of ``erfc`` values
    on the right tail, mirroring the window about 0 when its midpoint is
    below 0, so that no two nearly equal numbers are subtracted. The result
    underflows to 0 only once both bounds are beyond the range of ``erfc``
    in float64, :math:`z \gtrsim 27` on the same side.

    Args:
        z_lower: Lower bound, in units of :math:`\sigma\sqrt{2}` from the mean;
            may be :math:`-\infty`.
        z_upper: Upper bound, broadcastable against ``z_lower``.

    Returns:
        The probability, with the broadcast shape of the bounds.
    """
    # Mirror about mu when the window's midpoint is below it, so that both
    # arguments of erfc sit on the right tail, where erfc is accurate.
    mirrored = (z_lower + z_upper) < 0
    z_near = pt.switch(mirrored, -z_upper, z_lower)
    z_far = pt.switch(mirrored, -z_lower, z_upper)
    return cast(TensorVar, 0.5 * (pt.erfc(z_near) - pt.erfc(z_far)))


class GaussianDist(SampleableDistribution, BatchableDistribution):
    r"""
    Gaussian (normal) probability distribution.

    Implements the standard Gaussian probability density function:

    .. math::

        f(x; \mu, \sigma) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)

    The HS3 type is ``gaussian_dist``. HS3 v0.3 adds ``normal_dist`` as
    another name for it, read as :class:`NormalDist`.

    Parameters:
        mean (str): Parameter name for the mean (μ).
        sigma (str): Parameter name for the standard deviation (sigma).
        x (str): Input variable name.
    """

    elementwise: ClassVar[bool] = True
    variates: ClassVar[tuple[str, ...]] = ("x",)

    hs3_since = "0.2"
    hs3_ref = "hs3.gaussiannormal-distribution"

    type: Literal["gaussian_dist"] = "gaussian_dist"
    mean: str | float | int
    sigma: str | float | int
    x: str | float | int

    #: The density is symmetric in ``x`` and ``mean``, so either is drawn
    #: from a Gaussian centred on the other.
    sampled_fields: ClassVar[tuple[str, ...]] = ("x", "mean")

    def sampling_parameters(
        self, context: Context, field_name: str
    ) -> dict[str, TensorVar]:
        """Centre (the other of ``x`` and ``mean``) and width of the drawn field."""
        self._check_sampled_field(field_name)
        centre = "mean" if field_name == "x" else "x"
        return {
            "mean": self.field_tensor(context, centre),
            "sigma": self.field_tensor(context, "sigma"),
        }

    def sample(
        self,
        rng: np.random.Generator,
        parameters: Mapping[str, npt.NDArray[np.float64]],
        size: tuple[int, ...],
    ) -> npt.NDArray[np.float64]:
        """Gaussian draws around ``parameters["mean"]`` of width ``parameters["sigma"]``."""
        return rng.normal(parameters["mean"], parameters["sigma"], size=size)

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the Gaussian PDF.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the Gaussian PDF.
        """
        return cast(
            TensorVar,
            Normal.pdf(
                context[self._parameters["x"]],
                context[self._parameters["mean"]],
                context[self._parameters["sigma"]],
            ),
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the Gaussian log-PDF.

        Delegates to pytensor-distributions' analytic log form of
        :meth:`likelihood`:

        .. math::

            \log f(x; \mu, \sigma) = -\frac{1}{2}z^2 - \log\sigma - \frac{1}{2}\log(2\pi),
            \quad z = \frac{x-\mu}{\sigma}

        Evaluating this directly (rather than ``pt.log(self.likelihood(...))``)
        avoids computing :math:`\exp(-z^2/2)` and re-logging it, which
        underflows to 0.0 (and then to ``-inf``) once :math:`|z|` exceeds
        roughly 38 in float64.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the Gaussian log-PDF.
        """
        return cast(
            TensorVar,
            Normal.logpdf(
                context[self._parameters["x"]],
                context[self._parameters["mean"]],
                context[self._parameters["sigma"]],
            ),
        )

    def normalization_expression(  # ty: ignore[lost-keyword-for-regular-parameter]
        self, context: Context, observable_name: str
    ) -> TensorVar | None:
        r"""
        Analytic antiderivative of the Gaussian PDF.

        The antiderivative of the fully normalized :meth:`likelihood` density is
        the centered CDF

        .. math::

            F(x) = \frac{1}{2}\,\operatorname{erf}\!\left(\frac{x-\mu}{\sigma\sqrt{2}}\right)

        so that :math:`F(+\infty) - F(-\infty) = 1`. Returns None (deferring to
        quadrature) when the matching observable is not this distribution's
        ``x``, since the antiderivative is only defined with respect to ``x``,
        and when ``mean`` or ``sigma`` depends on that observable, since the
        CDF difference then is not the integral.

        ``_normalization_integral`` does not subtract this expression at
        the two bounds: far from :math:`\mu` both values approach
        :math:`\pm 1/2` and the difference loses all of its significant digits.

        Args:
            context: Mapping of names to pytensor variables.
            observable_name: Name of the observable to integrate over.

        Returns:
            Symbolic antiderivative expression, or None for numerical fallback.
        """
        if not self._closed_form_applies(
            context, observable_name, "x", ("mean", "sigma")
        ):
            return None

        x = context[self._parameters["x"]]
        mean = context[self._parameters["mean"]]
        sigma = context[self._parameters["sigma"]]
        return cast(TensorVar, 0.5 * pt.erf((x - mean) / (sigma * math.sqrt(2.0))))

    def _normalization_integral(
        self, context: Context, obs_name: str, lower: TensorVar, upper: TensorVar
    ) -> TensorVar | None:
        r"""
        Exact Gaussian probability between ``lower`` and ``upper``.

        Equals :math:`F(\text{upper}) - F(\text{lower})` for the antiderivative
        of :meth:`normalization_expression`, written with ``erfc`` on the tail
        side of the window so that no two nearly equal numbers are subtracted.
        With :math:`z = (x-\mu)/(\sigma\sqrt{2})`, the window is mirrored about
        :math:`\mu` so that its midpoint lies on the :math:`z > 0` side, where

        .. math::

            \frac{1}{2}\left[\operatorname{erfc}(z_\text{lo}) - \operatorname{erfc}(z_\text{hi})\right]

        keeps its relative precision for any distance from :math:`\mu` (the
        difference of two ``erf`` values underflows to 0 once both bounds are
        roughly :math:`6\sigma` out on one side, which would make the
        normalized density infinite or NaN).

        The bounds are substituted into the observable's view, so the result
        has the same static shape as the base-class integral: the view's shape
        with every axis of length 1.

        Returns None, deferring to quadrature, under the same conditions as
        :meth:`normalization_expression`.

        Args:
            context: Mapping of names to pytensor variables.
            obs_name: Name of the observable to integrate over.
            lower: Lower integration bound.
            upper: Upper integration bound.

        Returns:
            Symbolic integral expression, or None for numerical fallback.
        """
        if not self._closed_form_applies(context, obs_name, "x", ("mean", "sigma")):
            return None

        leaf = context.parameters[obs_name]
        view = context[self._parameters["x"]]
        mean = context[self._parameters["mean"]]
        sigma = context[self._parameters["sigma"]]
        scale = sigma * math.sqrt(2.0)

        # Bounds enter in the view's shape, e.g. (1, 1) for an (N, 1) view.
        lower_t, upper_t = bound_tensors(leaf, lower, upper)
        z_lower = (substitute_variable(view, leaf, lower_t) - mean) / scale
        z_upper = (substitute_variable(view, leaf, upper_t) - mean) / scale

        return _standard_normal_window(z_lower, z_upper)


class NormalDist(GaussianDist):
    """
    The Gaussian distribution under the HS3 type ``normal_dist``.

    HS3 v0.3 adds ``normal_dist`` as another name for ``gaussian_dist``. A
    separate class records that the name is newer, and keeps the name when
    the distribution is dumped. It evaluates as :class:`GaussianDist`.
    """

    hs3_since = "0.3"

    type: Literal["normal_dist"] = "normal_dist"  # ty: ignore[incompatible-attribute-override]


class UniformDist(Distribution):
    r"""
    Uniform (rectangular) probability distribution.

    Implements the continuous uniform probability density function with constant
    density over the domain of its single variable, as defined in ROOT's
    RooUniform. The HS3 specification defines

    .. math::

        \text{UniformPdf}(x) = \frac{1}{\mathcal{M}}

    with the fields

    - ``name``: custom unique string
    - ``type``: ``uniform_dist``
    - ``x``: name of the variable :math:`x`

    The normalization :math:`\mathcal{M}` is the measure of the domain of
    :math:`x`, so the density is

    .. math::

        f(x) = \frac{1}{u - l}

    where :math:`(l, u)` are the domain bounds of :math:`x`.

    Delegates to ``pytensor_distributions.uniform``, which already returns the
    self-normalized :math:`1/(u - l)` on the support, so the distribution
    opts out of pyhs3's own normalization (``_normalizable = False``) to avoid
    dividing by the domain measure a second time.

    Parameters:
        x (str): Input variable name.

    Note:
        The bounds are derived from the observable domain, not from distribution
        parameters, matching both the HS3 specification and ROOT's RooUniform.
        An ``x`` without a data axis takes its range from the analysis domain
        (HS3 v0.3 section 2.1, "Normalization range").
        A variable with no domain/observable bounds has no well-defined uniform
        density, so :meth:`likelihood` and :meth:`log_likelihood` raise
        ``ValueError`` naming that variable rather than returning a wrong density.
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.uniform-distribution"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["uniform_dist"] = "uniform_dist"
    x: str
    _normalizable: bool = PrivateAttr(default=False)

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the uniform PDF.

        Delegates to ``pytensor_distributions.uniform``, returning
        :math:`1/(u - l)` on the support. The bounds are derived from the
        observable domain, so ``x`` itself does not appear in the density.

        Args:
            context: Mapping of names to pytensor variables (includes observables).

        Returns:
            pytensor.tensor.variable.TensorVariable: Self-normalized uniform density.

        Raises:
            ValueError: If ``x`` has no observable/domain bounds.
        """
        lower, upper = self._resolved_bounds(context)
        return cast(
            TensorVar, Uniform.pdf(context[self._parameters["x"]], lower, upper)
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the uniform log-PDF.

        Analytic log form of :meth:`likelihood`:
        ``pytensor_distributions.uniform.logpdf``, i.e. :math:`-\\log(u - l)`
        on the support. The term is a constant independent of any parameter,
        so there is no underflow concern to guard against here.

        Args:
            context: Mapping of names to pytensor variables (includes observables).

        Returns:
            pytensor.tensor.variable.TensorVariable: Self-normalized uniform log-density.

        Raises:
            ValueError: If ``x`` has no observable/domain bounds.
        """
        lower, upper = self._resolved_bounds(context)
        return cast(
            TensorVar, Uniform.logpdf(context[self._parameters["x"]], lower, upper)
        )


# Not a BatchableDistribution: the gradient of pytensor's xlogy, which
# Poisson.logpdf uses, does not sum over the axes it broadcasts (pytensor
# 3.3.8), so the gradient for a (1, K) stack of means against an (N, 1)
# observable comes out (N, K) and the model's gradient fails to evaluate.
# Tracked in https://github.com/scipp-atlas/pyhs3/issues/600 (upstream:
# https://github.com/pymc-devs/pytensor/issues/2865).
class PoissonDist(SampleableDistribution):
    r"""
    Poisson probability distribution.

    Implements the Poisson probability mass function:

    .. math::

        P(x; \lambda) = \frac{1}{\mathcal{M}}
        \exp\left(x \ln\lambda - \lambda - \ln\Gamma(x+1)\right)

    where :math:`\mathcal{M}` is the sum of the mass function over the integers
    in the domain of ``x`` (1 when the domain holds every non-negative
    integer), not its integral; see ``_normalization_integral``.

    The HS3 type is ``poisson_dist``, for non-negative integer ``x``. HS3 v0.3
    adds ``poisson_continuous_dist`` for non-negative real ``x``, read as
    :class:`PoissonContinuousDist`, which evaluates the same expression.

    Parameters:
        mean (str): Parameter name for the rate parameter (λ).
        x (str): Input variable name (count).
    """

    elementwise: ClassVar[bool] = True

    hs3_since = "0.2"
    hs3_ref = "hs3.dist:poisson"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["poisson_dist"] = "poisson_dist"
    mean: str | float | int
    x: str | float | int

    def sampling_parameters(
        self, context: Context, field_name: str
    ) -> dict[str, TensorVar]:
        """Rate of the drawn count ``x``."""
        self._check_sampled_field(field_name)
        return {"mean": self.field_tensor(context, "mean")}

    def sample(
        self,
        rng: np.random.Generator,
        parameters: Mapping[str, npt.NDArray[np.float64]],
        size: tuple[int, ...],
    ) -> npt.NDArray[np.float64]:
        """Whole-number Poisson draws of rate ``parameters["mean"]``, as float64."""
        return rng.poisson(parameters["mean"], size=size).astype(np.float64)

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the Poisson PMF.

        Delegates to pytensor-distributions, which exponentiates the analytic
        log-pmf of :meth:`log_likelihood`.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the Poisson PMF.
        """
        return cast(
            TensorVar,
            Poisson.pdf(
                context[self._parameters["x"]],
                context[self._parameters["mean"]],
            ),
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the Poisson log-PMF.

        Delegates to pytensor-distributions' analytic log form:

        .. math::

            \log P(k; \lambda) = k \log\lambda - \lambda - \log\Gamma(k+1)

        Evaluating this directly (rather than ``pt.log(self.likelihood(...))``)
        avoids a ``pt.log(pt.exp(log_pmf))`` round-trip that underflows to
        ``-inf`` once the true log-pmf is a large negative number (e.g. far into
        the tail).

        pytensor-distributions writes the :math:`k \log\lambda` term as
        ``xlogy(k, lambda)``, which is ``0`` at ``k == 0`` (Poisson(k=0 |
        lambda=0) = 1, so log-pmf = ``-lambda`` = 0) and whose gradient with
        respect to ``lambda`` is guarded to stay finite there, avoiding the
        ``0 * log(0) = NaN`` value and ``k/lambda = 0/0`` NaN gradient that a
        naive ``k * pt.log(lambda)`` would produce.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the Poisson log-PMF.
        """
        return cast(
            TensorVar,
            Poisson.logpdf(
                context[self._parameters["x"]],
                context[self._parameters["mean"]],
            ),
        )

    def _normalization_integral(
        self, context: Context, obs_name: str, lower: TensorVar, upper: TensorVar
    ) -> TensorVar | None:
        r"""
        Sum of the probability mass function over the integers in the domain.

        HS3 normalizes ``poisson_dist`` and ``poisson_continuous_dist`` by the
        sum of the mass function over the integers :math:`k` with
        :math:`\text{lower} \le k \le \text{upper}`, clipped to the
        natural support :math:`k \ge 0`, not by its integral. With
        :math:`k_\text{lo} = \max(\lceil\text{lower}\rceil, 0)` and
        :math:`k_\text{hi} = \lfloor\text{upper}\rfloor`, the sum is a
        difference of the Poisson CDF :math:`F` or of its survival function
        :math:`S = 1 - F`, both from ``pytensor_distributions.poisson``:

        .. math::

            \mathcal{M} = F(k_\text{hi}; \lambda) - F(k_\text{lo} - 1; \lambda)
                         = S(k_\text{lo} - 1; \lambda) - S(k_\text{hi}; \lambda).

        A window holding no integer (:math:`k_\text{lo} > k_\text{hi}`) gives
        0 in either form. The CDF form is used when the window's midpoint lies
        below :math:`\lambda` and the survival form otherwise, so that the two
        terms are never both close to one, where their difference would lose
        its significant digits. A window far in either tail still gives a sum
        that can underflow to 0, and the normalized density is then infinite.

        The bounds are substituted into the observable's view, so the result
        has the view's shape with every axis of length 1, as for the base-class
        integral.

        Returns None, deferring to the base class, when the observable is not
        this distribution's ``x``.

        See https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.1_fundamental_distributions.md

        Args:
            context: Mapping of names to pytensor variables.
            obs_name: Name of the observable to sum over.
            lower: Lower bound of the domain.
            upper: Upper bound of the domain.

        Returns:
            Symbolic normalization sum, or None for the base-class fallback.

        Raises:
            NotImplementedError: If ``mean`` is built from ``x``, for which the
                sum has no closed form here.
        """
        if obs_name != self._parameters["x"]:
            return None
        if self._depends_on_observable(context, obs_name, ("mean",)):
            msg = (
                f"{self.type} {self.name!r}: the mean depends on its variate "
                f"{obs_name!r}, so its normalization sum over the integers of "
                f"the domain is not supported."
            )
            raise NotImplementedError(msg)

        leaf = context.parameters[obs_name]
        view = context[self._parameters["x"]]
        mean = context[self._parameters["mean"]]

        # Bounds enter in the view's shape, e.g. (1, 1) for an (N, 1) view.
        lower_t, upper_t = bound_tensors(leaf, lower, upper)
        k_lo = pt.maximum(pt.ceil(substitute_variable(view, leaf, lower_t)), 0.0)
        k_hi = pt.floor(substitute_variable(view, leaf, upper_t))
        # P(K > k_hi); upstream sf has a NaN d/d(mean) at k_hi = inf, so a
        # finite placeholder stands in for it in the unused branch.
        unbounded = pt.isinf(k_hi)
        sf_above = pt.switch(
            unbounded, 0.0, Poisson.sf(pt.switch(unbounded, 0.0, k_hi), mean)
        )

        upper_tail = (k_lo + k_hi) > 2.0 * mean
        return cast(
            TensorVar,
            pt.switch(
                upper_tail,
                Poisson.sf(k_lo - 1.0, mean) - sf_above,
                Poisson.cdf(k_hi, mean) - Poisson.cdf(k_lo - 1.0, mean),
            ),
        )


class PoissonContinuousDist(PoissonDist):
    """
    The Poisson distribution under the HS3 type ``poisson_continuous_dist``.

    HS3 v0.3 adds ``poisson_continuous_dist`` for non-negative real ``x``,
    such as the counts of an Asimov data set or the auxiliary observations of
    constraint terms. It evaluates as :class:`PoissonDist`.
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.dist:poisson-continuous"

    type: Literal["poisson_continuous_dist"] = "poisson_continuous_dist"  # ty: ignore[incompatible-attribute-override]


class ExponentialDist(BatchableDistribution):
    r"""
    Exponential probability distribution.

    Implements the HS3 exponential probability density function
    :math:`\exp(-c \cdot x) / \mathcal{M}`, normalized in one of two ways,
    depending on whether :math:`x` has a normalization range (a data axis or
    an axis of the analysis domains):

    - **Bounded range** :math:`[a, b]`: the raw density is

      .. math::

          f(x; c) = \exp(-c \cdot x)

      on the whole range, with no restriction on the sign of :math:`x` or
      :math:`c`, and :math:`\mathcal{M} = \int_a^b \exp(-c \cdot x)\,dx`: a
      decaying exponential for :math:`c > 0`, a growing one for :math:`c < 0`,
      and the uniform density :math:`1/(b - a)` for :math:`c = 0`. A range
      open on either side is not normalized (see
      :func:`pyhs3.normalization.require_finite_bounds`).
    - **No range**: HS3 then normalizes over the natural support of the
      distribution, which for :math:`c > 0` is :math:`[0, \infty)`, so the
      density is

      .. math::

          f(x; c) = c \exp(-c \cdot x), \quad x \ge 0,

      with log-density :math:`\log c - c x`, and 0 (log-density
      :math:`-\infty`) for :math:`x < 0`, outside the support. For
      :math:`c \le 0` there is no normalizable support: a constant
      :math:`c \le 0` raises ``ValueError`` when the model is built, and a
      free :math:`c \le 0` gives a NaN density and log-density. HS3 does not
      state the natural support of the exponential; see
      https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/181.

    Parameters:
        x (str): Input variable name.
        c (str): Rate/decay parameter (coefficient).

    Note:
        The sign convention matches ROOT's RooExponential with the
        negateCoefficient flag set to True; RooExponential without it is
        :math:`\exp(c \cdot x)`.

    ROOT Reference:
        :root:`RooExponential`
    """

    elementwise: ClassVar[bool] = True

    hs3_since = "0.2"
    hs3_ref = "hs3.exponential-distribution"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["exponential_dist"] = "exponential_dist"
    x: str | float | int
    c: str | float | int

    def _natural_support_log_density(self, context: Context) -> TensorVar:
        r"""
        Log-density :math:`\log c - c x` on the natural support :math:`x \ge 0`, for no range.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: :math:`-\infty` for
            :math:`x < 0`, and NaN wherever :math:`c \le 0`.

        Raises:
            ValueError: If ``c`` is a constant :math:`\le 0`, for which there
                is no normalizable natural support.
        """
        x = context[self._parameters["x"]]
        c = context[self._parameters["c"]]
        if isinstance(c, TensorConstant) and np.any(c.data <= 0):
            msg = (
                f"Cannot normalize exponential_dist '{self.name}' over its natural "
                f"support: x has no range and c = {c.data} <= 0, for which "
                f"exp(-c x) is not integrable on [0, inf). Give "
                f"'{self._parameters['x']}' a range, or use c > 0."
            )
            raise ValueError(msg)
        # NaN rather than log(0) = -inf at c = 0, so that every c <= 0 is
        # visibly not a density; NaN also wins over the -inf below 0.
        log_c = pt.switch(c > 0, pt.log(c), np.nan)
        return cast(TensorVar, log_c + pt.switch(x >= 0, -c * x, -np.inf))

    def likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the exponential PDF.

        With a normalization range for ``x``, the raw density
        :math:`\exp(-c x)`; with none, :math:`c \exp(-c x)` on the natural
        support :math:`x \ge 0` (see the class docstring).

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of exponential PDF.
        """
        if not self._matching_observables(context):
            return cast(TensorVar, pt.exp(self._natural_support_log_density(context)))
        return cast(
            TensorVar,
            pt.exp(-context[self._parameters["c"]] * context[self._parameters["x"]]),
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the exponential log-PDF.

        The analytic log form of :meth:`likelihood`: with a normalization
        range for ``x``,

        .. math::

            \log f(x; c) = -c x

        finite for either sign of :math:`c`; with none,
        :math:`\log c - c x` on :math:`x \ge 0`. Evaluating this directly
        (rather than ``pt.log(self.likelihood(...))``) avoids computing
        :math:`\exp(-cx)` and re-logging it, which underflows to 0.0 (and then
        to ``-inf``) once :math:`cx` exceeds roughly 745 in float64.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of exponential log-PDF.
        """
        if not self._matching_observables(context):
            return self._natural_support_log_density(context)
        return cast(
            TensorVar,
            -context[self._parameters["c"]] * context[self._parameters["x"]],
        )

    def _normalization_integral(
        self, context: Context, obs_name: str, lower: TensorVar, upper: TensorVar
    ) -> TensorVar | None:
        r"""
        Exact integral of the raw density :math:`e^{-cx}` between ``lower`` and ``upper``.

        With :math:`a` = ``lower``, :math:`b` = ``upper``, :math:`w = b - a`,
        and :math:`s` the end of the window where the density is larger
        (:math:`s = a` for :math:`c > 0`, :math:`s = b` otherwise),

        .. math::

            \int_a^b e^{-cx}\,dx = e^{-cs}\,w\,\frac{\operatorname{expm1}(u)}{u},
            \qquad u = -|c|\,w \le 0,

        which is :math:`(e^{-ca} - e^{-cb})/c` for :math:`c \ne 0` and
        :math:`w` for :math:`c = 0`. Factoring at :math:`s` keeps
        :math:`\operatorname{expm1}(u)/u` in :math:`(0, 1]`, so the factor
        neither overflows nor, in a narrow window, loses the digits that
        :math:`e^{-ca} - e^{-cb}` would. At :math:`u = 0` the factor is
        replaced by its series :math:`1 + u/2`, which has the right value and
        derivative there, so the gradient at :math:`c = 0` is the limit from
        either side. :math:`e^{-cs}` still overflows once :math:`-cs` exceeds
        roughly 709 in float64, and underflows to 0 below roughly -745, where
        the normalized density is infinite or NaN.

        The bounds are substituted into the observable's view, so the result
        has the view's shape with every axis of length 1, as for the
        base-class integral.

        Returns None, deferring to quadrature, when the observable is not
        this distribution's ``x`` or when ``c`` depends on it.

        Args:
            context: Mapping of names to pytensor variables.
            obs_name: Name of the observable to integrate over.
            lower: Lower integration bound.
            upper: Upper integration bound.

        Returns:
            Symbolic integral expression, or None for numerical fallback.
        """
        if not self._closed_form_applies(context, obs_name, "x", ("c",)):
            return None

        leaf = context.parameters[obs_name]
        view = context[self._parameters["x"]]
        c = context[self._parameters["c"]]

        # Bounds enter in the view's shape, e.g. (1, 1) for an (N, 1) view.
        lower_t, upper_t = bound_tensors(leaf, lower, upper)
        a = substitute_variable(view, leaf, lower_t)
        b = substitute_variable(view, leaf, upper_t)
        width = b - a

        decaying = c > 0
        start = pt.switch(decaying, a, b)
        # -|c| w, written with c itself on the c <= 0 side so that the
        # gradient at c = 0 is the limit from either side.
        u = pt.switch(decaying, -c, c) * width
        nonzero = u < 0
        # expm1(u)/u, with a placeholder divisor of 1 at u = 0 so that the
        # unused branch has a finite gradient.
        ratio = pt.switch(
            nonzero, pt.expm1(u) / pt.switch(nonzero, u, 1.0), 1.0 + u / 2.0
        )
        return cast(TensorVar, pt.exp(-c * start) * width * ratio)


class LogNormalDist(SampleableDistribution, BatchableDistribution):
    r"""
    Log-normal probability distribution.

    Implements the log-normal probability density function:

    .. math::

        f(x; \mu, \sigma) = \frac{1}{x\sigma\sqrt{2\pi}} \exp\left(-\frac{(\ln(x)-\mu)^2}{2\sigma^2}\right)

    Parameters:
        x (str): Input variable name (must be > 0).
        mu (str): Location parameter (log-scale mean).
        sigma (str): Scale parameter (log-scale standard deviation).

    Note:
        This implementation uses the standard parametrization where mu and sigma
        are the mean and standard deviation of the underlying normal distribution
        in log-space. ROOT handles parameter transformations automatically for
        compatibility with median/shape parametrization.
    """

    elementwise: ClassVar[bool] = True

    hs3_since = "0.2"
    hs3_ref = "hs3.log-normal-distribution"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["lognormal_dist"] = "lognormal_dist"
    x: str | float | int
    mu: str | float | int
    sigma: str | float | int

    def sampling_parameters(
        self, context: Context, field_name: str
    ) -> dict[str, TensorVar]:
        """Log-scale location and width of the drawn ``x``."""
        self._check_sampled_field(field_name)
        return {
            "mu": self.field_tensor(context, "mu"),
            "sigma": self.field_tensor(context, "sigma"),
        }

    def sample(
        self,
        rng: np.random.Generator,
        parameters: Mapping[str, npt.NDArray[np.float64]],
        size: tuple[int, ...],
    ) -> npt.NDArray[np.float64]:
        """Log-normal draws whose logarithm has mean ``mu`` and width ``sigma``."""
        return rng.lognormal(parameters["mu"], parameters["sigma"], size=size)

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the log-normal PDF.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of log-normal PDF.
        """
        return cast(
            TensorVar,
            LogNormal.pdf(
                context[self._parameters["x"]],
                context[self._parameters["mu"]],
                context[self._parameters["sigma"]],
            ),
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the log-normal log-PDF.

        Delegates to pytensor-distributions' analytic log form of
        :meth:`likelihood`:

        .. math::

            \log f(x; \mu, \sigma) = -\log x - \log\sigma - \frac{1}{2}\log(2\pi)
            - \frac{1}{2}z^2, \quad z = \frac{\ln x - \mu}{\sigma}

        Evaluating this directly (rather than ``pt.log(self.likelihood(...))``)
        avoids computing :math:`\exp(-z^2/2)` and re-logging it, which
        underflows to 0.0 (and then to ``-inf``) once :math:`|z|` exceeds
        roughly 38 in float64.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of log-normal log-PDF.
        """
        return cast(
            TensorVar,
            LogNormal.logpdf(
                context[self._parameters["x"]],
                context[self._parameters["mu"]],
                context[self._parameters["sigma"]],
            ),
        )

    def _normalization_integral(
        self, context: Context, obs_name: str, lower: TensorVar, upper: TensorVar
    ) -> TensorVar | None:
        r"""
        Exact log-normal probability between ``lower`` and ``upper``.

        The log-normal CDF is the normal CDF of :math:`\ln x`, so with
        :math:`z = (\ln x - \mu)/(\sigma\sqrt{2})` the probability is the
        normal probability between :math:`z_\text{lo}` and
        :math:`z_\text{hi}`, computed with ``erfc`` on the tail side of the
        window as for :meth:`GaussianDist._normalization_integral`. A bound
        at or below 0, outside the support, gives :math:`z = -\infty`, so the
        integral runs from 0. Both bounds far in the same tail, beyond
        roughly :math:`38\sigma` in :math:`\ln x`, make the integral underflow
        to 0, and the normalized density is then infinite or NaN.

        The bounds are substituted into the observable's view, so the result
        has the view's shape with every axis of length 1, as for the
        base-class integral.

        Returns None, deferring to quadrature, when the observable is not
        this distribution's ``x`` or when ``mu`` or ``sigma`` depends on it.

        Args:
            context: Mapping of names to pytensor variables.
            obs_name: Name of the observable to integrate over.
            lower: Lower integration bound.
            upper: Upper integration bound.

        Returns:
            Symbolic integral expression, or None for numerical fallback.
        """
        if not self._closed_form_applies(context, obs_name, "x", ("mu", "sigma")):
            return None

        leaf = context.parameters[obs_name]
        view = context[self._parameters["x"]]
        mu = context[self._parameters["mu"]]
        scale = context[self._parameters["sigma"]] * math.sqrt(2.0)

        def z(bound: TensorVar) -> TensorVar:
            # log of a placeholder 1 where the bound is outside the support,
            # so that the unused branch has a finite gradient.
            positive = bound > 0
            log_bound = pt.log(pt.switch(positive, bound, 1.0))
            return cast(
                TensorVar, pt.switch(positive, (log_bound - mu) / scale, -np.inf)
            )

        # Bounds enter in the view's shape, e.g. (1, 1) for an (N, 1) view.
        lower_t, upper_t = bound_tensors(leaf, lower, upper)
        return _standard_normal_window(
            z(substitute_variable(view, leaf, lower_t)),
            z(substitute_variable(view, leaf, upper_t)),
        )


# Coefficients of the rational approximation to the Landau density by
# K.S. Koelbig and B. Schorr, CPC 31 (1984) 97 (CERNLIB
# G110 DENLAN), as used by ROOT's ``landau_pdf`` in
# ``math/mathcore/src/PdfFuncMathCore.cxx``. Each ``_LANDAU_P*`` / ``_LANDAU_Q*``
# pair holds numerator / denominator polynomial coefficients in increasing power.
_LANDAU_P1 = (
    0.4259894875,
    -0.1249762550,
    0.03984243700,
    -0.006298287635,
    0.001511162253,
)
_LANDAU_Q1 = (1.0, -0.3388260629, 0.09594393323, -0.01608042283, 0.003778942063)
_LANDAU_P2 = (
    0.1788541609,
    0.1173957403,
    0.01488850518,
    -0.001394989411,
    0.0001283617211,
)
_LANDAU_Q2 = (1.0, 0.7428795082, 0.3153932961, 0.06694219548, 0.008790609714)
_LANDAU_P3 = (
    0.1788544503,
    0.09359161662,
    0.006325387654,
    0.00006611667319,
    -0.000002031049101,
)
_LANDAU_Q3 = (1.0, 0.6097809921, 0.2560616665, 0.04746722384, 0.006957301675)
_LANDAU_P4 = (0.9874054407, 118.6723273, 849.2794360, -743.7792444, 427.0262186)
_LANDAU_Q4 = (1.0, 106.8615961, 337.6496214, 2016.712389, 1597.063511)
_LANDAU_P5 = (1.003675074, 167.5702434, 4789.711289, 21217.86767, -22324.94910)
_LANDAU_Q5 = (1.0, 156.9424537, 3745.310488, 9834.698876, 66924.28357)
_LANDAU_P6 = (1.000827619, 664.9143136, 62972.92665, 475554.6998, -5743609.109)
_LANDAU_Q6 = (1.0, 651.4101098, 56974.73333, 165917.4725, -2815759.939)
_LANDAU_A1 = (0.04166666667, -0.01996527778, 0.02709538966)
_LANDAU_A2 = (-1.845568670, -4.284640743)
_LANDAU_INV_SQRT_2PI = 0.3989422803  # 1/sqrt(2*pi), truncated as in ROOT


def _horner(coefficients: tuple[float, ...], t: TensorVar) -> TensorVar:
    """Evaluate ``sum_k coefficients[k] * t**k`` by Horner's rule."""
    result = pt.as_tensor_variable(coefficients[-1]) + 0.0 * t
    for c in reversed(coefficients[:-1]):
        result = result * t + c
    return cast(TensorVar, result)


def _log_rational(
    p: tuple[float, ...], q: tuple[float, ...], t: TensorVar
) -> TensorVar:
    """Log of the rational function ``P(t) / Q(t)`` of the given coefficients."""
    return cast(TensorVar, pt.log(_horner(p, t)) - pt.log(_horner(q, t)))


def _landau_log_density(v: TensorVar) -> TensorVar:
    r"""
    Log of the standard (location 0, scale 1) Landau density at ``v``.

    Piecewise approximation of Koelbig and Schorr, selected by ``v``. Every
    region is evaluated on an argument clipped into that region (the
    "double-where" pattern), so the unselected branches of ``pt.switch`` never
    produce inf or NaN that would poison gradients. ``v`` may have any shape;
    the result has the same shape.
    """
    # v < -5.5: exp(-1/u) / sqrt(u) * (1 + a1 polynomial in u), u = exp(v + 1).
    v_left = pt.minimum(v, -5.5)
    u_left = pt.exp(v_left + 1.0)
    log_left = (
        math.log(_LANDAU_INV_SQRT_2PI)
        - 1.0 / u_left
        - 0.5 * (v_left + 1.0)
        + pt.log(_horner(_LANDAU_A1, u_left) * u_left + 1.0)
    )

    # -5.5 <= v < -1: exp(-u) sqrt(u) P1(v) / Q1(v), u = exp(-v - 1).
    v_a = pt.clip(v, -5.5, -1.0)
    log_a = (
        -pt.exp(-v_a - 1.0)
        + 0.5 * (-v_a - 1.0)
        + _log_rational(_LANDAU_P1, _LANDAU_Q1, v_a)
    )

    # -1 <= v < 1 and 1 <= v < 5: rational functions of v.
    v_b = pt.clip(v, -1.0, 1.0)
    log_b = _log_rational(_LANDAU_P2, _LANDAU_Q2, v_b)
    v_c = pt.clip(v, 1.0, 5.0)
    log_c = _log_rational(_LANDAU_P3, _LANDAU_Q3, v_c)

    # v >= 5: u**2 * P(u) / Q(u) with u = 1/v, split at 12, 50, 300.
    def log_inverse_branch(
        p: tuple[float, ...], q: tuple[float, ...], lower: float, upper: float
    ) -> TensorVar:
        u = 1.0 / pt.clip(v, lower, upper)
        return cast(TensorVar, 2.0 * pt.log(u) + _log_rational(p, q, u))

    log_d = log_inverse_branch(_LANDAU_P4, _LANDAU_Q4, 5.0, 12.0)
    log_e = log_inverse_branch(_LANDAU_P5, _LANDAU_Q5, 12.0, 50.0)
    log_f = log_inverse_branch(_LANDAU_P6, _LANDAU_Q6, 50.0, 300.0)

    # v >= 300: u**2 * (1 + a2 polynomial in u), u = 1 / (v - v log(v) / (v + 1)).
    v_tail = pt.maximum(v, 300.0)
    u_tail = 1.0 / (v_tail - v_tail * pt.log(v_tail) / (v_tail + 1.0))
    log_tail = 2.0 * pt.log(u_tail) + pt.log(
        1.0 + (_LANDAU_A2[0] + _LANDAU_A2[1] * u_tail) * u_tail
    )

    return cast(
        TensorVar,
        pt.switch(
            v < -5.5,
            log_left,
            pt.switch(
                v < -1.0,
                log_a,
                pt.switch(
                    v < 1.0,
                    log_b,
                    pt.switch(
                        v < 5.0,
                        log_c,
                        pt.switch(
                            v < 12.0,
                            log_d,
                            pt.switch(
                                v < 50.0,
                                log_e,
                                pt.switch(v < 300.0, log_f, log_tail),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


class LandauDist(BatchableDistribution):
    r"""
    Landau probability distribution.

    Implements the Landau probability density function as defined in ROOT's
    :root:`RooLandau`, used in high-energy physics to model energy loss. The
    density is

    .. math::

        f(x; \mu, \sigma) = \frac{1}{\sigma}\,\phi(v), \qquad
        v = \frac{x-\mu}{\sigma},

    where :math:`\phi(v) = \frac{1}{2\pi i}\int_{c-i\infty}^{c+i\infty}
    \exp(s\ln s + vs)\,ds` is the standard Landau density. :math:`\phi` is
    evaluated with the piecewise rational approximation of Koelbig and Schorr
    (CPC 31 (1984) 97; CERNLIB G110 ``DENLAN``), the same
    one ROOT's ``TMath::Landau`` uses (``landau_pdf`` in
    ``math/mathcore/src/PdfFuncMathCore.cxx``). The approximation uses
    different expressions on ``v < -5.5``, ``[-5.5, -1)``, ``[-1, 1)``,
    ``[1, 5)``, ``[5, 12)``, ``[12, 50)``, ``[50, 300)`` and ``v >= 300``.

    Parameter mapping: ``mu`` is the location parameter of the distribution,
    not its mean (the Landau distribution has no finite mean) and not its most
    probable value. The mode lies at :math:`\mu - 0.22278\,\sigma`. The pyhs3
    parameters map onto ROOT's ``RooLandau(x, mean, sigma)`` and
    ``TMath::Landau(x, mean, sigma)`` with ``mean = mu``. ``scipy.stats.landau``
    uses a different standardization (its variable is rescaled by :math:`2/\pi`
    and shifted by :math:`\ln(\pi/2)`), so the mapping is
    ``loc = mu + sigma * log(pi / 2)`` and ``scale = sigma * pi / 2``.

    Parameters:
        x (str): Input variable name.
        mu (str): Location parameter.
        sigma (str): Scale parameter, must be positive.

    Note:
        Array shapes follow the inputs: ``x`` of shape ``(N,)`` or an ``(N, 1)``
        observable view broadcast against parameter batches in the usual way.

    ROOT Reference:
        :root:`RooLandau`
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.landau-distribution"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["landau_dist"] = "landau_dist"
    x: str | float | int
    mu: str | float | int
    sigma: str | float | int

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the Landau PDF.

        Evaluated as the exponential of :meth:`log_likelihood`, which underflows
        to 0.0 deep in the left tail.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of Landau PDF.
        """
        return cast(TensorVar, pt.exp(self.log_likelihood(context)))

    def log_likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the Landau log-PDF.

        Analytic log of the piecewise approximation described in the class
        docstring, taken region by region. In the left tail the log density
        is :math:`-e^{-(v+1)} + \dots`, which stays finite long after the
        density itself underflows.

        .. math::

            \log f(x; \mu, \sigma) = \log\phi(v) - \log\sigma,
            \quad v = \frac{x-\mu}{\sigma}

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the
            Landau log-PDF.
        """
        x = context[self._parameters["x"]]
        mu = context[self._parameters["mu"]]
        sigma = context[self._parameters["sigma"]]

        return cast(TensorVar, _landau_log_density((x - mu) / sigma) - pt.log(sigma))


class GenNormalDist(BatchableDistribution):
    r"""
    Generalized normal (Subbotin) probability distribution, version 1.

    Implements the symmetric generalized normal probability density function:

    .. math::

        f(x; \mu, \alpha, \beta) = \frac{\beta}{2\alpha\,\Gamma(1/\beta)}
        \exp\left\{ -\left( \frac{|x-\mu|}{\alpha} \right)^\beta \right\}

    :math:`\mu` is the location, :math:`\alpha > 0` the scale, and
    :math:`\beta > 0` the shape. :math:`\beta = 2` recovers a Gaussian with
    :math:`\sigma = \alpha/\sqrt{2}`; :math:`\beta = 1` recovers a Laplace with
    scale :math:`\alpha`. Large :math:`\beta` (e.g. :math:`\beta \sim 8`)
    produces a flat-topped shape used for "2 point" parameter constraints
    between models with no clear preference.

    The pyhs3 parameter names (``mean``, ``alpha``, ``beta``) map onto
    :data:`scipy.stats.gennorm` as ``loc = mean``, ``scale = alpha``,
    ``beta = beta`` with no additional scale factor.

    Parameters:
        x (str): Input variable name.
        mean (str): Location parameter (μ).
        alpha (str): Scale parameter (alpha), corresponding to sigma = alpha/sqrt(2) at beta = 2.
        beta (str): Shape/power parameter (beta), with beta = 2 the Gaussian shape.
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.generalized-normal-distribution"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["generalized_normal_dist"] = "generalized_normal_dist"
    x: str | float | int
    mean: str | float | int
    alpha: str | float | int
    beta: str | float | int

    def likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the generalized normal PDF.

        Returns the fully normalized density (over infinite support)

        .. math::

            f(x; \mu, \alpha, \beta) = \frac{\beta}{2\alpha\,\Gamma(1/\beta)}
            \exp\left\{ -\left( \frac{|x-\mu|}{\alpha} \right)^\beta \right\}

        matching :data:`scipy.stats.gennorm`. When the model carries a finite
        observable domain, :meth:`normalization_expression` renormalizes this
        over that domain exactly.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the
            generalized normal PDF.
        """
        x = context[self._parameters["x"]]
        mu = context[self._parameters["mean"]]
        alpha = context[self._parameters["alpha"]]
        beta = context[self._parameters["beta"]]

        norm = beta / (2.0 * alpha * pt.gamma(1.0 / beta))
        return cast(
            TensorVar,
            norm * pt.exp(-((pt.abs(x - mu) / alpha) ** beta)),
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the generalized normal log-PDF.

        Analytic log form of :meth:`likelihood`:

        .. math::

            \log f(x; \mu, \alpha, \beta) = \log\beta - \log 2 - \log\alpha
            - \log\Gamma(1/\beta) - \left( \frac{|x-\mu|}{\alpha} \right)^\beta

        Evaluating this directly (rather than ``pt.log(self.likelihood(...))``)
        avoids computing :math:`\exp(-(|x-\mu|/\alpha)^\beta)` and re-logging it,
        which underflows to 0.0 (and then to ``-inf``) once the exponent grows
        large in the tail. ``pt.gammaln`` is used for :math:`\log\Gamma(1/\beta)`.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the
            generalized normal log-PDF.
        """
        x = context[self._parameters["x"]]
        mu = context[self._parameters["mean"]]
        alpha = context[self._parameters["alpha"]]
        beta = context[self._parameters["beta"]]

        log_norm = pt.log(beta) - math.log(2.0) - pt.log(alpha) - pt.gammaln(1.0 / beta)
        return cast(
            TensorVar,
            log_norm - (pt.abs(x - mu) / alpha) ** beta,
        )

    def normalization_expression(  # ty: ignore[lost-keyword-for-regular-parameter]
        self, context: Context, observable_name: str
    ) -> TensorVar | None:
        r"""
        Analytic antiderivative of the generalized normal PDF.

        The antiderivative of the fully normalized :meth:`likelihood` density is
        the centered CDF

        .. math::

            F(x) = \frac{1}{2}\,\operatorname{sign}(x-\mu)\,
            P\!\left( \frac{1}{\beta}, \left(\frac{|x-\mu|}{\alpha}\right)^\beta \right)

        where :math:`P(a, z)` is the regularized lower incomplete gamma function
        (``pt.gammainc``). The :math:`1/M` normalization constant of the density
        collapses the antiderivative's prefactor to exactly :math:`1/2`, so
        :math:`F(+\infty) - F(-\infty) = 1`. The framework evaluates
        :math:`F(\text{upper}) - F(\text{lower})` to renormalize over a finite
        observable domain, which is exact and avoids the Gauss-Legendre
        quadrature fallback.

        Returns None (deferring to quadrature) when the matching observable is
        not this distribution's ``x``, since the antiderivative is only defined
        with respect to ``x``, and when ``mean``, ``alpha`` or ``beta`` depends on
        that observable, since the CDF difference then is not the integral.

        Args:
            context: Mapping of names to pytensor variables.
            observable_name: Name of the observable to integrate over.

        Returns:
            Symbolic antiderivative expression, or None for numerical fallback.
        """
        if not self._closed_form_applies(
            context, observable_name, "x", ("mean", "alpha", "beta")
        ):
            return None

        x = context[self._parameters["x"]]
        mu = context[self._parameters["mean"]]
        alpha = context[self._parameters["alpha"]]
        beta = context[self._parameters["beta"]]

        # F(x) = 0.5 * sign(x - mu) * P(1/beta, (|x-mu|/alpha)^beta); the
        # regularized lower incomplete gamma P is pt.gammainc.
        return cast(
            TensorVar,
            0.5
            * pt.sign(x - mu)
            * pt.gammainc(1.0 / beta, (pt.abs(x - mu) / alpha) ** beta),
        )


class MultivariateNormalDist(Distribution):
    r"""
    Multivariate normal (Gaussian) probability distribution.

    The density of the :math:`k` variates :math:`\mathbf{x}` is

    .. math::

        f(\mathbf{x}; \boldsymbol\mu, \boldsymbol\Sigma) =
        \frac{1}{\sqrt{(2\pi)^k \det\boldsymbol\Sigma}}
        \exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol\mu)^{\mathsf{T}}
        \boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\right)

    with a symmetric, positive-definite :math:`k \times k` covariance matrix
    :math:`\boldsymbol\Sigma`.

    Every entry of ``x``, ``mean`` and ``covariances`` is a parameter name or a
    number. ``covariances`` must be symmetric entry by entry: entry
    :math:`(i, j)` and entry :math:`(j, i)` are the same number or the same
    name, and only the lower triangle enters the density. A numeric
    ``covariances`` must be positive-definite. One whose entries come from
    parameters is checked only when evaluated: where it is not
    positive-definite, the log density is NaN.

    The density is normalized over :math:`\mathbb{R}^k`, which is the
    normalization when no variate has a bounded range. A variate with a
    bounded range (a data axis with a finite ``min`` or ``max``, or a range
    from the analysis domains) needs normalization over a box, which has no
    closed form for a correlated :math:`\boldsymbol\Sigma`; pyhs3 then raises
    the ``NotImplementedError`` of multi-dimensional normalization
    (`#214 <https://github.com/scipp-atlas/pyhs3/issues/214>`_). ROOT's
    ``RooMultiVarGaussian`` ignores the variables' ranges and normalizes over
    :math:`\mathbb{R}^k` in that case.

    Parameters:
        x (list[str | float]): The :math:`k` variates :math:`\mathbf{x}`.
        mean (list[str | float]): The :math:`k` means :math:`\boldsymbol\mu`.
        covariances (list[list[str | float]]): The :math:`k` rows of
            :math:`\boldsymbol\Sigma`, each of length :math:`k`.

    ROOT Reference:
        :root:`RooMultiVarGaussian`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.multivariate-normal-distribution"

    variates: ClassVar[tuple[str, ...]] = ("x",)

    type: Literal["multivariate_normal_dist"] = "multivariate_normal_dist"
    x: list[str | float | int] = Field(min_length=1)
    mean: list[str | float | int]
    covariances: list[list[str | float | int]] = Field(
        json_schema_extra={"preprocess": False}
    )

    @model_validator(mode="after")
    def _register_covariances(self) -> MultivariateNormalDist:
        """Check the shapes and symmetry of the fields; register the lower triangle of ``covariances``."""
        k = len(self.x)
        if len(self.mean) != k:
            msg = f"mean has {len(self.mean)} entries, but x has {k}"
            raise ValueError(msg)
        if len(self.covariances) != k or any(len(row) != k for row in self.covariances):
            msg = f"covariances must be {k} rows of {k} entries, one per variate"
            raise ValueError(msg)
        for i in range(k):
            for j in range(i):
                if self.covariances[i][j] != self.covariances[j][i]:
                    msg = (
                        f"covariances must be symmetric: entry ({i}, {j}) is "
                        f"{self.covariances[i][j]!r} but entry ({j}, {i}) is "
                        f"{self.covariances[j][i]!r}"
                    )
                    raise ValueError(msg)
        if not any(isinstance(v, str) for row in self.covariances for v in row):
            try:
                np.linalg.cholesky(np.array(self.covariances, dtype=np.float64))
            except np.linalg.LinAlgError:
                msg = "covariances must be positive-definite"
                raise ValueError(msg) from None
        # Only the lower triangle enters the density; the upper one equals it.
        for i in range(k):
            for j in range(i + 1):
                key = f"covariances[{i}][{j}]"
                value = self.covariances[i][j]
                if isinstance(value, str):
                    self._parameters[key] = value
                    continue
                constant_name = f"constant_{self.name}_{key}"
                self._parameters[key] = constant_name
                self._constants_values[constant_name] = value
        return self

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the multivariate normal PDF.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: The exponential of :meth:`log_likelihood`.
        """
        return cast(TensorVar, pt.exp(self.log_likelihood(context)))

    def log_likelihood(self, context: Context) -> TensorVar:
        r"""
        Builds a symbolic expression for the multivariate normal log-PDF.

        With the Cholesky factor :math:`\boldsymbol\Sigma = LL^{\mathsf{T}}`
        and :math:`\mathbf{z}` the solution of the triangular system
        :math:`L\mathbf{z} = \mathbf{x} - \boldsymbol\mu`,

        .. math::

            \log f = -\frac{1}{2}\mathbf{z}^{\mathsf{T}}\mathbf{z}
            - \sum_i \log L_{ii} - \frac{k}{2}\log(2\pi),

        so no inverse or determinant of :math:`\boldsymbol\Sigma` is formed.

        Shapes: each variate, mean and covariance entry broadcasts against
        the others, e.g. an observable's ``(N, 1)`` view of N events against a
        parameter batch's ``(1, M)`` view. The residuals are stacked on a last
        axis of length k, shape ``S + (k,)``, and :math:`\boldsymbol\Sigma`
        on two, shape ``B + (k, k)``; the Cholesky factor and triangular
        solve act on those last axes and broadcast ``S`` against ``B``. The
        result has the broadcast shape of ``S`` and ``B``: a scalar for scalar
        inputs, ``(N, 1)`` for observables, ``(N, M)`` with a batch.

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the
            multivariate normal log-PDF.
        """
        k = len(self.x)
        x = self.get_parameter_list(context, "x")
        mean = self.get_parameter_list(context, "mean")
        # S + (k,)
        residuals = pt.stack(
            pt.broadcast_arrays(*(xi - mi for xi, mi in zip(x, mean, strict=True))),
            axis=-1,
        )
        entries = [
            [
                context[self._parameters[f"covariances[{max(i, j)}][{min(i, j)}]"]]
                for j in range(k)
            ]
            for i in range(k)
        ]
        flat = pt.broadcast_arrays(*(entry for row in entries for entry in row))
        # B + (k, k)
        covariance = pt.stack(
            [pt.stack(flat[i * k : (i + 1) * k], axis=-1) for i in range(k)], axis=-2
        )
        # NaN, not an exception, where the covariance is not positive-definite.
        lower = linalg.cholesky(covariance, lower=True, on_error="nan")
        z = linalg.solve_triangular(lower, residuals, lower=True, b_ndim=1)
        log_det_half = pt.sum(pt.log(pt.diagonal(lower, axis1=-2, axis2=-1)), axis=-1)
        return cast(
            TensorVar,
            -0.5 * pt.sum(z**2, axis=-1)
            - log_det_half
            - 0.5 * k * math.log(2.0 * math.pi),
        )

    def _closed_form_normalization(
        self, matching: list[tuple[str, TensorVar, TensorVar]]
    ) -> None:
        """Require that the closed-form density is normalized over ``matching``.

        It is when every matching name is a variate whose range is the whole
        real line, given by constant infinite bounds.

        Args:
            matching: (name, lower, upper), as returned by _matching_observables().

        Raises:
            NotImplementedError: If a variate has a bounded range, or an
                observable reaches the density through another field, so the
                normalization is multi-dimensional.
        """
        variates = set(self.variate_names())
        if not all(
            name in variates
            and isinstance(lower, TensorConstant)
            and isinstance(upper, TensorConstant)
            and np.all(np.isneginf(lower.data))
            and np.all(np.isposinf(upper.data))
            for name, lower, upper in matching
        ):
            raise multidimensional_normalization_error(
                [name for name, _, _ in matching]
            )

    def _normalization_integral_for(
        self,
        raw: TensorVar,
        context: Context,
        matching: list[tuple[str, TensorVar, TensorVar]],
    ) -> TensorVar:
        """1, the integral of the closed-form density over the real line in every variate.

        Raises:
            NotImplementedError: Where the normalization is multi-dimensional
                (see ``_closed_form_normalization``).
        """
        del raw, context
        self._closed_form_normalization(matching)
        return cast(TensorVar, pt.constant(1.0, dtype="float64"))

    def _log_normalization_integral_for(
        self,
        context: Context,
        matching: list[tuple[str, TensorVar, TensorVar]],
    ) -> TensorVar:
        """0, the log of :meth:`_normalization_integral_for`.

        Raises:
            NotImplementedError: Where the normalization is multi-dimensional
                (see ``_closed_form_normalization``).
        """
        del context
        self._closed_form_normalization(matching)
        return cast(TensorVar, pt.constant(0.0, dtype="float64"))


# Registry of basic distributions
distributions: dict[str, type[Distribution]] = {
    "gaussian_dist": GaussianDist,
    "normal_dist": NormalDist,
    "uniform_dist": UniformDist,
    "poisson_dist": PoissonDist,
    "poisson_continuous_dist": PoissonContinuousDist,
    "exponential_dist": ExponentialDist,
    "lognormal_dist": LogNormalDist,
    "generalized_normal_dist": GenNormalDist,
    "landau_dist": LandauDist,
    "multivariate_normal_dist": MultivariateNormalDist,
}

# Define what should be exported from this module
__all__ = [
    "ExponentialDist",
    "GaussianDist",
    "GenNormalDist",
    "LandauDist",
    "LogNormalDist",
    "MultivariateNormalDist",
    "NormalDist",
    "PoissonContinuousDist",
    "PoissonDist",
    "UniformDist",
    "distributions",
]

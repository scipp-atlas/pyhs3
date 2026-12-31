# pylint: disable=too-many-lines
"""
Composite distribution implementations.

Provides classes for handling composite probability distributions that combine
multiple other distributions, including mixtures and products of distributions,
and the combined and array distributions of HS3 v0.3.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
import pytensor.tensor as pt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from pyhs3.axes import BinnedAxes, CategoricalAxis
from pyhs3.base import DecayType, HasInternalNodes, ResolutionModel, balanced_sum
from pyhs3.context import Context
from pyhs3.data import BinnedData, CombinedData, Datum, check_selection_keys
from pyhs3.distributions import basic, mathematical
from pyhs3.distributions.core import Distribution, LogProbTerms
from pyhs3.distributions.histfactory import poisson_log_pmf
from pyhs3.normalization import (
    gauss_legendre_bin_integrals,
    gauss_legendre_log_integral,
    require_finite_bounds,
)
from pyhs3.typing.aliases import TensorVar

if TYPE_CHECKING:
    from pyhs3.distributions import Distributions


def _stable_logsumexp(
    x: TensorVar, axis: int, weights: TensorVar | None = None
) -> TensorVar:
    """Numerically stable log-sum-exp, built explicitly instead of via ``pt.logsumexp``.

    ``pt.logsumexp`` lowers to the literal ``log(sum(exp(x)))`` graph; the
    protection against overflow/underflow is not part of that graph but is
    instead an emergent property of the ``local_log_sum_exp`` graph rewrite,
    which only runs in the stabilize/specialize passes under ``FAST_RUN``.
    Any mode that skips those passes (e.g. ``FAST_COMPILE``, which
    ``Model``/``Workspace.model()`` expose to callers via ``mode=``) silently
    loses the protection. Building the max-shifted form here makes the
    stability structural rather than rewrite-dependent. See
    https://github.com/scipp-atlas/pyhs3/issues/277 for the failure mode and
    https://github.com/pymc-devs/pytensor/issues/2288 for the tracked
    upstream request for a stable-by-construction ``logsumexp``.

    With ``weights``, the reduction is log(sum(weights * exp(x))): each term
    enters the sum multiplied by the corresponding entry of ``weights``, which
    may be negative or zero.  This is how :class:`MixtureDist` evaluates
    log(sum_i c_i f_i) with ``x = log f`` and ``weights = c``.  The max shift
    is taken over the entries of ``x`` with a nonzero weight only, so every
    weighted exp(x - m) stays <= 1 and the result is stable in the same
    regimes: a zero-weight term far above the weighted ones would otherwise
    set the shift and underflow every weighted term to 0.0, giving -inf
    where the result is finite.  The weights enter linearly: the derivative
    with respect to a weight is exp(x - m) / sum, finite even where the
    weight is exactly zero (unlike writing the term as log|w| + x, whose
    derivative 1/w is infinite there).  A zero-weight term can sit above the
    shift, so its exp(x - m) is capped at exp(L) with L half the log of the
    largest float: the term still adds 0 * exp(L) = 0, never 0 * inf = NaN,
    and its weight's derivative stays finite.  The cap binds only more than
    L above every weighted term, where that derivative exceeds exp(L) / sum
    and is reported as exp(L) / sum instead; half the log of the largest
    float leaves room to multiply two such derivatives without overflow.  A negative total gives NaN (log of a
    negative number), surfacing a density that is negative somewhere; a total
    of exactly zero gives -inf.  When positive and negative terms nearly
    cancel, the relative precision of the total is limited by that
    cancellation, as it is for the probability-space sum.

    Args:
        x: Tensor to reduce.
        axis: Axis to reduce over.
        weights: Optional tensor broadcastable to ``x`` holding each term's
            weight.  ``None`` means every weight is one.

    Returns:
        log(sum(exp(x), axis=axis)), stable against underflow (large
        negative x, the case relevant to :class:`MixtureDist`) and overflow
        (large positive x). Reduces to -inf (not NaN) when every entry along
        axis is -inf: the ``pt.isinf`` guard below substitutes 0.0 for the
        max in that slice so the subsequent subtraction is ``-inf - 0.0``
        rather than ``-inf - -inf`` (NaN). The *value* is finite there, but
        its gradient is not: d/ds log(s) diverges as s = sum(exp(x - safe_m))
        approaches 0, so the gradient at an all-(-inf) point is NaN. That is
        a genuine singularity of log at its domain boundary -- present in
        any logsumexp implementation, not an artifact of the guard above
        (whose own gradient contribution stays finite; see the
        ``_stable_logsumexp`` tests in ``tests/test_distributions.py``).
    """
    if weights is None:
        m = pt.max(x, axis=axis, keepdims=True)
        safe_m = pt.switch(pt.isinf(m), 0.0, m)
        shifted = pt.exp(x - safe_m)
    else:
        # x and weights broadcast to their common shape here; the shift
        # comes from the weighted entries only (see the docstring).
        weighted = pt.switch(pt.neq(weights, 0.0), x, -np.inf)
        m = pt.max(weighted, axis=axis, keepdims=True)
        safe_m = pt.switch(pt.isinf(m), 0.0, m)
        cap = 0.5 * np.log(np.finfo(x.dtype).max)
        shifted = weights * pt.exp(pt.minimum(x - safe_m, cap))
    result = safe_m + pt.log(pt.sum(shifted, axis=axis, keepdims=True))
    return cast(TensorVar, pt.squeeze(result, axis=axis))


def _weighted_logsumexp(
    log_terms: Sequence[TensorVar], weights: Sequence[TensorVar]
) -> TensorVar:
    """log(Σᵢ wᵢ·exp(log_termsᵢ)) via :func:`_stable_logsumexp`, term by term.

    ``log_terms[i]`` and ``weights[i]`` belong to the same summand.  The log
    terms share a shape (e.g. ``(N, M)`` per event, ``(N, 1)`` for an
    observable with scalar parameters, or a scalar); terms of different
    types are first broadcast against each other.  Each weight is a scalar
    or a parameter batch (``(M,)`` or a ``(1, M)`` view).  The weights are
    padded with leading broadcastable axes to the terms' rank, (1, 1) or
    (1, M), and given a common shape among themselves only, so that their
    stack ``(n_summands, 1, 1 or M)`` broadcasts against the stacked terms
    ``(n_summands, N, M)``; the reduction over the stacking axis gives the
    terms' shape back.  Broadcasting each weight to its term's full shape
    would need that term's symbolic shape, which is slow to build for large
    expressions.
    """
    if len({term.type for term in log_terms}) > 1:
        log_terms = list(pt.broadcast_arrays(*log_terms))
    ndim = max(term.ndim for term in log_terms)
    padded = [
        weight.dimshuffle(("x",) * (ndim - weight.ndim) + tuple(range(weight.ndim)))
        if weight.ndim < ndim
        else weight
        for weight in weights
    ]
    if len({weight.type for weight in padded}) > 1:
        padded = list(pt.broadcast_arrays(*padded))
    return _stable_logsumexp(
        pt.stack(log_terms, axis=0), axis=0, weights=pt.stack(padded, axis=0)
    )


class MixtureDist(Distribution):
    r"""
    Mixture of probability distributions.

    Implements a weighted combination of multiple distributions following ROOT's RooAddPdf.
    Supports both N and N-1 coefficient configurations where :math:`N` represents number of distributions (`summands`):

    **N-1 coefficients:**

    .. math::

        f(x) = \sum_{i=1}^{n-1} c_i \cdot f_i(x) + (1 - \sum_{i=1}^{n-1} c_i) \cdot f_n(x)

    **N coefficients:**

    .. math::

        f(x) = \frac{\sum_{i=1}^{n} c_i \cdot f_i(x)}{\sum_{i=1}^{n} c_i}

    **N coefficients with `ref_coef_norm`:**

    .. math::

        f(x) = \frac{\sum_{i=1}^{n} c_i \cdot f_i(x)}{\sum_{j \in \text{ref\_coef\_norm}} c_j}

    Both log-space paths build log(Σcᵢfᵢ) via logsumexp over each summand's
    own log-space expression rather than pt.log of the probability-space
    sum, so they stay finite even when every component underflows to 0.0:
    :meth:`log_prob_terms` for an extended mixture in the joint likelihood,
    and :meth:`log_likelihood` (behind
    :meth:`~pyhs3.distributions.Distribution.log_expression`, used for
    non-extended mixtures and standalone evaluation), which reads the
    summands' log-space tensors from the context (see
    https://github.com/scipp-atlas/pyhs3/issues/282).

    Parameters:
        coefficients (list[str]): Names of coefficient parameters.
        summands (list[str]): Names of component distributions.
        extended (bool): Whether the mixture is extended, i.e. carries a
            Poisson term for the number of events with the coefficient sum as
            its rate. Required for N coefficients, where it alone decides; with
            N coefficients and ``extended=False`` the coefficients sum to
            (approximately) one. Must be False for N-1 coefficients, where it
            may be omitted.
        ref_coef_norm (list[str] | None): Optional list of coefficient names for custom normalization.
            Only valid when using N coefficients (extended=True).

    ROOT Reference:
        :root:`RooAddPdf`
    """

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:mixture-distribution"

    type: Literal["mixture_dist"] = "mixture_dist"
    summands: list[str]
    coefficients: list[str]
    extended: bool = False
    ref_coef_norm: list[str] | None = Field(
        default=None, json_schema_extra={"preprocess": False}
    )

    # PyTensor nodes built by the most recent likelihood() call, reused by
    # unnormalized_expression() and expected_yield() so that model.log_prob
    # shares the same subgraphs instead of building duplicates the compiler
    # then has to merge (a measurable compile-time cost on large workspaces).
    # Components are already-normalized densities; re-normalizing over the
    # observables they depend on would add a redundant integral.
    _normalizable: bool = PrivateAttr(default=False)
    _cached_unnorm_expr: TensorVar | None = PrivateAttr(default=None)
    _cached_nu_expr: TensorVar | None = PrivateAttr(default=None)

    # Per-summand coefficient nodes (context[coeff] for each entry in
    # self.coefficients, N==N case only), cached alongside _cached_unnorm_expr
    # so that log_prob_terms can build the log-space logsumexp directly from
    # the same coefficient tensors used in the probability-space sum, rather
    # than re-resolving them from a context it is not given.
    _cached_coeffs: list[TensorVar] | None = PrivateAttr(default=None)

    # The caches above are set by this object's own likelihood() call and read
    # by its log_prob_terms(); an alias sharing another mixture's expression
    # would never set them.
    share_identical_expressions: ClassVar[bool] = False

    @model_serializer(mode="wrap")
    def serialize_model(self, handler: Callable[[Any], Any]) -> Any:
        """Do not serialize ref_coef_norm if it is unspecified (None)."""
        data = handler(self)
        if self.ref_coef_norm is None:
            # exclude_none / exclude may already have dropped the key.
            data.pop("ref_coef_norm", None)
        return data

    @field_validator("ref_coef_norm", mode="before")
    @classmethod
    def split_comma_separated_ref_coef_norm(cls, v: object) -> object:
        """Convert comma-separated string to list for ref_coef_norm."""
        if isinstance(v, str):
            v = v.strip()
            return None if v == "" else v.split(",")
        return v

    @field_validator("ref_coef_norm", mode="after")
    @classmethod
    def validate_ref_coef_norm_usage(
        cls, ref_coef_norm: list[str] | None, info: ValidationInfo
    ) -> list[str] | None:
        """Validate that ref_coef_norm is only used with N=N coefficient case."""
        if ref_coef_norm is not None:
            # Get summands and coefficients from the values being validated
            summands = info.data.get("summands", [])
            coefficients = info.data.get("coefficients", [])
            n_coeffs = len(coefficients)
            n_summands = len(summands)

            if n_coeffs != n_summands:
                msg = (
                    f"ref_coef_norm can only be used with N coefficients and N summands "
                    f"(N={n_summands}), but got {n_coeffs} coefficients."
                )
                raise ValueError(msg)

        return ref_coef_norm

    @field_serializer("ref_coef_norm")
    def serialize_ref_coef_norm(self, ref_coef_norm: list[str] | None) -> str | None:
        """Convert list back to comma-separated string for serialization."""
        if ref_coef_norm is None:
            return None
        return ",".join(ref_coef_norm)

    @field_validator("coefficients", mode="after")
    @classmethod
    def validate_coefficient_count(
        cls, coefficients: list[str], info: ValidationInfo
    ) -> list[str]:
        """Validate that coefficient count matches summand count appropriately."""
        # Get summands from the values being validated
        summands = info.data.get("summands", [])
        n_coeffs = len(coefficients)
        n_summands = len(summands)

        if n_coeffs not in (n_summands, n_summands - 1):
            msg = (
                f"Invalid coefficient configuration: {n_coeffs} coefficients "
                f"for {n_summands} summands. Must have N ({n_summands}) or "
                f"N-1 ({n_summands - 1}) coefficients."
            )
            raise ValueError(msg)

        return coefficients

    @model_validator(mode="after")
    def validate_extended_matches_coefficients(self) -> MixtureDist:
        """Validate that extended matches coefficient configuration.

        HS3 v0.3 requires ``extended`` when there are as many coefficients as
        summands, and requires it to be false, if given, with one coefficient
        fewer; see
        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md
        """
        n_coeffs = len(self.coefficients)
        n_summands = len(self.summands)

        if n_coeffs == n_summands:
            if "extended" not in self.model_fields_set:
                msg = (
                    f"extended is required when N coefficients = N summands "
                    f"({n_coeffs} coefficients, {n_summands} summands)."
                )
                raise ValueError(msg)
        elif self.extended:
            msg = (
                f"extended must be False when N-1 coefficients with N summands "
                f"({n_coeffs} coefficients, {n_summands} summands)."
            )
            raise ValueError(msg)

        return self

    def likelihood(self, context: Context) -> TensorVar:
        """
        Builds a symbolic expression for the mixture distribution.

        Handles both N and N-1 coefficient cases:
        - N-1 coefficients: Traditional approach with automatic normalization
        - N coefficients: Direct summation with optional custom normalization

        Args:
            context (dict): Mapping of names to pytensor variables.

        Returns:
            pytensor.tensor.variable.TensorVariable: Symbolic representation of the mixture PDF.
        """
        n_coeffs = len(self.coefficients)
        n_summands = len(self.summands)

        if n_coeffs == n_summands:
            # N coefficients case: direct summation with normalization

            # Calculate the mixture sum (unnormalized: Σ cᵢ fᵢ)
            coeff_tensors = [context[coeff] for coeff in self.coefficients]
            mixture_terms = [
                coeff_tensor * context[summand]
                for coeff_tensor, summand in zip(
                    coeff_tensors, self.summands, strict=True
                )
            ]
            mixturesum = balanced_sum(mixture_terms, pt.constant(0.0))

            # Cache the unnormalized Σcᵢfᵢ so that model.log_prob can build
            # the extended log-likelihood as Σⱼ log(Σcᵢfᵢ(xⱼ)) - nu without
            # introducing a separate pt.log(nu) node that triggers costly
            # optimizer rewrites when combined with log(Σcᵢfᵢ/nu).
            self._cached_unnorm_expr = mixturesum
            # Cache the per-summand coefficient nodes (same order as
            # self.summands) so log_prob_terms can build the log-space
            # equivalent Σᵢ cᵢfᵢ = logsumexp(log cᵢ + log fᵢ) directly, which
            # stays finite where the probability-space fᵢ underflow to 0.0.
            self._cached_coeffs = coeff_tensors

            # Handle normalization
            if self.ref_coef_norm is not None:
                # Custom normalization using specified coefficients
                norm_sum = balanced_sum(
                    [context[norm_coeff] for norm_coeff in self.ref_coef_norm],
                    pt.constant(0.0),
                )
                # Cache the normalisation sum so expected_yield() can reuse
                # the same PyTensor node rather than building a duplicate
                # summation subgraph that the compiler then has to merge.
                self._cached_nu_expr = norm_sum
                mixturesum = mixturesum / norm_sum
            else:
                # Standard normalization: divide by sum of all coefficients
                coeffsum = balanced_sum(
                    [context[coeff] for coeff in self.coefficients],
                    pt.constant(0.0),
                )
                # Cache so expected_yield() reuses this node.
                self._cached_nu_expr = coeffsum
                mixturesum = mixturesum / coeffsum

        else:
            # N-1 coefficients case: traditional approach with automatic last term
            coeffsum = balanced_sum(
                [context[coeff] for coeff in self.coefficients], pt.constant(0.0)
            )

            # First N-1 terms
            mixture_terms = [
                context[coeff] * context[self.summands[i]]
                for i, coeff in enumerate(self.coefficients)
            ]

            # Add the last term with remaining coefficient
            last_index = len(self.summands) - 1
            f_last = context[self.summands[last_index]]
            mixture_terms.append((1 - coeffsum) * f_last)

            mixturesum = balanced_sum(mixture_terms, pt.constant(0.0))

        return mixturesum

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        Log-space mixture density built from the summands' log-densities.

        Evaluates log(Σᵢ wᵢ·fᵢ) as a weighted logsumexp over each summand's
        log-space tensor (``context.log_density(summand)``) rather than
        ``pt.log`` of the probability-space sum, so it stays finite where
        every fᵢ underflows to 0.0.  The weights are the same as in
        :meth:`likelihood`:

        - N coefficients: wᵢ = cᵢ / Σⱼcⱼ, or cᵢ / Σ_{j ∈ ref_coef_norm} cⱼ.
        - N-1 coefficients: wᵢ = cᵢ for the first N-1 summands and
          w_N = 1 - Σᵢcᵢ for the last.

        The weights enter linearly (see ``_stable_logsumexp``), so negative
        weights are allowed: the result is NaN exactly where the mixture
        density itself is negative.

        Args:
            context: Mapping of names to pytensor variables, with the
                summands' log-space tensors registered by the model builder.

        Returns:
            TensorVar: Log of the mixture PDF, with the summands' shape.
        """
        log_terms = [context.log_density(summand) for summand in self.summands]
        return _weighted_logsumexp(log_terms, self._weights(context))

    def _weights(self, context: Context) -> list[TensorVar]:
        """The weight wᵢ of each summand, as :meth:`log_likelihood` lists them."""
        if len(self.coefficients) == len(self.summands):
            # likelihood() fills the coefficient and yield caches that
            # log_prob_terms() and expected_yield() read; reuse its nodes.
            self.likelihood(context)
            coeffs = cast(list[TensorVar], self._cached_coeffs)
            nu = cast(TensorVar, self._cached_nu_expr)
            return [coeff / nu for coeff in coeffs]
        coeffs = [context[coeff] for coeff in self.coefficients]
        last = 1 - balanced_sum(coeffs, pt.constant(0.0))
        return [*coeffs, cast(TensorVar, last)]

    def expected_yield(self, context: Context) -> TensorVar:
        """
        Compute the total expected yield nu in the extended case.

        - N coefficients case: nu = sum(coefficients) or sum(ref_coef_norm) if specified
        - N-1 coefficients case: not defined (extended=False always)

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            Expected yield (nu) for extended likelihood

        Raises:
            RuntimeError: If called on non-extended PDF
        """
        if not self.extended:
            msg = "expected_yield only valid for extended PDFs"
            raise RuntimeError(msg)

        # Reuse the normalisation sum cached by likelihood() to avoid building
        # a duplicate PyTensor summation subgraph (which would slow compilation).
        if self._cached_nu_expr is not None:
            return self._cached_nu_expr

        # Fallback: likelihood() hasn't been called yet, compute fresh.
        coeff_names = (
            self.ref_coef_norm if self.ref_coef_norm is not None else self.coefficients
        )
        return balanced_sum([context[coeff] for coeff in coeff_names], pt.constant(0.0))

    def unnormalized_expression(self, context: Context) -> TensorVar:
        """Return the unnormalized mixture Σcᵢfᵢ (before dividing by Σcᵢ).

        After :meth:`likelihood` has been called this just returns the cached
        intermediate result.  This is a probability-space quantity: for the
        per-event log-likelihood, :meth:`log_prob_terms` builds
        log(Σcᵢfᵢ(xⱼ)) directly from each summand's own log-space expression
        via logsumexp instead of taking ``pt.log`` of this sum, so that the
        result stays finite where the probability-space fᵢ(xⱼ) underflow to
        0.0.  This method remains available for callers wanting the raw
        probability-space value itself.

        The Poisson yield term enters the likelihood once per channel and
        involves the observed event count, so it is assembled by
        :meth:`pyhs3.Model.log_prob` (which owns the channel-dataset
        pairing) through :meth:`log_prob_terms`, rather than multiplied into
        the per-event density, where it would be overcounted when summing
        over events.
        """
        if self._cached_unnorm_expr is not None:
            return self._cached_unnorm_expr

        # Fallback: recompute (likelihood() hasn't been called yet).
        unnorm_terms = [
            context[coeff] * context[self.summands[i]]
            for i, coeff in enumerate(self.coefficients)
        ]
        return balanced_sum(unnorm_terms, pt.constant(0.0))

    def log_prob_terms(  # pylint: disable=redefined-outer-name  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        expressions: Mapping[str, TensorVar],
        log_expressions: Mapping[str, TensorVar],
        distributions: Distributions,
    ) -> LogProbTerms:
        """
        Extended-likelihood contributions for the mixture.

        For an extended mixture the per-channel log-likelihood is built from
        the unnormalized mixture and the expected yield:

            Σⱼ log(Σᵢcᵢfᵢ(xⱼ))  -  nu

        which simplifies from Σⱼ log(Σᵢcᵢfᵢ(xⱼ)/nu) + N·log(nu) - nu (the
        log(nu) terms cancel).  This is algebraically identical to the full
        extended likelihood but avoids introducing pt.log(nu) into the graph,
        preventing costly optimizer rewrite cascades triggered by
        log(a/b) + N·log(b).  For weighted data this form also reproduces
        RooFit's sum-of-weights convention: weighting the log(Σᵢcᵢfᵢ) term
        gives Σⱼwⱼ·log(PDF) + (Σwⱼ)·log(nu) - nu.

        log(Σᵢcᵢfᵢ(xⱼ)) is evaluated as logsumexp(log cᵢ + log fᵢ(xⱼ)) using
        each summand's own log-space expression (``log_expressions``) rather
        than ``pt.log`` of the probability-space sum
        (``_cached_unnorm_expr``).  fᵢ(xⱼ) can underflow to 0.0 in
        float64 for xⱼ far in a component's tail, which would make every
        cᵢfᵢ(xⱼ) — and hence their sum — exactly 0.0 and ``pt.log`` of it
        ``-inf``, even though log fᵢ(xⱼ) itself is finite.  Building the sum
        in log space keeps it finite in that regime.  The log cᵢ + log fᵢ(xⱼ)
        terms are stacked on a new leading axis (shape ``(n_summands, N, M)``
        for ``N`` events and parameter-batch size ``M``, matching the
        per-event shape documented on :class:`LogProbTerms`) and reduced with
        ``_stable_logsumexp`` over that axis, giving the ``(N, M)``
        per-event term.  ``_stable_logsumexp`` is used instead of
        ``pt.logsumexp`` because the latter's stability is an emergent
        property of a graph rewrite that only runs under ``FAST_RUN`` (see
        ``_stable_logsumexp``'s docstring and
        https://github.com/scipp-atlas/pyhs3/issues/277).

        Coefficients may be negative: HS3 defines the mixture as Σᵢcᵢfᵢ
        without restricting the sign of cᵢ (and c_n = 1 - Σcᵢ can be negative
        by construction), and RooFit's RooAddPdf accepts it.  The terms are
        therefore log fᵢ(xⱼ), reduced with the cᵢ as linear weights, so the
        result equals log(Σᵢcᵢfᵢ(xⱼ)) whenever that sum is positive and is NaN
        where it is negative (see
        https://github.com/scipp-atlas/pyhs3/issues/348).  Keeping cᵢ linear
        also keeps the gradient with respect to cᵢ finite at cᵢ = 0, the
        usual starting point of e.g. a spurious-signal yield.

        The data-only -log(N!) constant is omitted and N_eff = Σwⱼ is used
        for weighted data; both are RooFit conventions adopted because HS3
        does not specify the extended term exactly.  See
        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/91
        and https://github.com/scipp-atlas/pyhs3/issues/241.

        Non-extended mixtures contribute the default per-event log(PDF).
        """
        if not self.extended:
            return super().log_prob_terms(expressions, log_expressions, distributions)

        if (
            self._cached_unnorm_expr is None
            or self._cached_nu_expr is None
            or self._cached_coeffs is None
        ):
            msg = (
                f"log_prob_terms for extended mixture '{self.name}' requires "
                f"likelihood() to have been called (the model graph build does "
                f"this) so the unnormalized mixture and yield nodes exist."
            )
            raise RuntimeError(msg)

        # Each log f_i has the per-event shape (N, M); each coefficient is a
        # scalar or a (M,) batch.  The weighted reduction over the summands
        # gives the (N, M) per-event term.
        per_event_term = _weighted_logsumexp(
            [log_expressions[summand] for summand in self.summands],
            self._cached_coeffs,
        )

        return LogProbTerms(
            per_event=[per_event_term],
            channel=[-self._cached_nu_expr],
        )


class MixtureModel(MixtureDist, ResolutionModel):
    r"""
    Mixture model: a weighted sum of resolution models or model densities.

    .. math::

        \text{MixtureModel}(x) = \sum_{i=1}^{n} c_i\,m_i(x),

    with :math:`c_n = 1 - \sum_{i=1}^{n-1} c_i` when one coefficient fewer
    than summands is given. It evaluates as a :class:`MixtureDist` with the
    same ``summands``, ``coefficients`` and ``extended``, and it has no
    ``ref_coef_norm``. Its summands may be functions, such as
    :class:`~pyhs3.functions.GaussModelFunction`; their densities over the
    real line then enter the sum, not renormalized over the domain.

    When every summand is a :class:`~pyhs3.base.ResolutionModel`, the mixture
    is one too, as RooFit's ``RooAddModel``: a
    :class:`~pyhs3.distributions.DecayDist` may name it as its
    ``resolutionModel``, and by linearity of the convolution,
    :math:`B * \sum_i w_i m_i = \sum_i w_i (B * m_i)` with the weights
    :math:`w_i` of :meth:`MixtureDist.log_likelihood`. A
    :class:`~pyhs3.Workspace` resolves the summands to their objects. For a
    mixture of a ``truth_model_function`` and a ``gauss_model_function``,
    RooFit weights the Gaussian convolution twice as much, since
    ``RooGaussModel`` computes twice :math:`B * m_i` before normalization;
    this implementation follows the HS3 definition.

    HS3 v0.3 marks this type provisional.

    ROOT Reference:
        :root:`RooAddModel`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.mixture-model"

    type: Literal["mixture_model"] = "mixture_model"  # ty: ignore[incompatible-attribute-override]
    # HS3 defines no ref_coef_norm for mixture_model: only None validates.
    ref_coef_norm: None = Field(default=None, json_schema_extra={"preprocess": False})
    _summand_models: list[ResolutionModel] | None = PrivateAttr(default=None)

    @property
    def summand_models(self) -> list[ResolutionModel]:
        """The resolution models ``summands`` names, as the workspace resolved them."""
        if self._summand_models is None:
            msg = (
                f"mixture_model '{self.name}' is no resolution model: its "
                f"summands {self.summands} are not all resolution models a "
                "Workspace resolved"
            )
            raise RuntimeError(msg)
        return self._summand_models

    def resolve(self, targets: list[ResolutionModel] | None) -> None:
        """Set the resolution models ``summands`` names, in order.

        ``None`` clears them: the mixture is then no resolution model.
        """
        self._summand_models = targets

    def log_decay_convolution(
        self,
        context: Context,
        t: TensorVar,
        tau: TensorVar,
        decay_type: DecayType,
    ) -> TensorVar:
        r""":math:`\log \sum_i w_i (B * m_i)(t)`, a weighted logsumexp of the summands' log convolutions."""
        log_terms = [
            model.log_decay_convolution(context, t, tau, decay_type)
            for model in self.summand_models
        ]
        return _weighted_logsumexp(log_terms, self._weights(context))

    def decay_convolution_antiderivative(
        self,
        context: Context,
        t: TensorVar,
        tau: TensorVar,
        decay_type: DecayType,
    ) -> TensorVar:
        r""":math:`\sum_i w_i F_i(t)` for the summands' antiderivatives :math:`F_i`."""
        terms = [
            weight * model.decay_convolution_antiderivative(context, t, tau, decay_type)
            for weight, model in zip(
                self._weights(context), self.summand_models, strict=True
            )
        ]
        return balanced_sum(terms, pt.constant(0.0))

    def convolution_parameters(self) -> list[str]:
        """The coefficients and the summands' convolution parameters."""
        return [
            *self.coefficients,
            *(
                name
                for model in self.summand_models
                for name in model.convolution_parameters()
            ),
        ]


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
        expressions: Mapping[str, TensorVar],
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
                expressions, log_expressions, distributions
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

    def log_prob_terms(  # pylint: disable=redefined-outer-name  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        expressions: Mapping[str, TensorVar],
        log_expressions: Mapping[str, TensorVar],
        distributions: Distributions,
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

    def log_prob_terms(  # pylint: disable=redefined-outer-name  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        expressions: Mapping[str, TensorVar],
        log_expressions: Mapping[str, TensorVar],
        distributions: Distributions,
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


class CombinedDistComponent(BaseModel):
    """
    The distribution a combined distribution uses for one key.

    Attributes:
        key: One label per entry of the combined distribution's ``columns``
        dist: Name of the sub-distribution used for this key
    """

    model_config = ConfigDict(extra="forbid")

    key: list[str]
    dist: str
    _target: Distribution | None = PrivateAttr(default=None)

    @property
    def target(self) -> Distribution:
        """The distribution ``dist`` names, as the workspace resolved it."""
        if self._target is None:
            msg = f"The distribution '{self.dist}' is not resolved; a Workspace resolves it"
            raise RuntimeError(msg)
        return self._target

    def resolve(self, target: Distribution) -> None:
        """Set the distribution ``dist`` names."""
        self._target = target


#: The names a list of names refers to, directly or through other components,
#: those names included; :meth:`pyhs3.Workspace._reference_walk` builds one.
ReferencedNames = Callable[[Iterable[str]], Iterable[str]]


class CombinedDist(Distribution):
    r"""
    Combined distribution: sub-distributions selected by key.

    HS3 v0.3, Combined distribution
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):

    .. math::

        \text{CombinedPdf}(\{x_c\}) = \prod_{c} \text{PDF}(m_c(\theta), x_c),

    where the product runs over the keys with a sub-data set in the paired
    combined data set. Paired in a likelihood, each component is evaluated on
    the sub-data set with its ``key`` exactly as if paired with it directly,
    and identical factors enter once (union composition); see
    :meth:`pyhs3.Workspace.model`. A combined distribution has no expected
    event count, so it rejects the component ``extended``.

    Evaluated on its own, outside a likelihood, its density is the product
    of its components' densities, each distinct component name once.

    Parameters:
        columns: Names of the selection columns, equal to the ``columns`` of
            the paired combined data set
        components: The sub-distribution of each key
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.sec:combined-distribution"

    model_config = ConfigDict(extra="forbid")

    type: Literal["combined_dist"] = "combined_dist"
    columns: list[str] = Field(..., json_schema_extra={"preprocess": False})
    components: list[CombinedDistComponent] = Field(
        ..., json_schema_extra={"preprocess": False}
    )
    # The components are already-normalized densities, each over its own
    # variates.
    _normalizable: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _depend_on_components(self) -> CombinedDist:
        """Check the keys, and depend on the component distributions."""
        check_selection_keys(
            f"combined_dist '{self.name}'",
            self.columns,
            [component.key for component in self.components],
        )
        self._parameters = {
            f"components[{index}]": component.dist
            for index, component in enumerate(self.components)
        }
        return self

    def factor_pairs(
        self, datum: Datum | float, referenced_names: ReferencedNames
    ) -> list[tuple[Distribution, Datum]]:
        """The factors paired with ``datum``, each with its sub-data set, identical ones once.

        HS3 v0.3, Composition of factors and Combined distribution
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):
        "Identical factors [...] are contained in the set once", and their
        sub-data sets "must supply the same observed values for the variates
        of these factors"; "Two factors of such a set that are not identical
        must not share a variate". Two factors are identical if they have the
        same name or the same
        :meth:`~pyhs3.distributions.Distribution.structural_key`, unless
        their type shares no expressions, which leaves only the name.

        Raises:
            ValueError: For identical factors whose sub-data sets hold
                different values of their variates, non-identical factors
                sharing a variate, or a pairing :meth:`expand` rejects.
            TypeError: For a pairing :meth:`expand` rejects.
        """
        # identity -> (factor, its sub-data set, its variates)
        kept: dict[str, tuple[Distribution, Datum, dict[str, Any]]] = {}
        # variate -> name of the kept factor it belongs to
        users: dict[str, str] = {}
        for factor, sub in self.expand(datum):
            variates = _variates(factor, sub, referenced_names)
            identity = (
                factor.structural_key()
                if factor.share_identical_expressions
                else factor.name
            )
            if identity in kept:
                first, first_sub, first_variates = kept[identity]
                if variates != first_variates:
                    msg = (
                        f"combined_dist '{self.name}': the identical factors "
                        f"'{first.name}' and '{factor.name}' are paired with "
                        f"'{first_sub.name}' and '{sub.name}', which hold "
                        "different observed values for their variates"
                    )
                    raise ValueError(msg)
                continue
            for name in variates:
                if name in users:
                    msg = (
                        f"combined_dist '{self.name}': the factors '{users[name]}' "
                        f"and '{factor.name}' share the variate '{name}' but are "
                        "not identical"
                    )
                    raise ValueError(msg)
                users[name] = factor.name
            kept[identity] = (factor, sub, variates)
        return [(factor, sub) for factor, sub, _ in kept.values()]

    def expand(
        self,
        datum: Datum | float,
        memo: dict[tuple[str, str], list[tuple[Distribution, Datum]]] | None = None,
    ) -> list[tuple[Distribution, Datum]]:
        """Pair each factor with its sub-data set of ``datum``, recursively, each pair once.

        HS3 v0.3, Combined distribution
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):
        ``columns`` "must equal the columns of the paired combined data set,
        in the same order"; "The paired combined data set must not list a
        key that has no entry in components"; a component that is itself a
        combined distribution pairs with a combined sub-data set. A key
        without a sub-data set contributes no factor.

        A component paired with a sub-data set is expanded once, however many
        keys share them: ``memo`` holds the pairs of each (component, sub-data
        set) by name, so components shared through many levels of nesting do
        not multiply out.

        Raises:
            TypeError: For ``datum`` that is no combined data, or a pairing
                ``pairs_of`` rejects.
            ValueError: For different columns, or a key of the data with no
                component.
        """
        if not isinstance(datum, CombinedData):
            paired = repr(datum) if isinstance(datum, int | float) else repr(datum.name)
            msg = (
                f"combined_dist '{self.name}' must be paired with combined data, "
                f"not {paired}"
            )
            raise TypeError(msg)
        if self.columns != datum.columns:
            msg = (
                f"The columns {self.columns} of combined_dist '{self.name}' differ "
                f"from the columns {datum.columns} of the combined data "
                f"'{datum.name}' it is paired with; they must be equal, in the "
                "same order"
            )
            raise ValueError(msg)
        by_key = {tuple(c.key): c for c in self.components}
        memo = {} if memo is None else memo
        # (factor name, data set name) -> the pair
        pairs: dict[tuple[str, str], tuple[Distribution, Datum]] = {}
        for sub in datum.components:
            component = by_key.get(tuple(sub.key))
            if component is None:
                msg = (
                    f"combined data '{datum.name}' lists the key {sub.key}, "
                    "which has no entry in the components of combined_dist "
                    f"'{self.name}'"
                )
                raise ValueError(msg)
            shared = (component.dist, sub.dataset)
            if shared not in memo:
                memo[shared] = cast(
                    list[tuple[Distribution, Datum]],
                    pairs_of(component.target, sub.target, memo),
                )
            for factor, factor_datum in memo[shared]:
                pairs.setdefault(
                    (factor.name, factor_datum.name), (factor, factor_datum)
                )
        return list(pairs.values())

    def _component_names(self) -> list[str]:
        """Each distinct component name once, in order."""
        return list(dict.fromkeys(component.dist for component in self.components))

    def likelihood(self, context: Context) -> TensorVar:
        """Product of the component densities."""
        return cast(
            TensorVar,
            pt.mul(*[context[name] for name in self._component_names()]),
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        """Sum of the component log-densities."""
        return balanced_sum(
            [context.log_density(name) for name in self._component_names()],
            default=cast(TensorVar, pt.constant(0.0)),
        )


class ArrayDistComponent(BaseModel):
    """
    One component of an array distribution.

    Attributes:
        x: Name of the component's observable
        **parameters: The parameters of the component type, each a number
            or a name
    """

    model_config = ConfigDict(extra="allow")

    x: str


#: Fundamental distributions pyhs3 implements, by type, for array_dist.
_FUNDAMENTAL_DISTRIBUTIONS: dict[str, type[Distribution]] = {
    **basic.distributions,
    **mathematical.distributions,
}


class ArrayDist(Distribution, HasInternalNodes):
    r"""
    Array distribution: a product of univariate distributions of one type.

    HS3 v0.3, Array distribution
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):

    .. math::

        \text{ArrayPdf}(\vec{x}) = \prod_{i=1}^{n} m(x_i; p_{i,1},\cdots,p_{i,k}).

    Each component is one factor: a distribution of the type
    ``component_type`` with the component's ``x`` and its parameters, those
    it omits taken from ``default_parameters``. The factors are
    :attr:`factors`, named ``{name}[{x}]``, and enter the model's
    dependency graph as distributions of their own; a likelihood evaluates
    each factor as its own term (union composition).

    Parameters:
        component_type: Type of every component; one of the univariate
            fundamental distributions with the variate ``x``
        components: One entry per component, with its ``x`` and parameters
        default_parameters: Parameters for the components that omit them

    Examples:
        >>> from pyhs3.distributions import ArrayDist
        >>> constraints = ArrayDist(
        ...     name="gauss_constraints",
        ...     component_type="gaussian_dist",
        ...     default_parameters={"sigma": 1.0},
        ...     components=[
        ...         {"x": "nom_alpha_1", "mean": "alpha_1"},
        ...         {"x": "nom_alpha_2", "mean": "alpha_2", "sigma": 0.5},
        ...     ],
        ... )
        >>> [(factor.name, factor.sigma) for factor in constraints.factors]
        [('gauss_constraints[nom_alpha_1]', 1.0), ('gauss_constraints[nom_alpha_2]', 0.5)]
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.sec:array-distribution"

    type: Literal["array_dist"] = "array_dist"
    component_type: Literal[
        "chebychev_dist",
        "uniform_dist",
        "exponential_dist",
        "gaussian_dist",
        "normal_dist",
        "generalized_normal_dist",
        "lognormal_dist",
        "landau_dist",
        "poisson_dist",
        "poisson_continuous_dist",
        "polynomial_dist",
    ] = Field(..., json_schema_extra={"preprocess": False})
    components: list[ArrayDistComponent] = Field(
        ..., json_schema_extra={"preprocess": False}
    )
    default_parameters: dict[str, Any] | None = Field(
        default=None, json_schema_extra={"preprocess": False}
    )
    # The factors are normalized, each over its own observable.
    _normalizable: bool = PrivateAttr(default=False)
    _factors: list[Distribution] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _build_factors(self) -> ArrayDist:
        """Build one distribution of ``component_type`` per component."""
        kind = _FUNDAMENTAL_DISTRIBUTIONS[self.component_type]
        fields = set(kind.model_fields) - {"name", "type", "x"}
        required = {name for name in fields if kind.model_fields[name].is_required()}
        defaults = self.default_parameters or {}
        self._check_parameter_names(defaults, fields, "default_parameters")

        observables: set[str] = set()
        factors: list[Distribution] = []
        for component in self.components:
            if component.x in observables:
                msg = f"array_dist '{self.name}' names the observable '{component.x}' more than once"
                raise ValueError(msg)
            observables.add(component.x)
            self._check_parameter_names(
                component.model_extra or {}, fields, f"component '{component.x}'"
            )
            parameters = self.component_parameters(component)
            missing = sorted(required - set(parameters))
            if missing:
                msg = (
                    f"array_dist '{self.name}': component '{component.x}' sets no "
                    f"{', '.join(repr(name) for name in missing)}, and "
                    "default_parameters declares no default for it"
                )
                raise ValueError(msg)
            # The name {array}[{x}] is no identifier, which keeps the factor
            # apart from every name of the document.
            factors.append(
                kind.model_validate(
                    {
                        "name": f"{self.name}[{component.x}]",
                        "type": self.component_type,
                        "x": component.x,
                        **parameters,
                    }
                )
            )
        self._factors = factors
        self._parameters = {
            f"components[{index}]": factor.name for index, factor in enumerate(factors)
        }
        return self

    def check_parameter_dependencies(self, referenced_names: ReferencedNames) -> None:
        """Require the parameters of the components not to depend on the observables.

        HS3 v0.3, Array distribution
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md):
        "The parameters must not depend, directly or through functions, on
        any observable x_k of the same Array distribution".

        Raises:
            ValueError: For a component whose parameters refer, directly or
                through other components, to an observable of the array.
        """
        observables = {component.x for component in self.components}
        for component in self.components:
            names = [
                name
                for value in self.component_parameters(component).values()
                for name in (value if isinstance(value, list) else [value])
                if isinstance(name, str)
            ]
            used = [name for name in referenced_names(names) if name in observables]
            if used:
                msg = (
                    f"array_dist '{self.name}': component '{component.x}' "
                    f"depends on {', '.join(repr(name) for name in used)}; the "
                    "parameters of its components must not depend on its "
                    "observables"
                )
                raise ValueError(msg)

    def component_parameters(self, component: ArrayDistComponent) -> dict[str, Any]:
        """The parameters of ``component``, those it omits from ``default_parameters``."""
        return {**(self.default_parameters or {}), **(component.model_extra or {})}

    def _check_parameter_names(
        self, parameters: Mapping[str, Any], fields: set[str], where: str
    ) -> None:
        """Require every name in ``parameters`` to be a parameter of the component type."""
        for name in parameters:
            if name not in fields:
                msg = (
                    f"array_dist '{self.name}': '{name}' is no parameter of "
                    f"{self.component_type}, in {where}"
                )
                raise ValueError(msg)

    @property
    def factors(self) -> list[Distribution]:
        """One distribution of ``component_type`` per component, in order."""
        return self._factors

    def get_internal_nodes(self) -> list[Any]:
        """The factors, which the dependency graph holds as distributions."""
        return list(self._factors)

    def likelihood(self, context: Context) -> TensorVar:
        """Product of the factor densities."""
        return cast(
            TensorVar, pt.mul(*[context[factor.name] for factor in self._factors])
        )

    def log_likelihood(self, context: Context) -> TensorVar:
        """Sum of the factor log-densities."""
        return balanced_sum(
            [context.log_density(factor.name) for factor in self._factors],
            default=cast(TensorVar, pt.constant(0.0)),
        )


# Largest difference between two bin edges, as a fraction of the narrowest
# bin, for the edges to count as the same.
_EDGE_TOLERANCE = 1e-9


def _same_edges(ours: Sequence[float], theirs: Sequence[float]) -> bool:
    """Whether two equally long, ascending edge arrays describe the same bins.

    The tolerance is ``_EDGE_TOLERANCE`` times the narrowest bin of
    ``ours``, plus four float64 spacings at the largest edge magnitude for the
    rounding of edges computed differently (``np.linspace`` against written
    values).  A relative tolerance on the edges would instead grow with
    their distance from zero and accept other bin widths far from it, and
    reject a rounded edge next to zero.
    """
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(theirs, dtype=np.float64)
    scale = np.max(np.abs(np.concatenate([a, b])))
    tolerance = _EDGE_TOLERANCE * np.min(np.diff(a)) + 4 * np.spacing(scale)
    return bool(np.all(np.abs(a - b) <= tolerance))


class BinCountsDistribution(Distribution, ABC):
    r"""
    Base class of the bin-count distributions of HS3.

    A bin-count distribution is the distribution of the counts :math:`n_i`
    in the :math:`B` bins of its ``axes``: independent Poisson distributions
    whose rates :math:`\nu_i` subclasses give in :meth:`expected_counts`,

    .. math::

        \log P(\mathbf{n}) = \sum_{i=1}^{B} \left( n_i \log \nu_i - \nu_i - \log \Gamma(n_i + 1) \right),

    evaluated as the continuous Poisson distribution, as for a
    :class:`~pyhs3.distributions.HistFactoryDistChannel`, so that the
    non-integer counts of an Asimov data set are allowed.  The
    :math:`\log \Gamma(n_i + 1)` term is the spec's Poisson PDF; it depends
    on the data alone.  A rate that is zero in a bin with a non-zero count
    gives :math:`-\infty`, and a negative rate gives NaN; neither is masked.

    The counts are the observed data, read from the input named
    ``{name}_observed``, which the model fills with the contents of the binned
    data the likelihood pairs the distribution with.  The bin rates are
    integrals of a density over each bin, computed by
    :func:`~pyhs3.normalization.gauss_legendre_bin_integrals`; only one axis
    is supported.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#dist:bin-counts
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.dist:bin-counts"

    axes: BinnedAxes | None = Field(
        default=None, json_schema_extra={"preprocess": False}
    )

    # A distribution of the bin counts, not a density over the axis variable:
    # the bin integrals already account for the axis range.
    _normalizable: bool = PrivateAttr(default=False)

    # Each distribution reads its observed counts by its own name
    # (``<name>_observed``), so two never share one built expression.
    share_identical_expressions: ClassVar[bool] = False

    @property
    def parameters(self) -> set[str]:
        """The parameters of the fields, and the ``{name}_observed`` input of the counts."""
        return {*super().parameters, f"{self.name}_observed"}

    @abstractmethod
    def expected_counts(self, context: Context) -> TensorVar:
        """The Poisson rate of each bin.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: The rates, of shape ``(B,)``, or ``(B, ...)`` with the
            trailing axes of the integrated density (``(B, 1)`` for a density
            on an observable's ``(N, 1)`` view, ``(B, M)`` for parameters
            batched over ``M`` points).
        """

    def check_data_binning(self, datum: BinnedData) -> None:
        """Require ``datum`` to have the binning of :attr:`axes`.

        Two axes match when they have the same name and the same bin edges,
        whether written as regular or irregular binning; a categorical axis
        of the data matches none.  Edges agree when they differ by at most
        a billionth of the narrowest bin plus a few float64 roundings at the
        largest edge, so the tolerance follows the binning
        and not the distance of the edges from zero.

        Args:
            datum: The binned data the likelihood pairs the distribution with.

        Raises:
            ValueError: If the axes of ``datum`` differ in number, name or
                bin edges.
        """
        mine = self.axes.root if self.axes is not None else []
        theirs = datum.axes
        if len(mine) == len(theirs) and all(
            ours.name == other.name
            and not isinstance(other, CategoricalAxis)
            and len(ours.edges) == len(other.edges)
            and _same_edges(ours.edges, other.edges)
            for ours, other in zip(mine, theirs, strict=True)
        ):
            return
        msg = (
            f"Distribution '{self.name}' is paired with binned data "
            f"'{datum.name}' of another binning: the axes of the data must be "
            f"the axes of the distribution."
        )
        raise ValueError(msg)

    def _bin_integrals(self, context: Context, density: TensorVar) -> TensorVar:
        """Integrals of ``density`` over the bins of the single axis.

        Args:
            context: Mapping of names to pytensor variables (includes observables)
            density: The density to integrate, built on the axis variable.

        Returns:
            TensorVar: One integral per bin, of shape ``(B,)`` or ``(B, ...)``
            (see :func:`~pyhs3.normalization.gauss_legendre_bin_integrals`).

        Raises:
            NotImplementedError: If :attr:`axes` is absent or holds several axes.
            ValueError: If the axis does not name an observable leaf (a 1-D
                vector) of ``context``.
        """
        if self.axes is None:
            msg = (
                f"Distribution '{self.name}' has no axes; inferring the binning "
                f"from a binned underlying distribution is not supported."
            )
            raise NotImplementedError(msg)
        if len(self.axes) != 1:
            msg = (
                f"Distribution '{self.name}' has {len(self.axes)} axes; bin "
                f"integrals over more than one axis are not yet supported. "
                f"See https://github.com/scipp-atlas/pyhs3/issues/214."
            )
            raise NotImplementedError(msg)
        axis = self.axes[0]
        leaf = context.parameters.get(axis.name)
        if leaf is None or leaf.ndim != 1:
            msg = (
                f"Distribution '{self.name}' bins the axis '{axis.name}', which "
                f"is not an observable its density is built on; the axis must "
                f"be an axis of the binned data the distribution is paired with."
            )
            raise ValueError(msg)
        return gauss_legendre_bin_integrals(density, leaf, axis.edges)

    def observed_counts(self, context: Context) -> TensorVar:
        """The observed count of each bin, shape ``(B,)``, from ``{name}_observed``.

        Raises:
            ValueError: If the counts are not a vector, or a vector with a
                number of counts other than the number of bins.
        """
        observed = context[f"{self.name}_observed"]
        # Without a likelihood, the model makes the counts a free vector and
        # hands out its (B, 1) broadcasting view; take back the (B,) leaf, as
        # HistFactoryDistChannel.observed_counts does.
        if observed.ndim == 2:
            observed = observed[:, 0]
        n_bins = self.axes.get_total_bins() if self.axes is not None else None
        if observed.ndim != 1:
            msg = (
                f"Distribution '{self.name}' has {n_bins} bins, but its observed "
                f"counts are not a vector; pair it with binned data."
            )
            raise ValueError(msg)
        n_counts = observed.type.shape[0]
        if None not in (n_counts, n_bins) and n_counts != n_bins:
            msg = (
                f"Distribution '{self.name}' has {n_bins} bins, but its observed "
                f"data has {n_counts} counts"
            )
            raise ValueError(msg)
        return observed

    def log_likelihood(self, context: Context) -> TensorVar:
        """Sum over the bins of the Poisson log-pmf of the observed counts.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: The log-likelihood: a scalar or ``(1,)`` for scalar
            parameters, ``(M,)`` for parameters batched over ``M`` points.
        """
        expected = self.expected_counts(context)
        observed = self.observed_counts(context)
        # (B,) -> (B, 1, ...) so that the counts broadcast against the
        # trailing axes of the rates.
        observed = observed.reshape((-1,) + (1,) * (expected.ndim - 1))
        # poisson_log_pmf returns -rate wherever the count is 0, which would
        # make a negative rate in an empty bin raise the likelihood above 1;
        # surface it as NaN, as a negative rate in a filled bin already is.
        log_pmf = pt.switch(
            pt.lt(expected, 0), np.float64(np.nan), poisson_log_pmf(observed, expected)
        )
        return cast(TensorVar, pt.sum(log_pmf, axis=0))

    def likelihood(self, context: Context) -> TensorVar:
        """The product of the bins' Poisson pmfs, as ``exp`` of :meth:`log_likelihood`.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: The likelihood, of the shape of :meth:`log_likelihood`.
        """
        return cast(TensorVar, pt.exp(self.log_likelihood(context)))


class BinCountsExtendedDist(BinCountsDistribution):
    r"""
    Bin-count distribution with a global rate and an underlying distribution.

    The ``bincounts_extended_dist`` of HS3: the counts in the bins of
    ``axes`` of a Poisson point process with global rate :math:`\lambda` and
    underlying distribution :math:`m`, so the rate of bin :math:`i` is

    .. math::

        \nu_i = \lambda \int_{\text{bin}_i} \text{PDF}(m, y) \, dy.

    The underlying distribution enters normalized over the range of its
    observable, as the model builds every distribution.  When the binning
    covers that range, :math:`\sum_i \nu_i = \lambda` up to the precision of
    the quadratures of the normalization and of the bins.  The variable is
    the axis of ``axes``.  See :class:`BinCountsDistribution` for the
    likelihood.

    Parameters:
        rate: The global rate :math:`\lambda`.
        dist: Name of the underlying distribution :math:`m`.
        axes: The binning.  HS3 makes it optional when ``dist`` is a binned
            distribution; pyhs3 does not infer the binning and needs it.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#dist:bin-counts
    """

    type: Literal["bincounts_extended_dist"] = "bincounts_extended_dist"
    rate: str | float | int
    dist: str

    @model_serializer(mode="wrap")
    def serialize_model(self, handler: Callable[[Any], Any]) -> Any:
        """Do not serialize axes if it is unspecified (None)."""
        data = handler(self)
        if self.axes is None:
            data.pop("axes", None)
        return data

    def expected_counts(self, context: Context) -> TensorVar:
        """The rate times the underlying distribution's integral over each bin.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: The bin rates (see :meth:`BinCountsDistribution.expected_counts`).
        """
        integrals = self._bin_integrals(context, context[self.dist])
        return cast(TensorVar, context[self._parameters["rate"]] * integrals)


class BinCountsDensityDist(BinCountsDistribution):
    r"""
    Bin-count distribution of a rate density.

    The ``bincounts_density_dist`` of HS3: the counts in the bins of
    ``axes`` of the Poisson point process of the non-normalized rate density
    :math:`f(x)`, so the rate of bin :math:`i` is

    .. math::

        \nu_i = \int_{\text{bin}_i} f(y) \, dy.

    The global rate is :math:`\int f(y) \, dy` and is not computed on its
    own.  See :class:`BinCountsDistribution` for the likelihood.

    Parameters:
        x: Name of the variable :math:`x`, the axis of ``axes``.
        density: Name of the rate density function :math:`f`.
        axes: The binning, one axis named ``x``.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.1.2_composite_distributions/#dist:bin-counts
    """

    type: Literal["bincounts_density_dist"] = "bincounts_density_dist"
    x: str
    density: str
    axes: BinnedAxes = Field(..., json_schema_extra={"preprocess": False})

    def expected_counts(self, context: Context) -> TensorVar:
        """The rate density's integral over each bin.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: The bin rates (see :meth:`BinCountsDistribution.expected_counts`).

        Raises:
            ValueError: If the axis is not named ``x``.
        """
        names = [axis.name for axis in self.axes]
        if names[:1] != [self.x]:
            binned = f"the axis '{names[0]}'" if names else "no axis"
            msg = (
                f"Distribution '{self.name}' bins {binned}, but its density is "
                f"a function of the variable '{self.x}'."
            )
            raise ValueError(msg)
        return self._bin_integrals(context, context[self.density])


def pairs_of(
    dist: Distribution,
    datum: Datum | float,
    memo: dict[tuple[str, str], list[tuple[Distribution, Datum]]] | None = None,
) -> list[tuple[Distribution, Datum | float]]:
    """The factors of ``dist``, each paired with its data set of ``datum``.

    A combined distribution pairs its factors with the sub-data sets of
    ``datum`` (:meth:`CombinedDist.expand`, passing on ``memo``), an array
    distribution each of its factors with ``datum``, and any other
    distribution itself.

    Raises:
        TypeError: For combined data paired with a distribution that is no
            combined distribution, or a pairing :meth:`CombinedDist.expand`
            rejects.
    """
    if isinstance(dist, CombinedDist):
        return cast(list[tuple[Distribution, Datum | float]], dist.expand(datum, memo))
    if isinstance(datum, CombinedData):
        msg = (
            f"combined data '{datum.name}' is paired with '{dist.name}', "
            "which is no combined_dist"
        )
        raise TypeError(msg)
    factors = dist.factors if isinstance(dist, ArrayDist) else [dist]
    return [(factor, datum) for factor in factors]


def _variates(
    factor: Distribution, datum: Datum, referenced_names: ReferencedNames
) -> dict[str, Any]:
    """The observed values ``datum`` supplies for the variates of ``factor``.

    The variates of a distribution paired with binned data are its bin
    counts, so they are all of the data set's
    :meth:`~pyhs3.data.Datum.axis_values`; otherwise they are the axes the
    distribution refers to, directly or through other components.
    """
    values = datum.axis_values()
    if isinstance(datum, BinnedData):
        return values
    referenced = set(referenced_names(sorted(factor.parameters)))
    return {name: value for name, value in values.items() if name in referenced}


# Registry of composite distributions
distributions: dict[str, type[Distribution]] = {
    "mixture_dist": MixtureDist,
    "mixture_model": MixtureModel,
    "product_dist": ProductDist,
    "efficiency_product_pdf_dist": EfficiencyProductDist,
    "density_function_dist": DensityFunctionDist,
    "log_density_function_dist": LogDensityFunctionDist,
    "rate_extended_dist": RateExtendedDist,
    "rate_density_dist": RateDensityDist,
    "combined_dist": CombinedDist,
    "array_dist": ArrayDist,
    "bincounts_extended_dist": BinCountsExtendedDist,
    "bincounts_density_dist": BinCountsDensityDist,
}

# Define what should be exported from this module
__all__ = [
    "ArrayDist",
    "ArrayDistComponent",
    "BinCountsDensityDist",
    "BinCountsDistribution",
    "BinCountsExtendedDist",
    "CombinedDist",
    "CombinedDistComponent",
    "DensityFunctionDist",
    "EfficiencyProductDist",
    "LogDensityFunctionDist",
    "MixtureDist",
    "MixtureModel",
    "ProductDist",
    "RateDensityDist",
    "RateExtendedDist",
    "ReferencedNames",
    "distributions",
    "pairs_of",
]

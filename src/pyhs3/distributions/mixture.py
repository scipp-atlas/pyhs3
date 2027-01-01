"""
Mixture distribution implementations.

Provides the mixture distributions of HS3, ``mixture_dist`` and
``mixture_model``, and the weighted log-sum-exp their log-densities use.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
import pytensor.tensor as pt
from pydantic import (
    Field,
    PrivateAttr,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from pyhs3.base import DecayType, ResolutionModel, balanced_sum
from pyhs3.context import Context
from pyhs3.distributions.core import Distribution, LogProbTerms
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
    # log_likelihood() and log_prob_terms() so that model.log_prob
    # shares the same subgraphs instead of building duplicates the compiler
    # then has to merge (a measurable compile-time cost on large workspaces).
    # Components are already-normalized densities; re-normalizing over the
    # observables they depend on would add a redundant integral.
    _normalizable: bool = PrivateAttr(default=False)
    _cached_nu_expr: TensorVar | None = PrivateAttr(default=None)

    # Per-summand coefficient nodes (context[coeff] for each entry in
    # self.coefficients, N==N case only), cached alongside _cached_nu_expr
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
                # Cache the normalisation sum so log_prob_terms() can reuse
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
                # Cache so log_prob_terms() reuses this node.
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
            # log_prob_terms() reads; reuse its nodes.
            self.likelihood(context)
            coeffs = cast(list[TensorVar], self._cached_coeffs)
            nu = cast(TensorVar, self._cached_nu_expr)
            return [coeff / nu for coeff in coeffs]
        coeffs = [context[coeff] for coeff in self.coefficients]
        last = 1 - balanced_sum(coeffs, pt.constant(0.0))
        return [*coeffs, cast(TensorVar, last)]

    def log_prob_terms(  # pylint: disable=redefined-outer-name  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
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
        log(a/b) + N·log(b).  For weighted data, weighting the log(Σᵢcᵢfᵢ)
        term gives Σⱼwⱼ·log(PDF) + W·log(nu) - nu with W = Σⱼwⱼ, the weighted
        extended contribution of the HS3 pairing table.

        log(Σᵢcᵢfᵢ(xⱼ)) is evaluated as logsumexp(log cᵢ + log fᵢ(xⱼ)) using
        each summand's own log-space expression (``log_expressions``) rather
        than ``pt.log`` of the probability-space sum built by
        :meth:`likelihood`.  fᵢ(xⱼ) can underflow to 0.0 in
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

        The parameter-independent -log(N!) (unweighted) and -log Γ(W+1)
        (weighted) terms are omitted, which HS3 allows when documented (see
        :doc:`/explanation/comparing_nll_with_roofit`).  RooFit omits the
        same terms.

        HS3 Reference:
            https://hep-statistics-serialization-standard.github.io/chapters/2.4_likelihoods/#sec:likelihood-pairings

        Non-extended mixtures contribute the default per-event log(PDF).
        """
        if not self.extended:
            return super().log_prob_terms(log_expressions, distributions)

        if self._cached_nu_expr is None or self._cached_coeffs is None:
            msg = (
                f"log_prob_terms for extended mixture '{self.name}' requires "
                f"likelihood() to have been called (the model graph build does "
                f"this) so the coefficient and yield nodes exist."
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


# Registry of mixture distributions
distributions: dict[str, type[Distribution]] = {
    "mixture_dist": MixtureDist,
    "mixture_model": MixtureModel,
}

# Define what should be exported from this module
__all__ = [
    "MixtureDist",
    "MixtureModel",
    "distributions",
]

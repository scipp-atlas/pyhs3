"""
Core distribution classes and utilities.

Provides the base Distribution class and common utilities used by both
standard and CMS-specific distribution implementations.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, ClassVar, Self, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pydantic import PrivateAttr
from pytensor.graph.traversal import ancestors
from pytensor.tensor.shape import specify_shape

from pyhs3.base import Evaluable
from pyhs3.context import Context
from pyhs3.normalization import (
    _BREAKPOINT_GL_ORDER,
    _GL_ORDER,
    gauss_legendre_integral,
    require_finite_bounds,
    substitute_variable,
)
from pyhs3.typing.aliases import TensorVar

log = logging.getLogger(__name__)

# A key of Evaluable._parameters: a field name, or ``field[i]`` for element
# ``i`` of a list-valued field (keys of nested fields match neither).
_FIELD_KEY = re.compile(r"(\w+)(?:\[(\d+)\])?")

if TYPE_CHECKING:
    from pyhs3.distributions import Distributions


def multidimensional_normalization_error(
    observable_names: Sequence[str],
) -> NotImplementedError:
    """The error for a density that needs normalization over several observables.

    pyhs3 normalizes over one observable at a time
    (https://github.com/scipp-atlas/pyhs3/issues/214).

    Args:
        observable_names: The observables the density would be normalized over.

    Returns:
        The error to raise.
    """
    msg = (
        f"Multi-dimensional normalization is not yet supported "
        f"(observables: {list(observable_names)}). "
        f"See https://github.com/scipp-atlas/pyhs3/issues/214. "
        f"A distribution that depends on an observable only through "
        f"a function is also affected: whether it is normalized over "
        f"that observable (joint) or conditioned on it is undecided, "
        f"see https://github.com/scipp-atlas/pyhs3/issues/396"
    )
    return NotImplementedError(msg)


@dataclass
class LogProbTerms:
    """
    Structured per-channel contributions to :attr:`pyhs3.Model.log_prob`.

    Distributions describe *what* they contribute via
    :meth:`Distribution.log_prob_terms`; the model owns the channel-dataset
    pairing and decides *how* the pieces enter the joint log-likelihood
    (event weighting, summing over events).

    Attributes:
        per_event: Log-density terms evaluated on every entry: with the
            observable as a free pt.vector input, broadcasting to shape (N, M)
            for N events and parameter batch size M; a term of parameters
            alone (a scalar, or (1, M) when batched) broadcasts against them.
            The model adds these, then sums over the event axis (applying
            per-event weights when present).
        channel: Terms added once per channel (e.g. the -nu yield term of an
            extended mixture): scalars, or (1, M) when built from batched
            parameters; the model combines them onto the (M,) parameter batch
            axis.
    """

    per_event: list[TensorVar] = field(default_factory=list)
    channel: list[TensorVar] = field(default_factory=list)


class Distribution(Evaluable, ABC):
    """
    Base class for probability distributions in HS3.

    Provides the foundation for all distribution implementations,
    handling parameter management, constant generation, and symbolic
    expression evaluation using PyTensor.

    A distribution's density is its likelihood(). Constraint terms are not
    part of it: a likelihood lists its constraint distributions, and the model
    adds each one. Terms that enter the likelihood once per channel instead of
    once per event, such as an extended yield term, come from log_prob_terms().

    All distributions are automatically normalized over the domain of their
    observables unless explicitly opted out via _normalizable = False.

    Inherits parameter processing functionality from Evaluable.
    Subclasses must implement likelihood() to define computation logic;
    _expression() wraps it with the normalization.
    """

    _normalizable: bool = PrivateAttr(default=True)

    #: Whether two distributions of this class that are equal in every field
    #: except ``name`` may share one built expression (see
    #: :meth:`structural_key`).  Classes that keep per-object state while
    #: their expression is built must set this to ``False``: an alias reuses
    #: the first object's tensors and never builds, so its own state would be
    #: missing.
    share_identical_expressions: ClassVar[bool] = True

    #: Whether :meth:`log_likelihood` is elementwise in every field: given a
    #: stack of several instances' scalar inputs in place of each field, it
    #: returns their log-likelihoods stacked the same way.
    elementwise: ClassVar[bool] = False

    #: Names of the fields that hold the variates of the distribution, e.g.
    #: ``("x",)`` for ``gaussian_dist``, whose ``mean`` and ``sigma`` are
    #: parameters.  Empty when pyhs3 does not know them; such a distribution
    #: is normalized over observables only.  A variate with no data axis is
    #: normalized over the range
    #: :attr:`~pyhs3.context.Context.normalization_ranges` gives it
    #: (HS3 v0.3 section 2.1, "Normalization range").
    variates: ClassVar[tuple[str, ...]] = ()

    def structural_key(self) -> str:
        """Identity of this distribution's expression, independent of its name.

        Two distributions with the same key reference the same parameters,
        functions and constants in the same fields, so in one model they
        build identical expressions.  The key is the class name plus the
        JSON dump of every field except ``name``.

        Examples:
            Equal fields under different names give the same key:

            >>> from pyhs3.distributions import GaussianDist
            >>> a = GaussianDist(name="sig", x="m", mean="mu", sigma=1.0)
            >>> b = GaussianDist(name="bkg", x="m", mean="mu", sigma=1.0)
            >>> a.structural_key() == b.structural_key()
            True

            A different value, or a constant in place of a parameter
            reference, gives a different key:

            >>> c = GaussianDist(name="bkg", x="m", mean="mu", sigma=2.0)
            >>> d = GaussianDist(name="bkg", x="m", mean=0.0, sigma=1.0)
            >>> a.structural_key() in {c.structural_key(), d.structural_key()}
            False

        Returns:
            str: The structural key.
        """
        fields = self.model_dump(mode="json", exclude={"name"})
        return f"{type(self).__name__}:{json.dumps(fields, sort_keys=True)}"

    @abstractmethod
    def likelihood(self, context: Context) -> TensorVar:
        """
        Main probability model for the distribution.

        This is the core probability density function (PDF) for the distribution.
        For example, the Poisson probability for observed data, Gaussian PDF, etc.
        Must be implemented by all subclasses.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: Main probability density

        Raises:
            TypeError: Must be implemented by subclasses
        """

    def log_likelihood(self, context: Context) -> TensorVar:
        """
        Log-space counterpart of :meth:`likelihood`.

        Default implementation takes the log of the probability-space
        likelihood. Override with an analytic log-space form wherever one
        exists (e.g. Gaussian, Poisson, LogNormal): the default round-trips
        through a probability value that can underflow to 0.0 for parameter
        points far from the mode, at which point ``pt.log(0.0)`` is ``-inf``
        even though the true log-density is finite.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: Log of the main probability density
        """
        return cast(TensorVar, pt.log(self.likelihood(context)))

    def normalization_expression(
        self, _context: Context, _observable_name: str
    ) -> TensorVar | None:
        """
        Return the antiderivative expression, or None for numerical fallback.

        Override in subclasses to provide analytical normalization. The returned
        expression should be the antiderivative F(x) such that the integral
        ∫f(x)dx from a to b equals F(b) - F(a).

        Args:
            context: Mapping of names to pytensor variables
            observable_name: Name of the observable to integrate over

        Returns:
            Symbolic antiderivative expression, or None for numerical fallback.
        """
        return None

    def breakpoints(self, context: Context, observable_name: str) -> list[TensorVar]:
        """
        Return symbolic breakpoints for numerical normalization.

        The default is no breakpoints, leaving the single Gauss-Legendre rule
        unchanged. A distribution whose density changes formula at a kink can
        return the positions of those kinks in the coordinate of the integrated
        observable ``observable_name``. Scalar points are split at; they are
        clipped to the observable domain before integration, and since the
        pieces telescope, their order only affects accuracy (return them in
        increasing order to keep the pieces aligned with the kinks). Non-scalar
        points (parameter scans) keep the unsplit rule with a warning.

        Args:
            context: Mapping of names to pytensor variables
            observable_name: Name of the observable being integrated over

        Returns:
            Breakpoints in increasing order, or an empty list.
        """
        del context, observable_name
        return []

    def _normalization_integral(
        self, context: Context, obs_name: str, lower: TensorVar, upper: TensorVar
    ) -> TensorVar | None:
        """
        Evaluate normalization integral using the antiderivative expression.

        This is a private method that evaluates F(upper) - F(lower) where F is
        the antiderivative returned by normalization_expression().

        Args:
            context: Mapping of names to pytensor variables
            obs_name: Name of the observable to integrate over
            lower: Lower integration bound
            upper: Upper integration bound

        Returns:
            Symbolic integral expression, or None if normalization_expression() returns None.
        """
        expr = self.normalization_expression(context, obs_name)  # pylint: disable=assignment-from-none
        if expr is None:
            return None
        # Use the leaf (not the view) as the substitution target so the
        # replacement propagates through every ExpandDims(leaf) view in the
        # expression.
        leaf = context.parameters[obs_name]
        lower_t, upper_t = self._bound_tensors(leaf, lower, upper)
        # substitute_variable rebuilds only the nodes downstream of x and
        # infers their types again from the (1,) bound, so the integral's
        # former event axis is statically length 1 (broadcastable,
        # https://github.com/scipp-atlas/pyhs3/issues/346), while the
        # antiderivative's parameter-only parts stay shared by both bounds.
        upper_val = substitute_variable(expr, leaf, upper_t)
        lower_val = substitute_variable(expr, leaf, lower_t)
        return cast(TensorVar, upper_val - lower_val)

    @staticmethod
    def _bound_tensors(
        leaf: TensorVar, lower: TensorVar, upper: TensorVar
    ) -> tuple[TensorVar, TensorVar]:
        """
        ``(lower, upper)`` as tensors to substitute for ``leaf``.

        An observable's leaf is a vector, so each bound becomes a list of one,
        shape ``(1,)``. A scalar leaf (a variate with a range from the
        analysis domains) takes the bounds as scalars, so the integral is a
        scalar like the variate and gains no length-1 event axis.

        Args:
            leaf: The variable the bounds are substituted for.
            lower: Lower integration bound.
            upper: Upper integration bound.

        Returns:
            The bounds, with ``leaf``'s dtype.
        """
        if leaf.ndim == 0:
            return (
                pt.as_tensor_variable(lower, dtype=leaf.dtype),
                pt.as_tensor_variable(upper, dtype=leaf.dtype),
            )
        return (
            pt.as_tensor_variable([lower], dtype=leaf.dtype),
            pt.as_tensor_variable([upper], dtype=leaf.dtype),
        )

    def _resolved_bounds(self, context: Context) -> tuple[TensorVar, TensorVar]:
        """
        ``(lower, upper)`` domain bounds of ``x``.

        Bounds come from the observable domain of ``x`` in the context, for
        a distribution whose density is defined through the domain of its
        variable ``x`` (e.g. ``uniform_dist``, ``chebychev_dist``).  An ``x``
        with no data axis takes its range from
        :attr:`~pyhs3.context.Context.normalization_ranges`, filled from the
        domains of the analysis (HS3 v0.3 section 2.1, "Normalization range");
        a data axis takes precedence.

        Args:
            context: Mapping of names to pytensor variables (includes observables).

        Returns:
            The ``(lower, upper)`` bounds of ``x``.

        Raises:
            ValueError: If ``x`` has no observable/domain bounds.
        """
        name = self._parameters["x"]
        bounds = context.observables.get(name)
        if bounds is None:
            bounds = context.normalization_ranges.get(name)
        if bounds is None:
            msg = (
                f"{self.type} {self.name!r} requires domain/observable bounds "
                f"for {name!r}, but none were found in the context. "
                f"Provide the range via a data axis or the analysis domain "
                f"(e.g. observables={{{name!r}: (lower, upper)}})."
            )
            raise ValueError(msg)
        return bounds

    def _depends_on_observable(
        self, context: Context, observable_name: str, fields: Sequence[str]
    ) -> bool:
        """Whether any of ``fields`` is built from the observable ``observable_name``.

        An analytic antiderivative in ``x`` assumes the distribution's other
        parameters are constant in ``x``. When one of them is computed from the
        observable, :meth:`normalization_expression` should return None so the
        integral falls back to quadrature.

        Args:
            context: Mapping of names to pytensor variables.
            observable_name: Name of the observable being integrated over.
            fields: Names of this distribution's parameter fields to check.

        Returns:
            True if the observable's leaf is an ancestor of any of the fields.
        """
        leaf = context.parameters[observable_name]
        return bool(
            self._upstream_among(context, [self._parameters[f] for f in fields], {leaf})
        )

    @staticmethod
    def _upstream_among(
        context: Context,
        names: Iterable[str],
        candidates: set[TensorVar],
    ) -> set[TensorVar]:
        """
        The ``candidates`` found in the graphs of ``names``, the named variables included.

        Filtering while walking avoids materializing every ancestor of a large
        graph just to test a few variables for membership.

        Args:
            context: Mapping of names to pytensor variables.
            names: Names of the context entries whose graphs to walk.
            candidates: Variables to look for.

        Returns:
            The subset of ``candidates`` that is a named variable or one of its ancestors.
        """
        return cast(
            set[TensorVar],
            {
                variable
                for variable in ancestors([context[name] for name in names])
                if variable in candidates
            },
        )

    def _matching_observables(
        self, context: Context
    ) -> list[tuple[str, TensorVar, TensorVar]]:
        """
        Observable bounds from context that this distribution depends on.

        An observable matches when it is one of the distribution's parameters or
        when its leaf is an ancestor of a parameter's tensor, so an observable
        that reaches the density only through a function still counts. The
        ancestors are collected once for all observables.

        A variate of the distribution (see :attr:`variates`) that is not an
        observable matches with its range in ``context.normalization_ranges``.

        Shared by _apply_normalization() and log_expression() so both agree on
        whether any normalization applies without duplicating the matching logic.

        Args:
            context: Mapping of names to pytensor variables (includes observables)

        Returns:
            List of (name, lower, upper) for each observable this distribution depends on.
        """
        leaves = context.parameters
        direct = [
            (name, bounds)
            for name, bounds in context.observables.items()
            if name in self.parameters
        ]
        # Observables of data this graph never builds have no leaf.
        indirect = {
            leaves[name]: (name, bounds)
            for name, bounds in context.observables.items()
            if name not in self.parameters and name in leaves
        }
        if indirect:
            found = self._upstream_among(context, self.parameters, set(indirect))
            direct += [indirect[leaf] for leaf in found]
        # A variate with no data axis takes its range from the analysis
        # domains; the ranges of names that are not variates do not enter.
        ranges = context.normalization_ranges
        matched = {name for name, _ in direct}
        direct += [
            (name, ranges[name])
            for name in self.variate_names()
            if name in ranges and name not in matched
        ]
        return [(name, lower, upper) for name, (lower, upper) in direct]

    def variate_names(self) -> list[str]:
        """Names of the variates of this distribution, in the order of :attr:`variates`.

        A list-valued variate field, such as the ``x`` of
        ``multivariate_normal_dist``, gives one name per entry.

        Examples:
            >>> from pyhs3.distributions import GaussianDist, MultivariateNormalDist
            >>> GaussianDist(name="g", x="m", mean="mu", sigma=1.0).variate_names()
            ['m']
            >>> MultivariateNormalDist(
            ...     name="mvn",
            ...     x=["a", "b"],
            ...     mean=[0.0, 0.0],
            ...     covariances=[[1.0, 0.0], [0.0, 1.0]],
            ... ).variate_names()
            ['a', 'b']

        Returns:
            The names, including generated constant names of numeric entries.
        """
        names = []
        for key in self.variates:
            if key in self._parameters:
                names.append(self._parameters[key])
                continue
            index = 0
            while f"{key}[{index}]" in self._parameters:
                names.append(self._parameters[f"{key}[{index}]"])
                index += 1
        return names

    def _normalization_integral_for(
        self,
        raw: TensorVar,
        context: Context,
        matching: list[tuple[str, TensorVar, TensorVar]],
    ) -> TensorVar:
        """
        Compute the normalization integral for a non-empty set of matching observables.

        Attempts analytical integration first via _normalization_integral(),
        then falls back to nested Gauss-Legendre quadrature.

        Args:
            raw: Raw (unnormalized) likelihood expression, used only by the
                Gauss-Legendre quadrature fallback (the analytical branch
                integrates the antiderivative directly and does not need it).
            context: Mapping of names to pytensor variables (includes observables)
            matching: Non-empty list of (name, lower, upper), as returned by
                _matching_observables().

        Returns:
            Symbolic normalization integral.

        Raises:
            NotImplementedError: If more than one observable matches (multi-dimensional
                normalization is not yet supported), or if an observable's
                domain is unbounded on either side.
        """
        for obs_name, lower, upper in matching:
            require_finite_bounds(self.name, obs_name, lower, upper)

        # Single observable: try analytical integral first
        if len(matching) == 1:
            obs_name, lower, upper = matching[0]
            integral = self._normalization_integral(context, obs_name, lower, upper)
            if integral is not None:
                return integral

        if len(matching) > 1:
            raise multidimensional_normalization_error(
                [name for name, _, _ in matching]
            )

        # Single observable: fall back to Gauss-Legendre quadrature.
        # Pass the leaf (not the view) so graph_replace substitutes through
        # every ExpandDims(leaf) view inside the integrand.
        obs_name, lower, upper = matching[0]
        leaf = context.parameters[obs_name]
        points = self.breakpoints(context, obs_name)
        if not points:
            return gauss_legendre_integral(raw, leaf, lower, upper)

        # Vector overrides (parameter scans) keep the unsplit rule: the split
        # is what fixes #442, so warn instead of silently losing its accuracy.
        if any(point.ndim != 0 for point in points):
            log.warning(
                "non-scalar breakpoints (parameter scan): normalization keeps "
                "the unsplit %d-node rule (see #497)",
                _GL_ORDER,
            )
            return gauss_legendre_integral(raw, leaf, lower, upper)

        # Integrate each smooth piece separately. The points are clipped so a
        # breakpoint outside the domain contributes a zero-width piece; the
        # pieces telescope, so their order only affects accuracy.
        edges = [lower]
        for point in points:
            edges.append(pt.clip(point, lower, upper))
        edges.append(upper)

        return cast(
            TensorVar,
            pt.add(
                *(
                    gauss_legendre_integral(raw, leaf, lo, hi, n=_BREAKPOINT_GL_ORDER)
                    for lo, hi in pairwise(edges)
                )
            ),
        )

    def _apply_normalization(
        self,
        raw: TensorVar,
        context: Context,
    ) -> TensorVar:
        """
        Apply normalization to a raw likelihood expression.

        Normalizes a likelihood over observables present in the context.
        For a single matching observable, attempts analytical integration
        first via _normalization_integral(), then falls back to Gauss-Legendre
        quadrature. Multi-dimensional normalization is not yet supported and
        raises NotImplementedError.

        Args:
            raw: Raw (unnormalized) likelihood expression
            context: Mapping of names to pytensor variables (includes observables)

        Returns:
            Normalized likelihood expression
        """
        # Explicit opt-out for distributions that should not be normalized
        if not self._normalizable:
            return raw

        matching = self._matching_observables(context)
        if not matching:
            return raw

        integral = self._normalization_integral_for(raw, context, matching)
        return cast(TensorVar, raw / integral)

    def _expression(self, context: Context) -> TensorVar:
        """
        Complete probability density of the distribution.

        All distributions are automatically normalized over observables present
        in the context, unless explicitly opted out via _normalizable = False.

        Subclasses typically do not need to override this method - just
        implement likelihood().

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: Complete probability density
        """
        # Apply normalization (respects _normalizable flag internally)
        return self._apply_normalization(self.likelihood(context), context)

    def log_expression(self, context: Context) -> TensorVar:
        """
        Log-probability density of the distribution.

        Returns log_likelihood() minus the log of the normalization integral
        where normalization applies. This is mathematically equivalent to
        log(_expression()) but starts from log_likelihood() so that a distribution's analytic log form
        (e.g. Gaussian, Poisson, LogNormal) is used directly instead of round-
        tripping through a probability value that can underflow to 0.0.

        Normalization itself stays probability-space: the normalization
        integral (whether analytic or Gauss-Legendre quadrature) is a sum of
        positive terms and is far less underflow-prone than the raw density,
        so log(integral) is subtracted rather than computed as its own
        analytic log form.  A distribution given by the log of its density,
        whose probability-space likelihood can itself overflow, overrides
        ``_log_normalization_integral_for`` to integrate in log space
        (:class:`~pyhs3.distributions.LogDensityFunctionDist`).

        All distributions are automatically normalized over observables present
        in the context, unless explicitly opted out via _normalizable = False.

        PyTensor handles optimization and simplification automatically.

        Args:
            context: Mapping of names to pytensor variables

        Returns:
            TensorVar: Log-probability density
        """
        log_raw = self.log_likelihood(context)

        # Apply normalization (respects _normalizable flag internally). Only
        # compute the raw (probability-space) likelihood when normalization
        # actually applies -- it's needed for the Gauss-Legendre fallback.
        if self._normalizable:
            matching = self._matching_observables(context)
            if matching:
                log_raw = log_raw - self._log_normalization_integral_for(
                    context, matching
                )

        return log_raw

    def _log_normalization_integral_for(
        self,
        context: Context,
        matching: list[tuple[str, TensorVar, TensorVar]],
    ) -> TensorVar:
        """
        Log of the normalization integral, for :meth:`log_expression`.

        Default: the log of :meth:`_normalization_integral_for` applied to the
        probability-space :meth:`likelihood`.  Override where the likelihood
        itself can overflow or underflow, e.g. a density given by its log,
        to integrate in log space instead.

        Args:
            context: Mapping of names to pytensor variables (includes observables)
            matching: Non-empty list of (name, lower, upper), as returned by
                _matching_observables().

        Returns:
            Symbolic log of the normalization integral.
        """
        raw = self.likelihood(context)
        return cast(
            TensorVar, pt.log(self._normalization_integral_for(raw, context, matching))
        )

    def stackable(self, context: Context) -> bool:
        """Whether the model can sum this log-density with others of its type from one stack.

        The model stacks the scalar :meth:`log_expression` of the stackable
        auxiliary distributions of each type, and
        ``pyhs3.nll_graph.vectorize_stacks`` lifts their matching
        operations into operations on stacked inputs.

        That needs an :attr:`elementwise` type, a scalar input for every field
        (no list-valued fields, no batched parameters), and no observable of
        ``context`` that normalizes the distribution, so that its
        :meth:`log_expression` is its :meth:`log_likelihood` less, for a
        variate with a range in ``context.normalization_ranges``, the log of
        an analytic normalization integral (``_normalization_integral()``).
        """
        if not self.elementwise:
            return False
        names = self._parameters.values()
        if any(context[name].ndim != 0 for name in names):
            return False
        # The range of a variate is a pair of scalars per member, so its
        # normalization is a scalar that stacks like the fields; an
        # observable is not.
        ranges = context.normalization_ranges
        return not self._normalizable or all(
            name in ranges
            and name not in context.observables
            and self._normalization_integral(context, name, lower, upper) is not None
            for name, lower, upper in self._matching_observables(context)
        )

    def log_prob_terms(
        self,
        log_expressions: Mapping[str, TensorVar],
        _distributions: Distributions,
    ) -> LogProbTerms:
        """
        Structured contributions of this distribution to the joint log-likelihood.

        Called by :attr:`pyhs3.Model.log_prob` for each channel after the
        model graph is built.  Override when the distribution's terms do not
        all enter the likelihood as a per-event log-density — e.g. once-per-
        channel yield terms (extended :class:`~pyhs3.distributions.MixtureDist`,
        also as a factor of a :class:`~pyhs3.distributions.ProductDist`).

        Default: a single per-event ``log(PDF)`` term sourced from the
        pre-built log-space expression so it stays finite where the
        probability-space PDF underflows.

        Args:
            log_expressions: Compiled log-space symbolic expressions for all
                distributions, keyed by name (``model.log_distributions``).
            _distributions: Distribution objects keyed by name, so composite
                distributions can delegate to their components' hooks.

        Returns:
            LogProbTerms: per-event and per-channel contributions.
        """
        return LogProbTerms(per_event=[log_expressions[self.name]])


class SampleableDistribution(Distribution, ABC):
    """
    A distribution type that can draw values of one of its fields.

    :meth:`pyhs3.Model.sample_data` draws the global observables of a
    likelihood's constraint terms with it: the field that holds the global
    observable is drawn from the distribution given the values of the other
    fields at the chosen parameter point.  Drawing happens in two steps, so
    that one compiled function evaluates the parameters of every constraint
    term: :meth:`sampling_parameters` returns them as tensors, and
    :meth:`sample` draws from their values.
    """

    #: Fields whose value :meth:`sample` can draw given the others, in the
    #: order a constraint term's global observable is looked for.
    sampled_fields: ClassVar[tuple[str, ...]] = ("x",)

    def field_tensor(self, context: Context, field_name: str) -> TensorVar:
        """The tensor ``context`` holds for one of this distribution's fields."""
        return context[self._parameters[field_name]]

    def _check_sampled_field(self, field_name: str) -> None:
        """Raise if ``field_name`` is not one of :attr:`sampled_fields`."""
        if field_name not in self.sampled_fields:
            msg = (
                f"{type(self).__name__} draws only {list(self.sampled_fields)}, "
                f"not '{field_name}'."
            )
            raise ValueError(msg)

    @abstractmethod
    def sampling_parameters(
        self, context: Context, field_name: str
    ) -> dict[str, TensorVar]:
        """Parameters of the distribution of ``field_name`` given the other fields.

        Args:
            context: Mapping of names to PyTensor variables.
            field_name: One of :attr:`sampled_fields`.

        Returns:
            dict[str, TensorVar]: Tensors keyed by the names :meth:`sample`
            reads, each a scalar or of the shape of the drawn field.

        Raises:
            ValueError: If ``field_name`` is not one of :attr:`sampled_fields`.
        """

    @abstractmethod
    def sample(
        self,
        rng: np.random.Generator,
        parameters: Mapping[str, npt.NDArray[np.float64]],
        size: tuple[int, ...],
    ) -> npt.NDArray[np.float64]:
        """Draw values of the sampled field.

        Args:
            rng: Source of the random draws; the draws advance its state.
            parameters: Values of the tensors of :meth:`sampling_parameters`,
                each broadcastable to ``size``.
            size: Shape of the result, e.g. ``(n, B)`` for ``n`` draws of a
                field of shape ``(B,)``.

        Returns:
            numpy.ndarray: float64 draws of shape ``size``.
        """


class BatchableDistribution(Distribution, ABC):
    """
    A distribution type whose instances can be evaluated together, as one family.

    The distribution counterpart of
    :class:`~pyhs3.functions.BatchableFunction`: :class:`~pyhs3.Model` groups
    the instances of a batchable type that feed the same root distribution into
    one family node and builds all of them with a single call to
    :meth:`batch_log_expressions`.

    Inheriting this class asserts that the type's ``log_likelihood``,
    ``likelihood`` and ``normalization_expression`` are elementwise in every
    parameter: evaluated with each parameter replaced by a stack of the
    members' values along a new leading axis, they return the members' results
    stacked along that axis.  The default :meth:`batch_log_expressions` relies
    on that and needs no code in the subclass.

    The built-in distributions whose math is elementwise inherit this class,
    so :class:`~pyhs3.Model` batches their per-event densities unless it is
    built with ``batch_distributions=False``.  A type whose normalization is
    split at :meth:`~Distribution.breakpoints` does not: batched, its
    breakpoints are no longer scalars and the split falls back to the single
    rule.  See ``docs/explanation/batched_families.rst``.
    """

    @classmethod
    def batch_log_expressions(
        cls, members: Sequence[Self], context: Context
    ) -> dict[str, TensorVar]:
        """
        Build every member's log-space expression with one evaluation of the class's math.

        Fields that name the same input for every member (typically the
        observable) are kept as they are.  Every other field is replaced by a
        stack of the members' scalar inputs placed on the parameter-batch
        axis: an observable enters as an ``(N, 1)`` view whose last axis is
        that batch axis (length 1 for scalar parameters), so the stack has
        shape ``(1, K)`` for ``K`` members and the log density comes out
        ``(N, K)``.  Normalization works unchanged, since Gauss-Legendre
        quadrature also sums over axis 0.  One :meth:`log_expression` of a
        member whose fields name those stacks, normalization included, is
        then split along the last axis into one ``(N, 1)`` expression per
        member.  A list-valued field is stacked element by element.

        Members are first split by the non-scalar inputs their fields name,
        and each such group is batched on its own; a group of one member is
        simply that member's :meth:`log_expression`.  Members whose inputs
        are all scalars (a constraint on parameters) are each built with
        their own :meth:`log_expression`: :attr:`~pyhs3.Model.log_prob` sums
        the scalar constraints of an :attr:`~Distribution.elementwise` type
        from one stack already.  If a shared input of a group is not
        ``(N, 1)``-like (its last axis already batches parameters), each of
        its members is built with its own :meth:`log_expression` and the
        reason is logged at debug level.

        Args:
            members: Instances of this class with the same observables.
            context: Built tensors by name.

        Returns:
            dict[str, TensorVar]: Log-space expression per member name, equal
            to that member's ``log_expression(context)`` up to rounding.
        """
        groups: dict[tuple[tuple[str, str | None], ...], list[Self]] = {}
        for member in members:
            signature = tuple(
                (key, name if context[name].ndim != 0 else None)
                for key, name in member._parameters.items()  # pylint: disable=protected-access
            )
            groups.setdefault(signature, []).append(member)
        outputs: dict[str, TensorVar] = {}
        for signature, group in groups.items():
            if all(name is None for _, name in signature):
                # Constraints on parameters stay scalar expressions of their
                # own, for Model.log_prob to stack by type.
                outputs.update({m.name: m.log_expression(context) for m in group})
                continue
            if len(group) > 1:
                outputs.update(cls._batch_log_expressions_of_one_shape(group, context))
                continue
            if len(members) > 1:
                log.debug(
                    "%s '%s' is built on its own, not batched: no other member "
                    "uses the same non-scalar inputs",
                    cls.__name__,
                    group[0].name,
                )
            outputs[group[0].name] = group[0].log_expression(context)
        return outputs

    @classmethod
    def _family_layout(
        cls, members: Sequence[Self], context: Context
    ) -> tuple[str | None, dict[str, list[str]], int]:
        """Work out how members of one shape stack (see :meth:`_batch_log_expressions_of_one_shape`).

        Returns ``(reason, differing, shared_ndim)``: why the members cannot be
        batched (``None`` if they can), the input names of each field that
        differs between members, and the largest ``ndim`` of their shared inputs.
        """
        keys = list(members[0]._parameters)  # pylint: disable=protected-access
        differing: dict[str, list[str]] = {}
        # Every group has a shared non-scalar input (batch_log_expressions
        # builds the others member by member), so this ends up >= 2.
        shared_ndim = 0
        if not all(_FIELD_KEY.fullmatch(key) for key in keys):
            return "it has nested fields", differing, shared_ndim
        for key in keys:
            names = [m._parameters[key] for m in members]  # pylint: disable=protected-access
            if len(set(names)) > 1:
                differing[key] = names
                continue
            tensor = context[names[0]]
            if tensor.ndim == 1 or (
                tensor.ndim > 1 and not tensor.type.broadcastable[-1]
            ):
                reason = f"its shared '{key}' input has no length-1 batch axis"
                return reason, differing, shared_ndim
            shared_ndim = max(shared_ndim, tensor.ndim)
        # A stacked variate has no name in context.normalization_ranges, so
        # the stand-in would drop the members' ranges from their normalization.
        ranges, variates = context.normalization_ranges, members[0].variates
        if any(name in ranges for key in variates for name in differing.get(key, ())):
            reason = "a variate has a normalization range from the domains"
            return reason, differing, shared_ndim
        return None, differing, shared_ndim

    @classmethod
    def _batch_log_expressions_of_one_shape(
        cls, members: Sequence[Self], context: Context
    ) -> dict[str, TensorVar]:
        """Batch members whose fields name the same non-scalar inputs (see :meth:`batch_log_expressions`)."""
        # batch_log_expressions groups members by their fields and the names of
        # their non-scalar inputs, so every member has the same keys, and a
        # field whose input names differ between members is scalar for each.
        first = members[0]
        reason, differing, shared_ndim = cls._family_layout(members, context)
        if reason is not None:
            for member in members:
                log.debug(
                    "%s '%s' is built on its own, not batched: %s",
                    cls.__name__,
                    member.name,
                    reason,
                )
            return {m.name: m.log_expression(context) for m in members}
        if not differing:
            # Every field names the same inputs: the members are one expression.
            shared = first.log_expression(context)
            return {m.name: shared for m in members}

        batched_context = context.copy()
        fields = first.model_dump()
        for key, names in differing.items():
            placeholder = f"__family__{first.name}__{key}"
            stacked = pt.stack([context[name] for name in names])  # (K,)
            # (1, ..., 1, K): the members ride on the shared inputs' last
            # (parameter-batch) axis.
            stacked = stacked.dimshuffle(*(["x"] * (shared_ndim - 1)), 0)
            batched_context.add_parameter(placeholder, cast(TensorVar, stacked))
            field_name, index = cast(re.Match[str], _FIELD_KEY.fullmatch(key)).groups()
            if index is None:
                fields[field_name] = placeholder
            else:
                fields[field_name][int(index)] = placeholder
        fields["name"] = f"__family__{first.name}"
        batched = type(first).model_validate(fields).log_expression(batched_context)
        k = len(members)
        last = batched.ndim - 1
        pieces = (
            pt.split(batched, [1] * k, n_splits=k, axis=last) if k > 1 else [batched]
        )
        outputs = {}
        for member, piece in zip(members, pieces, strict=True):
            # Restore the member's own (N, 1) shape, length-1 batch axis included.
            outputs[member.name] = cast(
                TensorVar, specify_shape(piece, (None,) * last + (1,))
            )
        return outputs

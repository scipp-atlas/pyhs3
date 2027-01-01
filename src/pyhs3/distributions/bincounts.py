"""
Bin-count distribution implementations.

Provides the ``bincounts_extended_dist`` and ``bincounts_density_dist`` of
HS3 v0.3.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal, cast

import numpy as np
import pytensor.tensor as pt
from pydantic import (
    Field,
    PrivateAttr,
    model_serializer,
)

from pyhs3.axes import BinnedAxes, CategoricalAxis
from pyhs3.context import Context
from pyhs3.data import BinnedData
from pyhs3.distributions.core import Distribution
from pyhs3.distributions.histfactory import poisson_log_pmf
from pyhs3.normalization import gauss_legendre_bin_integrals
from pyhs3.typing.aliases import TensorVar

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


# Registry of bin-count distributions
distributions: dict[str, type[Distribution]] = {
    "bincounts_extended_dist": BinCountsExtendedDist,
    "bincounts_density_dist": BinCountsDensityDist,
}

# Define what should be exported from this module
__all__ = [
    "BinCountsDensityDist",
    "BinCountsDistribution",
    "BinCountsExtendedDist",
    "distributions",
]

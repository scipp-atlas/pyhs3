"""
The joint log-probability of the likelihood of a :class:`~pyhs3.Model`.

:func:`build_log_prob` builds :attr:`pyhs3.Model.log_prob` from the
expressions the model's graph holds, and records the constraint terms whose
global observables :attr:`pyhs3.Model.auxdata` reports.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytensor.tensor as pt
from pytensor.graph.traversal import ancestors
from pytensor.tensor.variable import TensorConstant

from pyhs3.context import Context
from pyhs3.data import BinnedData, Datum, PointData, UnbinnedData
from pyhs3.distributions import (
    BinCountsDistribution,
    Distribution,
    Distributions,
    HistFactoryDistChannel,
)
from pyhs3.distributions.core import SampleableDistribution
from pyhs3.distributions.histfactory import joint_log_likelihood
from pyhs3.exceptions import WorkspaceValidationError, object_label
from pyhs3.nll_graph import vectorize_stacks
from pyhs3.tensorutils import merge_duplicate_nodes
from pyhs3.typing.aliases import TensorVar
from pyhs3.typing.annotations import ref_name

if TYPE_CHECKING:
    from pyhs3.likelihoods import Likelihood


def _drop_view_axis(term: TensorVar) -> TensorVar:
    """Return a likelihood term as a scalar or an ``(M,)`` vector.

    Batched non-observable parameters reach distributions as ``(1, M)``
    views so that they broadcast against ``(N, 1)`` observables.  Per-event
    terms lose that leading axis when summed over events, but terms that are
    not summed (once-per-channel yields, constraints) keep it as ``(1, M)``,
    and adding them to an ``(M,)`` term would give ``(1, M)``.  Dropping the
    length-1 axis lets every term broadcast to the ``(M,)`` result; ``()``
    and ``(M,)`` terms are returned unchanged.
    """
    if term.ndim == 2:
        # Fails at graph construction if the leading axis is not length 1.
        return cast(TensorVar, pt.squeeze(term, axis=0))
    return term


@dataclass(frozen=True)
class AuxdataTerm:
    """A constraint term of the likelihood and its global observable.

    ``distribution``'s field ``field_name``, in ``context``, is the constant
    ``observable``: the term's auxiliary datum, a scalar or ``(B',)`` array.
    """

    distribution: SampleableDistribution
    context: Context
    field_name: str
    observable: TensorConstant[Any]


@dataclass(frozen=True)
class LogProb:
    """The joint log-probability of a likelihood and its constraint terms.

    ``auxdata_terms`` holds the constraint terms whose global observable is
    a constant, keyed by constraint name in the order they enter ``tensor``;
    ``unsampleable_auxdata_terms`` maps the other constraint terms to their
    distribution type.
    """

    tensor: TensorVar
    auxdata_terms: dict[str, AuxdataTerm]
    unsampleable_auxdata_terms: dict[str, str]


def require_likelihood(likelihood: Likelihood | None, attribute: str) -> Likelihood:
    """Return ``likelihood``, or raise if the model was built without one.

    Args:
        likelihood: The likelihood the model was built from, if any.
        attribute: Name of the :class:`pyhs3.Model` attribute that needs it,
            for the message.

    Raises:
        RuntimeError: If ``likelihood`` is ``None``.
    """
    if likelihood is None:
        msg = f"{attribute} requires a likelihood context; build via ws.model(analysis_name) or ws.model(likelihood=...)"
        raise RuntimeError(msg)
    return likelihood


def build_log_prob(
    likelihood: Likelihood | None,
    context: Context,
    distributions: Distributions,
    log_distributions: Mapping[str, TensorVar],
    hfdc_log_poisson: Mapping[str, TensorVar],
    hfdc_joint_channels: Mapping[str, HistFactoryDistChannel],
    observed_constants: Mapping[str, TensorConstant[Any]],
) -> LogProb:
    """Build :attr:`pyhs3.Model.log_prob` for ``likelihood``.

    ``context`` is the context the model's graph was built in, and the
    mappings hold the expressions and constants it built (see
    :class:`pyhs3.Model`).

    Raises:
        RuntimeError: If ``likelihood`` is ``None`` or a pure model.
        ValueError: For a distribution pyhs3 cannot evaluate on its data.
        WorkspaceValidationError: For a data entry that is an unresolved
            reference.
    """
    likelihood = require_likelihood(likelihood, "log_prob")

    if likelihood.data is None:
        msg = (
            f"{object_label('likelihoods', likelihood.name)}: is a pure model: its "
            "data is null, so its distributions are paired with no data "
            "and it has no terms to evaluate until data is supplied."
        )
        raise RuntimeError(msg)

    auxdata_terms: dict[str, AuxdataTerm] = {}
    unsampleable_auxdata_terms: dict[str, str] = {}

    # The likelihood is exactly its listed terms (HS3 v0.3, section 2.4,
    # https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md):
    # one per pair of distribution and data, one per auxiliary
    # distribution, and nothing else.  A term listed twice enters twice.
    # Collect them into a flat list, then combine with a
    # single n-ary pt.add so that PyTensor sees one Elemwise{add} node rather
    # than a left-deep chain of binary Adds.  Summing over axis 0 (events)
    # yields shape (M,) per term — the parameter batch size.
    terms: list[TensorVar] = [
        *_data_terms(
            likelihood,
            likelihood.data,
            context,
            distributions,
            log_distributions,
            hfdc_log_poisson,
            hfdc_joint_channels,
        ),
        *_constraint_terms(
            likelihood,
            context,
            distributions,
            log_distributions,
            auxdata_terms,
            unsampleable_auxdata_terms,
        ),
    ]

    terms = [_drop_view_axis(term) for term in terms]
    joint = (
        terms[0] if len(terms) == 1 else cast(TensorVar, pt.add(*terms))  # pylint: disable=no-value-for-parameter
    )
    # Observables are (N, 1) columns so that they broadcast against
    # batched (1, M) parameters; with only scalar parameters the per-event
    # sums are therefore (1,).  A static length of 1 means there is no
    # batch axis, so the joint term becomes 0-d, as it is for likelihoods
    # without per-event terms.  A batch of M points keeps shape (M,).
    if joint.type.shape == (1,):
        joint = cast(TensorVar, pt.squeeze(joint, axis=0))
    # Distributions that share parameters build identical subgraphs (e.g.
    # mixture summands with the same shape); merge them here so that
    # PyTensor's rewriter does not have to.  The observed-count constants
    # and the global observables are kept apart from equal constants (a
    # sample with the same contents, say, or the many 0s and 1s of the
    # graph) so that compile_nll can replace them alone.
    tensor = merge_duplicate_nodes(
        vectorize_stacks(joint),
        keep=[
            *observed_constants.values(),
            *(term.observable for term in auxdata_terms.values()),
        ],
    )
    return LogProb(tensor, auxdata_terms, unsampleable_auxdata_terms)


def _data_terms(
    likelihood: Likelihood,
    data: Sequence[Datum | str | float],
    context: Context,
    distributions: Distributions,
    log_distributions: Mapping[str, TensorVar],
    hfdc_log_poisson: Mapping[str, TensorVar],
    hfdc_joint_channels: Mapping[str, HistFactoryDistChannel],
) -> list[TensorVar]:
    """The terms of the pairs of distribution and datum of ``likelihood``.

    ``data`` is the likelihood's data, one datum per distribution.  A datum
    with entries contributes the distribution's per-event terms (see
    :func:`_event_terms`), any other datum the distribution's term on
    binned data (see :func:`_binned_data_term`).

    Raises:
        ValueError: For a distribution pyhs3 cannot evaluate on its data.
        WorkspaceValidationError: For a data entry that is an unresolved
            reference.
    """
    terms: list[TensorVar] = []
    # HistFactory channels whose yields one kernel can hold; their Poisson
    # terms enter as one joint term (see joint_log_likelihood).
    joint_channels: list[HistFactoryDistChannel] = []

    for dist_obj, datum in zip(likelihood.distributions, data, strict=True):
        if isinstance(datum, str):
            # A Workspace replaces each data reference with the data it
            # names; a string reaches here only from a Likelihood that no
            # workspace resolved, and there is no data to evaluate it on.
            msg = (
                f"{object_label('likelihoods', likelihood.name)}: data "
                f"'{datum}' is an unresolved reference; build the model "
                f"through a Workspace so its data references resolve."
            )
            raise WorkspaceValidationError(msg)
        dist_name = ref_name(dist_obj)
        dist_type = dist_obj.type if isinstance(dist_obj, Distribution) else None
        # The distribution as messages name it, and the likelihood pairing it.
        paired = (
            f"{object_label('distributions', dist_name, dist_type)} in "
            f"{object_label('likelihoods', likelihood.name)}"
        )
        if isinstance(datum, int | float):
            # A number given in-line supplies the single variate of the
            # distribution.  HS3 v0.3 section 2.4 leaves determining that
            # variate to the implementation, which must reject the
            # document where it cannot; pyhs3 never determines it.
            msg = (
                f"{paired}: is paired with the in-line "
                f"value {datum}, but pyhs3 cannot determine the "
                f"distribution's single variate. Pair it with point data "
                f"whose 'axes' name the variate."
            )
            # The document's content, not an argument's type, is what
            # pyhs3 cannot evaluate, as for point data without axes.
            raise ValueError(msg)  # noqa: TRY004

        if isinstance(datum, UnbinnedData) or (
            isinstance(datum, PointData) and datum.entries is not None
        ):
            terms.extend(
                _event_terms(dist_name, paired, datum, distributions, log_distributions)
            )
            continue

        term = _binned_data_term(
            dist_name,
            paired,
            datum,
            distributions,
            log_distributions,
            hfdc_log_poisson,
            hfdc_joint_channels,
        )
        if isinstance(term, HistFactoryDistChannel):
            joint_channels.append(term)
        else:
            terms.append(term)

    if joint_channels:
        # One kernel for all the channels: each operation of their yields
        # appears once in the graph, whatever the channels' shapes, so
        # the C backend compiles it once rather than once per channel.
        terms.append(joint_log_likelihood(joint_channels, context))
    return terms


def _binned_data_term(
    dist_name: str,
    paired: str,
    datum: Datum,
    distributions: Distributions,
    log_distributions: Mapping[str, TensorVar],
    hfdc_log_poisson: Mapping[str, TensorVar],
    hfdc_joint_channels: Mapping[str, HistFactoryDistChannel],
) -> TensorVar | HistFactoryDistChannel:
    """The term of the distribution ``dist_name`` paired with ``datum``, which has no entries.

    ``paired`` names the distribution and its likelihood in error messages.

    Returns the HistFactory channel itself where its Poisson term enters
    the likelihood through the joint kernel of ``hfdc_joint_channels``.

    Raises:
        ValueError: For a distribution other than a HistFactory channel or
            a bin-count distribution, or for data that is not binned.
    """
    # HFDC: log_prob uses the Poisson-only term here; the
    # constraint terms are listed terms of their own.  Bin-count
    # distributions add their summed Poisson log-pmf.  Other
    # distributions paired with BinnedData raise: HS3 does not define the
    # likelihood of a continuous pdf evaluated on binned data
    # (bin centers vs bin integrals), and ROOT exports do not record
    # which convention the original fit used.  Native support is
    # tracked in https://github.com/scipp-atlas/pyhs3/issues/242
    # (spec: hep-statistics-serialization-standard issue #93,
    # export: root-project/root issue #22598).
    if dist_name in hfdc_log_poisson:
        # Log-space Poisson term: sum of per-bin log-pmfs, finite even
        # where the probability-space product underflows to 0.0.
        if dist_name in hfdc_joint_channels:
            return hfdc_joint_channels[dist_name]
        return hfdc_log_poisson[dist_name]
    if isinstance(datum, BinnedData) and isinstance(
        dist := distributions[dist_name],
        BinCountsDistribution,
    ):
        # A distribution of bin counts (HS3 v0.3 section 2.1.2):
        # its log-density is the summed Poisson log-pmf of the
        # counts it reads from this data.
        dist.check_data_binning(datum)
        return log_distributions[dist_name]
    if isinstance(datum, BinnedData):
        msg = (
            f"{paired}: is paired with binned data "
            f"'{datum.name}', but HS3 does not define the likelihood "
            f"of a distribution on binned data other than a "
            f"HistFactory or bin-count distribution "
            f"(see https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/93). "
            f"Convert the binned data to unbinned data instead: "
            f"entries = bin centres, weights = bin contents."
        )
        # The document's pairing, not an argument's type, is what pyhs3
        # cannot evaluate.
        raise ValueError(msg)  # noqa: TRY004
    # Only PointData remains: UnbinnedData always has entries, and
    # PointData only has entries when axes name the variate.
    msg = (
        f"{paired}: is paired with point data "
        f"'{datum.name}', but pyhs3 cannot determine the "
        f"distribution's single variate. Give the point data "
        f"'axes' naming the variate."
    )
    raise ValueError(msg)


def _event_terms(
    dist_name: str,
    paired: str,
    datum: UnbinnedData | PointData,
    distributions: Distributions,
    log_distributions: Mapping[str, TensorVar],
) -> list[TensorVar]:
    """The terms of the distribution ``dist_name`` paired with ``datum``'s entries.

    ``paired`` names the distribution and its likelihood in error messages.

    Its per-event log-density enters summed over the entries, weighted by
    the entries' weights if ``datum`` has them; its once-per-channel terms
    enter as they are.

    Raises:
        ValueError: For weights whose sum is zero or not finite, and for a
            distribution that depends on no axis of ``datum``.
    """
    terms: list[TensorVar] = []
    # Resolve weight tensor once for this datum.
    weights = datum.weights if isinstance(datum, UnbinnedData) else None
    weights_t: TensorVar | None = None
    if weights is not None:
        warnings.warn(
            f"'{datum.name}' has per-event weights; weights are baked as "
            f"pt.constant and cannot be changed without rebuilding the model.",
            UserWarning,
            # Model.log_prob, which calls build_log_prob.
            stacklevel=4,
        )
        weights_arr = np.asarray(weights, dtype=np.float64)
        total_weight = float(np.sum(weights_arr))
        if not np.isfinite(total_weight) or np.isclose(total_weight, 0.0):
            msg = (
                f"'{datum.name}' has invalid total weight ({total_weight}); "
                "sum of weights must be finite and non-zero."
            )
            raise ValueError(msg)
        # (N,) → (N, 1) so it broadcasts against (N, M) log_pdf.
        weights_t = pt.constant(weights_arr)[:, None]

    # Each distribution describes its own structured contributions
    # (per-event log-density, once-per-channel scalars) via
    # Distribution.log_prob_terms; the model owns the channel-dataset
    # pairing and applies event weights and sums over events.
    contrib = distributions[dist_name].log_prob_terms(
        log_distributions,
        distributions,
    )

    # Sum the per-event log-density over events.  Weighted:
    # Σᵢ wᵢ log f(xᵢ); unweighted: Σᵢ log f(xᵢ).  No /total_weight:
    # that would give an average NLL (wrong scale).  The weighted form
    # is the HS3 pairing table's (densities raised to the weights), see
    # https://hep-statistics-serialization-standard.github.io/chapters/2.4_likelihoods/#sec:likelihood-pairings
    if contrib.per_event:
        log_pdf: TensorVar = (
            pt.add(*contrib.per_event)
            if len(contrib.per_event) > 1
            else contrib.per_event[0]
        )
        # Observables enter as (N, 1) views, so a density on an axis
        # of the data has an event axis 0 that is not length-1; a
        # batched parameter's (1, M) view only adds a length-1 one.
        if log_pdf.ndim == 0 or log_pdf.type.broadcastable[0]:
            msg = (
                f"{paired}: depends on no axis of its "
                f"data '{datum.name}', so it has no density per entry; "
                f"HS3 matches the variates of a distribution to the "
                f"axes of its data by name."
            )
            raise ValueError(msg)
        if weights_t is not None:
            terms.append(pt.sum(weights_t * log_pdf, axis=0))
        else:
            terms.append(pt.sum(log_pdf, axis=0))

    # Once-per-channel scalar terms (e.g. the -nu yield term of an
    # extended mixture).
    terms.extend(contrib.channel)
    return terms


def _constraint_terms(
    likelihood: Likelihood,
    context: Context,
    distributions: Distributions,
    log_distributions: Mapping[str, TensorVar],
    auxdata_terms: dict[str, AuxdataTerm],
    unsampleable_auxdata_terms: dict[str, str],
) -> list[TensorVar]:
    """The terms of the auxiliary distributions of ``likelihood``.

    Records each term's global observable in ``auxdata_terms`` or
    ``unsampleable_auxdata_terms`` (see :func:`register_auxdata_term`).
    """
    terms: list[TensorVar] = []
    # Auxiliary distributions (constraint terms) are scalars: their names
    # take values from the parameter point or fixed axes, never from data
    # (see Workspace._check_aux_distributions_use_no_data).  They broadcast
    # onto the parameter-scan axis when non-scalar params are present.
    # Stack the existing log densities by type. The rewrite below can
    # then batch common operations all the way to their scalar inputs.
    stacks: dict[type[Distribution], list[TensorVar]] = {}
    # id() of each global observable auxdata_terms holds, so that finding
    # whether an earlier term holds one is not a scan of every term.
    claimed: set[int] = {id(term.observable) for term in auxdata_terms.values()}
    for aux in likelihood.aux_distributions or []:
        name = ref_name(aux)
        dist = distributions[name]
        term = log_distributions[name]
        register_auxdata_term(
            auxdata_terms,
            unsampleable_auxdata_terms,
            claimed,
            name,
            dist,
            context,
            term,
        )
        if dist.stackable(context):
            stacks.setdefault(type(dist), []).append(term)
        else:
            terms.append(term)
    for group in stacks.values():
        terms.append(group[0] if len(group) == 1 else pt.stack(group).sum())
    return terms


def register_auxdata_term(
    auxdata_terms: dict[str, AuxdataTerm],
    unsampleable_auxdata_terms: dict[str, str],
    claimed: set[int],
    name: str,
    dist: Distribution,
    context: Context,
    log_term: TensorVar,
) -> None:
    """Record the global observable of the constraint term ``log_term``.

    The global observable is the first of the distribution's
    :attr:`~pyhs3.distributions.SampleableDistribution.sampled_fields`
    that is a constant ``log_term`` depends on; for a Gaussian written as
    Gauss(alpha | nom_alpha, sigma), as ROOT does, that is its ``mean``.
    A term without one, or whose observable an earlier term already
    holds, is recorded as unsampleable.  ``claimed`` holds the ``id()`` of
    the observable of every term in ``auxdata_terms``, and is updated with
    it.
    """
    if isinstance(dist, SampleableDistribution):
        graph = set(ancestors([log_term]))
        for field_name in dist.sampled_fields:
            tensor = dist.field_tensor(context, field_name)
            if not isinstance(tensor, TensorConstant) or tensor not in graph:
                continue
            # By identity: TensorConstant compares equal by value, and two
            # constraints may have equal global observables of their own.
            if id(tensor) in claimed:
                break
            auxdata_terms[name] = AuxdataTerm(dist, context, field_name, tensor)
            claimed.add(id(tensor))
            return
    unsampleable_auxdata_terms[name] = type(dist).__name__

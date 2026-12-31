# pylint: disable=too-many-lines
"""
Conversion of HS3 workspaces to pyhf workspaces (HistFactory JSON, "HiFa").

:func:`to_hifa` turns the HistFactory channels of a :class:`~pyhs3.Workspace`
into a dict following pyhf's ``schemas/1.0.0/workspace.json``, and
:func:`hifa_modifier_settings` gives the interpolation codes pyhf's JSON cannot
hold. pyhf is not a dependency: a :class:`pyhf.Workspace` is built from the
returned dict.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, get_args

import numpy as np

from pyhs3.analyses import Analysis
from pyhs3.axes import CategoricalAxis, FixedAxis
from pyhs3.collections import NamedModel
from pyhs3.data import BinnedData
from pyhs3.distributions import Distribution, Distributions
from pyhs3.distributions.basic import GaussianDist, PoissonContinuousDist, PoissonDist
from pyhs3.distributions.composite import ArrayDist
from pyhs3.distributions.histfactory import HistFactoryDistChannel
from pyhs3.distributions.histfactory.interpolations import Interpolation
from pyhs3.distributions.histfactory.modifiers import (
    CustomModifier,
    HistoSysModifier,
    Modifier,
    NormFactorModifier,
    NormSysModifier,
    ShapeFactorModifier,
    StatErrorModifier,
)
from pyhs3.distributions.histfactory.samples import Sample
from pyhs3.domains import ProductDomain
from pyhs3.exceptions import AnalysisParameterError, UnlistedParameterError
from pyhs3.functions import Functions, ProductFunction
from pyhs3.hifa._defaults import _CHANNEL_PREFIX, _DEFAULTS, _PYHF_INTERPOLATIONS
from pyhs3.hifa._parameters import (
    _Observation,
    _PerBinType,
    _PyhfParameter,
    _Registry,
)
from pyhs3.hifa._schema import (
    HistoSysInterpolation,
    NormSysInterpolation,
    _HiFaWorkspace,
    _ModifierSettings,
)
from pyhs3.likelihoods import Likelihood
from pyhs3.parameter_points import ParameterPoint, ParameterSet
from pyhs3.workspace import Workspace

__all__ = ["hifa_modifier_settings", "to_hifa"]

log = logging.getLogger(__name__)

PYHF_VERSION = "1.0.0"
# Relative tolerance between a staterror's constraint widths and the ones
# pyhf derives from the samples' errors, which a writer may have rounded.
_WIDTH_RTOL = 1e-9

#: The pyhf interpolation code that gives each descriptor.
_PYHF_CODE_OF: dict[Interpolation, str] = {
    Interpolation.model_validate(descriptor): code
    for code, descriptor in _PYHF_INTERPOLATIONS.items()
}


@dataclass(frozen=True)
class _Channel:
    """One HS3 channel to convert, with its observed data and pyhf name."""

    name: str
    dist: HistFactoryDistChannel
    datum: BinnedData


@dataclass(frozen=True)
class _Lookup:
    """The workspace's distributions and functions, to resolve named constraints.

    ``constants`` holds the value of every name that each converted analysis
    holds constant (``const`` in its parameter point, or a fixed axis of its
    domains) at one and the same value.
    """

    distributions: Distributions
    functions: Functions
    constants: Mapping[str, float]

    def constraints(self, modifier: Modifier) -> list[Distribution | None]:
        """The constraint distribution of each of ``modifier``'s parameters, if any.

        A named ``array_dist`` gives the factor that refers to the
        parameter, directly or through one function; the array itself when
        no factor does.
        """
        names = modifier.constraints or [None] * len(modifier.parameters)
        return [
            None if name is None else self._constraint(name, parameter)
            for name, parameter in zip(names, modifier.parameters, strict=True)
        ]

    def _constraint(self, name: str, parameter: str) -> Distribution:
        dist = self.distributions[name]
        if not isinstance(dist, ArrayDist):
            return dist
        for factor in dist.factors:
            referenced = set(factor.parameters)
            for ref in factor.parameters:
                if ref in self.functions:
                    referenced |= self.functions[ref].parameters
            if parameter in referenced:
                return factor
        return dist

    def value(self, ref: Any) -> float | None:
        """The constant value of a number or name in a constraint; None if it is not one.

        HS3 v0.3
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md):
        every name of a distribution without paired data "takes its value
        from a fixed axis of the domains in use or from the parameter point
        in use".
        """
        if isinstance(ref, str):
            return self.constants.get(ref)
        return float(ref)


@dataclass(frozen=True)
class _LumiConstraint:
    """The ``gaussian_dist`` on ``lumi`` in one likelihood's aux distributions.

    ``x`` is a number, or a name whose value each analysis gives.
    """

    name: str
    x: float | str
    sigma: float

    def auxdata(self, constants: Mapping[str, float], analysis: str) -> float:
        """pyhf's ``auxdata`` of ``lumi`` in the measurement made from ``analysis``.

        ``constants`` holds the values the analysis holds constant.

        Raises:
            ValueError: For an ``x`` the analysis does not hold constant.
        """
        return _observed_value(
            f"lumi constraint '{self.name}'", self.x, constants, analysis
        )


def _observed_value(
    constraint: str, x: float | str, constants: Mapping[str, float], analysis: str
) -> float:
    """The value of a constraint's ``x`` in ``analysis``: pyhf's auxdata.

    ``constants`` holds the values the analysis holds constant.

    Raises:
        ValueError: For an ``x`` the analysis does not hold constant.
    """
    if not isinstance(x, str):
        return x
    if x not in constants:
        msg = (
            f"The {constraint} takes x from '{x}', which analysis '{analysis}' "
            f"does not hold const; pyhf's auxdata is a number"
        )
        raise ValueError(msg)
    return constants[x]


def _select_likelihoods(
    ws: Workspace, likelihood: str | int | None
) -> list[Likelihood]:
    """The likelihoods to convert.

    Without ``likelihood``, every likelihood, provided they all pair the same
    channels with the same data.

    Raises:
        ValueError: For an unknown likelihood, or likelihoods pairing the
            channels with different data when ``likelihood`` is not given.
    """
    likelihoods = list(ws.likelihoods or [])
    by_name = {lk.name: lk for lk in likelihoods}
    if isinstance(likelihood, int):
        if not -len(likelihoods) <= likelihood < len(likelihoods):
            msg = (
                f"The workspace has no likelihood at index {likelihood}; it has "
                f"{len(likelihoods)}"
            )
            raise ValueError(msg)
        return [likelihoods[likelihood]]
    if likelihood is not None:
        if likelihood not in by_name:
            msg = f"The workspace has no likelihood named '{likelihood}'"
            raise ValueError(msg)
        return [by_name[likelihood]]
    if not likelihoods:
        msg = "The workspace has no likelihood to convert"
        raise ValueError(msg)
    pairings = {name: _pairing(lk) for name, lk in by_name.items()}
    if len(set(pairings.values())) > 1:
        msg = (
            f"Likelihoods {list(pairings)} pair the channels with different data, "
            f"and pyhf holds one observation per channel; choose one with "
            f"likelihood="
        )
        raise ValueError(msg)
    return likelihoods


def _name(ref: Any) -> str:
    """Name of a resolved reference, or the reference itself."""
    return ref.name if isinstance(ref, NamedModel) else str(ref)


def _pairing(lk: Likelihood) -> tuple[tuple[str, str], ...]:
    """The (distribution, data) names a likelihood pairs; none for a pure model."""
    if lk.data is None:
        return ()
    return tuple(
        (_name(d), _name(x)) for d, x in zip(lk.distributions, lk.data, strict=True)
    )


def _channels(ws: Workspace, likelihood: Likelihood) -> list[_Channel]:
    """The channels of ``likelihood``, each paired with its observed data.

    A ``combined_dist`` paired with ``combined`` data gives the pairs of its
    factors with their sub-data sets, as the workspace evaluates it (HS3
    v0.3, Composition of factors,
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md).

    Raises:
        ValueError: For a pure model (``data`` null), a distribution other
            than ``histfactory_dist``, data other than ``binned``, a bin count
            that differs between a channel and its data, or two distributions
            with one pyhf channel name.
    """
    if likelihood.data is None:
        msg = (
            f"Likelihood '{likelihood.name}' is a pure model, with data null; "
            "pyhf holds an observation for every channel"
        )
        raise ValueError(msg)
    # The workspace's own factoring, so that to_hifa reads the likelihood
    # exactly as a model built from it evaluates it.
    factored = ws._factor_likelihood(likelihood)  # pylint: disable=protected-access
    channels: list[_Channel] = []
    # The workspace's content, not an argument's type, is what pyhf cannot
    # express, so these raise ValueError like every other such check (TRY004).
    for dist, datum in zip(factored.distributions, factored.data or [], strict=True):
        if not isinstance(dist, HistFactoryDistChannel):
            kind = getattr(dist, "type", type(dist).__name__)
            msg = (
                f"Distribution '{_name(dist)}' is a {kind}; pyhf expresses only "
                f"histfactory_dist channels"
            )
            raise ValueError(msg)  # noqa: TRY004
        if not isinstance(datum, BinnedData):
            kind = getattr(datum, "type", type(datum).__name__)
            msg = f"Data '{_name(datum)}' is {kind}; pyhf observations are binned"
            raise ValueError(msg)  # noqa: TRY004
        nbins = dist.axes.get_total_bins()
        if len(datum.contents) != nbins:
            msg = (
                f"Data '{datum.name}' has {len(datum.contents)} bins, but "
                f"distribution '{dist.name}' has {nbins}"
            )
            raise ValueError(msg)
        name = dist.name.removeprefix(_CHANNEL_PREFIX)
        if name in (c.name for c in channels):
            msg = (
                f"Two distributions of likelihood '{likelihood.name}' have the "
                f"pyhf channel name '{name}'"
            )
            raise ValueError(msg)
        channels.append(_Channel(name, dist, datum))
    return channels


def _modifier_settings(channels: list[_Channel]) -> dict[str, dict[str, str]]:
    """pyhf's ``modifier_settings`` for the interpolation codes of ``channels``.

    Each modifier's interpolation descriptor maps to the pyhf code giving the
    same response.

    Raises:
        ValueError: For a descriptor no pyhf code gives, and for one modifier
            type using more than one code.
    """
    codes: dict[str, set[str]] = {"normsys": set(), "histosys": set()}
    for channel in channels:
        for sample in channel.dist.samples:
            for modifier in sample.modifiers:
                if isinstance(modifier, NormSysModifier | HistoSysModifier):
                    codes[modifier.type].add(_pyhf_interpcode(modifier))
    for modifier_type, found in codes.items():
        if len(found) > 1:
            msg = (
                f"{modifier_type} modifiers use interpolation codes "
                f"{sorted(found)}; pyhf applies one code per modifier type"
            )
            raise ValueError(msg)
    settings = _ModifierSettings.model_validate(
        {t: {"interpcode": found.pop()} for t, found in codes.items() if found}
    )
    if settings.histosys.interpcode == "code2":
        log.warning(
            "histosys uses code2, which pyhs3 evaluates differently from pyhf for "
            "|alpha| > 1 (pyhf#2729), so the two likelihoods disagree there"
        )
    return settings.model_dump()


def _pyhf_interpcode(modifier: NormSysModifier | HistoSysModifier) -> str:
    """The pyhf interpolation code of ``modifier``'s interpolation descriptor.

    Raises:
        ValueError: If no pyhf code of the modifier's type gives the descriptor.
    """
    interpolation = modifier.effective_interpolation
    allowed = get_args(
        NormSysInterpolation
        if isinstance(modifier, NormSysModifier)
        else HistoSysInterpolation
    )
    code = _PYHF_CODE_OF.get(interpolation)
    if code is not None and code in allowed:
        return code
    msg = (
        f"{modifier.type} modifier {modifier.label} has interpolation "
        f"{interpolation.model_dump()}, which no pyhf {modifier.type} interpolation code "
        f"({', '.join(allowed)}) gives"
    )
    raise ValueError(msg)


def _lumi_constraint(
    likelihoods: list[Likelihood], named: set[str], lookup: _Lookup
) -> _LumiConstraint | None:
    """The lumi constraint the likelihoods share, if any.

    ``named`` holds the constraints the modifiers name; every other aux
    distribution must be the lumi constraint.

    Raises:
        ValueError: For an aux distribution that is not a ``gaussian_dist`` on
            parameter ``lumi`` with a constant ``sigma`` and a number or name
            as ``x``, or likelihoods that differ in whether they constrain
            ``lumi``.
    """
    constraints: dict[str, _LumiConstraint | None] = {}
    for lk in likelihoods:
        aux = [a for a in lk.aux_distributions or [] if _name(a) not in named]
        if len(aux) > 1:
            msg = (
                f"Likelihood '{lk.name}' has aux distributions "
                f"{[_name(a) for a in aux]} that no modifier names; pyhf "
                f"expresses one, the lumi constraint"
            )
            raise ValueError(msg)
        if not aux:
            constraints[lk.name] = None
            continue
        (dist,) = aux
        sigma = lookup.value(dist.sigma) if isinstance(dist, GaussianDist) else None
        if (
            not isinstance(dist, GaussianDist)
            or not isinstance(dist.mean, str)
            or sigma is None
        ):
            msg = (
                f"Likelihood '{lk.name}' has aux distribution '{_name(dist)}', "
                f"which is not a lumi constraint: pyhf expresses a gaussian_dist "
                f"with a parameter as mean and a constant sigma"
            )
            raise ValueError(msg)
        if dist.mean != "lumi":
            msg = (
                f"pyhf's lumi modifier must be named 'lumi', but the parameter "
                f"constrained by '{dist.name}' is '{dist.mean}'"
            )
            raise ValueError(msg)
        constraints[lk.name] = _LumiConstraint(
            dist.name, dist.x if isinstance(dist.x, str) else float(dist.x), sigma
        )
    if len({c is None for c in constraints.values()}) > 1:
        msg = (
            f"Likelihoods {list(constraints)} differ in whether they constrain "
            f"lumi; choose one with likelihood="
        )
        raise ValueError(msg)
    return next(iter(constraints.values()))


def _observe(
    registry: _Registry,
    name: str,
    modifier: Modifier,
    lookup: _Lookup,
    defaults: list[float],
) -> None:
    """Record the ``x`` of each parameter's constraint as pyhf's auxdata of its bin.

    ``defaults`` holds pyhf's default auxdata of each parameter's bin of
    pyhf parameter ``name``; the caller has checked each constraint is
    pyhf's Gauss or Poisson.
    """
    for parameter, dist, default in zip(
        modifier.parameters, lookup.constraints(modifier), defaults, strict=True
    ):
        if dist is None:
            continue
        assert isinstance(dist, GaussianDist | PoissonDist)
        x = dist.x if isinstance(dist.x, str) else float(dist.x)
        # The workspace has each parameter named with one constraint.
        registry.parameters[name].observations[parameter] = _Observation(
            dist.name, x, default
        )


def _gauss_widths(
    modifier: Modifier, lookup: _Lookup, channel: str
) -> list[float | None]:
    """The ``sigma`` of each parameter's Gauss constraint, None for no constraint.

    pyhf's Gauss constraint is a ``gaussian_dist`` with the parameter as
    ``mean`` and a constant ``sigma``; see :meth:`_Lookup.value`. Its ``x``
    is the auxdata, which each measurement sets (:func:`_observe`).

    Raises:
        ValueError: For any other constraint.
    """
    widths: list[float | None] = []
    for parameter, dist in zip(
        modifier.parameters, lookup.constraints(modifier), strict=True
    ):
        if dist is None:
            widths.append(None)
            continue
        sigma = lookup.value(dist.sigma) if isinstance(dist, GaussianDist) else None
        if (
            not isinstance(dist, GaussianDist)
            or dist.mean != parameter
            or sigma is None
        ):
            msg = (
                f"{modifier.type} {modifier.label} in channel '{channel}': the "
                f"constraint '{dist.name}' of '{parameter}' is not pyhf's Gauss, a "
                f"gaussian_dist with mean '{parameter}' and a constant sigma"
            )
            raise ValueError(msg)
        widths.append(sigma)
    return widths


def _poisson_taus(
    modifier: Modifier, lookup: _Lookup, channel: str
) -> list[float | None]:
    """The tau of each parameter's Poisson constraint, None for no constraint.

    pyhf's Poisson constraint on gamma is Pois(auxdata | gamma * tau): a
    ``poisson_continuous_dist`` with, as ``mean``, a ``product`` function of
    gamma and a constant factor tau; see :meth:`_Lookup.value`. Its ``x`` is
    the auxdata, tau by default, which each measurement sets
    (:func:`_observe`).

    Raises:
        ValueError: For any other constraint.
    """
    taus: list[float | None] = []
    for parameter, dist in zip(
        modifier.parameters, lookup.constraints(modifier), strict=True
    ):
        if dist is None:
            taus.append(None)
            continue
        tau: float | None = None
        if isinstance(dist, PoissonContinuousDist) and isinstance(dist.mean, str):
            mean = lookup.functions.get(dist.mean)
            factors = list(mean.factors) if isinstance(mean, ProductFunction) else []
            if len(factors) == 2 and parameter in factors:
                factors.remove(parameter)
                tau = lookup.value(factors[0])
        if tau is None:
            msg = (
                f"{modifier.type} {modifier.label} in channel '{channel}': the "
                f"constraint '{dist.name}' of '{parameter}' is neither pyhf's Gauss "
                f"nor its Poisson, a poisson_continuous_dist with the product "
                f"function of '{parameter}' and a constant tau as mean"
            )
            raise ValueError(msg)
        taus.append(tau)
    return taus


def _require_unit_gauss(
    modifier: NormSysModifier | HistoSysModifier, lookup: _Lookup, channel: str
) -> None:
    """Require pyhf's constraint of a ``normsys`` or ``histosys``: Gauss(0 | alpha, 1).

    Raises:
        ValueError: For any other constraint, or none.
    """
    if _gauss_widths(modifier, lookup, channel) != [1.0]:
        msg = (
            f"{modifier.type} {modifier.label} in channel '{channel}': pyhf "
            f"constrains {modifier.type} with a gaussian_dist of sigma = 1"
        )
        raise ValueError(msg)


def _convert_modifier(
    modifier: Modifier,
    sample: Sample,
    channel: str,
    lumi: bool,
    registry: _Registry,
    lookup: _Lookup,
) -> dict[str, Any]:
    """pyhf modifier of one HS3 modifier on ``sample``, other than a staterror.

    Raises:
        ValueError: For a ``normfactor`` naming a constraint, a
            ``normsys``/``histosys`` not constrained by Gauss(0 | alpha, 1),
            a ``shapefactor`` with constraints other than pyhf's Gauss or
            Poisson, or a ``custom`` modifier, which pyhf has no type for.
    """
    # The workspace's content, not an argument's type, is what pyhf cannot
    # express (TRY004).
    if isinstance(modifier, CustomModifier):
        msg = (
            f"custom modifier {modifier.label} in channel '{channel}' scales its "
            "sample by a function, which no pyhf modifier type can express"
        )
        raise ValueError(msg)  # noqa: TRY004
    if isinstance(modifier, NormFactorModifier):
        if lumi and modifier.parameter == "lumi":
            registry.add_scalar("lumi", "lumi")
            return {"name": "lumi", "type": "lumi", "data": None}
        name = registry.add_scalar("normfactor", modifier.parameter)
        if modifier.constraints and any(modifier.constraints):
            msg = (
                f"normfactor {modifier.label} in channel '{channel}' names the "
                f"constraint {next(c for c in modifier.constraints if c)!r}; "
                f"pyhf's normfactor is "
                f"unconstrained (lumi takes its constraint from the likelihood's "
                f"aux_distributions)"
            )
            raise ValueError(msg)
        return {"name": name, "type": "normfactor", "data": None}
    if isinstance(modifier, NormSysModifier):
        name = registry.add_scalar("normsys", modifier.parameter)
        _require_unit_gauss(modifier, lookup, channel)
        _observe(registry, name, modifier, lookup, [0.0])
        return {
            "name": name,
            "type": "normsys",
            "data": {"hi": modifier.data.hi, "lo": modifier.data.lo},
        }
    if isinstance(modifier, HistoSysModifier):
        name = registry.add_scalar("histosys", modifier.parameter)
        _require_unit_gauss(modifier, lookup, channel)
        _observe(registry, name, modifier, lookup, [0.0])
        return {
            "name": name,
            "type": "histosys",
            "data": {
                "hi_data": list(modifier.data.hi.contents),
                "lo_data": list(modifier.data.lo.contents),
            },
        }
    assert isinstance(modifier, ShapeFactorModifier)
    if not any(modifier.constraints or []):
        name = registry.add_per_bin(
            "shapefactor", modifier.label, modifier.parameters, channel
        )
        return {"name": name, "type": "shapefactor", "data": None}
    # A constrained shapefactor is a pyhf shapesys (Poisson) or a
    # single-sample staterror (Gauss), whose absolute uncertainty delta gives
    # tau = (nu / delta)**2 or the width delta / nu.
    first = next(d for d in lookup.constraints(modifier) if d is not None)
    # Shape (nbins,): nominal yields.
    nominal = np.asarray(sample.data.contents, dtype=np.float64)
    modifier_type: _PerBinType
    if isinstance(first, GaussianDist):
        modifier_type = "staterror"
        widths = _gauss_widths(modifier, lookup, channel)
        deltas = [
            0.0 if w is None else w * nu for w, nu in zip(widths, nominal, strict=True)
        ]
        auxdata = [1.0] * len(widths)
    else:
        modifier_type = "shapesys"
        taus = _poisson_taus(modifier, lookup, channel)
        deltas = [
            0.0 if t is None else nu / math.sqrt(t)
            for t, nu in zip(taus, nominal, strict=True)
        ]
        auxdata = [1.0 if t is None else t for t in taus]
    name = registry.add_per_bin(
        modifier_type, modifier.label, modifier.parameters, channel
    )
    _observe(registry, name, modifier, lookup, auxdata)
    registry.parameters[name].auto_fixed.update(
        p for p, delta in zip(modifier.parameters, deltas, strict=True) if delta == 0
    )
    return {"name": name, "type": modifier_type, "data": deltas}


def _lite_staterror(channel: _Channel, lookup: _Lookup) -> tuple[list[str], set[str]]:
    """Parameters of the channel's staterror group and its unconstrained bins.

    pyhf derives the Gauss width of each bin from the samples' uncertainties,
    sqrt(sum delta**2) / sum nu over the samples carrying the staterror, and
    leaves a bin of width 0 unconstrained.

    Raises:
        ValueError: For staterror modifiers on different parameter lists, or
            constraints other than pyhf's Gauss with that width.
    """
    staterrors = [
        m
        for s in channel.dist.samples
        for m in s.modifiers
        if isinstance(m, StatErrorModifier)
    ]
    if not staterrors:
        return [], set()
    lists = sorted({tuple(m.parameters) for m in staterrors})
    if len(lists) > 1:
        msg = (
            f"Channel '{channel.name}' has staterror modifiers on parameter lists "
            f"{[list(p) for p in lists]}; pyhs3's Barlow-Beeston lite constrains "
            f"them as one group, which pyhf expresses with one list only"
        )
        raise ValueError(msg)
    # Shape (samples, nbins) -> (nbins,): the yield and uncertainty combined
    # over the samples carrying a staterror, as pyhs3 and pyhf both combine them.
    carriers = [
        s
        for s in channel.dist.samples
        if any(isinstance(m, StatErrorModifier) for m in s.modifiers)
    ]
    nominal = np.sum([s.data.contents for s in carriers], axis=0)
    sigma = np.sqrt(np.sum(np.square([s.data.errors for s in carriers]), axis=0))
    parameters = list(lists[0])
    # Shape (nbins,): pyhf's width, 0 for a bin it leaves unconstrained.
    width = np.divide(sigma, nominal, out=np.zeros_like(sigma), where=nominal > 0)
    for modifier in staterrors:
        widths = _gauss_widths(modifier, lookup, channel.name)
        given = np.array([0.0 if w is None else w for w in widths])
        if any(
            (w is None) != (pyhf == 0) for w, pyhf in zip(widths, width, strict=True)
        ) or (not np.allclose(given, width, rtol=_WIDTH_RTOL, atol=0.0)):
            msg = (
                f"staterror {modifier.label} in channel '{channel.name}' has "
                f"constraint widths {widths}, but pyhf derives {width.tolist()} "
                f"from the samples' errors"
            )
            raise ValueError(msg)
    return parameters, {p for p, w in zip(parameters, width, strict=True) if w == 0}


def _convert_channel(
    channel: _Channel, lumi: bool, registry: _Registry, lookup: _Lookup
) -> dict[str, Any]:
    """pyhf channel of one HS3 channel."""
    log.debug(
        "Dropping the binning of channel '%s' (axes %s): pyhf holds the bins, "
        "flattened in HS3's order, without edges",
        channel.name,
        [a.name for a in channel.dist.axes],
    )
    lite, lite_unconstrained = _lite_staterror(channel, lookup)
    samples: list[dict[str, Any]] = []
    for sample, sample_name in zip(
        channel.dist.samples, channel.dist.samples.labels(), strict=True
    ):
        modifiers: list[dict[str, Any]] = []
        for modifier in sample.modifiers:
            if isinstance(modifier, StatErrorModifier):
                name = registry.add_per_bin(
                    "staterror", modifier.label, lite, channel.name, lite=True
                )
                registry.parameters[name].auto_fixed.update(lite_unconstrained)
                _observe(
                    registry, name, modifier, lookup, [1.0] * len(modifier.parameters)
                )
                modifiers.append(
                    {
                        "name": name,
                        "type": "staterror",
                        "data": list(sample.data.errors),
                    }
                )
            else:
                modifiers.append(
                    _convert_modifier(
                        modifier, sample, channel.name, lumi, registry, lookup
                    )
                )
        if sample.data.v_errors is not None and not any(
            isinstance(m, StatErrorModifier) for m in sample.modifiers
        ):
            log.debug(
                "Dropping the errors of sample '%s' in channel '%s': it has no "
                "staterror",
                sample_name,
                channel.name,
            )
        samples.append(
            {
                "name": sample_name,
                "data": list(sample.data.contents),
                "modifiers": modifiers,
            }
        )
    return {"name": channel.name, "samples": samples}


def _choose_poi(analysis: Analysis, poi: str | None) -> str:
    """The POI of the measurement made from ``analysis``.

    Raises:
        ValueError: For a ``poi`` the analysis does not list, or no ``poi``
            when the analysis lists none or several.
    """
    pois = list(analysis.parameters_of_interest or [])
    if poi is not None:
        if pois and poi not in pois:
            msg = (
                f"'{poi}' is not one of analysis '{analysis.name}''s parameters "
                f"of interest {pois}"
            )
            raise ValueError(msg)
        return poi
    if not pois:
        msg = (
            f"Analysis '{analysis.name}' has no parameters of interest; pyhf "
            f"needs one, so pass poi="
        )
        raise ValueError(msg)
    if len(pois) > 1:
        msg = (
            f"Analysis '{analysis.name}' has parameters of interest {pois}, and "
            f"pyhf allows one; choose one with poi="
        )
        raise ValueError(msg)
    return pois[0]


def _analysis_bounds(analysis: Analysis) -> dict[str, tuple[float, float]]:
    """Bounds of each parameter: the intersection over the analysis's domains.

    A side an axis leaves open is infinite. Fixed and categorical axes give
    no bounds.
    """
    bounds: dict[str, tuple[float, float]] = {}
    for domain in analysis.domains:
        # The workspace resolves domain references, and product_domain is HS3
        # v0.3's only domain type.
        assert isinstance(domain, ProductDomain)
        for axis in domain.axes:
            if isinstance(axis, FixedAxis | CategoricalAxis):
                continue
            old_lo, old_hi = bounds.get(axis.name, (-math.inf, math.inf))
            bounds[axis.name] = (max(old_lo, axis.min), min(old_hi, axis.max))
    return bounds


def _config_entry(
    name: str,
    parameter: _PyhfParameter,
    points: dict[str, ParameterPoint],
    bounds: dict[str, tuple[float, float]],
    lumi: tuple[float, float] | None,
    constants: Mapping[str, float],
    analysis: str,
) -> dict[str, Any]:
    """pyhf's measurement-config entry for one parameter in ``analysis``.

    Holds ``inits``, ``bounds`` and ``auxdata`` where they differ from pyhf's
    defaults, and ``fixed`` when set. The ``auxdata`` of a constrained bin is
    the value of its constraint's ``x`` among ``constants``, the values the
    analysis holds constant; a bin pyhf fixes keeps pyhf's 1. ``lumi``, given
    its constraint's ``(auxdata, sigma)``, always gets ``inits``, ``bounds``,
    ``auxdata`` and ``sigmas``, which pyhf requires.

    Raises:
        ValueError: For a categorical (string) value, bounds that are open
            (or, for ``lumi``, missing), a per-bin parameter whose bins are
            only partly ``const`` (other than bins pyhf fixes itself), or a
            constraint ``x`` the analysis does not hold constant.
    """
    defaults = _DEFAULTS[parameter.modifier_type]
    hs3_names = parameter.hs3_names(name)
    default_init = lumi[0] if lumi is not None else defaults.init
    for hs3_name in hs3_names:
        value = points[hs3_name].value if hs3_name in points else None
        if isinstance(value, str):
            msg = (
                f"Parameter '{hs3_name}' has the categorical value {value!r} in "
                f"the parameter point of analysis '{analysis}', but pyhf has no "
                "categorical parameters"
            )
            # A value pyhf cannot represent, raised like the other
            # unconvertible parameters of this function.
            raise ValueError(msg)  # noqa: TRY004
    inits = [float(points[n].value) if n in points else default_init for n in hs3_names]
    ranges: list[tuple[float, float]] = []
    for hs3_name in hs3_names:
        bound = bounds.get(hs3_name, defaults.bounds)
        if bound is None or not all(math.isfinite(b) for b in bound):
            msg = (
                f"pyhf needs finite bounds for '{name}', but parameter "
                f"'{hs3_name}' has {bound} in the analysis's domains"
            )
            raise ValueError(msg)
        ranges.append(bound)
    const = {n: n in points and bool(points[n].const) for n in hs3_names}
    free = [n for n in hs3_names if n not in parameter.auto_fixed]
    fixed = [n for n in free if const[n]]
    if fixed and len(fixed) < len(free):
        msg = (
            f"pyhf's fixed applies to every bin of '{name}', but only some of its "
            f"bins are const: {fixed}"
        )
        raise ValueError(msg)
    entry: dict[str, Any] = {"name": name}
    if lumi is not None or inits != [defaults.init] * len(hs3_names):
        entry["inits"] = inits
    if lumi is not None or ranges != [defaults.bounds] * len(hs3_names):
        entry["bounds"] = [list(r) for r in ranges]
    if parameter.observations:
        observations = [parameter.observations.get(n) for n in hs3_names]
        auxdata = [
            1.0
            if o is None
            else _observed_value(
                f"constraint '{o.constraint}'", o.x, constants, analysis
            )
            for o in observations
        ]
        if auxdata != [1.0 if o is None else o.default for o in observations]:
            entry["auxdata"] = auxdata
    if lumi is not None:
        entry["auxdata"] = [lumi[0]]
        entry["sigmas"] = [lumi[1]]
    if fixed:
        entry["fixed"] = True
    return entry


def _suggested_parameter_set(ws: Workspace, analysis: Analysis) -> str | None:
    """The parameter point to use for an analysis with no ``init``, if it needs one.

    An analysis needs one when it violates HS3 section 2.7 without it, as ROOT
    exports do by holding ``Lumi`` const only in their parameter points. The
    first parameter point in which everything outside the domains is
    ``const`` is chosen, as :class:`~pyhs3.exceptions.UnlistedParameterError`
    suggests for :meth:`~pyhs3.Workspace.model`.

    Raises:
        ValueError: If the analysis needs a parameter point and no parameter
            point holds every parameter outside its domains ``const``.
    """
    try:
        ws.parameter_context(analysis.name)
    except UnlistedParameterError as err:
        if not err.const_parameter_sets:
            msg = (
                f"{err} Pass to_hifa(..., parameter_set=) to name a parameter "
                f"point that holds them const."
            )
            raise ValueError(msg) from err
        name = err.const_parameter_sets[0]
        log.warning(
            "Analysis '%s' has no init, and %s are in none of its domains; "
            "taking initial values and const flags from parameter point '%s', "
            "the first in which they are all const. Pass parameter_set= to "
            "choose another.",
            analysis.name,
            err.parameters,
            name,
        )
        return name
    except AnalysisParameterError:
        # HS3 section 2.7 holds without a parameter point; the other checks
        # are about building a model, and pyhf has defaults for the rest.
        pass
    return None


def _parameter_set(
    ws: Workspace, analysis: Analysis, parameter_set: str | None
) -> ParameterSet | None:
    """The parameter point giving an analysis's initial values and const flags.

    ``parameter_set`` overrides the analysis's ``init``; without either, see
    :func:`_suggested_parameter_set`.

    Raises:
        ValueError: For a ``parameter_set`` the workspace does not have, or
            no usable parameter point for an analysis that needs one.
    """
    if parameter_set is not None:
        if ws.parameter_points is None or parameter_set not in ws.parameter_points:
            msg = (
                f"The workspace has no parameter point parameter_set='{parameter_set}'"
            )
            raise ValueError(msg)
        return ws.parameter_points[parameter_set]
    name = analysis.init or _suggested_parameter_set(ws, analysis)
    if name is None or ws.parameter_points is None:
        return None
    return ws.parameter_points[name]


def _measurement(
    analysis: Analysis,
    parameter_set: ParameterSet | None,
    registry: _Registry,
    lumi: _LumiConstraint | None,
    poi: str | None,
) -> dict[str, Any]:
    """pyhf measurement of one analysis, named after it."""
    points: dict[str, ParameterPoint] = {p.name: p for p in parameter_set or []}
    bounds = _analysis_bounds(analysis)
    constants = _analysis_constants(analysis, parameter_set)
    lumi_values = (
        None if lumi is None else (lumi.auxdata(constants, analysis.name), lumi.sigma)
    )
    entries = [
        _config_entry(
            name,
            registry.parameters[name],
            points,
            bounds,
            lumi_values if registry.parameters[name].modifier_type == "lumi" else None,
            constants,
            analysis.name,
        )
        for name in sorted(registry.parameters)
    ]
    return {
        "name": analysis.name,
        "config": {
            "poi": _choose_poi(analysis, poi),
            "parameters": [entry for entry in entries if len(entry) > 1],
        },
    }


def _analysis_constants(
    analysis: Analysis, parameter_set: ParameterSet | None
) -> dict[str, float]:
    """The numeric values an analysis holds constant.

    A name is constant when it is ``const`` in ``parameter_set`` or has a
    fixed axis in the analysis's domains (HS3 v0.3,
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.5_domains.md).
    """
    constants = {
        point.name: float(point.value)
        for point in parameter_set or []
        if point.const and not isinstance(point.value, str)
    }
    for domain in analysis.domains:
        # The workspace resolves domain references, and product_domain is HS3
        # v0.3's only domain type.
        assert isinstance(domain, ProductDomain)
        constants.update(
            (axis.name, axis.value)
            for axis in domain.axes
            if isinstance(axis, FixedAxis)
        )
    return constants


def _shared_constants(constants: list[dict[str, float]]) -> dict[str, float]:
    """The names every analysis holds constant, at one and the same value."""
    first, *others = constants
    return {
        name: value
        for name, value in first.items()
        if all(other.get(name) == value for other in others)
    }


def _log_dropped(ws: Workspace, used: set[str]) -> None:
    """Log the HS3 content that has no place in a pyhf workspace.

    ``used`` names the parameter points the measurements took values from.
    """
    log.debug("Dropping the workspace metadata: pyhf workspaces have none")
    if ws.misc:
        log.debug("Dropping the workspace misc: pyhf workspaces have none")
    others = [p.name for p in ws.parameter_points or [] if p.name not in used]
    if others:
        log.debug(
            "Dropping parameter points %s: pyhf takes initial values from one "
            "parameter point per analysis only",
            others,
        )


def hifa_modifier_settings(
    ws: Workspace, *, likelihood: str | int | None = None
) -> dict[str, dict[str, str]]:
    """pyhf's ``modifier_settings`` for the workspace :func:`to_hifa` converts.

    pyhf's JSON holds no interpolation codes; pass these to
    ``pyhf.Workspace.model(modifier_settings=...)`` so pyhf interpolates as
    pyhs3 does. Each modifier's HS3 v0.3 interpolation descriptor (its own or
    its channel's default) maps to the pyhf code giving the same response. Both modifier types are always given, with pyhs3's (and
    ROOT's) defaults ``code4`` for ``normsys`` and ``code4p`` for
    ``histosys`` when no modifier of that type is converted: pyhf falls back
    to other codes for a type ``modifier_settings`` leaves out.

    ``likelihood`` selects the channels as it does for :func:`to_hifa`, so
    channels the conversion leaves out cannot make the codes ambiguous.

    A ``histosys`` with ``code2`` logs a warning: pyhs3's ``code2`` differs
    from pyhf's for ``|alpha| > 1`` (pyhf#2729).

    Args:
        ws: The HS3 workspace.
        likelihood: Name or index of the likelihood to convert, as for
            :func:`to_hifa`.

    Returns:
        ``{"normsys": {"interpcode": ...}, "histosys": {"interpcode": ...}}``.

    Raises:
        ValueError: For one modifier type using more than one code, or an
            interpolation descriptor no pyhf code gives, and
            whatever :func:`to_hifa` raises while selecting the likelihood and
            its channels.

    Examples:
        >>> import pyhs3
        >>> spec = {
        ...     "channels": [
        ...         {
        ...             "name": "SR",
        ...             "samples": [
        ...                 {
        ...                     "name": "background",
        ...                     "data": [50.0],
        ...                     "modifiers": [
        ...                         {
        ...                             "name": "bkg_norm",
        ...                             "type": "normsys",
        ...                             "data": {"hi": 1.1, "lo": 0.9},
        ...                         }
        ...                     ],
        ...                 }
        ...             ],
        ...         }
        ...     ],
        ...     "observations": [{"name": "SR", "data": [52.0]}],
        ...     "measurements": [
        ...         {"name": "meas", "config": {"poi": "bkg_norm", "parameters": []}}
        ...     ],
        ...     "version": "1.0.0",
        ... }
        >>> ws = pyhs3.from_hifa(
        ...     spec, modifier_settings={"normsys": {"interpcode": "code1"}}
        ... )
        >>> pyhs3.hifa_modifier_settings(ws)
        {'normsys': {'interpcode': 'code1'}, 'histosys': {'interpcode': 'code4p'}}
    """
    likelihoods = _select_likelihoods(ws, likelihood)
    return _modifier_settings(_channels(ws, likelihoods[0]))


def to_hifa(
    ws: Workspace,
    *,
    likelihood: str | int | None = None,
    poi: str | None = None,
    parameter_set: str | None = None,
) -> dict[str, Any]:
    """Convert an HS3 workspace of HistFactory channels to a pyhf workspace.

    The result is a dict valid against pyhf's
    ``schemas/1.0.0/workspace.json``; ``pyhf.Workspace(result)`` loads it. pyhf's
    JSON holds no interpolation codes, so build the model with
    ``modifier_settings=hifa_modifier_settings(ws)``. This reverses
    :func:`~pyhs3.from_hifa`: converting a workspace it produced gives back the
    pyhf workspace, up to measurement-config entries equal to pyhf's defaults.

    **What is converted.** Without ``likelihood``, every likelihood is
    converted, which requires them to pair the same channels with the same
    data; ``likelihood`` (a name or an index into ``ws.likelihoods``) picks one.
    Each channel of the likelihood, in order, becomes a pyhf channel with the
    likelihood's data for it as the observation. A ``combined_dist`` paired
    with ``combined`` data stands for its channels, in the order of its
    components, and a constraint named as an ``array_dist`` for the factor
    of the array that refers to the parameter. Each analysis on a converted
    likelihood becomes a pyhf measurement.

    **Names**

    ================================  =========================================
    HS3                               pyhf
    ================================  =========================================
    ``histfactory_dist`` ``model_c``  channel and observation ``c`` (a name
                                      without ``model_`` is kept as is)
    analysis ``m``                    measurement ``m``
    sample without a ``name``         sample ``sample_<i>``, ``i`` its position
                                      (see :meth:`~pyhs3.distributions.histfactory.samples.Samples.labels`)
    modifier on parameter ``x``       modifier ``x``: pyhf correlates modifiers
                                      by name, HS3 by parameter, so the HS3
                                      modifier name is not used
    parameters ``x_bin_0``, ...,      one per-bin modifier ``x``, whose bin
    ``x_bin_<n-1>``                   ``i`` is ``x[i]``
    ================================  =========================================

    A per-bin modifier's parameter list is one group ``x`` when every name in
    it is ``x`` followed by one of these bin suffixes, the same one for the
    whole list, with indices that count up by one in list order:

    - ``x_bin_<i>``, as :func:`~pyhs3.from_hifa` writes them;
    - ``x_bin<i>``;
    - ``x_<i>``, as ROOT writes them.

    The suffixes are tried in that order, so ``x_bin_0`` is bin 0 of ``x``,
    not of ``x_bin``. One pyhf bin ``x[i]`` must come from one HS3 parameter
    wherever ``x`` is used. A ``shapefactor`` or ``shapesys`` must number its
    bins from 0. A
    ``staterror`` must number them as pyhf does: over the channels using its
    name, sorted by channel name, so a channel's first bin is the number of
    bins in the channels before it.

    **Modifiers.** ``normfactor``, ``normsys`` and ``histosys`` map to the
    same pyhf type; a ``normsys`` or ``histosys`` on ``alpha`` must name the
    constraint pyhf puts on it, a ``gaussian_dist`` with ``mean`` =
    ``alpha`` and ``sigma`` = 1. A ``shapefactor`` without constraints maps
    to pyhf ``shapefactor``. One whose constraints are Pois(x | gamma * tau)
    (a ``poisson_continuous_dist`` with the ``product`` function of gamma
    and tau as ``mean``) maps to pyhf ``shapesys`` with uncertainties
    nu / sqrt(tau), and one whose constraints are Gauss(x | gamma, sigma)
    to a single-sample pyhf
    ``staterror`` with uncertainties sigma * nu; a bin without constraint
    gets uncertainty 0. A ``staterror`` maps to pyhf ``staterror``, with each
    sample's ``data.errors`` as its uncertainties; its constraints must be
    the Gauss(x | gamma, sigma) with the sigma pyhf derives from them. A ``normfactor`` on
    ``lumi`` with a ``gaussian_dist`` on ``lumi`` in the likelihood's
    ``aux_distributions`` that no modifier names maps to pyhf ``lumi``.

    **Values in constraints.** The ``sigma`` and a ``product`` factor tau of
    a constraint are each a number, or a name that every converted analysis
    holds constant at one value: ``const`` in its parameter point, or a
    fixed axis of its domains (HS3 v0.3, section 2.4). The ``x`` is a
    number, or a name each analysis holds constant, at a value that may
    differ between analyses: it gives each measurement its ``auxdata``.

    **Measurement config.** ``poi`` is the analysis's one parameter of
    interest, or ``poi`` when given. Initial values and ``const`` flags come
    from one parameter point: ``parameter_set`` when given, else the
    analysis's ``init``. An analysis with neither that violates HS3 section
    2.7 without a parameter point (ROOT exports, which hold ``Lumi`` const
    only in their parameter points, do) takes the first parameter point in
    which every parameter outside its domains is ``const``, as
    :class:`~pyhs3.exceptions.UnlistedParameterError` suggests, and logs a
    warning naming it. Bounds come from the analysis's domains (intersected
    when a parameter is in several). The config lists only
    ``inits``, ``bounds`` and ``auxdata`` that differ from pyhf's defaults
    (see :func:`~pyhs3.from_hifa`; a bin pyhf fixes on its own keeps
    ``auxdata`` 1) and ``fixed: true`` for ``const`` parameters,
    plus, for ``lumi``, the ``inits``, ``bounds``, ``auxdata`` and ``sigmas``
    pyhf requires (``auxdata`` and ``sigmas`` are the constraint's ``x`` and
    ``sigma``; ``inits`` defaults to ``x``). A parameter missing from the
    parameter point or the domains takes pyhf's default. A per-bin parameter
    is ``fixed`` when every bin is ``const``, leaving out bins pyhf fixes on
    its own (no positive yield or no uncertainty).

    **Multi-dimensional channels** are flattened: HS3 already stores a
    channel's bins as one flat list, in the same order for the samples and
    the data, and the HistFactory likelihood is a product over bins, so pyhf's
    likelihood equals pyhs3's. Only the binning is lost, as for one axis.

    **Dropped, with a debug log message:** each channel's binning, the
    workspace's ``metadata`` and ``misc``, ``errors`` on samples without a
    ``staterror``, and parameter points other than the ones used.

    Args:
        ws: The HS3 workspace.
        likelihood: Name or index of the likelihood to convert. Required when
            the workspace's likelihoods pair the channels with different data.
        poi: The parameter of interest, for an analysis listing several or
            none.
        parameter_set: Name of the parameter point to take initial values
            and ``const`` flags from, instead of each analysis's ``init``.

    Returns:
        The pyhf workspace, as a dict.

    Raises:
        ValueError: For content pyhf cannot express: a likelihood holding a
            distribution other than ``histfactory_dist`` or data other than
            ``binned``, or data whose bin count differs from its channel's;
            an aux distribution no modifier names other than one
            ``gaussian_dist`` on ``lumi`` with a constant ``x`` and ``sigma``, or
            a lumi constraint with no ``normfactor`` on ``lumi``; a modifier
            parameter that is a function; a ``normsys`` or ``histosys``
            constraint other than Gauss(x | alpha, 1); ``shapefactor``
            constraints other than the Gauss or Poisson above; ``staterror``
            constraints other than the Gauss pyhf derives from the samples'
            errors, or ``staterror`` modifiers on different parameters in one
            channel;
            per-bin parameters that are not one group (see above), not
            numbered as pyhf numbers them, or naming one pyhf bin with two
            HS3 parameters;
            per-bin parameter lists that only partly overlap, including a
            ``shapefactor`` with different bin counts in different channels;
            a ``shapesys`` whose parameters sit on more than one sample or
            channel; one HS3 parameter that would be two pyhf parameters; one
            pyhf name used by modifier types with different pyhf defaults; one
            modifier type with mixed interpolation codes, or an interpolation
            descriptor no pyhf code gives; a per-bin parameter
            only partly ``const``; a constraint ``x`` that an analysis does
            not hold constant; or a parameter with an open bound in the
            analysis's domains, or ``lumi`` with none. Also for ambiguous
            input: likelihoods pairing the channels with different data (or
            differing in their lumi constraint) without ``likelihood``, an
            unknown ``likelihood``, two channels with one pyhf name, a
            likelihood without an analysis, or an analysis with no or several
            parameters of interest and no ``poi`` (or a ``poi`` it does not
            list). Also for an unknown ``parameter_set``, or an analysis with
            neither ``init`` nor ``parameter_set`` that violates HS3 section
            2.7 without a parameter point when no parameter point holds every
            parameter outside its domains ``const``.

    Examples:
        >>> import pyhs3
        >>> spec = {
        ...     "channels": [
        ...         {
        ...             "name": "SR",
        ...             "samples": [
        ...                 {
        ...                     "name": "signal",
        ...                     "data": [5.0, 10.0],
        ...                     "modifiers": [
        ...                         {"name": "mu", "type": "normfactor", "data": None}
        ...                     ],
        ...                 }
        ...             ],
        ...         }
        ...     ],
        ...     "observations": [{"name": "SR", "data": [6.0, 9.0]}],
        ...     "measurements": [
        ...         {
        ...             "name": "meas",
        ...             "config": {
        ...                 "poi": "mu",
        ...                 "parameters": [{"name": "mu", "bounds": [[0.0, 5.0]]}],
        ...             },
        ...         }
        ...     ],
        ...     "version": "1.0.0",
        ... }
        >>> pyhs3.to_hifa(pyhs3.from_hifa(spec)) == spec
        True
    """
    likelihoods = _select_likelihoods(ws, likelihood)
    channels = _channels(ws, likelihoods[0])
    _modifier_settings(channels)
    names = {lk.name for lk in likelihoods}
    analyses = [a for a in ws.analyses or [] if _name(a.likelihood) in names]
    if not analyses:
        msg = (
            f"Likelihoods {sorted(names)} have no analysis; pyhf needs a "
            f"measurement with a parameter of interest"
        )
        raise ValueError(msg)
    parameter_sets = [_parameter_set(ws, a, parameter_set) for a in analyses]
    lookup = _Lookup(
        ws.distributions or Distributions(),
        ws.functions or Functions(),
        _shared_constants(
            [
                _analysis_constants(a, pset)
                for a, pset in zip(analyses, parameter_sets, strict=True)
            ]
        ),
    )
    named = {
        constraint
        for c in channels
        for sample in c.dist.samples
        for modifier in sample.modifiers
        for constraint in modifier.constraints or []
        if constraint is not None
    }
    lumi = _lumi_constraint(likelihoods, named, lookup)
    registry = _Registry({f.name for f in ws.functions or []})
    pyhf_channels = [
        _convert_channel(c, lumi is not None, registry, lookup) for c in channels
    ]
    registry.check()
    if lumi is not None and "lumi" not in registry.parameters:
        msg = "The likelihood constrains 'lumi', but no normfactor uses it"
        raise ValueError(msg)

    measurements = [
        _measurement(a, pset, registry, lumi, poi)
        for a, pset in zip(analyses, parameter_sets, strict=True)
    ]
    _log_dropped(ws, {pset.name for pset in parameter_sets if pset is not None})
    result = {
        "channels": pyhf_channels,
        "observations": [
            {"name": c.name, "data": list(c.datum.contents)} for c in channels
        ],
        "measurements": measurements,
        "version": PYHF_VERSION,
    }
    # The schema models from_hifa reads with: the result is valid pyhf JSON.
    _HiFaWorkspace.model_validate(result)
    return result

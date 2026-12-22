# pylint: disable=too-many-lines
"""
Conversion of pyhf workspaces (HistFactory JSON, "HiFa") to HS3.

:func:`from_hifa` turns a pyhf workspace into a :class:`~pyhs3.Workspace`.
pyhf is not a dependency: the input is any mapping that follows pyhf's
``schemas/1.0.0/workspace.json`` (a :class:`pyhf.Workspace` is a ``dict``
subclass), checked by the private pydantic models in ``_schema``.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from pyhs3.hifa._defaults import (
    _CHANNEL_PREFIX,
    _DEFAULTS,
    _PYHF_INTERPOLATIONS,
    _bin_names,
    _ParameterDefaults,
)
from pyhs3.hifa._schema import (
    _Channel,
    _HiFaWorkspace,
    _HistoSys,
    _Lumi,
    _Measurement,
    _Modifier,
    _ModifierSettings,
    _NormSys,
    _Observation,
    _Parameter,
    _Sample,
    _ShapeFactor,
    _ShapeSys,
    _StatError,
)
from pyhs3.metadata import HS3_VERSION
from pyhs3.workspace import Workspace

__all__ = ["from_hifa"]

log = logging.getLogger(__name__)


# The auxiliary data and widths from_hifa writes for a Gauss constraint.
_GAUSS_AUX: dict[str, list[float] | None] = {"auxdata": [0.0], "sigmas": [1.0]}
# The constraint distribution of parameter ``x`` is ``x_constraint``.
_CONSTRAINT_SUFFIX = "_constraint"
# The observed value of the constraint of parameter ``x`` is ``nom_x``, as
# ROOT names it.
_OBSERVATION_PREFIX = "nom_"
# The staterror constraints of channel ``c`` are ``model_c`` + this suffix.
_STATERROR_ARRAY_SUFFIX = "_staterror_constraints"
# lumi's constraint takes its auxiliary data and width from each measurement.
_LUMI_AUX: dict[str, list[float] | None] = {"auxdata": None, "sigmas": None}
# Relative tolerance for config auxdata, factors and sigmas that pyhf derives
# from the sample data, which a writer may have rounded.
_AUX_RTOL = 1e-9


@dataclass(frozen=True)
class _ParameterSet:
    """One pyhf parameter: a scalar, or one entry per bin."""

    modifier_type: str
    defaults: _ParameterDefaults
    # The config ``auxdata``, ``factors`` and ``sigmas`` pyhf derives; a
    # measurement may repeat these but not change them, except ``auxdata``
    # of a constrained bin, its observed value. None: pyhf derives nothing,
    # so each measurement must set it.
    aux: Mapping[str, list[float] | None]
    # Shape (size,): bins with no constraint term in HS3, which pyhf fixes.
    unconstrained: tuple[bool, ...] = (False,)

    @property
    def size(self) -> int:
        """Number of parameters: 1 for a scalar, else the number of bins."""
        return len(self.unconstrained)

    def names(self, name: str) -> list[str]:
        """HS3 names of the parameters of pyhf parameter ``name``."""
        if not self.defaults.per_bin:
            return [name]
        return _bin_names(name, 0, self.size)


@dataclass(frozen=True)
class _StatErrorLayout:
    """Where each pyhf ``staterror`` lives, and how pyhs3 holds it."""

    # name -> channel -> the (sample, modifier) pairs carrying it there.
    groups: Mapping[str, Mapping[str, list[tuple[_Sample, _StatError]]]]
    # name -> channel -> pyhf's global index of that channel's first bin.
    offsets: Mapping[str, Mapping[str, int]]
    # channel -> the one staterror group pyhs3's Barlow-Beeston lite holds.
    lite: Mapping[str, str]


# Where a modifier sits: its channel, its sample and the modifier itself.
_Use = tuple[_Channel, _Sample, _Modifier]


def _check_unique(kind: str, names: Iterable[str]) -> None:
    duplicates = sorted(name for name, n in Counter(names).items() if n > 1)
    if duplicates:
        msg = f"Duplicate {kind} names: {duplicates}"
        raise ValueError(msg)


def _check_consistency(hifa: _HiFaWorkspace) -> None:
    """Check names and bin counts, as pyhf does when it builds a model."""
    _check_unique("channel", (c.name for c in hifa.channels))
    _check_unique("observation", (o.name for o in hifa.observations))
    _check_unique("measurement", (m.name for m in hifa.measurements))
    for measurement in hifa.measurements:
        _check_unique(
            f"parameter (measurement '{measurement.name}')",
            (p.name for p in measurement.config.parameters),
        )

    observations = {o.name: o for o in hifa.observations}
    channel_names = {c.name for c in hifa.channels}
    # A patch that removes a channel can leave its observation behind; pyhf
    # ignores such observations, and so does the conversion.
    for name in sorted(observations.keys() - channel_names):
        log.debug("Observation '%s' has no channel of that name; ignoring it", name)

    for channel in hifa.channels:
        nbins = len(channel.samples[0].data)
        for sample in channel.samples:
            if len(sample.data) != nbins:
                msg = (
                    f"Sample '{sample.name}' in channel '{channel.name}' has "
                    f"{len(sample.data)} bins, expected {nbins}"
                )
                raise ValueError(msg)
            for modifier in sample.modifiers:
                if isinstance(modifier, _HistoSys):
                    lengths = {
                        key: len(getattr(modifier.data, key))
                        for key in ("hi_data", "lo_data")
                    }
                elif isinstance(modifier, _ShapeSys | _StatError):
                    lengths = {"data": len(modifier.data)}
                else:
                    continue
                for key, n in lengths.items():
                    if n != nbins:
                        msg = (
                            f"{modifier.type} modifier '{modifier.name}' on sample "
                            f"'{sample.name}' in channel '{channel.name}': {key} "
                            f"has {n} bins, expected {nbins}"
                        )
                        raise ValueError(msg)
        if channel.name not in observations:
            msg = f"channel '{channel.name}' has no observation"
            raise ValueError(msg)
        n_observed = len(observations[channel.name].data)
        if n_observed != nbins:
            msg = (
                f"Observation '{channel.name}' has {n_observed} bins, but channel "
                f"'{channel.name}' has {nbins}"
            )
            raise ValueError(msg)


def _staterror_layout(hifa: _HiFaWorkspace) -> _StatErrorLayout:
    """Group each channel's ``staterror`` modifiers and number their bins as pyhf does.

    pyhf gives a ``staterror`` name one parameter per bin of the channels
    using it, numbered over those channels sorted by name. pyhs3's
    Barlow-Beeston lite holds one staterror group per channel: the group on
    more than one sample if there is one, else the first group to appear.
    Every other group sits on a single sample.

    Raises:
        ValueError: For two staterror groups in one channel that each sit on
            more than one sample, or a sample carrying a staterror name in only
            some of the channels using it (which pyhf rejects).
    """
    groups: dict[str, dict[str, list[tuple[_Sample, _StatError]]]] = {}
    lite: dict[str, str] = {}
    for channel in hifa.channels:
        by_name: dict[str, list[tuple[_Sample, _StatError]]] = {}
        for sample in channel.samples:
            for modifier in sample.modifiers:
                if isinstance(modifier, _StatError):
                    by_name.setdefault(modifier.name, []).append((sample, modifier))
        shared = [name for name, members in by_name.items() if len(members) > 1]
        if len(shared) > 1:
            msg = (
                f"Channel '{channel.name}' has staterror modifiers {shared} each on "
                f"more than one sample; pyhs3's Barlow-Beeston lite holds one "
                f"staterror group per channel"
            )
            raise ValueError(msg)
        if by_name:
            lite[channel.name] = shared[0] if shared else next(iter(by_name))
        for name, members in by_name.items():
            groups.setdefault(name, {})[channel.name] = members

    offsets: dict[str, dict[str, int]] = {}
    for name, channels in groups.items():
        carriers: dict[str, set[str]] = {}
        for channel_name, members in channels.items():
            for sample, _ in members:
                carriers.setdefault(sample.name, set()).add(channel_name)
        for sample_name, carried in carriers.items():
            if carried != channels.keys():
                msg = (
                    f"staterror '{name}' is on sample '{sample_name}' in channels "
                    f"{sorted(carried)}, but is used in channels {sorted(channels)}; "
                    f"pyhf needs each sample carrying a staterror to carry it in "
                    f"every channel using it"
                )
                raise ValueError(msg)
        start = 0
        offsets[name] = {}
        for channel_name in sorted(channels):
            offsets[name][channel_name] = start
            start += len(channels[channel_name][0][0].data)
    return _StatErrorLayout(groups=groups, offsets=offsets, lite=lite)


def _shapefactor_parameter(
    name: str, defaults: _ParameterDefaults, uses: list[_Use]
) -> _ParameterSet:
    """Parameter set of a ``shapefactor``, whose bin ``i`` is shared wherever it appears.

    Raises:
        ValueError: For a shapefactor on channels with different bin counts
            (pyhf raises ``InvalidNameReuse``).
    """
    nbins = {len(sample.data) for _, sample, _ in uses}
    if len(nbins) > 1:
        msg = (
            f"shapefactor '{name}' is used on channels with different bin counts "
            f"{sorted(nbins)}; its parameters are shared bin by bin"
        )
        raise ValueError(msg)
    return _ParameterSet(
        "shapefactor", defaults, aux={}, unconstrained=(False,) * nbins.pop()
    )


def _shapesys_parameter(
    name: str, defaults: _ParameterDefaults, uses: list[_Use]
) -> _ParameterSet:
    """Parameter set of a ``shapesys``, Poisson-constrained with tau = (nu / delta)**2.

    A bin with no positive yield or no positive uncertainty has no tau; pyhf
    fixes it (with tau = 1) and pyhs3 gives it no constraint term.

    Raises:
        ValueError: For a shapesys used on more than one sample or channel,
            whose constraint pyhs3 would emit once per use (pyhf raises
            ``InvalidModel``).
    """
    if len(uses) > 1:
        where = [f"'{sample.name}' in '{channel.name}'" for channel, sample, _ in uses]
        msg = (
            f"shapesys modifier '{name}' is used on more than one sample or channel "
            f"({', '.join(where)}); give each use its own name"
        )
        raise ValueError(msg)
    ((_, sample, modifier),) = uses
    assert isinstance(modifier, _ShapeSys)
    # Shape (nbins,): nominal yields and absolute uncertainties.
    nominal = np.asarray(sample.data, dtype=np.float64)
    delta = np.asarray(modifier.data, dtype=np.float64)
    valid = (nominal > 0) & (delta > 0)
    tau = np.divide(nominal**2, delta**2, out=np.ones_like(nominal), where=valid)
    return _ParameterSet(
        "shapesys",
        defaults,
        aux={"auxdata": tau.tolist(), "factors": tau.tolist()},
        unconstrained=tuple((~valid).tolist()),
    )


def _staterror_parameter(
    name: str, defaults: _ParameterDefaults, layout: _StatErrorLayout
) -> _ParameterSet:
    """Parameter set of a ``staterror``, Gauss-constrained around 1.

    Per bin, pyhf's width is sqrt(sum delta**2) / sum nu over the samples
    carrying the name, the same as pyhs3's Barlow-Beeston lite. A bin whose
    width is 0 (no positive summed yield, or no uncertainty) has none; pyhf
    fixes it (with width 1) and pyhs3 gives it no constraint term.
    """
    channels = layout.groups[name]
    size = sum(len(members[0][0].data) for members in channels.values())
    # Shape (size,): pyhf's relative width of every bin of the parameter.
    width = np.zeros(size)
    for channel_name, members in channels.items():
        # Shape (samples, nbins) -> (nbins,).
        nominal = np.sum([sample.data for sample, _ in members], axis=0)
        delta = np.sqrt(np.sum(np.square([m.data for _, m in members]), axis=0))
        start = layout.offsets[name][channel_name]
        width[start : start + len(nominal)] = np.divide(
            delta, nominal, out=np.zeros_like(delta), where=nominal > 0
        )
    unconstrained = width == 0
    return _ParameterSet(
        "staterror",
        defaults,
        aux={
            "auxdata": [1.0] * size,
            "sigmas": np.where(unconstrained, 1.0, width).tolist(),
        },
        unconstrained=tuple(unconstrained.tolist()),
    )


def _collect_parameters(
    hifa: _HiFaWorkspace, layout: _StatErrorLayout
) -> dict[str, _ParameterSet]:
    """Map each pyhf parameter to its parameter set.

    pyhf correlates modifiers by name. Modifier types whose parameters have
    different defaults cannot share a name (pyhf raises ``InvalidNameReuse``).

    Raises:
        ValueError: For a name shared by modifier types with different defaults,
            or a per-bin modifier pyhs3 cannot express as pyhf builds it.
    """
    types: dict[str, tuple[str, _ParameterDefaults]] = {}
    uses: dict[str, list[_Use]] = {}
    for channel in hifa.channels:
        for sample in channel.samples:
            for modifier in sample.modifiers:
                defaults = _DEFAULTS[modifier.type]
                first_type, first_defaults = types.setdefault(
                    modifier.name, (modifier.type, defaults)
                )
                if first_defaults != defaults:
                    names = " and ".join(sorted({first_type, modifier.type}))
                    msg = (
                        f"Parameter '{modifier.name}' is used by modifier types "
                        f"with different pyhf defaults: {names}"
                    )
                    raise ValueError(msg)
                uses.setdefault(modifier.name, []).append((channel, sample, modifier))

    parameters: dict[str, _ParameterSet] = {}
    for name, (modifier_type, defaults) in types.items():
        if modifier_type == "shapefactor":
            parameters[name] = _shapefactor_parameter(name, defaults, uses[name])
        elif modifier_type == "shapesys":
            parameters[name] = _shapesys_parameter(name, defaults, uses[name])
        elif modifier_type == "staterror":
            parameters[name] = _staterror_parameter(name, defaults, layout)
        elif modifier_type == "lumi":
            parameters[name] = _ParameterSet(modifier_type, defaults, aux=_LUMI_AUX)
        else:
            aux = _GAUSS_AUX if defaults.constraint == "Gauss" else {}
            parameters[name] = _ParameterSet(modifier_type, defaults, aux=aux)
    return parameters


def _staterror_array(channel: str) -> str:
    """Name of the ``array_dist`` holding the staterror constraints of ``channel``."""
    return f"{_CHANNEL_PREFIX}{channel}{_STATERROR_ARRAY_SUFFIX}"


def _constraint_names(
    name: str, parameter: _ParameterSet, start: int, nbins: int, channel: str
) -> list[str | None]:
    """Names of the constraint distributions of bins ``[start, start + nbins)`` of ``name``.

    A scalar parameter is its own bin 0. A bin with no constraint term has
    none (``null``). A ``staterror`` bin, which sits in ``channel``, is
    constrained by that channel's staterror ``array_dist``.
    """
    stop = start + nbins
    if parameter.modifier_type == "staterror":
        return [
            None if unconstrained else _staterror_array(channel)
            for unconstrained in parameter.unconstrained[start:stop]
        ]
    return [
        None if unconstrained else f"{hs3_name}{_CONSTRAINT_SUFFIX}"
        for hs3_name, unconstrained in zip(
            parameter.names(name)[start:stop],
            parameter.unconstrained[start:stop],
            strict=True,
        )
    ]


def _staterror_components(
    name: str, parameter: _ParameterSet, layout: _StatErrorLayout
) -> dict[str, list[dict[str, Any]]]:
    """The ``array_dist`` component of each constrained bin of staterror ``name``, per channel.

    Bin ``p`` has ``x`` = ``nom_p``, ``mean`` = ``p`` and ``sigma`` = pyhf's
    width.
    """
    names = parameter.names(name)
    sigmas = cast(list[float], parameter.aux["sigmas"])
    components: dict[str, list[dict[str, Any]]] = {}
    for channel, start in layout.offsets[name].items():
        nbins = len(layout.groups[name][channel][0][0].data)
        components[channel] = [
            {
                "x": f"{_OBSERVATION_PREFIX}{names[i]}",
                "mean": names[i],
                "sigma": sigmas[i],
            }
            for i in range(start, start + nbins)
            if not parameter.unconstrained[i]
        ]
    return components


def _emit_constraints(
    parameters: Mapping[str, _ParameterSet],
    layout: _StatErrorLayout,
    channels: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    """The constraint distributions pyhf puts on its parameters, their functions and observed values.

    Each constraint's ``x`` is ``nom_p`` for its parameter ``p``, whose value
    the measurement's parameter point holds ``const`` (HS3 v0.3, section 2.4,
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md).
    A ``normsys`` or ``histosys`` parameter gets a Gauss ``gaussian_dist``
    with ``x`` of value 0 and ``sigma`` = 1, and a ``shapesys`` bin a
    ``poisson_continuous_dist`` with ``x`` of value tau and ``mean`` = gamma
    * tau, a ``product`` function, each named as :func:`_constraint_names`
    names it. The ``staterror`` bins of each channel, in ``channels`` order,
    are the components of one ``array_dist`` of ``gaussian_dist``, with
    ``x`` of value 1 and ``sigma`` = pyhf's width, as HS3 v0.3 section 3.3
    recommends. ``lumi``'s constraint belongs to each measurement instead.

    Returns:
        The distributions, the functions, and the value of each ``nom_p``.
    """
    distributions: list[dict[str, Any]] = []
    functions: list[dict[str, Any]] = []
    observed_values: dict[str, float] = {}
    arrays: dict[str, list[dict[str, Any]]] = {channel: [] for channel in channels}
    for name in sorted(parameters):
        parameter = parameters[name]
        if parameter.modifier_type in ("normsys", "histosys"):
            observation = f"{_OBSERVATION_PREFIX}{name}"
            observed_values[observation] = 0.0
            distributions.append(
                {
                    "type": "gaussian_dist",
                    "name": f"{name}{_CONSTRAINT_SUFFIX}",
                    "x": observation,
                    "mean": name,
                    "sigma": 1.0,
                }
            )
        elif parameter.modifier_type == "staterror":
            for channel, components in _staterror_components(
                name, parameter, layout
            ).items():
                arrays[channel].extend(components)
                observed_values.update((c["x"], 1.0) for c in components)
        elif parameter.modifier_type == "shapesys":
            taus = cast(list[float], parameter.aux["auxdata"])
            for hs3_name, tau, unconstrained in zip(
                parameter.names(name), taus, parameter.unconstrained, strict=True
            ):
                if unconstrained:
                    continue
                observation = f"{_OBSERVATION_PREFIX}{hs3_name}"
                observed_values[observation] = tau
                functions.append(
                    {
                        "type": "product",
                        "name": f"{hs3_name}_scaled",
                        "factors": [hs3_name, tau],
                    }
                )
                distributions.append(
                    {
                        "type": "poisson_continuous_dist",
                        "name": f"{hs3_name}{_CONSTRAINT_SUFFIX}",
                        "x": observation,
                        "mean": f"{hs3_name}_scaled",
                    }
                )
    distributions.extend(
        {
            "type": "array_dist",
            "name": _staterror_array(channel),
            "component_type": "gaussian_dist",
            "components": components,
        }
        for channel, components in arrays.items()
        if components
    )
    return distributions, functions, observed_values


def _emit_modifier(
    modifier: _Modifier,
    settings: _ModifierSettings,
    parameter: _ParameterSet,
    channel: str,
) -> dict[str, Any]:
    """HS3 modifier for a pyhf ``normfactor``, ``normsys``, ``histosys`` or ``lumi``."""
    common = {"type": modifier.type, "parameters": [modifier.name]}
    if isinstance(modifier, _Lumi):
        # Its constraint is the measurement's ``lumi_constraint_<m>``.
        return {**common, "type": "normfactor"}
    if isinstance(modifier, _NormSys):
        return {
            **common,
            "constraints": _constraint_names(modifier.name, parameter, 0, 1, channel),
            "data": {"hi": modifier.data.hi, "lo": modifier.data.lo},
            "interpolation": _PYHF_INTERPOLATIONS[settings.normsys.interpcode],
        }
    if isinstance(modifier, _HistoSys):
        return {
            **common,
            "constraints": _constraint_names(modifier.name, parameter, 0, 1, channel),
            "data": {
                "hi": {"contents": list(modifier.data.hi_data)},
                "lo": {"contents": list(modifier.data.lo_data)},
            },
            "interpolation": _PYHF_INTERPOLATIONS[settings.histosys.interpcode],
        }
    return common


def _emit_per_bin_modifier(
    modifier: _ShapeFactor | _ShapeSys | _StatError,
    parameter: _ParameterSet,
    start: int,
    nbins: int,
    lite: bool,
    channel: str,
) -> dict[str, Any]:
    """HS3 modifier for a pyhf ``shapefactor``, ``shapesys`` or ``staterror``.

    A ``shapesys`` is a ``shapefactor`` with Poisson constraints. The
    channel's lite ``staterror`` group is a ``staterror``, whose
    uncertainties go in the sample's ``errors``. Any other ``staterror``
    group sits on a single sample: a ``shapefactor`` with Gauss constraints
    of width |delta| / nominal, as pyhf's.
    """
    common: dict[str, Any] = {
        "type": "staterror" if lite else "shapefactor",
        "parameters": _bin_names(modifier.name, start, nbins),
    }
    if isinstance(modifier, _ShapeFactor):
        return common
    return {
        **common,
        "constraints": _constraint_names(
            modifier.name, parameter, start, nbins, channel
        ),
    }


def _emit_sample(
    sample: _Sample,
    channel: str,
    settings: _ModifierSettings,
    layout: _StatErrorLayout,
    parameters: Mapping[str, _ParameterSet],
) -> dict[str, Any]:
    """HS3 sample of one pyhf sample in channel ``channel``."""
    nbins = len(sample.data)
    data: dict[str, list[float]] = {"contents": list(sample.data)}
    modifiers: list[dict[str, Any]] = []
    for modifier in sample.modifiers:
        parameter = parameters[modifier.name]
        if isinstance(modifier, _StatError):
            start = layout.offsets[modifier.name][channel]
            lite = layout.lite[channel] == modifier.name
            if lite:
                data["errors"] = list(modifier.data)
            modifiers.append(
                _emit_per_bin_modifier(modifier, parameter, start, nbins, lite, channel)
            )
        elif isinstance(modifier, _ShapeFactor | _ShapeSys):
            modifiers.append(
                _emit_per_bin_modifier(modifier, parameter, 0, nbins, False, channel)
            )
        else:
            modifiers.append(_emit_modifier(modifier, settings, parameter, channel))
    return {"name": sample.name, "data": data, "modifiers": modifiers}


def _emit_channel(
    channel: _Channel,
    observation: _Observation,
    settings: _ModifierSettings,
    layout: _StatErrorLayout,
    parameters: Mapping[str, _ParameterSet],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """HS3 ``histfactory_dist`` and ``binned`` data for one pyhf channel."""
    nbins = len(channel.samples[0].data)
    # hist2workspace's convention: one unit-width bin per pyhf bin.
    axis = {"name": f"obs_x_{channel.name}", "min": 0, "max": nbins, "nbins": nbins}
    distribution = {
        "type": "histfactory_dist",
        "name": f"{_CHANNEL_PREFIX}{channel.name}",
        "axes": [axis],
        "samples": [
            _emit_sample(sample, channel.name, settings, layout, parameters)
            for sample in channel.samples
        ],
    }
    datum = {
        "type": "binned",
        "name": f"obsData_{channel.name}",
        "axes": [dict(axis)],
        "contents": list(observation.data),
    }
    return distribution, datum


def _check_auxdata(
    where: str, parameter: _ParameterSet, values: list[float], expected: list[float]
) -> None:
    """Check config ``auxdata``: any value for a constrained bin, pyhf's default otherwise.

    The ``auxdata`` of a constrained bin is the observed value ``nom_p`` of
    its constraint, which each measurement's parameter point sets. A bin
    with no constraint term has no observed value to set.

    Raises:
        ValueError: For the wrong number of values, or a value other than
            pyhf's default for a bin with no constraint term.
    """
    if len(values) != len(expected):
        msg = f"{where} has {len(values)} auxdata, expected {len(expected)}"
        raise ValueError(msg)
    bins = [
        i
        for i, (value, default, unconstrained) in enumerate(
            zip(values, expected, parameter.unconstrained, strict=True)
        )
        if unconstrained and not np.isclose(value, default, rtol=_AUX_RTOL, atol=0.0)
    ]
    if bins:
        msg = (
            f"{where} sets auxdata={list(values)}, but bins {bins} have no "
            f"constraint term in the HS3 workspace; from_hifa only expresses "
            f"pyhf's default {[expected[i] for i in bins]} there"
        )
        raise ValueError(msg)


def _check_aux_entry(
    where: str, parameter: _ParameterSet, key: str, values: list[float]
) -> None:
    """Check the config ``auxdata``, ``sigmas`` or ``factors`` of one parameter.

    Raises:
        ValueError: For a key the modifier does not use, non-positive
            ``sigmas``, or values from_hifa cannot express.
    """
    if key not in parameter.aux:
        msg = f"{where} is a {parameter.modifier_type}, which does not use {key}"
        raise ValueError(msg)
    expected = parameter.aux[key]
    if key == "auxdata" and expected is not None:
        _check_auxdata(where, parameter, values, expected)
        return
    if expected is None:
        if key == "sigmas" and min(values) <= 0:
            # pyhf evaluates the constraint to NaN instead of raising.
            msg = f"{where} sets sigmas={list(values)}, which must be positive"
            raise ValueError(msg)
        return
    if len(values) != len(expected) or not np.allclose(
        values, expected, rtol=_AUX_RTOL, atol=0.0
    ):
        msg = (
            f"{where} sets {key}={list(values)}; from_hifa only expresses "
            f"pyhf's default {key}={expected}"
        )
        raise ValueError(msg)


def _resolve_parameter(
    measurement: str,
    name: str,
    parameter: _ParameterSet,
    entry: _Parameter | None,
) -> list[tuple[float, tuple[float, float], bool]]:
    """Initial value, bounds and fixed flag of each entry of one parameter.

    A bin with no constraint term is fixed whatever the config says, so an
    entry setting ``fixed`` to false for such a parameter raises.

    Raises:
        ValueError: For a config entry pyhf would reject or from_hifa cannot
            express, or a missing one pyhf has no default for.
    """
    defaults = parameter.defaults
    size = parameter.size
    where = f"Measurement '{measurement}': parameter '{name}'"
    # The config keys pyhf has no default for; pyhf fails without them.
    required = [
        key
        for key, default in [
            ("inits", defaults.init),
            ("bounds", defaults.bounds),
            *parameter.aux.items(),
        ]
        if default is None
    ]
    missing = [k for k in required if entry is None or getattr(entry, k) is None]
    if missing:
        msg = (
            f"{where} is a {parameter.modifier_type}, which needs {missing} in "
            f"the measurement config"
        )
        raise ValueError(msg)
    if entry is None:
        entry = _Parameter(name=name)
    for key in ("inits", "bounds", *required):
        values = getattr(entry, key)
        if values is not None and len(values) != size:
            msg = f"{where} has {len(values)} {key}, expected {size}"
            raise ValueError(msg)
    for key in ("auxdata", "sigmas", "factors"):
        values = getattr(entry, key)
        if values is not None:
            _check_aux_entry(where, parameter, key, values)
    if entry.fixed is False and any(parameter.unconstrained):
        bins = [i for i, u in enumerate(parameter.unconstrained) if u]
        msg = (
            f"{where} sets fixed=false, but bins {bins} have no constraint term "
            f"in the HS3 workspace; pyhf would free them under a dummy constraint"
        )
        raise ValueError(msg)
    # The check of ``required`` above leaves no None default in use here.
    inits = cast(
        list[float], entry.inits if entry.inits is not None else [defaults.init] * size
    )
    bounds = cast(
        list[tuple[float, float]],
        entry.bounds if entry.bounds is not None else [defaults.bounds] * size,
    )
    return [
        (init, bound, bool(entry.fixed) or unconstrained)
        for init, bound, unconstrained in zip(
            inits, bounds, parameter.unconstrained, strict=True
        )
    ]


def _emit_measurement(
    measurement: _Measurement,
    parameters: Mapping[str, _ParameterSet],
    distributions: list[str],
    data: list[str],
    constraints: list[str],
    observed_values: Mapping[str, float],
) -> dict[str, Any]:
    """HS3 likelihood, analysis, domain, parameter point and lumi constraint of one measurement.

    The likelihood's ``aux_distributions`` list ``constraints``, the
    constraint distributions of the modifiers, and the parameter point holds
    ``observed_values``, their observed values, ``const``, with the
    measurement's config ``auxdata`` in place of pyhf's default. ``lumi`` gets a
    Gauss constraint ``lumi_constraint_<m>`` there too, with ``x`` =
    ``nom_lumi`` of this measurement's ``auxdata`` and its ``sigmas``. A
    fixed ``lumi`` keeps it: pyhf still evaluates the constraint at the
    fixed value, so the likelihoods agree.
    """
    name = measurement.name
    # Entries for parameters absent from the model are ignored, as in pyhf.
    entries = {p.name: p for p in measurement.config.parameters}
    points: list[dict[str, Any]] = []
    axes: list[dict[str, Any]] = []
    for parameter in sorted(parameters):
        parameter_set = parameters[parameter]
        resolved = _resolve_parameter(
            name, parameter, parameter_set, entries.get(parameter)
        )
        for hs3_name, (init, (lo, hi), fixed) in zip(
            parameter_set.names(parameter), resolved, strict=True
        ):
            points.append({"name": hs3_name, "value": init, "const": fixed})
            axes.append({"name": hs3_name, "min": lo, "max": hi})
    likelihood: dict[str, Any] = {
        "name": name,
        "distributions": distributions,
        "data": data,
    }
    lumi_constraints: list[dict[str, Any]] = []
    values = dict(observed_values)
    # Config auxdata, checked by _resolve_parameter, gives this measurement's
    # observed value of each constrained bin.
    for parameter in sorted(parameters):
        entry = entries.get(parameter)
        parameter_set = parameters[parameter]
        if entry is None or entry.auxdata is None or parameter == "lumi":
            continue
        values.update(
            (f"{_OBSERVATION_PREFIX}{hs3_name}", float(value))
            for hs3_name, value, unconstrained in zip(
                parameter_set.names(parameter),
                entry.auxdata,
                parameter_set.unconstrained,
                strict=True,
            )
            if not unconstrained
        )
    if "lumi" in parameters:
        lumi = entries["lumi"]
        # _resolve_parameter checked that the config sets both, one value each.
        assert lumi.auxdata is not None
        assert lumi.sigmas is not None
        observation = f"{_OBSERVATION_PREFIX}lumi"
        values[observation] = lumi.auxdata[0]
        lumi_constraints.append(
            {
                "type": "gaussian_dist",
                "name": f"lumi_constraint_{name}",
                "x": observation,
                "mean": "lumi",
                "sigma": lumi.sigmas[0],
            }
        )
    points.extend(
        {"name": observation, "value": value, "const": True}
        for observation, value in values.items()
    )
    aux = [*constraints, *(c["name"] for c in lumi_constraints)]
    if aux:
        likelihood["aux_distributions"] = aux
    return {
        "likelihood": likelihood,
        "constraints": lumi_constraints,
        "analysis": {
            "name": name,
            "likelihood": name,
            "parameters_of_interest": [measurement.config.poi],
            "domains": [f"{name}_domain"],
            "init": f"{name}_init",
        },
        # The likelihood, domain and parameter point share the global
        # namespace (HS3 v0.3 section 1); the analysis does not.
        "domain": {"name": f"{name}_domain", "type": "product_domain", "axes": axes},
        "parameter_point": {"name": f"{name}_init", "parameters": points},
    }


def from_hifa(
    spec: Mapping[str, Any],
    *,
    modifier_settings: Mapping[str, Mapping[str, str]] | None = None,
) -> Workspace:
    """Convert a pyhf workspace (HistFactory JSON) to an HS3 workspace.

    The input is a workspace following pyhf's ``schemas/1.0.0/workspace.json``,
    with any patches already applied (a ``pyhf.Workspace`` works, since it
    is a ``dict``). The result goes through all of :class:`~pyhs3.Workspace`'s
    validation.

    Every pyhf modifier type is supported: ``normfactor``, ``normsys``,
    ``histosys``, ``shapefactor``, ``shapesys``, ``staterror`` and ``lumi``.

    **Names of the generated HS3 objects**

    =============================  =================================================
    pyhf                           HS3
    =============================  =================================================
    channel ``c`` with ``n`` bins  ``histfactory_dist`` ``model_c`` with axis
                                   ``obs_x_c`` (``min=0``, ``max=n``, ``nbins=n``)
    observation of channel ``c``   ``binned`` data ``obsData_c`` on axis ``obs_x_c``
    measurement ``m``              likelihood and analysis ``m``,
                                   ``product_domain`` ``m_domain`` and parameter
                                   point ``m_init``
    scalar modifier ``x``          parameter ``x`` (no ``alpha_`` prefix)
    per-bin modifier ``x``         parameters ``x_bin_0``, ``x_bin_1``, ... (pyhf's
                                   ``x[i]``, which ROOT rejects as a name)
    constraint of parameter ``p``  distribution ``p_constraint`` (and, for a
                                   ``shapesys``, ``product`` function
                                   ``p_scaled``), in every likelihood's
                                   ``aux_distributions``
    staterror constraints of       ``array_dist`` ``model_c_staterror_constraints``,
    channel ``c``                  in every likelihood's ``aux_distributions``
    auxdata of parameter ``p``     ``nom_p``, ``const`` in every parameter point,
                                   at measurement ``m``'s ``auxdata`` in ``m_init``
    ``lumi`` in measurement ``m``  ``gaussian_dist`` ``lumi_constraint_m``, in
                                   likelihood ``m``'s ``aux_distributions``, and
                                   ``nom_lumi``, ``const`` in ``m_init``
    =============================  =================================================

    The HS3 modifiers have no ``name``: their ``parameters`` carry the pyhf
    name. HS3 v0.3 requires a modifier's name to be "unique within this
    sample", and pyhf correlates a ``normsys`` and a ``histosys`` by giving
    both one name.

    A ``shapefactor`` or ``shapesys`` numbers the bins of its own channel. A
    ``staterror`` numbers them as pyhf does: over the channels using its name,
    sorted by channel name, so ``x_bin_i`` is pyhf's ``x[i]``. Its parameters
    stay per channel.

    Each likelihood pairs every channel's distribution with its data, in the
    input's channel order. An observation whose name matches no channel is
    ignored, as pyhf ignores it, and logged at debug level: a patch that
    removes a channel can leave its observation behind. Each analysis has ``init`` and its one domain set to
    ``m``, and ``parameters_of_interest`` set to the measurement's ``poi``,
    copied as given even when no modifier uses it. Parameter point ``m`` and
    domain ``m`` list every parameter of the model, sorted by pyhf name, with
    per-bin parameters in bin order. The parameter point then lists the
    observed values of the constraints (``nom_p``), in the same order.

    **Parameter defaults** (pyhf's), which the measurement config's ``inits``,
    ``bounds`` and ``fixed`` override; a fixed parameter is ``const``. Its
    ``auxdata`` sets the observed value ``nom_p`` of each constrained bin in
    that measurement's parameter point; a ``shapesys`` keeps tau as the
    factor of its Poisson mean, as pyhf keeps ``factors``:

    ===========================  ====  ===========  ==============================
    modifier                     init  bounds       constraint
    ===========================  ====  ===========  ==============================
    ``normfactor``               1     [0, 10]      none
    ``normsys``, ``histosys``    0     [-5, 5]      ``Gauss`` (aux 0, width 1)
    ``shapefactor``              1     [0, 10]      none
    ``shapesys``                 1     [1e-10, 10]  ``Poisson``, tau = (nu/delta)^2
    ``staterror``                1     [1e-10, 10]  ``Gauss``, width
                                                    sqrt(sum delta^2) / sum nu
    ``lumi``                     none  none         ``Gauss``, config ``auxdata``
                                                    and ``sigmas``
    ===========================  ====  ===========  ==============================

    For a per-bin parameter, ``inits`` and ``bounds`` hold one entry per bin
    and ``fixed`` applies to every bin. Config entries naming a parameter the
    model does not use are ignored, as pyhf ignores them.

    **Constraints.** Each modifier names the constraint distribution of each
    of its parameters in ``constraints``, as HS3 v0.3 does, and every
    likelihood lists them all in its ``aux_distributions``. HS3 v0.3 has no
    global observables: the ``x`` of the constraint of parameter ``p`` is the
    name ``nom_p``, as ROOT writes it, whose value, pyhf's auxdata, every
    parameter point holds ``const`` (`section 2.4
    <https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md>`_).
    A pyhf parameter named ``nom_p`` would clash with it: the parameter
    point would name it twice, which the workspace rejects. A
    ``normsys`` or ``histosys`` parameter ``p`` is constrained by the
    ``gaussian_dist`` ``p_constraint`` with ``x`` = ``nom_p`` of value 0,
    ``mean`` = ``p`` and ``sigma`` = 1.

    **Per-bin modifiers.** A ``shapefactor`` maps to HS3 ``shapefactor``, and
    bin ``i`` is shared wherever its name appears, as in pyhf. A ``shapesys``
    maps to an HS3 ``shapefactor`` whose bin ``p`` is constrained by the
    ``poisson_continuous_dist`` ``p_constraint`` with ``x`` = ``nom_p`` of
    value tau and ``mean`` = ``p_scaled``, the ``product`` function of ``p``
    and tau. A ``staterror`` maps to an HS3 ``staterror`` on each sample
    carrying it, whose uncertainties go in that sample's ``data.errors``;
    samples without it get no ``errors``. The staterror bins of channel
    ``c`` are constrained by one ``array_dist``
    ``model_c_staterror_constraints`` of ``gaussian_dist``, as `HS3 v0.3
    section 3.3
    <https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md>`_
    recommends: one component per constrained bin ``p``, with ``x`` =
    ``nom_p`` of value 1, ``mean`` = ``p`` and ``sigma`` = pyhf's width. A
    channel holds one ``staterror`` group: the group on more than one sample
    if there is one, else the first to appear. Any other group in the
    channel sits on a single sample and maps to a ``shapefactor``, whose
    bins are components of the same ``array_dist``, of width abs(delta) /
    nu.

    A ``shapesys`` bin with no positive yield or no positive uncertainty, and a
    ``staterror`` bin with no positive summed yield or a combined uncertainty
    of 0, has no constraint (``null`` in ``constraints``). pyhf fixes such a
    bin, so its parameter is ``const`` at its initial value (1 unless
    ``inits`` says otherwise).

    **lumi.** pyhf requires ``inits``, ``bounds``, ``auxdata`` and ``sigmas``
    (one value each) for ``lumi`` in every measurement. ``lumi`` maps to a
    ``normfactor`` on parameter ``lumi`` plus, per measurement ``m``, a
    ``gaussian_dist`` with ``x`` = ``nom_lumi``, ``mean`` = ``lumi`` and
    ``sigma`` = sigmas; ``m_init`` holds ``nom_lumi`` ``const`` at auxdata. A fixed ``lumi`` is ``const`` and keeps its constraint, which
    pyhf still evaluates at the fixed value.

    **Interpolation.** Each ``normsys`` and ``histosys`` modifier records its
    code as the HS3 v0.3 ``interpolation`` descriptor that gives the same
    response: ``code0`` is ``{"type": "add", "in": "poly1", "out": null}``,
    ``code1`` ``{"type": "mult", "in": "exp", "out": null}``, ``code2``
    ``{"type": "add", "in": "poly2", "out": "poly1"}``, ``code4``
    ``{"type": "mult", "in": "poly6", "out": "exp"}`` and ``code4p``
    ``{"type": "add", "in": "poly6", "out": "poly1"}``. The defaults are
    pyhs3's (and ROOT's): ``code4`` for ``normsys`` and ``code4p`` for
    ``histosys``.
    ``modifier_settings`` overrides them per modifier type, in pyhf's shape,
    e.g. ``{"normsys": {"interpcode": "code1"}}``; a type it leaves out keeps
    pyhs3's default. Accepted codes are ``code1`` and ``code4`` for ``normsys``,
    and ``code0``, ``code2`` and ``code4p`` for ``histosys``.

    Args:
        spec: The pyhf workspace.
        modifier_settings: Interpolation code per modifier type, as passed to
            ``pyhf.Workspace.model(modifier_settings=...)``.

    Returns:
        The HS3 workspace.

    Raises:
        pydantic_core.ValidationError: If ``spec`` does not follow pyhf's schema,
            ``modifier_settings`` names an unknown modifier type, key or code,
            or a pyhf parameter is named as the observed value of a
            constraint, ``nom_p``, which the parameter point would then name
            twice.
        ValueError: For duplicate channel, observation, measurement or
            config-parameter names; a channel without an observation; bin counts that disagree within a
            channel, including a ``histosys``, ``shapesys`` or ``staterror``'s
            data; one name used by modifier types with different pyhf
            defaults, such as ``normfactor`` with ``normsys`` or ``shapefactor``,
            ``shapesys`` with ``staterror``, and ``lumi`` with any other type; a
            ``shapefactor`` on channels with different bin counts; a ``shapesys`` name used on more than one
            sample or channel, whose constraint pyhs3 would emit once per use;
            two ``staterror`` groups in one channel that each sit on more than
            one sample; a sample carrying a ``staterror`` in only some of the
            channels using its name, which pyhf rejects; config ``inits`` or
            ``bounds`` whose length is not the parameter's number of bins (1 for
            a scalar); config ``fixed: false`` on a per-bin parameter with a bin
            that has no constraint term, which pyhf would free under a dummy
            constraint; config ``auxdata``, ``sigmas`` or ``factors`` a
            modifier type does not use (all three on ``normfactor`` and
            ``shapefactor``, ``factors`` on ``normsys``, ``histosys`` and
            ``staterror``, ``sigmas`` on ``shapesys``); config ``auxdata``
            of the wrong length, or other than pyhf's default, 1, for a
            ``shapesys`` or ``staterror`` bin with no constraint term, which
            has no observed value; and config ``sigmas`` or
            ``factors`` other than the values pyhf derives, within a relative
            tolerance of 1e-9, which from_hifa cannot express: ``[1]`` for
            ``normsys``/``histosys``, tau (1 for a bin with no constraint
            term) for ``shapesys``, and the width (1 for a bin with no
            constraint term) for ``staterror``; a ``lumi`` whose config lacks ``inits``,
            ``bounds``, ``auxdata`` or ``sigmas``, sets more than one value
            for any of them, sets ``factors``, or sets a non-positive
            ``sigmas``.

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
        ...                 },
        ...                 {
        ...                     "name": "background",
        ...                     "data": [50.0, 60.0],
        ...                     "modifiers": [
        ...                         {
        ...                             "name": "bkg_norm",
        ...                             "type": "normsys",
        ...                             "data": {"hi": 1.1, "lo": 0.9},
        ...                         }
        ...                     ],
        ...                 },
        ...             ],
        ...         }
        ...     ],
        ...     "observations": [{"name": "SR", "data": [53.0, 65.0]}],
        ...     "measurements": [
        ...         {"name": "meas", "config": {"poi": "mu", "parameters": []}}
        ...     ],
        ...     "version": "1.0.0",
        ... }
        >>> ws = pyhs3.from_hifa(spec)
        >>> [p.name for p in ws.parameter_points["meas_init"]]
        ['bkg_norm', 'mu', 'nom_bkg_norm']
        >>> ws.domains["meas_domain"]["mu"]
        (0.0, 10.0)
    """
    hifa = _HiFaWorkspace.model_validate(dict(spec))
    settings = _ModifierSettings.model_validate(dict(modifier_settings or {}))
    _check_consistency(hifa)
    layout = _staterror_layout(hifa)
    parameters = _collect_parameters(hifa, layout)

    observations = {o.name: o for o in hifa.observations}
    distributions: list[dict[str, Any]] = []
    data: list[dict[str, Any]] = []
    for channel in hifa.channels:
        distribution, datum = _emit_channel(
            channel, observations[channel.name], settings, layout, parameters
        )
        distributions.append(distribution)
        data.append(datum)
    constraints, functions, observed_values = _emit_constraints(
        parameters, layout, [channel.name for channel in hifa.channels]
    )

    measurements = [
        _emit_measurement(
            measurement,
            parameters,
            [d["name"] for d in distributions],
            [d["name"] for d in data],
            [c["name"] for c in constraints],
            observed_values,
        )
        for measurement in hifa.measurements
    ]
    hs3: dict[str, Any] = {
        "metadata": {"hs3_version": HS3_VERSION},
        "distributions": distributions
        + constraints
        + [c for m in measurements for c in m["constraints"]],
        "data": data,
        "likelihoods": [m["likelihood"] for m in measurements],
        "analyses": [m["analysis"] for m in measurements],
        "domains": [m["domain"] for m in measurements],
        "parameter_points": [m["parameter_point"] for m in measurements],
    }
    if functions:
        hs3["functions"] = functions
    return Workspace(**hs3)

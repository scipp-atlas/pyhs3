"""
pyhf's parameter defaults, its constraint conventions and the naming of per-bin parameters.

Both directions of the pyhf <-> HS3 conversion use these.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

# The HS3 distribution of pyhf channel ``c`` is ``model_c``.
_CHANNEL_PREFIX = "model_"

# The HS3 v0.3 interpolation descriptor of each pyhf interpolation code
# (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md).
# pyhf applies a normsys code as a factor and a histosys code as an added
# variation, which are the HS3 types ``mult`` and ``add`` here.
_PYHF_INTERPOLATIONS: dict[str, dict[str, str | None]] = {
    "code0": {"type": "add", "in": "poly1", "out": None},
    "code1": {"type": "mult", "in": "exp", "out": None},
    "code2": {"type": "add", "in": "poly2", "out": "poly1"},
    "code4": {"type": "mult", "in": "poly6", "out": "exp"},
    "code4p": {"type": "add", "in": "poly6", "out": "poly1"},
}


@dataclass(frozen=True)
class _ParameterDefaults:
    """pyhf's defaults for the parameter of one modifier type."""

    # None: pyhf has no default, so the measurement config must set it.
    init: float | None
    bounds: tuple[float, float] | None
    # The constraint pyhf puts on the parameter, if any.
    constraint: Literal["Gauss", "Poisson"] | None
    # One parameter per bin (``name_bin_i``) instead of a scalar.
    per_bin: bool = False


# Relative tolerance for constraint values (auxdata, factors, sigmas) that
# pyhf derives from the sample data, which a writer may have rounded.
_DERIVED_RTOL = 1e-9


_NORMFACTOR_DEFAULTS = _ParameterDefaults(init=1.0, bounds=(0.0, 10.0), constraint=None)
_NORMAL_DEFAULTS = _ParameterDefaults(init=0.0, bounds=(-5.0, 5.0), constraint="Gauss")
_DEFAULTS: dict[str, _ParameterDefaults] = {
    "normfactor": _NORMFACTOR_DEFAULTS,
    "normsys": _NORMAL_DEFAULTS,
    "histosys": _NORMAL_DEFAULTS,
    "shapefactor": _ParameterDefaults(
        init=1.0, bounds=(0.0, 10.0), constraint=None, per_bin=True
    ),
    "shapesys": _ParameterDefaults(
        init=1.0, bounds=(1e-10, 10.0), constraint="Poisson", per_bin=True
    ),
    "staterror": _ParameterDefaults(
        init=1.0, bounds=(1e-10, 10.0), constraint="Gauss", per_bin=True
    ),
    "lumi": _ParameterDefaults(init=None, bounds=None, constraint="Gauss"),
}


def _bin_names(name: str, start: int, nbins: int) -> list[str]:
    """``name_bin_i`` for ``i`` in ``[start, start + nbins)``.

    ROOT rejects pyhf's ``name[i]`` as an object name.
    """
    return [f"{name}_bin_{i}" for i in range(start, start + nbins)]


def _check_same_defaults(name: str, first_type: str, modifier_type: str) -> None:
    """Check that two modifier types sharing parameter ``name`` have the same pyhf defaults.

    pyhf correlates modifiers by name and raises ``InvalidNameReuse`` for a
    name shared by modifier types whose parameters have different defaults.

    Raises:
        ValueError: If the defaults of the two modifier types differ.
    """
    if _DEFAULTS[first_type] != _DEFAULTS[modifier_type]:
        names = " and ".join(sorted({first_type, modifier_type}))
        msg = (
            f"Parameter '{name}' is used by modifier types with different "
            f"pyhf defaults: {names}"
        )
        raise ValueError(msg)


def _staterror_widths(
    nominals: npt.ArrayLike, deltas: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """pyhf's relative Gauss width of each bin of a ``staterror``.

    Per bin, the width is sqrt(sum delta**2) / sum nu over the samples
    carrying the staterror, the same as pyhs3's Barlow-Beeston lite. A bin
    with no positive summed yield gets width 0, which pyhf leaves
    unconstrained.

    Args:
        nominals: Shape (samples, nbins): each carrying sample's yields nu.
        deltas: Shape (samples, nbins): each carrying sample's absolute
            uncertainties delta.

    Returns:
        Shape (nbins,): the width of each bin, 0 for an unconstrained bin.
    """
    # Shape (samples, nbins) -> (nbins,).
    nominal = np.sum(np.asarray(nominals, dtype=np.float64), axis=0)
    delta = np.sqrt(np.sum(np.square(np.asarray(deltas, dtype=np.float64)), axis=0))
    return np.divide(delta, nominal, out=np.zeros_like(delta), where=nominal > 0)


def _shapesys_taus(
    nominal: npt.NDArray[np.float64], delta: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """pyhf's Poisson factor tau = (nu / delta)**2 of each bin of a ``shapesys``.

    A bin with no positive yield or no positive uncertainty has no tau; pyhf
    fixes it with tau = 1.

    Args:
        nominal: Shape (nbins,): the sample's yields nu.
        delta: Shape (nbins,): the sample's absolute uncertainties delta.

    Returns:
        Two arrays of shape (nbins,): tau (1 for a bin without one) and
        whether the bin has a tau.
    """
    valid = (nominal > 0) & (delta > 0)
    tau = np.divide(nominal**2, delta**2, out=np.ones_like(nominal), where=valid)
    return tau, valid


def _shapesys_uncertainty(nominal: float, tau: float) -> float:
    """The absolute uncertainty delta = nu / sqrt(tau) whose tau pyhf derives as ``tau``.

    Inverts :func:`_shapesys_taus` for one bin of yield ``nominal``.
    """
    return nominal / math.sqrt(tau)

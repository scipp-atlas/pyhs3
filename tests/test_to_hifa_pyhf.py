"""Integration tests: ``pyhs3.to_hifa`` against pyhf.

Round trips over the specs of ``tests/test_hifa_pyhf.py``:

- pyhf -> HS3 -> pyhf gives back the input JSON, as :func:`normalized` compares
  them: dicts compare without regard to key order, and lists in order, except
  each measurement's config ``parameters``, which compare as a mapping by
  name after dropping what carries no information (see :func:`normalized`).
- HS3 -> pyhf -> HS3, for each workspace ``from_hifa`` produced, gives back
  the same HS3 workspace.

pyhf loads every converted workspace and builds its model with the
``modifier_settings`` from ``hifa_modifier_settings``.

The ROOT-exported fixtures in ``tests/test_histfactory`` go through
``to_hifa`` to pyhf and are compared against their companion ``*_hifa.json``
pyhf models by ``logpdf`` at seeded points.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_hifa_pyhf import SPECS

from pyhs3 import Workspace, from_hifa, hifa_modifier_settings, to_hifa

pyhf = pytest.importorskip("pyhf")

RTOL = 1e-10
SEEDS = [0, 1, 2]
FIXTURES = Path(__file__).parent / "test_histfactory"

# pyhf's defaults for config ``inits`` and ``bounds`` per modifier type, for
# one scalar parameter or one bin (pyhf's ``schemas/1.0.0`` and
# ``pyhf.modifiers``); lumi has none.
PYHF_DEFAULTS: dict[str, tuple[float, tuple[float, float]]] = {
    "normfactor": (1.0, (0.0, 10.0)),
    "normsys": (0.0, (-5.0, 5.0)),
    "histosys": (0.0, (-5.0, 5.0)),
    "shapefactor": (1.0, (0.0, 10.0)),
    "shapesys": (1.0, (1e-10, 10.0)),
    "staterror": (1.0, (1e-10, 10.0)),
}


def modifier_types(spec: dict[str, Any]) -> dict[str, str]:
    """pyhf modifier name -> type, over every sample of every channel."""
    return {
        modifier["name"]: modifier["type"]
        for channel in spec["channels"]
        for sample in channel["samples"]
        for modifier in sample["modifiers"]
    }


def default_auxdata(spec: dict[str, Any]) -> dict[str, list[float]]:
    """pyhf's default ``auxdata`` of each constrained parameter other than ``lumi``.

    0 for ``normsys`` and ``histosys``; 1 per bin for ``staterror``, over the
    channels using its name; tau = (nu / delta)**2 per bin for ``shapesys``,
    1 for a bin pyhf fixes (no positive yield or uncertainty).
    """
    defaults: dict[str, list[float]] = {}
    for channel in spec["channels"]:
        for sample in channel["samples"]:
            for modifier in sample["modifiers"]:
                name, kind = modifier["name"], modifier["type"]
                if kind in ("normsys", "histosys"):
                    defaults[name] = [0.0]
                elif kind == "shapesys":
                    defaults[name] = [
                        (nu / delta) ** 2 if nu > 0 and delta > 0 else 1.0
                        for nu, delta in zip(
                            sample["data"], modifier["data"], strict=True
                        )
                    ]
    for name, kind in modifier_types(spec).items():
        if kind == "staterror":
            # One bin per bin of each channel using the name.
            nbins = sum(
                len(channel["samples"][0]["data"])
                for channel in spec["channels"]
                if any(
                    m["name"] == name
                    for s in channel["samples"]
                    for m in s["modifiers"]
                )
            )
            defaults[name] = [1.0] * nbins
    return defaults


def normalized(spec: dict[str, Any]) -> dict[str, Any]:
    """``spec`` with each measurement's config parameters as a mapping by name.

    An entry drops ``inits`` and ``bounds`` equal to pyhf's default for every
    bin, ``fixed: false``, and, except for ``lumi``, ``auxdata`` equal to
    pyhf's default within ``RTOL``, ``sigmas`` and ``factors`` (``from_hifa``
    accepts only the values pyhf derives, so they hold no information).
    Entries naming no parameter of the model, and entries left with only a
    name, are dropped. A ``shapesys`` bin pyhf fixes (no positive yield or
    uncertainty) has uncertainty 0: HS3 gives it no constraint, so its
    uncertainty holds no information.
    """
    types = modifier_types(spec)
    auxdata = default_auxdata(spec)
    result = copy.deepcopy(spec)
    for channel in result["channels"]:
        for sample in channel["samples"]:
            for modifier in sample["modifiers"]:
                if modifier["type"] == "shapesys":
                    modifier["data"] = [
                        delta if nu > 0 and delta > 0 else 0.0
                        for nu, delta in zip(
                            sample["data"], modifier["data"], strict=True
                        )
                    ]
    for measurement in result["measurements"]:
        entries: dict[str, dict[str, Any]] = {}
        for entry in measurement["config"]["parameters"]:
            name = entry["name"]
            if name not in types:
                continue
            kept = {k: v for k, v in entry.items() if k != "name"}
            if types[name] != "lumi":
                init, bounds = PYHF_DEFAULTS[types[name]]
                for key in ("sigmas", "factors"):
                    kept.pop(key, None)
                if "auxdata" in kept and np.allclose(
                    kept["auxdata"], auxdata[name], rtol=RTOL, atol=0.0
                ):
                    del kept["auxdata"]
                if all(v == init for v in kept.get("inits", [])):
                    kept.pop("inits", None)
                if all(tuple(b) == bounds for b in kept.get("bounds", [])):
                    kept.pop("bounds", None)
            if kept.get("fixed") is False:
                del kept["fixed"]
            if kept:
                entries[name] = kept
        measurement["config"]["parameters"] = entries
    return result


@pytest.mark.parametrize("name", list(SPECS))
def test_pyhf_to_hs3_to_pyhf(name):
    spec = SPECS[name]
    ws = from_hifa(spec)
    result = to_hifa(ws)
    # from_hifa drops observations without a channel, as pyhf ignores them,
    # so they cannot come back.
    channels = {channel["name"] for channel in spec["channels"]}
    expected = {
        **spec,
        "observations": [
            obs for obs in spec["observations"] if obs["name"] in channels
        ],
    }
    assert normalized(result) == normalized(expected)
    # pyhf accepts the output and builds its model.
    pyhf.Workspace(result).model(modifier_settings=hifa_modifier_settings(ws))


@pytest.mark.parametrize("name", list(SPECS))
def test_hs3_to_pyhf_to_hs3(name):
    ws = from_hifa(SPECS[name])
    back = from_hifa(to_hifa(ws), modifier_settings=hifa_modifier_settings(ws))
    assert back.model_dump() == ws.model_dump()


@pytest.mark.parametrize(
    "settings",
    [
        {"normsys": {"interpcode": "code1"}, "histosys": {"interpcode": "code0"}},
        {"normsys": {"interpcode": "code4"}, "histosys": {"interpcode": "code2"}},
    ],
)
def test_interpolation_codes_round_trip(settings):
    ws = from_hifa(SPECS["shared_nuispar_across_types"], modifier_settings=settings)
    assert hifa_modifier_settings(ws) == settings
    back = from_hifa(to_hifa(ws), modifier_settings=hifa_modifier_settings(ws))
    assert back.model_dump() == ws.model_dump()


def test_unnamed_samples_convert_to_a_pyhf_workspace():
    """A document without sample names gives a pyhf workspace with the same logpdf."""
    spec = SPECS["shared_nuispar_across_types"]
    ws = from_hifa(spec)
    hs3 = ws.model_dump(mode="json", exclude_none=True)
    for distribution in hs3["distributions"]:
        for sample in distribution.get("samples", []):
            del sample["name"]
    result = to_hifa(Workspace(**hs3))
    settings = hifa_modifier_settings(ws)
    converted = pyhf.Workspace(result)
    model = converted.model(modifier_settings=settings)
    expected = pyhf.Workspace(spec)
    expected_model = expected.model(modifier_settings=settings)
    pars = expected_model.config.suggested_init()
    np.testing.assert_allclose(
        model.logpdf(pars, converted.data(model)),
        expected_model.logpdf(pars, expected.data(expected_model)),
        rtol=RTOL,
    )


# The ROOT-exported HS3 fixtures, with the likelihood to convert. ROOT names a
# normsys/histosys parameter ``alpha_<modifier>`` and adds a normfactor
# ``Lumi``, const at 1 in its parameter points; pyhf names the parameter after
# the modifier and has no ``Lumi``. The analyses set no ``init``, so
# ``to_hifa`` takes the first of those parameter points, which fixes ``Lumi``
# in pyhf at its suggested init.
ROOT_FIXTURES = [
    pytest.param("simplemodel_correlated-background", id="correlated"),
    pytest.param("simplemodel_uncorrelated-background", id="uncorrelated"),
]


def root_to_pyhf_name(name: str) -> str:
    return name.removeprefix("alpha_")


@pytest.mark.parametrize("fixture", ROOT_FIXTURES)
@pytest.mark.parametrize("seed", SEEDS)
def test_root_fixture_logpdf(fixture, seed):
    ws = Workspace(**json.loads((FIXTURES / f"{fixture}_hs3.json").read_text()))
    converted = pyhf.Workspace(to_hifa(ws, likelihood="simPdf_obsData"))
    model = converted.model(
        modifier_settings=hifa_modifier_settings(ws, likelihood="simPdf_obsData")
    )
    data = converted.data(model)

    companion = pyhf.Workspace(
        json.loads((FIXTURES / f"{fixture}_hifa.json").read_text())
    )
    expected_model = companion.model(
        modifier_settings={
            "normsys": {"interpcode": "code4"},
            "histosys": {"interpcode": "code4p"},
        }
    )
    expected_data = companion.data(expected_model)
    assert list(data) == list(expected_data)

    init = dict(zip(model.config.par_names, model.config.suggested_init(), strict=True))
    fixed = dict(
        zip(model.config.par_names, model.config.suggested_fixed(), strict=True)
    )
    assert fixed["Lumi"]
    assert init["Lumi"] == 1.0

    rng = np.random.default_rng(seed)
    names = expected_model.config.par_names
    bounds = expected_model.config.suggested_bounds()
    for _ in range(4):
        # One value per companion parameter, inside the middle of its bounds.
        point = {
            name: lo + (hi - lo) * rng.uniform(0.3, 0.7)
            for name, (lo, hi) in zip(names, bounds, strict=True)
        }
        pars = [
            init[name] if fixed[name] else point[root_to_pyhf_name(name)]
            for name in model.config.par_names
        ]
        expected = expected_model.logpdf([point[name] for name in names], expected_data)
        assert model.logpdf(pars, data)[0] == pytest.approx(expected[0], rel=RTOL)

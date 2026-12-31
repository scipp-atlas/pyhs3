"""Unit tests for the HS3 to pyhf (HiFa JSON) converter, ``pyhs3.to_hifa``.

Each test feeds an HS3 workspace in and checks the pyhf dict that comes out,
or the error, without pyhf itself. Most inputs start from what
``pyhs3.from_hifa`` produces for a small pyhf workspace and edit the HS3 dict
from there. ``tests/test_to_hifa_pyhf.py`` checks the output against pyhf.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest

from pyhs3 import Workspace, from_hifa, hifa_modifier_settings, to_hifa
from pyhs3.exceptions import WorkspaceValidationError

MU = {"name": "mu", "type": "normfactor", "data": None}
NORMSYS = {"name": "bkg_norm", "type": "normsys", "data": {"hi": 1.1, "lo": 0.9}}
HISTOSYS = {
    "name": "bkg_shape",
    "type": "histosys",
    "data": {"hi_data": [55.0, 62.0], "lo_data": [45.0, 58.0]},
}
SHAPEFACTOR = {"name": "sf", "type": "shapefactor", "data": None}
SHAPESYS = {"name": "bkg_unc", "type": "shapesys", "data": [5.0, 6.0]}
STATERROR = {"name": "staterror_SR", "type": "staterror", "data": [2.0, 3.0]}
# The same staterror name on a three-bin channel ``AA``.
STATERROR_AA = {**STATERROR, "data": [4.0, 5.0, 6.0]}
LUMI = {"name": "lumi", "type": "lumi", "data": None}
LUMI_CONFIG = {
    "name": "lumi",
    "auxdata": [1.0],
    "sigmas": [0.1],
    "inits": [1.0],
    "bounds": [[0.5, 1.5]],
}


def make_spec(
    modifiers: list[dict[str, Any]] | None = None,
    parameters: list[dict[str, Any]] | None = None,
    signal_modifiers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A one-channel, two-bin pyhf workspace with the given background modifiers."""
    return {
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "signal",
                        "data": [5.0, 10.0],
                        "modifiers": [MU, *(signal_modifiers or [])],
                    },
                    {
                        "name": "background",
                        "data": [50.0, 60.0],
                        "modifiers": modifiers or [],
                    },
                ],
            }
        ],
        "observations": [{"name": "SR", "data": [53.0, 65.0]}],
        "measurements": [
            {"name": "meas", "config": {"poi": "mu", "parameters": parameters or []}}
        ],
        "version": "1.0.0",
    }


def add_channel(
    spec: dict[str, Any], name: str, nbins: int, *modifiers: dict[str, Any]
) -> None:
    """Append a channel with one background sample of ``nbins`` bins of 100."""
    spec["channels"].append(
        {
            "name": name,
            "samples": [
                {
                    "name": "background",
                    "data": [100.0] * nbins,
                    "modifiers": list(modifiers),
                }
            ],
        }
    )
    spec["observations"].append({"name": name, "data": [100.0] * nbins})


def hs3_of(spec: dict[str, Any]) -> dict[str, Any]:
    """The HS3 dict ``from_hifa`` produces for ``spec``."""
    return from_hifa(spec).model_dump(mode="json", exclude_none=True)


def convert(hs3: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return to_hifa(Workspace(**copy.deepcopy(hs3)), **kwargs)


def dist(hs3: dict[str, Any], name: str = "model_SR") -> dict[str, Any]:
    """The distribution ``name`` of an HS3 dict, for editing in place."""
    return next(d for d in hs3["distributions"] if d["name"] == name)


def sample(hs3: dict[str, Any], name: str, channel: str = "model_SR") -> dict[str, Any]:
    return next(s for s in dist(hs3, channel)["samples"] if s["name"] == name)


def point(hs3: dict[str, Any], name: str) -> dict[str, Any]:
    """The entry for parameter ``name`` in the first parameter point."""
    return next(
        p for p in hs3["parameter_points"][0]["parameters"] if p["name"] == name
    )


def axis(hs3: dict[str, Any], name: str) -> dict[str, Any]:
    """The axis of parameter ``name`` in the first domain."""
    return next(a for a in hs3["domains"][0]["axes"] if a["name"] == name)


def observations_to_fixed_axes(hs3: dict[str, Any]) -> None:
    """Move the observed values ``nom_*`` from the parameter points to fixed axes.

    Each parameter point's values go to the domain of its measurement.
    """
    for parameter_set, domain in zip(
        hs3["parameter_points"], hs3["domains"], strict=True
    ):
        observed = [
            p for p in parameter_set["parameters"] if p["name"].startswith("nom_")
        ]
        for entry in observed:
            parameter_set["parameters"].remove(entry)
            domain["axes"].append({"name": entry["name"], "value": entry["value"]})


def numeric_observations(hs3: dict[str, Any]) -> None:
    """Write the observed value of each single-term constraint as a number in ``x``.

    The components of an ``array_dist`` keep their names: each needs a name
    as its ``x``.
    """
    values = {
        p["name"]: p["value"]
        for p in hs3["parameter_points"][0]["parameters"]
        if p["name"].startswith("nom_")
    }
    replaced = set()
    for distribution in hs3["distributions"]:
        if distribution.get("x") in values:
            replaced.add(distribution["x"])
            distribution["x"] = values[distribution["x"]]
    for parameter_set in hs3["parameter_points"]:
        parameter_set["parameters"] = [
            p for p in parameter_set["parameters"] if p["name"] not in replaced
        ]


def combine_channels(hs3: dict[str, Any]) -> None:
    """Pair the channels as one ``combined_dist`` with one ``combined`` data set.

    This is how ROOT exports a multi-channel HistFactory model.
    """
    likelihood = hs3["likelihoods"][0]
    keys = [name.removeprefix("model_") for name in likelihood["distributions"]]
    hs3["distributions"].append(
        {
            "name": "combPdf",
            "type": "combined_dist",
            "columns": ["channelCat"],
            "components": [
                {"key": [key], "dist": name}
                for key, name in zip(keys, likelihood["distributions"], strict=True)
            ],
        }
    )
    hs3["data"].append(
        {
            "name": "obsData",
            "type": "combined",
            "columns": ["channelCat"],
            "components": [
                {"key": [key], "dataset": name}
                for key, name in zip(keys, likelihood["data"], strict=True)
            ],
        }
    )
    hs3["domains"].append(
        {
            "name": "channels",
            "type": "product_domain",
            "axes": [{"name": "channelCat", "categories": keys}],
        }
    )
    likelihood["distributions"] = ["combPdf"]
    likelihood["data"] = ["obsData"]


def array_constraints(hs3: dict[str, Any], component_type: str) -> None:
    """Join the constraints of type ``component_type`` into one ``array_dist``, as ROOT does."""
    name = f"{component_type}_constraints"
    joined = [d for d in hs3["distributions"] if d.get("type") == component_type]
    components = []
    for constraint in joined:
        hs3["distributions"].remove(constraint)
        component = {k: v for k, v in constraint.items() if k not in ("name", "type")}
        components.append(component)
    hs3["distributions"].append(
        {
            "name": name,
            "type": "array_dist",
            "component_type": component_type,
            "components": components,
        }
    )
    old = {c["name"] for c in joined}
    for distribution in hs3["distributions"]:
        for s in distribution.get("samples", []):
            for modifier in s["modifiers"]:
                if "constraints" in modifier:
                    modifier["constraints"] = [
                        name if c in old else c for c in modifier["constraints"]
                    ]
    for likelihood in hs3["likelihoods"]:
        aux = [a for a in likelihood.get("aux_distributions", []) if a not in old]
        likelihood["aux_distributions"] = [*aux, name]


def lumi_spec(modifier: dict[str, Any]) -> dict[str, Any]:
    """``make_spec`` with ``modifier`` on the background, and lumi's config if it is lumi."""
    parameters = [LUMI_CONFIG] if modifier is LUMI else []
    return make_spec([modifier], parameters=parameters)


def config(result: dict[str, Any], index: int = 0) -> dict[str, Any]:
    return result["measurements"][index]["config"]


def renamed(hs3: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """``hs3`` with each parameter ``old`` renamed to ``new`` everywhere."""
    text = json.dumps(hs3)
    for old, new in names.items():
        text = text.replace(f'"{old}"', f'"{new}"')
    return json.loads(text)


class TestBasicMapping:
    def test_normfactor_and_normsys(self):
        assert convert(hs3_of(make_spec([NORMSYS]))) == {
            "channels": [
                {
                    "name": "SR",
                    "samples": [
                        {
                            "name": "signal",
                            "data": [5.0, 10.0],
                            "modifiers": [MU],
                        },
                        {
                            "name": "background",
                            "data": [50.0, 60.0],
                            "modifiers": [NORMSYS],
                        },
                    ],
                }
            ],
            "observations": [{"name": "SR", "data": [53.0, 65.0]}],
            "measurements": [
                {"name": "meas", "config": {"poi": "mu", "parameters": []}}
            ],
            "version": "1.0.0",
        }

    def test_histosys(self):
        result = convert(hs3_of(make_spec([HISTOSYS])))
        assert result["channels"][0]["samples"][1]["modifiers"] == [HISTOSYS]

    def test_modifier_name_is_the_parameter(self):
        hs3 = renamed(hs3_of(make_spec([NORMSYS])), {"bkg_norm": "alpha_bkg"})
        sample(hs3, "background")["modifiers"][0]["name"] = "renamed"
        result = convert(hs3)
        assert result["channels"][0]["samples"][1]["modifiers"] == [
            {**NORMSYS, "name": "alpha_bkg"}
        ]

    def test_unnamed_samples_are_named_by_position(self):
        """pyhf needs the sample names HS3 v0.3 makes optional: ``sample_<i>``."""
        hs3 = hs3_of(make_spec([NORMSYS]))
        for s in dist(hs3)["samples"]:
            del s["name"]
        result = convert(hs3)
        samples = result["channels"][0]["samples"]
        assert [s["name"] for s in samples] == ["sample_0", "sample_1"]
        assert samples[1]["modifiers"] == [NORMSYS]

    def test_position_name_taken_by_a_named_sample(self):
        hs3 = hs3_of(make_spec())
        signal, background = dist(hs3)["samples"]
        signal["name"] = "sample_1"
        del background["name"]
        result = convert(hs3)
        names = [s["name"] for s in result["channels"][0]["samples"]]
        assert names == ["sample_1", "sample_1_"]

    def test_channel_name_without_model_prefix_is_kept(self):
        hs3 = hs3_of(make_spec())
        dist(hs3)["name"] = "SR_dist"
        hs3["likelihoods"][0]["distributions"] = ["SR_dist"]
        assert convert(hs3)["channels"][0]["name"] == "SR_dist"
        assert convert(hs3)["observations"][0]["name"] == "SR_dist"

    def test_channels_and_observations_follow_the_likelihood(self):
        spec = make_spec()
        add_channel(spec, "CR", 3)
        hs3 = hs3_of(spec)
        hs3["likelihoods"][0]["distributions"].reverse()
        hs3["likelihoods"][0]["data"].reverse()
        result = convert(hs3)
        assert [c["name"] for c in result["channels"]] == ["CR", "SR"]
        assert result["observations"] == [
            {"name": "CR", "data": [100.0] * 3},
            {"name": "SR", "data": [53.0, 65.0]},
        ]

    def test_two_channels_with_one_name_raise(self):
        spec = make_spec()
        add_channel(spec, "CR", 2)
        hs3 = hs3_of(spec)
        dist(hs3, "model_CR")["name"] = "SR"
        hs3["likelihoods"][0]["distributions"][1] = "SR"
        with pytest.raises(ValueError, match=r"channel name 'SR'"):
            convert(hs3)

    def test_multidimensional_axes_are_flattened(self):
        hs3 = hs3_of(make_spec())
        hs3["distributions"][0]["axes"] = [
            {"name": "x", "min": 0.0, "max": 1.0, "nbins": 1},
            {"name": "y", "min": 0.0, "max": 2.0, "nbins": 2},
        ]
        hs3["data"][0]["axes"] = copy.deepcopy(hs3["distributions"][0]["axes"])
        result = convert(hs3)
        assert result["channels"][0]["samples"][1]["data"] == [50.0, 60.0]
        assert result["observations"][0]["data"] == [53.0, 65.0]


class TestPerBinModifiers:
    def test_shapefactor(self):
        result = convert(hs3_of(make_spec([SHAPEFACTOR])))
        assert result["channels"][0]["samples"][1]["modifiers"] == [SHAPEFACTOR]

    def test_poisson_shapesys(self):
        result = convert(hs3_of(make_spec([SHAPESYS])))
        assert result["channels"][0]["samples"][1]["modifiers"] == [SHAPESYS]

    def test_gauss_shapefactor_is_a_single_sample_staterror(self):
        """Gauss(1 | gamma, sigma) on a shapefactor bin has delta = sigma * nu."""
        hs3 = hs3_of(make_spec([SHAPESYS]))
        for i in range(2):
            constraint = dist(hs3, f"bkg_unc_bin_{i}_constraint")
            constraint.clear()
            constraint.update(
                {
                    "name": f"bkg_unc_bin_{i}_constraint",
                    "type": "gaussian_dist",
                    "x": 1.0,
                    "mean": f"bkg_unc_bin_{i}",
                    "sigma": 0.1,
                }
            )
        result = convert(hs3)
        assert result["channels"][0]["samples"][1]["modifiers"] == [
            {"name": "bkg_unc", "type": "staterror", "data": [5.0, 6.0]}
        ]

    def test_shapefactor_bin_without_constraint_has_no_uncertainty(self):
        hs3 = hs3_of(make_spec([SHAPESYS]))
        sample(hs3, "background")["modifiers"][0]["constraints"][1] = None
        hs3["likelihoods"][0]["aux_distributions"].remove("bkg_unc_bin_1_constraint")
        result = convert(hs3)
        assert result["channels"][0]["samples"][1]["modifiers"] == [
            {**SHAPESYS, "data": [5.0, 0.0]}
        ]

    @pytest.mark.parametrize(
        ("index", "edit", "match"),
        [
            (
                0,
                {
                    "type": "gaussian_dist",
                    "x": 0.0,
                    "mean": "bkg_unc_bin_0",
                    "sigma": 0.1,
                },
                "not pyhf's Gauss",
            ),
            (
                1,
                {
                    "type": "gaussian_dist",
                    "x": 1.0,
                    "mean": "bkg_unc_bin_1",
                    "sigma": 1,
                },
                "neither pyhf's Gauss nor its Poisson",
            ),
            (0, {"mean": "bkg_unc_bin_0"}, "neither pyhf's Gauss nor its Poisson"),
            (0, {"type": "poisson_dist"}, "neither pyhf's Gauss nor its Poisson"),
        ],
        ids=["gauss-x-0", "gauss-beside-poisson", "mean-not-product", "poisson_dist"],
    )
    def test_other_shapefactor_constraint_raises(self, index, edit, match):
        hs3 = hs3_of(make_spec([SHAPESYS]))
        dist(hs3, f"bkg_unc_bin_{index}_constraint").update(edit)
        with pytest.raises(
            ValueError,
            match=rf"shapefactor on 'bkg_unc_bin_0', 'bkg_unc_bin_1'.*{match}",
        ):
            convert(hs3)

    def test_lite_staterror_takes_the_sample_errors(self):
        spec = make_spec([STATERROR], signal_modifiers=[STATERROR])
        result = convert(hs3_of(spec))
        samples = result["channels"][0]["samples"]
        assert samples[0]["modifiers"] == [MU, STATERROR]
        assert samples[1]["modifiers"] == [STATERROR]

    def test_extra_staterror_group_round_trips(self):
        extra = {"name": "stat_extra", "type": "staterror", "data": [1.0, 0.5]}
        spec = make_spec([STATERROR, extra], signal_modifiers=[STATERROR])
        result = convert(hs3_of(spec))
        assert result["channels"][0]["samples"][1]["modifiers"] == [STATERROR, extra]

    def test_staterror_across_channels_uses_the_global_index(self):
        spec = make_spec([STATERROR])
        add_channel(spec, "AA", 3, STATERROR_AA)
        result = convert(hs3_of(spec))
        modifiers = [c["samples"][-1]["modifiers"] for c in result["channels"]]
        assert modifiers == [[STATERROR], [STATERROR_AA]]

    def test_staterror_off_the_global_index_raises(self):
        spec = make_spec([STATERROR])
        add_channel(spec, "AA", 3, STATERROR_AA)
        # pyhf numbers staterror_SR over AA (bins 0-2), then SR (bins 3-4).
        hs3 = renamed(
            hs3_of(spec),
            {
                "staterror_SR_bin_3": "staterror_SR_bin_5",
                "staterror_SR_bin_4": "staterror_SR_bin_6",
            },
        )
        with pytest.raises(
            ValueError, match=r"starts at bin 5, but pyhf numbers its bins from 3"
        ):
            convert(hs3)

    def test_shapefactor_not_from_bin_zero_raises(self):
        hs3 = hs3_of(make_spec([SHAPEFACTOR]))
        sample(hs3, "background")["modifiers"][0]["parameters"] = [
            "sf_bin_1",
            "sf_bin_2",
        ]
        with pytest.raises(ValueError, match=r"pyhf numbers its bins from 0"):
            convert(hs3)

    @pytest.mark.parametrize(
        "parameters",
        [
            ["sf_bin_0", "other_bin_1"],
            ["sf_bin_0", "sf_bin_2"],
            ["sf_bin_0", "sf_1"],
            ["sf_bin0", "sf_bin_1"],
            ["sf_0", "sf_01"],
            ["sf_1", "sf_0"],
        ],
    )
    def test_parameters_not_one_bin_group_raise(self, parameters):
        hs3 = hs3_of(make_spec([SHAPEFACTOR]))
        sample(hs3, "background")["modifiers"][0]["parameters"] = parameters
        with pytest.raises(ValueError, match=r"not one group <name>_bin_<i>"):
            convert(hs3)

    def test_root_bin_names(self):
        # ROOT names the bins of a per-bin modifier <name>_<i>.
        parameters = [{"name": "bkg_unc", "inits": [1.2, 0.8]}]
        hs3 = renamed(
            hs3_of(make_spec([SHAPESYS], parameters=parameters)),
            {"bkg_unc_bin_0": "bkg_unc_0", "bkg_unc_bin_1": "bkg_unc_1"},
        )
        result = convert(hs3)
        assert result["channels"][0]["samples"][1]["modifiers"] == [SHAPESYS]
        assert config(result)["parameters"] == parameters

    def test_bin_names_without_underscore(self):
        hs3 = renamed(
            hs3_of(make_spec([STATERROR], signal_modifiers=[STATERROR])),
            {
                "staterror_SR_bin_0": "staterror_model_SR_bin0",
                "staterror_SR_bin_1": "staterror_model_SR_bin1",
            },
        )
        point(hs3, "staterror_model_SR_bin0")["const"] = True
        point(hs3, "staterror_model_SR_bin1")["const"] = True
        result = convert(hs3)
        staterror = {**STATERROR, "name": "staterror_model_SR"}
        samples = result["channels"][0]["samples"]
        assert samples[0]["modifiers"] == [MU, staterror]
        assert samples[1]["modifiers"] == [staterror]
        assert config(result)["parameters"] == [
            {"name": "staterror_model_SR", "fixed": True}
        ]

    def test_two_names_for_one_pyhf_bin_raise(self):
        hs3 = hs3_of(make_spec([SHAPEFACTOR], signal_modifiers=[SHAPEFACTOR]))
        sample(hs3, "signal")["modifiers"][1]["parameters"] = ["sf_0", "sf_1"]
        with pytest.raises(ValueError, match=r"pyhf's sf\[0\] would be both"):
            convert(hs3)

    def test_one_name_for_two_pyhf_parameters_raises(self):
        hs3 = hs3_of(make_spec([SHAPEFACTOR]))
        # The signal's normfactor reuses the HS3 parameter of the first sf bin.
        sample(hs3, "signal")["modifiers"][0]["parameters"] = ["sf_bin_0"]
        with pytest.raises(ValueError, match=r"HS3 parameter 'sf_bin_0' would be both"):
            convert(hs3)

    def test_partly_overlapping_parameter_lists_raise(self):
        spec = make_spec([SHAPEFACTOR])
        add_channel(spec, "CR", 3)
        hs3 = hs3_of(spec)
        # pyhs3 accepts what pyhf does not: sf_bin_0..1 on SR, sf_bin_0..2 on CR.
        cr = sample(hs3, "background", "model_CR")
        cr["modifiers"] = [
            {
                "name": "sf",
                "type": "shapefactor",
                "parameters": ["sf_bin_0", "sf_bin_1", "sf_bin_2"],
            }
        ]
        with pytest.raises(ValueError, match=r"partly overlap"):
            convert(hs3)

    def test_one_name_on_other_bins_in_the_same_channel_raises(self):
        hs3 = hs3_of(make_spec([SHAPEFACTOR], signal_modifiers=[SHAPEFACTOR]))
        sample(hs3, "signal")["modifiers"][1]["parameters"] = ["sf_bin_2", "sf_bin_3"]
        with pytest.raises(ValueError, match=r"the same bins"):
            convert(hs3)

    def test_parameter_in_a_bin_group_and_a_scalar_raises(self):
        hs3 = hs3_of(make_spec([SHAPEFACTOR]))
        sample(hs3, "signal")["modifiers"][0]["parameter"] = "sf_bin_0"
        with pytest.raises(ValueError, match=r"'sf_bin_0'"):
            convert(hs3, poi="mu")

    def test_shapesys_group_on_two_samples_raises(self):
        hs3 = hs3_of(make_spec([SHAPESYS]))
        sample(hs3, "signal")["modifiers"].append(
            copy.deepcopy(sample(hs3, "background")["modifiers"][0])
        )
        with pytest.raises(ValueError, match=r"shapesys 'bkg_unc' .* more than one"):
            convert(hs3)

    def test_name_shared_by_types_with_different_defaults_raises(self):
        hs3 = hs3_of(make_spec([NORMSYS]))
        sample(hs3, "signal")["modifiers"].append(
            {"name": "n", "type": "normfactor", "parameters": ["bkg_norm"]}
        )
        # Unconstrained, so that both modifiers name the same (no) constraint.
        del sample(hs3, "background")["modifiers"][0]["constraints"]
        del hs3["likelihoods"][0]["aux_distributions"]
        with pytest.raises(ValueError, match=r"'bkg_norm' .* normfactor and normsys"):
            convert(hs3)

    def test_lite_staterrors_with_different_parameters_raise(self):
        spec = make_spec([STATERROR], signal_modifiers=[STATERROR])
        hs3 = hs3_of(spec)
        modifier = sample(hs3, "signal")["modifiers"][1]
        modifier["parameters"] = ["other_bin_0", "other_bin_1"]
        with pytest.raises(ValueError, match=r"Barlow-Beeston lite"):
            convert(hs3)

    def test_non_gauss_staterror_raises(self):
        """A Gauss whose mean is a function of gamma is not pyhf's."""
        hs3 = hs3_of(make_spec([STATERROR]))
        array = dist(hs3, "model_SR_staterror_constraints")
        array["components"][0]["mean"] = "twice_gamma"
        hs3["functions"] = [
            *hs3.get("functions", []),
            {
                "type": "product",
                "name": "twice_gamma",
                "factors": ["staterror_SR_bin_0", 2.0],
            },
        ]
        with pytest.raises(
            ValueError,
            match=r"staterror on 'staterror_SR_bin_0', 'staterror_SR_bin_1'.*Gauss",
        ):
            convert(hs3)

    @pytest.mark.parametrize("sigma", [0.06, None], ids=["width", "missing"])
    def test_staterror_width_not_from_the_errors_raises(self, sigma):
        """pyhf derives each bin's width from the errors: 2 / 50 and 3 / 60."""
        hs3 = hs3_of(make_spec([STATERROR]))
        array = dist(hs3, "model_SR_staterror_constraints")
        if sigma is not None:
            array["components"][1]["sigma"] = sigma
        else:
            del array["components"][1]
            modifier = sample(hs3, "background")["modifiers"][0]
            modifier["constraints"] = [modifier["constraints"][0], None]
        with pytest.raises(ValueError, match=r"but pyhf derives \[0.04, 0.05\]"):
            convert(hs3)

    def test_gauss_shapefactor_beside_a_staterror_of_its_name_raises(self):
        hs3 = hs3_of(make_spec([STATERROR], signal_modifiers=[SHAPEFACTOR]))
        staterror = sample(hs3, "background")["modifiers"][0]
        shapefactor = sample(hs3, "signal")["modifiers"][1]
        shapefactor["parameters"] = staterror["parameters"]
        shapefactor["constraints"] = staterror["constraints"]
        with pytest.raises(ValueError, match=r"staterror 'staterror_SR' shares"):
            convert(hs3)


class TestConstraints:
    @pytest.mark.parametrize("constraint", [{"sigma": 2.0}, {"type": "poisson_dist"}])
    @pytest.mark.parametrize("modifier", [NORMSYS, HISTOSYS])
    def test_non_gauss_normsys_and_histosys_raise(self, modifier, constraint):
        hs3 = hs3_of(make_spec([modifier]))
        constrained = dist(hs3, f"{modifier['name']}_constraint")
        constrained.update(constraint)
        if constrained["type"] == "poisson_dist":
            # poisson_dist has no width
            del constrained["sigma"]
        with pytest.raises(
            ValueError,
            match=rf"{modifier['type']} on '{modifier['name']}' in channel 'SR'",
        ):
            convert(hs3)

    def test_constrained_normfactor_raises(self):
        hs3 = hs3_of(make_spec([NORMSYS]))
        hs3["distributions"].append(
            {**dist(hs3, "bkg_norm_constraint"), "name": "mu_constraint", "mean": "mu"}
        )
        hs3["likelihoods"][0]["aux_distributions"].append("mu_constraint")
        sample(hs3, "signal")["modifiers"][0]["constraints"] = ["mu_constraint"]
        with pytest.raises(ValueError, match=r"normfactor on 'mu'.*'mu_constraint'"):
            convert(hs3)


class TestConstraintValues:
    """The values in a constraint (HS3 v0.3 section 2.4).

    ``from_hifa`` writes each observed value as ``nom_<param>``, const in
    the parameter point. A fixed axis of the domains, or a number, gives the
    same value.
    """

    @pytest.mark.parametrize("modifier", [NORMSYS, HISTOSYS, STATERROR, SHAPESYS, LUMI])
    def test_fixed_axes(self, modifier):
        hs3 = hs3_of(lumi_spec(modifier))
        expected = convert(hs3)
        observations_to_fixed_axes(hs3)
        assert convert(hs3) == expected

    @pytest.mark.parametrize("modifier", [NORMSYS, HISTOSYS, SHAPESYS, LUMI])
    def test_numbers(self, modifier):
        hs3 = hs3_of(lumi_spec(modifier))
        expected = convert(hs3)
        numeric_observations(hs3)
        assert not any(
            p["name"].startswith("nom_")
            for p in hs3["parameter_points"][0]["parameters"]
        )
        assert convert(hs3) == expected

    def test_sigma_by_name(self):
        hs3 = hs3_of(make_spec([NORMSYS]))
        expected = convert(hs3)
        dist(hs3, "bkg_norm_constraint")["sigma"] = "unit"
        hs3["parameter_points"][0]["parameters"].append(
            {"name": "unit", "value": 1.0, "const": True}
        )
        assert convert(hs3) == expected

    def test_shapesys_tau_by_name(self):
        """ROOT's form: tau is a const parameter, as is the observed value."""
        hs3 = hs3_of(make_spec([SHAPESYS]))
        expected = convert(hs3)
        # Bins 0 and 1: tau = (50 / 5)**2 = (60 / 6)**2 = 100.
        for i in range(2):
            gamma = f"bkg_unc_bin_{i}"
            scaled = next(f for f in hs3["functions"] if f["name"] == f"{gamma}_scaled")
            scaled["factors"] = [f"{gamma}_tau", gamma]
            hs3["parameter_points"][0]["parameters"].append(
                {"name": f"{gamma}_tau", "value": 100.0, "const": True}
            )
        assert convert(hs3) == expected

    def test_shapesys_x_other_than_tau_is_auxdata(self):
        """pyhf's Poisson observes auxdata at rate gamma * factors, tau = 100 here."""
        hs3 = hs3_of(make_spec([SHAPESYS]))
        point(hs3, "nom_bkg_unc_bin_0")["value"] = 99.0
        assert config(convert(hs3))["parameters"] == [
            {"name": "bkg_unc", "auxdata": [99.0, 100.0]}
        ]

    def test_value_other_than_default_is_auxdata(self):
        hs3 = hs3_of(make_spec([NORMSYS]))
        point(hs3, "nom_bkg_norm")["value"] = 0.5
        assert config(convert(hs3))["parameters"] == [
            {"name": "bkg_norm", "auxdata": [0.5]}
        ]

    def test_free_name_raises(self):
        """A name that is not const is a free parameter, not an observed value."""
        hs3 = hs3_of(make_spec([NORMSYS]))
        point(hs3, "nom_bkg_norm")["const"] = False
        hs3["domains"][0]["axes"].append(
            {"name": "nom_bkg_norm", "min": -5.0, "max": 5.0}
        )
        with pytest.raises(
            ValueError,
            match=r"'bkg_norm_constraint' takes x from 'nom_bkg_norm', which "
            r"analysis 'meas' does not hold const",
        ):
            convert(hs3)

    @pytest.mark.parametrize(
        ("modifier", "auxdata"),
        [
            (NORMSYS, [0.5]),
            (HISTOSYS, [-0.3]),
            (STATERROR, [1.1, 0.95]),
            # The default is tau = (nominal / delta)**2 = 100.
            (SHAPESYS, [93.0, 108.0]),
        ],
        ids=["normsys", "histosys", "staterror", "shapesys"],
    )
    def test_auxdata_per_measurement(self, modifier, auxdata):
        """Each measurement takes auxdata from its own analysis's observed values."""
        spec = make_spec([modifier])
        entry = {"name": modifier["name"], "auxdata": auxdata}
        spec["measurements"].append(
            {"name": "other", "config": {"poi": "mu", "parameters": [entry]}}
        )
        result = convert(hs3_of(spec))
        assert config(result, 0)["parameters"] == []
        assert config(result, 1)["parameters"] == [entry]

    def test_unconstrained_bin_auxdata_is_default(self):
        """pyhf keeps auxdata 1 for a bin it fixes, which has no observed value."""
        spec = make_spec(
            [{**STATERROR, "data": [2.0, 0.0]}],
            parameters=[{"name": "staterror_SR", "auxdata": [1.1, 1.0]}],
        )
        assert config(convert(hs3_of(spec)))["parameters"] == [
            {"name": "staterror_SR", "auxdata": [1.1, 1.0]}
        ]

    def test_lumi_auxdata_per_measurement(self):
        """Each measurement takes lumi's auxdata from its own analysis."""
        spec = lumi_spec(LUMI)
        spec["measurements"].append(
            {
                "name": "other",
                "config": {
                    "poi": "mu",
                    "parameters": [{**LUMI_CONFIG, "auxdata": [1.02]}],
                },
            }
        )
        result = convert(hs3_of(spec))
        assert config(result, 0)["parameters"] == [LUMI_CONFIG]
        assert config(result, 1)["parameters"] == [{**LUMI_CONFIG, "auxdata": [1.02]}]

    def test_lumi_x_not_const_raises(self):
        hs3 = hs3_of(lumi_spec(LUMI))
        point(hs3, "nom_lumi")["const"] = False
        hs3["domains"][0]["axes"].append({"name": "nom_lumi", "min": 0.0, "max": 2.0})
        with pytest.raises(
            ValueError, match=r"lumi_constraint_meas.*'nom_lumi'.*const"
        ):
            convert(hs3)


class TestCompositeDistributions:
    """ROOT's layout: a ``combined_dist`` on ``combined`` data, and constraints in ``array_dist``s.

    to_hifa reads the likelihood with each composite replaced by its factors
    (HS3 v0.3, Composition of factors).
    """

    def spec(self) -> dict[str, Any]:
        spec = make_spec([NORMSYS, HISTOSYS, STATERROR])
        add_channel(spec, "CR", 2, NORMSYS, SHAPESYS)
        return spec

    def test_combined_dist_and_data(self):
        hs3 = hs3_of(self.spec())
        expected = convert(hs3)
        combine_channels(hs3)
        assert convert(hs3) == expected

    @pytest.mark.parametrize(
        "component_type", ["gaussian_dist", "poisson_continuous_dist"]
    )
    def test_array_constraints(self, component_type):
        hs3 = hs3_of(self.spec())
        expected = convert(hs3)
        array_constraints(hs3, component_type)
        assert convert(hs3) == expected

    def test_combined_dist_with_array_constraints(self):
        hs3 = hs3_of(self.spec())
        expected = convert(hs3)
        combine_channels(hs3)
        array_constraints(hs3, "gaussian_dist")
        array_constraints(hs3, "poisson_continuous_dist")
        assert convert(hs3) == expected
        assert hifa_modifier_settings(Workspace(**hs3)) == hifa_modifier_settings(
            from_hifa(self.spec())
        )

    def test_array_without_a_component_for_the_parameter_raises(self):
        hs3 = hs3_of(self.spec())
        array = dist(hs3, "model_SR_staterror_constraints")
        array["components"] = [
            c for c in array["components"] if c["mean"] != "staterror_SR_bin_0"
        ]
        with pytest.raises(
            ValueError,
            match=r"constraint 'model_SR_staterror_constraints' of "
            r"'staterror_SR_bin_0' is not",
        ):
            convert(hs3)


class TestLumi:
    def spec(self) -> dict[str, Any]:
        return make_spec([LUMI], parameters=[LUMI_CONFIG], signal_modifiers=[LUMI])

    def test_lumi(self):
        result = convert(hs3_of(self.spec()))
        samples = result["channels"][0]["samples"]
        assert samples[0]["modifiers"] == [MU, LUMI]
        assert samples[1]["modifiers"] == [LUMI]
        assert config(result)["parameters"] == [LUMI_CONFIG]

    def test_fixed_lumi(self):
        spec = self.spec()
        spec["measurements"][0]["config"]["parameters"] = [
            {**LUMI_CONFIG, "inits": [1.05], "fixed": True}
        ]
        assert config(convert(hs3_of(spec)))["parameters"] == [
            {**LUMI_CONFIG, "inits": [1.05], "fixed": True}
        ]

    def test_lumi_init_defaults_to_its_auxdata(self):
        hs3 = hs3_of(self.spec())
        hs3["parameter_points"][0]["parameters"].remove(point(hs3, "lumi"))
        assert config(convert(hs3))["parameters"] == [LUMI_CONFIG]

    def test_lumi_without_bounds_raises(self):
        hs3 = hs3_of(self.spec())
        hs3["domains"][0]["axes"].remove(axis(hs3, "lumi"))
        with pytest.raises(ValueError, match=r"needs finite bounds for 'lumi'"):
            convert(hs3)

    def test_lumi_constraint_on_another_name_raises(self):
        hs3 = hs3_of(self.spec())
        for s in dist(hs3)["samples"]:
            for m in s["modifiers"]:
                if m["parameters"] == ["lumi"]:
                    m["parameters"] = ["Lumi"]
        hs3["distributions"][-1]["mean"] = "Lumi"
        point(hs3, "lumi")["name"] = "Lumi"
        axis(hs3, "lumi")["name"] = "Lumi"
        with pytest.raises(ValueError, match=r"named 'lumi'.*'Lumi'"):
            convert(hs3)

    def test_lumi_parameter_on_a_normsys_raises(self):
        hs3 = hs3_of(self.spec())
        sample(hs3, "background")["modifiers"].append(
            {
                "name": "x",
                "type": "normsys",
                "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                "parameters": ["lumi"],
                "data": {"hi": 1.1, "lo": 0.9},
            }
        )
        with pytest.raises(ValueError, match=r"'lumi' .* lumi and normsys"):
            convert(hs3)

    def test_aux_distribution_not_a_lumi_constraint_raises(self):
        hs3 = hs3_of(self.spec())
        hs3["distributions"][-1]["sigma"] = "lumi_width"
        hs3["parameter_points"][0]["parameters"].append(
            {"name": "lumi_width", "value": 0.1, "const": False}
        )
        hs3["domains"][0]["axes"].append({"name": "lumi_width", "min": 0.0, "max": 1.0})
        with pytest.raises(
            ValueError, match=r"aux distribution 'lumi_constraint_meas'"
        ):
            convert(hs3)

    def test_two_aux_distributions_raise(self):
        hs3 = hs3_of(self.spec())
        hs3["distributions"].append({**hs3["distributions"][-1], "name": "other"})
        hs3["likelihoods"][0]["aux_distributions"].append("other")
        with pytest.raises(
            ValueError, match=r"aux distributions \['lumi_constraint_meas', 'other'\]"
        ):
            convert(hs3)

    def test_likelihoods_differing_in_the_lumi_constraint_raise(self):
        hs3 = hs3_of(self.spec())
        hs3["likelihoods"].append(
            {**hs3["likelihoods"][0], "name": "no_lumi", "aux_distributions": []}
        )
        with pytest.raises(ValueError, match=r"differ in whether they constrain lumi"):
            convert(hs3)

    def test_lumi_constraint_without_a_lumi_normfactor_raises(self):
        hs3 = hs3_of(self.spec())
        for s in dist(hs3)["samples"]:
            s["modifiers"] = [m for m in s["modifiers"] if m["parameters"] != ["lumi"]]
        with pytest.raises(ValueError, match=r"no normfactor uses it"):
            convert(hs3)


class TestUnsupportedContent:
    def test_non_histfactory_distribution_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["distributions"].append(
            {
                "name": "g",
                "type": "gaussian_dist",
                "x": "obs",
                "mean": "mu",
                "sigma": 1.0,
            }
        )
        hs3["data"].append(
            {
                "name": "d",
                "type": "unbinned",
                "axes": [{"name": "obs", "min": -5.0, "max": 5.0}],
                "entries": [[0.1]],
            }
        )
        hs3["likelihoods"][0]["distributions"].append("g")
        hs3["likelihoods"][0]["data"].append("d")
        with pytest.raises(ValueError, match=r"'g' is a gaussian_dist"):
            convert(hs3)

    def test_histfactory_function_channel_raises(self):
        """A distribution of a ``histfactory`` function's yields is no pyhf channel.

        HS3 v0.3 lets any distribution depend on the function; pyhf holds only
        the Poisson model of ``histfactory_dist``.
        """
        hs3 = hs3_of(make_spec([NORMSYS]))
        hs3["functions"] = [{**dist(hs3), "name": "pred_SR", "type": "histfactory"}]
        hs3["distributions"].append(
            {"name": "pois_SR", "type": "poisson_dist", "x": "n_SR", "mean": "pred_SR"}
        )
        hs3["likelihoods"][0]["distributions"] = ["pois_SR"]
        hs3["likelihoods"][0]["data"] = [53.0]
        with pytest.raises(
            ValueError,
            match=r"'pois_SR' is a poisson_dist; pyhf expresses only histfactory_dist",
        ):
            convert(hs3)

    def test_unbinned_data_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["data"][0] = {
            "name": "obsData_SR",
            "type": "unbinned",
            "axes": [{"name": "obs_x_SR", "min": 0.0, "max": 2.0}],
            "entries": [[0.5]],
        }
        with pytest.raises(ValueError, match=r"'obsData_SR' is unbinned"):
            convert(hs3)

    def test_pure_model_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["likelihoods"][0]["data"] = None
        with pytest.raises(ValueError, match=r"'.*' is a pure model"):
            convert(hs3)

    def test_pure_model_beside_a_likelihood_with_data_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["likelihoods"].append(
            {**hs3["likelihoods"][0], "name": "pure", "data": None}
        )
        with pytest.raises(ValueError, match=r"pair the channels with different data"):
            convert(hs3)

    def test_data_with_another_bin_count_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["data"][0]["axes"][0].update(max=3.0, nbins=3)
        hs3["data"][0]["contents"] = [53.0, 65.0, 1.0]
        with pytest.raises(ValueError, match=r"'obsData_SR' has 3 bins"):
            convert(hs3)

    def test_parameter_that_is_a_function_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["functions"] = [
            {"name": "mu", "type": "product", "factors": ["mu_a", "mu_b"]}
        ]
        # A domain axis would list 'mu' as a parameter, a second definition of
        # the function's name in the global namespace.
        for domain in hs3["domains"]:
            domain["axes"] = [a for a in domain["axes"] if a["name"] != "mu"]
        with pytest.raises(ValueError, match=r"'mu' is a function"):
            convert(hs3, poi="mu_a")


class TestSelection:
    def two_likelihoods(self) -> dict[str, Any]:
        hs3 = hs3_of(make_spec())
        hs3["data"].append(
            {**hs3["data"][0], "name": "asimov_SR", "contents": [55.0, 70.0]}
        )
        hs3["likelihoods"].append(
            {**hs3["likelihoods"][0], "name": "asimov", "data": ["asimov_SR"]}
        )
        hs3["analyses"].append(
            {**hs3["analyses"][0], "name": "asimov_fit", "likelihood": "asimov"}
        )
        return hs3

    def test_ambiguous_likelihoods_raise(self):
        with pytest.raises(ValueError, match=r"choose one with likelihood="):
            convert(self.two_likelihoods())

    @pytest.mark.parametrize("likelihood", ["asimov", 1])
    def test_likelihood_by_name_or_index(self, likelihood):
        result = convert(self.two_likelihoods(), likelihood=likelihood)
        assert result["observations"] == [{"name": "SR", "data": [55.0, 70.0]}]
        assert [m["name"] for m in result["measurements"]] == ["asimov_fit"]

    @pytest.mark.parametrize("likelihood", ["nope", 2])
    def test_unknown_likelihood_raises(self, likelihood):
        with pytest.raises(ValueError, match=r"no likelihood"):
            convert(self.two_likelihoods(), likelihood=likelihood)

    def test_likelihoods_with_the_same_data_give_one_measurement_each(self):
        spec = make_spec()
        spec["measurements"].append(
            {
                "name": "other",
                "config": {
                    "poi": "mu",
                    "parameters": [{"name": "mu", "bounds": [[0.0, 5.0]]}],
                },
            }
        )
        result = convert(hs3_of(spec))
        assert result["measurements"] == [
            {"name": "meas", "config": {"poi": "mu", "parameters": []}},
            {
                "name": "other",
                "config": {
                    "poi": "mu",
                    "parameters": [{"name": "mu", "bounds": [[0.0, 5.0]]}],
                },
            },
        ]

    def test_workspace_without_likelihood_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["likelihoods"] = []
        hs3["analyses"] = []
        with pytest.raises(ValueError, match=r"no likelihood to convert"):
            convert(hs3)

    def test_likelihood_without_analysis_raises(self):
        hs3 = hs3_of(make_spec())
        hs3["analyses"] = []
        with pytest.raises(ValueError, match=r"no analysis"):
            convert(hs3)

    def test_several_pois_raise(self):
        hs3 = hs3_of(make_spec([NORMSYS]))
        hs3["analyses"][0]["parameters_of_interest"] = ["mu", "bkg_norm"]
        with pytest.raises(ValueError, match=r"choose one with poi="):
            convert(hs3)

    def test_poi_chooses_among_several(self):
        hs3 = hs3_of(make_spec([NORMSYS]))
        hs3["analyses"][0]["parameters_of_interest"] = ["mu", "bkg_norm"]
        assert config(convert(hs3, poi="bkg_norm"))["poi"] == "bkg_norm"

    def test_poi_not_listed_raises(self):
        with pytest.raises(ValueError, match=r"'nope' is not"):
            convert(hs3_of(make_spec()), poi="nope")

    def test_poi_given_when_none_listed(self):
        hs3 = hs3_of(make_spec())
        del hs3["analyses"][0]["parameters_of_interest"]
        assert config(convert(hs3, poi="mu"))["poi"] == "mu"
        with pytest.raises(ValueError, match=r"no parameters of interest"):
            convert(hs3)


class TestMeasurementConfig:
    def test_values_differing_from_pyhf_defaults_are_written(self):
        parameters = [
            {"name": "bkg_norm", "inits": [0.5], "fixed": True},
            {"name": "mu", "bounds": [[-1.0, 5.0]]},
            {"name": "sf", "inits": [1.2, 1.0], "bounds": [[0.0, 10.0], [0.0, 2.0]]},
        ]
        spec = make_spec([NORMSYS, SHAPEFACTOR], parameters=parameters)
        assert config(convert(hs3_of(spec)))["parameters"] == parameters

    def test_per_bin_fixed(self):
        parameters = [{"name": "sf", "fixed": True}]
        spec = make_spec([SHAPEFACTOR], parameters=parameters)
        assert config(convert(hs3_of(spec)))["parameters"] == parameters

    def test_per_bin_partly_fixed_raises(self):
        hs3 = hs3_of(make_spec([SHAPEFACTOR]))
        point(hs3, "sf_bin_0")["const"] = True
        with pytest.raises(ValueError, match=r"'sf', but only some"):
            convert(hs3)

    def test_bins_pyhf_fixes_itself_are_not_fixed(self):
        zero = {"name": "bkg_unc", "type": "shapesys", "data": [5.0, 0.0]}
        hs3 = hs3_of(make_spec([zero]))
        assert point(hs3, "bkg_unc_bin_1")["const"] is True
        assert config(convert(hs3))["parameters"] == []

    def test_missing_values_take_pyhf_defaults(self):
        hs3 = hs3_of(make_spec([NORMSYS]))
        observations_to_fixed_axes(hs3)
        hs3["parameter_points"][0]["parameters"] = []
        hs3["domains"][0]["axes"] = [
            a for a in hs3["domains"][0]["axes"] if a["name"] != "bkg_norm"
        ]
        assert config(convert(hs3))["parameters"] == []

    def test_analysis_without_init_takes_pyhf_defaults(self, caplog):
        hs3 = hs3_of(make_spec([NORMSYS], parameters=[{"name": "mu", "inits": [2.0]}]))
        # Without the parameter point, the observed values come from the domain.
        observations_to_fixed_axes(hs3)
        del hs3["analyses"][0]["init"]
        with caplog.at_level(logging.WARNING, logger="pyhs3.hifa"):
            assert config(convert(hs3))["parameters"] == []
        assert caplog.text == ""


class TestParameterSet:
    """The parameter point that gives initial values and const flags."""

    @staticmethod
    def root_like() -> dict[str, Any]:
        """An analysis with no init, as ROOT exports it.

        ``bkg_norm`` is in no domain and const only in parameter points
        ``held`` (at 0.5) and ``held_too`` (at 0.2), as ROOT holds ``Lumi``.
        """
        hs3 = hs3_of(make_spec([NORMSYS]))
        del hs3["analyses"][0]["init"]
        hs3["domains"][0]["axes"] = [axis(hs3, "mu")]
        free = hs3["parameter_points"][0]
        held = copy.deepcopy(free)
        held_too = copy.deepcopy(free)
        free["name"] = "free"
        held["name"] = "held"
        held_too["name"] = "held_too"
        for pset, value in ((held, 0.5), (held_too, 0.2)):
            entry = next(p for p in pset["parameters"] if p["name"] == "bkg_norm")
            entry.update(value=value, const=True)
        hs3["parameter_points"] = [free, held, held_too]
        return hs3

    def test_no_init_falls_back_to_the_first_const_set(self, caplog):
        with caplog.at_level(logging.WARNING, logger="pyhs3.hifa"):
            result = convert(self.root_like())
        assert config(result)["parameters"] == [
            {"name": "bkg_norm", "inits": [0.5], "fixed": True}
        ]
        assert "'held'" in caplog.text
        assert "parameter_set=" in caplog.text

    def test_parameter_set_overrides(self, caplog):
        with caplog.at_level(logging.WARNING, logger="pyhs3.hifa"):
            result = convert(self.root_like(), parameter_set="held_too")
        assert config(result)["parameters"] == [
            {"name": "bkg_norm", "inits": [0.2], "fixed": True}
        ]
        assert caplog.text == ""

    def test_parameter_set_overrides_init(self):
        hs3 = self.root_like()
        hs3["analyses"][0]["init"] = "held"
        result = convert(hs3, parameter_set="held_too")
        assert config(result)["parameters"] == [
            {"name": "bkg_norm", "inits": [0.2], "fixed": True}
        ]

    def test_no_const_set_raises(self):
        hs3 = self.root_like()
        hs3["parameter_points"] = hs3["parameter_points"][:1]
        with pytest.raises(ValueError, match=r"HS3 section 2.7.*parameter_set="):
            convert(hs3)

    def test_unknown_parameter_set_raises(self):
        with pytest.raises(ValueError, match=r"parameter_set='nope'"):
            convert(self.root_like(), parameter_set="nope")

    def test_categorical_value_raises(self):
        # No analysis uses the point ``categorical`` as init, so loading does
        # not check its string value against a categorical axis.
        hs3 = hs3_of(make_spec())
        categorical = copy.deepcopy(hs3["parameter_points"][0])
        categorical["name"] = "categorical"
        next(p for p in categorical["parameters"] if p["name"] == "mu")["value"] = "SR"
        hs3["parameter_points"].append(categorical)
        with pytest.raises(
            ValueError,
            match=r"'mu'.*categorical value 'SR'.*pyhf has no categorical parameters",
        ):
            convert(hs3, parameter_set="categorical")

    def test_bounds_of_a_parameter_in_several_domains(self):
        hs3 = hs3_of(make_spec())
        axis(hs3, "mu")["max"] = 3.0
        hs3["domains"].append(
            {
                "name": "again",
                "type": "product_domain",
                "axes": [{"name": "mu", "min": 0.0, "max": 3.0}],
            }
        )
        hs3["analyses"][0]["domains"].append("again")
        assert config(convert(hs3))["parameters"] == [
            {"name": "mu", "bounds": [[0.0, 3.0]]}
        ]

    def test_domains_giving_a_parameter_different_axes_raise(self):
        hs3 = hs3_of(make_spec())
        hs3["domains"].append(
            {
                "name": "narrow",
                "type": "product_domain",
                "axes": [{"name": "mu", "min": -1.0, "max": 3.0}],
            }
        )
        hs3["analyses"][0]["domains"].append("narrow")
        with pytest.raises(
            WorkspaceValidationError, match=r"parameter 'mu' different axes"
        ):
            convert(hs3)

    def test_open_bound_raises(self):
        hs3 = hs3_of(make_spec())
        del axis(hs3, "mu")["max"]
        with pytest.raises(ValueError, match=r"finite bounds for 'mu'"):
            convert(hs3)

    def test_open_bound_of_a_parameter_outside_the_model_is_ignored(self):
        hs3 = hs3_of(make_spec())
        hs3["domains"][0]["axes"].append({"name": "unused", "min": 0.0})
        assert config(convert(hs3))["parameters"] == []


class TestModifierSettings:
    def test_defaults(self):
        ws = Workspace(**hs3_of(make_spec()))
        assert hifa_modifier_settings(ws) == {
            "normsys": {"interpcode": "code4"},
            "histosys": {"interpcode": "code4p"},
        }

    def test_codes_from_the_workspace(self):
        settings = {
            "normsys": {"interpcode": "code1"},
            "histosys": {"interpcode": "code0"},
        }
        ws = from_hifa(make_spec([NORMSYS, HISTOSYS]), modifier_settings=settings)
        assert hifa_modifier_settings(ws) == settings

    def test_mixed_codes_raise(self):
        spec = make_spec([NORMSYS])
        add_channel(spec, "CR", 2, NORMSYS)
        hs3 = hs3_of(spec)
        sample(hs3, "background", "model_CR")["modifiers"][0]["interpolation"] = {
            "type": "mult",
            "in": "exp",
            "out": None,
        }
        with pytest.raises(ValueError, match=r"normsys .* \['code1', 'code4'\]"):
            hifa_modifier_settings(Workspace(**copy.deepcopy(hs3)))
        with pytest.raises(ValueError, match=r"normsys .* \['code1', 'code4'\]"):
            convert(hs3)

    def test_likelihood_restricts_the_channels(self):
        spec = make_spec([NORMSYS])
        add_channel(spec, "CR", 2, NORMSYS)
        hs3 = hs3_of(spec)
        sample(hs3, "background", "model_CR")["modifiers"][0]["interpolation"] = {
            "type": "mult",
            "in": "exp",
            "out": None,
        }
        hs3["likelihoods"].append(
            {
                "name": "SR_only",
                "distributions": ["model_SR"],
                "data": ["obsData_SR"],
                "aux_distributions": ["bkg_norm_constraint"],
            }
        )
        ws = Workspace(**hs3)
        assert hifa_modifier_settings(ws, likelihood="SR_only")["normsys"] == {
            "interpcode": "code4"
        }

    def test_channel_default_interpolation_gives_the_code(self):
        """A modifier without its own interpolation takes its channel's default."""
        hs3 = hs3_of(make_spec([NORMSYS]))
        del sample(hs3, "background")["modifiers"][0]["interpolation"]
        dist(hs3, "model_SR")["default_interpolation"] = {
            "type": "mult",
            "in": "exp",
            "out": None,
        }
        assert hifa_modifier_settings(Workspace(**hs3))["normsys"] == {
            "interpcode": "code1"
        }

    @pytest.mark.parametrize(
        ("modifier", "interpolation"),
        [
            pytest.param(
                NORMSYS, {"type": "add", "in": "poly1", "out": None}, id="normsys-code0"
            ),
            pytest.param(
                NORMSYS, {"type": "mult", "in": "exp", "out": "exp"}, id="mult-exp-exp"
            ),
            pytest.param(
                HISTOSYS,
                {"type": "add", "in": "poly1", "out": "poly1"},
                id="add-poly1-poly1",
            ),
            # pyhf's histosys is additive only: no code gives a multiplicative one.
            pytest.param(
                HISTOSYS,
                {"type": "mult", "in": "poly6", "out": "exp"},
                id="histosys-mult",
            ),
        ],
    )
    def test_interpolation_without_pyhf_code_raises(self, modifier, interpolation):
        """A descriptor that no pyhf code of the modifier type gives cannot convert."""
        hs3 = hs3_of(make_spec([modifier]))
        sample(hs3, "background", "model_SR")["modifiers"][0]["interpolation"] = (
            interpolation
        )
        with pytest.raises(
            ValueError, match=f"no pyhf {modifier['type']} interpolation code"
        ):
            hifa_modifier_settings(Workspace(**hs3))

    def test_histosys_code2_warns(self, caplog):
        settings = {"histosys": {"interpcode": "code2"}}
        ws = from_hifa(make_spec([HISTOSYS]), modifier_settings=settings)
        with caplog.at_level(logging.WARNING, logger="pyhs3.hifa"):
            assert hifa_modifier_settings(ws)["histosys"] == {"interpcode": "code2"}
        assert "code2" in caplog.text


class TestDroppedContent:
    def dropped(self, hs3: dict[str, Any], caplog: pytest.LogCaptureFixture) -> str:
        with caplog.at_level(logging.DEBUG, logger="pyhs3.hifa"):
            convert(hs3)
        return caplog.text

    def test_binning(self, caplog):
        assert "binning of channel 'SR'" in self.dropped(hs3_of(make_spec()), caplog)

    def test_metadata_and_misc(self, caplog):
        hs3 = hs3_of(make_spec())
        hs3["misc"] = {"note": "x"}
        text = self.dropped(hs3, caplog)
        assert "metadata" in text
        assert "misc" in text

    def test_errors_without_staterror(self, caplog):
        hs3 = hs3_of(make_spec())
        sample(hs3, "background")["data"]["errors"] = [1.0, 2.0]
        assert "errors of sample 'background'" in self.dropped(hs3, caplog)

    def test_other_parameter_points(self, caplog):
        hs3 = hs3_of(make_spec())
        hs3["parameter_points"].append({"name": "extra", "parameters": []})
        assert "parameter points ['extra']" in self.dropped(hs3, caplog)

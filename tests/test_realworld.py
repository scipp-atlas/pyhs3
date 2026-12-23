from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
from skhep_testdata import data_path as skhep_testdata_path

import pyhs3 as hs3


@pytest.fixture
def ws_json():
    """Load issue41_diHiggs_workspace.json file and return parsed JSON content.

    This workspace is from Alex Wang for the diHiggs gamgam bb analysis,
    related to GitHub issue #41.
    """
    fpath = Path(skhep_testdata_path("test_hs3_unbinned_pyhs3_validation_issue41.json"))
    return json.loads(fpath.read_text(encoding="utf-8"))


@pytest.fixture
def ws_workspace(ws_json):
    """Create workspace from WS.json content."""
    return hs3.Workspace(**ws_json)


def test_workspace_loading(ws_workspace):
    """Test loading workspace from WS.json."""
    assert ws_workspace is not None


class TestDiHiggsIssue41Workspace:
    """Test DiHiggs issue #41 workspace with expected NLL values."""

    def test_workspace_loads_successfully(self, ws_workspace):
        """Test that the workspace loads without errors."""
        assert ws_workspace is not None
        assert len(ws_workspace.distributions) > 0

    def test_workspace_has_expected_distributions(self, ws_workspace):
        """Test that workspace contains the expected distribution types."""
        # Check that we have the distributions we expect
        dist_types = set()
        for dist in ws_workspace.distributions:
            dist_types.add(type(dist).__name__)

        # Should have various distribution types
        assert len(dist_types) > 0

    def test_workspace_parameter_structure(self, ws_workspace):
        """Test that workspace has expected parameter structure."""
        assert len(ws_workspace.parameter_points) > 0
        assert len(ws_workspace.domains) > 0

        # Check that we have default collections
        param_names = [p.name for p in ws_workspace.parameter_points]
        domain_names = [d.name for d in ws_workspace.domains]

        # Should have at least default values
        assert len(param_names) > 0
        assert len(domain_names) > 0

    @pytest.mark.slow
    def test_workspace_model_creation(self, ws_workspace):
        """Test that we can create a model from the workspace."""
        # This tests basic model creation without full evaluation
        param_collection = ws_workspace.parameter_points[0]
        domain_collection = ws_workspace.domains[0]

        # Should be able to create model without errors
        model = ws_workspace.model(
            parameter_set=param_collection.name, domain=domain_collection.name
        )
        assert model is not None


# ROOT 6.42.02 reference NLLs of the analysis ModelConfig_combData of this
# workspace (scikit-hep-testdata 0.7.0), evaluated without fitting. ROOT read
# the file with RooJSONFactoryWSTool::importJSON and evaluated
# CombinedPdf.createNLL(combData, Offset("none"), EvalBackend("cpu")).getVal().
# CombinedPdf already holds the 148 Gaussian constraint terms the likelihood
# lists in aux_distributions. Each point starts from the parameter point
# default_values and changes only the parameters named in _root_point.
ROOT_NLL = {
    "default": 2115.1959101441757,
    "mu_HH_0": 2115.5907583268113,
    "mu_HH_2": 2115.611945313797,
    "constrained_shift": 2133.348193975899,
    "unconstrained_shift": 2118.0901201347087,
}
ANALYSIS = "ModelConfig_combData"


def _root_point(label, spec):
    """The parameters changed from default_values at the ROOT point ``label``."""
    if label == "default":
        return {}
    if label in {"mu_HH_0", "mu_HH_2"}:
        return {"mu_HH": float(label[-1])}
    analysis = next(a for a in spec["analyses"] if a["name"] == ANALYSIS)
    likelihood = next(
        lk for lk in spec["likelihoods"] if lk["name"] == analysis["likelihood"]
    )
    dists = {d["name"]: d for d in spec["distributions"]}
    constrained = sorted(dists[a]["x"] for a in likelihood["aux_distributions"])
    if label == "constrained_shift":
        # Every constrained nuisance parameter, sorted by name, at +-0.5 in turn.
        return {name: 0.5 * (-1) ** i for i, name in enumerate(constrained)}
    # The unconstrained nuisance parameters: the background yields nbkg_* up
    # by 10%, the background shapes BKG_p0_* up by 1%.
    (nuisance_domain,) = [
        d for d in spec["domains"] if d["name"] == f"{ANALYSIS}_nuisance_parameters"
    ]
    defaults = {
        p["name"]: p["value"]
        for p in next(
            pp for pp in spec["parameter_points"] if pp["name"] == "default_values"
        )["parameters"]
    }
    return {
        axis["name"]: defaults[axis["name"]]
        * (1.1 if axis["name"].startswith("nbkg_") else 1.01)
        for axis in nuisance_domain["axes"]
        if axis["name"] not in constrained
    }


@pytest.fixture(scope="module")
def bbyy_nll():
    """The NLL of ModelConfig_combData, with mu_HH free, and the spec it came from.

    ``mu_HH`` is const in ``default_values``; freeing it lets one compiled
    NLL cover the points that move it. The value at a point does not depend
    on which parameters are free.
    """
    fpath = Path(skhep_testdata_path("test_hs3_unbinned_pyhs3_validation_issue41.json"))
    spec = json.loads(fpath.read_text(encoding="utf-8"))
    free = copy.deepcopy(spec)
    default_values = next(
        pp for pp in free["parameter_points"] if pp["name"] == "default_values"
    )
    for parameter in default_values["parameters"]:
        if parameter["name"] == "mu_HH":
            parameter["const"] = False
    model = hs3.Workspace(**free).model(
        ANALYSIS, parameter_set="default_values", progress=False
    )
    return model.compile_nll(gradient=False), spec


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:.*has per-event weights:UserWarning")
@pytest.mark.parametrize("label", [k for k in ROOT_NLL if k != "default"])
def test_nll_differences_match_root(bbyy_nll, label):
    """pyhs3's NLL changes from default_values as ROOT 6.42.02's does.

    The absolute values differ by a constant, about 1694.27 at every point,
    which the test removes by comparing differences from default_values.
    It is sum(w) * log(14) to within 1e-4, sum(w) = 642 the summed event
    weights of combData:
    ROOT's RooSimultaneous normalizes over its 14-state channel index as one
    more observable, and pyhs3 composes the channels as a union (HS3 v0.3,
    Composition of factors,
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md).
    Both include the Gaussian normalization of the 148 constraint terms.
    """
    nll, spec = bbyy_nll
    names = list(nll.parameter_names)

    def value(overrides):
        x = nll.initial.copy()
        for name, val in overrides.items():
            x[names.index(name)] = val
        return nll.value(x)

    pyhs3_diff = value(_root_point(label, spec)) - value({})
    root_diff = ROOT_NLL[label] - ROOT_NLL["default"]
    assert pyhs3_diff == pytest.approx(root_diff, abs=1e-6)


# A two-channel HistFactory model built and exported to HS3 v0.3 by ROOT
# 6.42.02, with ROOT's NLLs at a few points; make_root_histfactory_export.py
# in the same directory regenerates both files.
ROOT_HISTFACTORY = Path(__file__).parent / "test_histfactory"
ROOT_HISTFACTORY_NLL = json.loads(
    (ROOT_HISTFACTORY / "root_histfactory_nll.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def root_histfactory():
    """The NLL of ROOT's HistFactory export on obsData, and the spec it came from.

    The model is built from the likelihood ModelConfig_obsData_likelihood
    rather than the analysis ModelConfig_obsData: ROOT lists the staterror
    constants (gamma_stat_*_tau, gamma_stat_*_sigma) only as fixed axes of
    default_domain, which the analysis does not reference, so the analysis
    violates HS3 v0.3 section 2.7 and pyhs3 rejects it
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.7_analyses.md).
    """
    spec = json.loads(
        (ROOT_HISTFACTORY / "root_histfactory_hs3.json").read_text(encoding="utf-8")
    )
    model = hs3.Workspace(**spec).model(
        likelihood="ModelConfig_obsData_likelihood",
        domain="default_domain",
        parameter_set="default_values",
        progress=False,
    )
    return model.compile_nll(gradient=False), spec


def _root_histfactory_value(nll, label):
    """pyhs3's NLL at the ROOT point ``label``."""
    names = list(nll.parameter_names)
    x = nll.initial.copy()
    for name, val in ROOT_HISTFACTORY_NLL["points"][label]["overrides"].items():
        x[names.index(name)] = val
    return nll.value(x)


@pytest.mark.parametrize(
    "label", [k for k in ROOT_HISTFACTORY_NLL["points"] if k != "initial"]
)
def test_root_histfactory_nll_differences_match_root(root_histfactory, label):
    """pyhs3's NLL changes from the initial point as ROOT 6.42.02's does.

    Each point moves the POI, a constrained nuisance parameter, a Poisson or a
    Gauss staterror gamma, or a shapefactor gamma with the lumi parameter.
    """
    nll, _ = root_histfactory
    points = ROOT_HISTFACTORY_NLL["points"]
    pyhs3_diff = _root_histfactory_value(nll, label) - _root_histfactory_value(
        nll, "initial"
    )
    root_diff = points[label]["nll"] - points["initial"]["nll"]
    assert pyhs3_diff == pytest.approx(root_diff, abs=1e-6)


def test_root_histfactory_nll_offset_is_channel_index_normalization(
    root_histfactory,
):
    """ROOT's NLL exceeds pyhs3's by sum(w) * log(2) at the initial point.

    ROOT's RooSimultaneous normalizes over its 2-state channel index as one
    more observable, adding log(2) per unit of event weight; pyhs3 composes
    the channels as a union (HS3 v0.3, Composition of factors,
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md).
    sum(w) is the summed bin contents of obsData's two channels.
    """
    nll, spec = root_histfactory
    data = {d["name"]: d for d in spec["data"]}
    channels = data["obsData"]["components"]
    sum_w = sum(sum(data[c["dataset"]]["contents"]) for c in channels)
    offset = ROOT_HISTFACTORY_NLL["points"]["initial"]["nll"] - float(
        _root_histfactory_value(nll, "initial")
    )
    assert offset == pytest.approx(sum_w * math.log(len(channels)), abs=1e-6)

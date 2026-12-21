"""
End-to-end: the diHiggs bbyy workspace built through its combined_dist.

The likelihoods of this ROOT export pair the ``combined_dist`` ``CombinedPdf``
with ``combined`` data sets such as ``combData`` (HS3 v0.3, section 2.1.2,
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md).
The model built from them must be the one built from the same likelihood
listing the 14 channels with their sub-data sets directly.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pytensor.graph.basic import equal_computations
from pytensor.graph.traversal import explicit_graph_inputs
from skhep_testdata import data_path as skhep_testdata_path

import pyhs3 as hs3

pytestmark = [
    pytest.mark.slow,
    # The data sets of the channels carry per-event weights, which the model
    # bakes in with a warning.
    pytest.mark.filterwarnings("ignore:.*has per-event weights:UserWarning"),
]

ANALYSIS = "ModelConfig_combData"


@pytest.fixture(scope="module")
def ws_json():
    """The bbyy workspace of GitHub issue #41, as parsed JSON."""
    fpath = Path(skhep_testdata_path("test_hs3_unbinned_pyhs3_validation_issue41.json"))
    return json.loads(fpath.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def flattened_json(ws_json):
    """The same workspace, its likelihood listing each channel with its sub-data set."""
    spec = copy.deepcopy(ws_json)
    analysis = next(a for a in spec["analyses"] if a["name"] == ANALYSIS)
    likelihood = next(
        lk for lk in spec["likelihoods"] if lk["name"] == analysis["likelihood"]
    )
    (combined_name,) = likelihood["distributions"]
    (data_name,) = likelihood["data"]
    combined = next(d for d in spec["distributions"] if d["name"] == combined_name)
    data = next(d for d in spec["data"] if d["name"] == data_name)
    by_key = {tuple(c["key"]): c["dist"] for c in combined["components"]}
    likelihood["distributions"] = [by_key[tuple(c["key"])] for c in data["components"]]
    likelihood["data"] = [c["dataset"] for c in data["components"]]
    return spec


@pytest.fixture(scope="module")
def models(ws_json, flattened_json):
    """The models of the workspace and of its flattened copy."""
    native = hs3.Workspace(**ws_json).model(
        ANALYSIS, parameter_set="default_values", progress=False
    )
    flattened = hs3.Workspace(**flattened_json).model(
        ANALYSIS, parameter_set="default_values", progress=False
    )
    return native, flattened


class TestDiHiggsIssue41CombinedPdf:
    """The bbyy likelihood through ``CombinedPdf`` and ``combData``."""

    def test_combined_likelihood_has_the_free_parameters_of_its_channels(self, models):
        native, flattened = models
        assert len(flattened.free_params) == 169
        assert set(native.free_params) == set(flattened.free_params)
        assert set(native.data) == set(flattened.data)

    def test_combined_log_prob_is_the_graph_of_its_channels(self, models):
        """Built, not compiled: the two log_prob graphs have the same operations and inputs."""
        native, flattened = models
        xs = {v.name: v for v in explicit_graph_inputs([native.log_prob])}
        ys = {v.name: v for v in explicit_graph_inputs([flattened.log_prob])}
        assert set(xs) == set(ys)
        names = sorted(xs)
        assert equal_computations(
            [native.log_prob],
            [flattened.log_prob],
            [xs[name] for name in names],
            [ys[name] for name in names],
        )

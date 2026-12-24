"""Smoke tests of the HistFactory benchmark harness in ``benchmarks/histfactory.py``.

The harness is a script outside the package, so it is loaded from its path.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import pyhs3

HARNESS_PATH = Path(__file__).parents[1] / "benchmarks" / "histfactory.py"


def _load_harness():
    spec = importlib.util.spec_from_file_location(
        "benchmarks_histfactory", HARNESS_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve their annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


harness = _load_harness()

# 2 channels x 3 bins x 2 samples; every modifier type present.
TINY = {
    "channels": 2,
    "bins": 3,
    "samples": 2,
    "normfactors": 2,
    "normsys": 2,
    "histosys": 1,
    "staterror": True,
    "shapesys": 1,
}


@pytest.fixture(scope="module")
def tiny_spec():
    return harness.synthetic_spec(harness.SyntheticConfig(**TINY, seed=1))


@pytest.fixture(scope="module")
def tiny_workspace(tiny_spec):
    return pyhs3.from_hifa(tiny_spec)


class TestSyntheticWorkspace:
    """The seeded N channels x B bins x S samples generator."""

    def test_same_seed_gives_same_workspace(self, tiny_spec):
        again = harness.synthetic_spec(harness.SyntheticConfig(**TINY, seed=1))
        assert again == tiny_spec

    def test_different_seed_gives_different_contents(self, tiny_spec):
        other = harness.synthetic_spec(harness.SyntheticConfig(**TINY, seed=2))
        assert other != tiny_spec

    def test_shape_and_modifier_entries(self, tiny_spec, tiny_workspace):
        channels = tiny_spec["channels"]
        assert len(channels) == 2
        for channel in channels:
            assert len(channel["samples"]) == 2
            for sample in channel["samples"]:
                assert len(sample["data"]) == 3
        counts = harness.modifier_entries(tiny_workspace)
        # normsys and histosys act on every sample of every channel; one
        # staterror per sample; shapesys (an HS3 shapefactor with a Poisson
        # constraint) on one sample per channel; each normfactor on one
        # sample per channel.
        assert counts == {
            "histosys": 1 * 2 * 2,
            "normfactor": 2 * 2,
            "normsys": 2 * 2 * 2,
            "shapefactor": 1 * 2,
            "staterror": 2 * 2,
        }

    def test_workspace_loads_and_nll_is_finite(self, tiny_workspace):
        model = tiny_workspace.model(harness.ANALYSIS, progress=False)
        nll = model.compile_nll()
        value, grad = nll.value_and_grad(nll.initial)
        assert math.isfinite(value)
        assert np.all(np.isfinite(grad))
        assert nll.parameters_of_interest == ("mu",)

    def test_written_json_round_trips(self, tiny_workspace, tmp_path):
        path = tmp_path / "ws.json"
        harness.write_workspace(tiny_workspace, path)
        loaded = pyhs3.Workspace.load(path)
        assert loaded.model_dump(mode="json") == tiny_workspace.model_dump(mode="json")


class TestMeasure:
    """One measurement of build, compile and evaluation cost."""

    @pytest.fixture(scope="class")
    def result(self, tiny_workspace):
        return harness.measure(tiny_workspace, harness.ANALYSIS, repeats=3)

    def test_phases_are_timed(self, result):
        for key in (
            "build_s",
            "log_prob_s",
            "compile_s",
            "rewrite_s",
            "link_s",
            "value_ms",
            "value_and_grad_ms",
        ):
            assert result[key] > 0, key

    def test_graph_is_counted(self, result):
        assert result["nodes"] > 0
        assert sum(result["nodes_by_op"].values()) == result["nodes"]
        assert result["compiled_nodes"] > 0
        assert result["free_parameters"] > 0

    def test_nll_is_finite(self, result):
        assert math.isfinite(result["nll_at_initial"])

    def test_peak_rss_is_recorded(self, result):
        assert result["peak_rss_mib"] > 0

    def test_result_is_json_serialisable(self, result):
        assert json.loads(json.dumps(result)) == result


class TestLikelihoodTarget:
    """Measuring a likelihood instead of an analysis.

    ROOT exports often break the HS3 section 2.7 rule for their analyses, so
    the harness must be able to build from the likelihood alone.
    """

    def test_measure_a_likelihood(self, tiny_workspace):
        likelihood = tiny_workspace.analyses[harness.ANALYSIS].likelihood.name
        result = harness.measure(tiny_workspace, likelihood=likelihood, repeats=3)
        assert result["analysis"] is None
        assert result["likelihood"] == likelihood
        assert math.isfinite(result["nll_at_initial"])

    def test_cli_forwards_likelihood_and_domain(self, tmp_path):
        parser_args = [
            str(tmp_path / "ws.json"),
            "--likelihood",
            "L",
            "--domain",
            "D",
            "--parameter-set",
            "P",
        ]
        args = harness.parse_args(["measure", *parser_args])
        assert harness._measure_flags(args) == [
            str(tmp_path / "ws.json"),
            "--repeats",
            "20",
            "--likelihood",
            "L",
            "--domain",
            "D",
            "--parameter-set",
            "P",
        ]


class TestCompileOptions:
    """Backend, linker and fusion choices, to tell compile costs apart.

    The default C linker builds one C module per distinct op; the ``c``
    linker builds one module for the whole function; JAX hands the whole
    graph to XLA.
    """

    @pytest.fixture(scope="class")
    def default(self, tiny_workspace):
        return harness.measure(tiny_workspace, harness.ANALYSIS, repeats=3)

    def test_defaults_are_recorded(self, default):
        assert default["backend"] == "c"
        assert default["linker"] == "cvm"
        assert default["fuse"] is False

    def test_first_call_is_timed(self, default):
        assert default["first_value_and_grad_s"] > 0

    @pytest.mark.parametrize(
        "options", [{"linker": "c"}, {"fuse": True}, {"linker": "c", "fuse": True}]
    )
    def test_c_options_give_the_same_nll(self, tiny_workspace, default, options):
        result = harness.measure(tiny_workspace, harness.ANALYSIS, repeats=3, **options)
        for key, value in options.items():
            assert result[key] == value
        assert result["nll_at_initial"] == pytest.approx(
            default["nll_at_initial"], rel=1e-12
        )
        assert result["compiled_nodes"] > 0

    def test_jax_backend_gives_the_same_nll(self, tiny_workspace, default):
        pytest.importorskip("jax")
        result = harness.measure(
            tiny_workspace, harness.ANALYSIS, repeats=3, backend="jax"
        )
        assert result["backend"] == "jax"
        assert result["nll_at_initial"] == pytest.approx(
            default["nll_at_initial"], rel=1e-10
        )
        assert result["first_value_and_grad_s"] > 0

    @pytest.mark.parametrize("options", [{"linker": "c"}, {"fuse": True}])
    def test_c_options_are_refused_with_jax(self, tiny_workspace, options):
        with pytest.raises(ValueError, match="C backend"):
            harness.measure(tiny_workspace, harness.ANALYSIS, backend="jax", **options)

    def test_cli_forwards_compile_options(self, tmp_path):
        args = harness.parse_args(
            [
                "run",
                str(tmp_path / "ws.json"),
                "--backend",
                "c",
                "--linker",
                "c",
                "--fuse",
                "--compiledir",
                str(tmp_path / "cdir"),
            ]
        )
        assert args.compiledir == tmp_path / "cdir"
        assert harness._measure_flags(args) == [
            str(tmp_path / "ws.json"),
            "--repeats",
            "20",
            "--backend",
            "c",
            "--linker",
            "c",
            "--fuse",
        ]

    def test_run_keeps_a_given_compiledir(self, tiny_workspace, tmp_path):
        path = tmp_path / "ws.json"
        harness.write_workspace(tiny_workspace, path)
        compiledir = tmp_path / "cdir"
        result = harness.run_isolated(
            [str(path), "--analysis", harness.ANALYSIS, "--repeats", "1"],
            tmp_path / "out.json",
            max_rss_gib=4,
            timeout_min=10,
            compiledir=compiledir,
        )
        assert result["terminated"] is None
        assert result["compiledir"] == str(compiledir)
        assert any(compiledir.iterdir())


class TestCompare:
    """Ratios between two result files."""

    def test_ratios_of_shared_numeric_fields(self):
        before = {"build_s": 2.0, "nodes": 100, "nodes_by_op": {"Add": 3}, "x": "a"}
        after = {"build_s": 1.0, "nodes": 50, "only_after": 1.0}
        rows = harness.compare(before, after)
        assert rows == [("build_s", 2.0, 1.0, 0.5), ("nodes", 100, 50, 0.5)]

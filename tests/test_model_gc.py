"""The cyclic garbage collector runs less often while a Model builds its graph.

Building and compiling a graph allocates many PyTensor objects that stay
alive, so at CPython's default thresholds the collector scans them again and
again. A Model raises the threshold of the youngest generation while it
builds its graph, builds ``log_prob`` and compiles the negative
log-likelihood, and restores the caller's thresholds afterwards, also when
the step raises.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import patch

import pytest

import pyhs3 as hs3
from pyhs3 import model as model_module
from pyhs3.model import _GRAPH_GC_THRESHOLD, Model

DEFAULT_THRESHOLDS = (700, 10, 10)

SPEC = {
    "channels": [
        {
            "name": "SR",
            "samples": [
                {
                    "name": "signal",
                    "data": [5.0, 10.0],
                    "modifiers": [{"name": "mu", "type": "normfactor", "data": None}],
                },
                {
                    "name": "background",
                    "data": [50.0, 60.0],
                    "modifiers": [
                        {
                            "name": "bkg_norm",
                            "type": "normsys",
                            "data": {"hi": 1.1, "lo": 0.9},
                        },
                        {
                            "name": "bkg_shape",
                            "type": "histosys",
                            "data": {
                                "hi_data": [52.0, 63.0],
                                "lo_data": [48.0, 58.0],
                            },
                        },
                    ],
                },
            ],
        }
    ],
    "observations": [{"name": "SR", "data": [55.0, 70.0]}],
    "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
    "version": "1.0.0",
}


@pytest.fixture(autouse=True)
def default_gc_state() -> Iterator[None]:
    """Start each test at CPython's default thresholds, enabled, and restore after."""
    thresholds = gc.get_threshold()
    enabled = gc.isenabled()
    gc.set_threshold(*DEFAULT_THRESHOLDS)
    gc.enable()
    yield
    gc.set_threshold(*thresholds)
    if not enabled:
        gc.disable()


@pytest.fixture
def workspace() -> hs3.Workspace:
    return hs3.from_hifa(SPEC)


def _recording(
    original: Callable[..., Any], seen: list[tuple[int, int, int]]
) -> Callable[..., Any]:
    """``original``, recording the thresholds in effect each time it runs."""

    def record(*args: Any, **kwargs: Any) -> Any:
        seen.append(gc.get_threshold())
        return original(*args, **kwargs)

    return record


def _raising(*_args: Any, **_kwargs: Any) -> Any:
    msg = "build failed"
    raise RuntimeError(msg)


class TestModelBuild:
    def test_threshold_raised_while_building(self, workspace):
        seen: list[tuple[int, int, int]] = []
        record = _recording(Model._build_dependency_graph, seen)
        with patch.object(Model, "_build_dependency_graph", record):
            workspace.model("meas", progress=False)
        assert seen == [(_GRAPH_GC_THRESHOLD, 10, 10)]

    def test_thresholds_restored_after_build(self, workspace):
        workspace.model("meas", progress=False)
        assert gc.get_threshold() == DEFAULT_THRESHOLDS
        assert gc.isenabled()

    def test_thresholds_restored_when_build_raises(self, workspace):
        with (
            patch.object(Model, "_build_dependency_graph", _raising),
            pytest.raises(RuntimeError, match="build failed"),
        ):
            workspace.model("meas", progress=False)
        assert gc.get_threshold() == DEFAULT_THRESHOLDS
        assert gc.isenabled()

    def test_disabled_collector_stays_disabled(self, workspace):
        gc.disable()
        workspace.model("meas", progress=False)
        assert not gc.isenabled()
        assert gc.get_threshold() == DEFAULT_THRESHOLDS

    def test_higher_caller_threshold_kept(self, workspace):
        """A caller's threshold above the build's is not lowered."""
        high = (_GRAPH_GC_THRESHOLD * 10, 20, 30)
        gc.set_threshold(*high)
        seen: list[tuple[int, int, int]] = []
        record = _recording(Model._build_dependency_graph, seen)
        with patch.object(Model, "_build_dependency_graph", record):
            workspace.model("meas", progress=False)
        assert seen == [high]
        assert gc.get_threshold() == high


class TestLogProb:
    def test_threshold_raised_while_building(self, workspace):
        model = workspace.model("meas", progress=False)
        seen: list[tuple[int, int, int]] = []
        record = _recording(Model._build_log_prob, seen)
        with patch.object(Model, "_build_log_prob", record):
            _ = model.log_prob
        assert seen == [(_GRAPH_GC_THRESHOLD, 10, 10)]
        assert gc.get_threshold() == DEFAULT_THRESHOLDS

    def test_thresholds_restored_when_build_raises(self, workspace):
        model = workspace.model("meas", progress=False)
        with (
            patch.object(Model, "_build_log_prob", _raising),
            pytest.raises(RuntimeError, match="build failed"),
        ):
            _ = model.log_prob
        assert gc.get_threshold() == DEFAULT_THRESHOLDS


class TestCompileNll:
    def test_threshold_raised_while_compiling(self, workspace):
        model = workspace.model("meas", progress=False)
        _ = model.log_prob
        seen: list[tuple[int, int, int]] = []
        record = _recording(model_module.compile_nll, seen)
        with patch.object(model_module, "compile_nll", record):
            model.compile_nll(gradient=False, mode="FAST_COMPILE")
        assert seen == [(_GRAPH_GC_THRESHOLD, 10, 10)]
        assert gc.get_threshold() == DEFAULT_THRESHOLDS

    def test_thresholds_restored_when_compile_raises(self, workspace):
        model = workspace.model("meas", progress=False)
        with (
            patch.object(model_module, "compile_nll", _raising),
            pytest.raises(RuntimeError, match="build failed"),
        ):
            model.compile_nll()
        assert gc.get_threshold() == DEFAULT_THRESHOLDS

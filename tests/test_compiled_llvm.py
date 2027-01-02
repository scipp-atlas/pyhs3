"""Tests for Model.compile_nll(backend="llvm").

No PyTensor release includes the LLVM backend yet.  The tests marked
``llvm`` compile with it and are skipped unless it is installed (the
optional LLVM CI job installs it); the others run everywhere, some with a C
linker registered as PyTensor's ``"LLVM"`` mode in its place.
"""

from __future__ import annotations

import importlib.util
import logging

import numpy as np
import pytest
from pytensor.compile.mode import Mode, predefined_modes
from pytensor.link.c.basic import OpWiseCLinker

# Reuse the workspace builder and references of the C-backend tests.
from test_compiled import (
    _finite_difference_hessian,
    _reference_hessian,
    _reference_nll,
    _workspace,
)

from pyhs3 import compiled as compiled_module
from pyhs3.compiled import llvm_nll_mode

LLVM_AVAILABLE = (
    importlib.util.find_spec("pytensor.link.llvm") is not None
    and importlib.util.find_spec("pytensor_llvm") is not None
)

requires_llvm = [
    pytest.mark.llvm,
    pytest.mark.skipif(
        not LLVM_AVAILABLE, reason="PyTensor's LLVM backend is not installed"
    ),
    # PyTensor warns at the first LLVM compile that the backend is experimental.
    pytest.mark.filterwarnings(
        "ignore:The LLVM backend .* is experimental:UserWarning"
    ),
]


class _StandInLLVMLinker(OpWiseCLinker):
    """C linker registered as the ``"LLVM"`` mode's where LLVM is not installed."""


@pytest.fixture
def stand_in_llvm(monkeypatch):
    """Make PyTensor's ``"LLVM"`` mode report as LLVM while compiling with C."""
    monkeypatch.setattr(compiled_module, "LLVMLinker", _StandInLLVMLinker)
    monkeypatch.setattr(compiled_module, "_HAS_PYTENSOR_LLVM", True)
    monkeypatch.setitem(
        predefined_modes,
        "LLVM",
        Mode(linker=_StandInLLVMLinker(), optimizer="fast_run"),
    )


@pytest.fixture
def model():
    return _workspace().model("A", progress=False)


class TestLLVMBackendArguments:
    @pytest.mark.parametrize(
        "kwargs", [{"fuse": True}, {"mode": "FAST_RUN"}], ids=["fuse", "mode"]
    )
    def test_c_only_options_are_rejected(self, model, kwargs):
        with pytest.raises(ValueError, match="backend='llvm'"):
            model.compile_nll(backend="llvm", **kwargs)

    def test_batched_is_rejected(self, model):
        with pytest.raises(ValueError, match="batched=True requires backend='jax'"):
            model.compile_nll(backend="llvm", batched=True)

    def test_unknown_backend_lists_llvm(self, model):
        with pytest.raises(ValueError, match="'llvm'"):
            model.compile_nll(backend="numba")


class TestLLVMUnavailable:
    @pytest.mark.skipif(LLVM_AVAILABLE, reason="PyTensor's LLVM backend is installed")
    def test_raises_import_error(self, model):
        with pytest.raises(ImportError, match="LLVM backend"):
            model.compile_nll(backend="llvm")

    def test_raises_without_the_pytensor_llvm_extension(self, model, monkeypatch):
        """A PyTensor with the LLVM linker still needs the pytensor-llvm package."""
        monkeypatch.setattr(compiled_module, "LLVMLinker", _StandInLLVMLinker)
        monkeypatch.setattr(compiled_module, "_HAS_PYTENSOR_LLVM", False)
        with pytest.raises(ImportError, match="pytensor-llvm"):
            model.compile_nll(backend="llvm")


@pytest.mark.usefixtures("stand_in_llvm")
class TestLLVMMode:
    def test_starts_from_the_llvm_mode(self):
        assert isinstance(llvm_nll_mode().linker, _StandInLLVMLinker)

    def test_excludes_the_incsubtensor_serialize_rewrite(self):
        query = llvm_nll_mode().provided_optimizer
        assert "pre_local_IncSubtensor_serialize" in query.exclude

    def test_keeps_fusion(self):
        query = llvm_nll_mode().provided_optimizer
        assert "fusion" not in query.exclude


@pytest.mark.usefixtures("stand_in_llvm")
class TestLLVMCacheSkip:
    """LLVM-compiled functions cannot be pickled, so the disk cache is skipped."""

    def test_nothing_is_written_or_loaded(self, model, tmp_path, caplog):
        with caplog.at_level(logging.INFO, logger="pyhs3.compiled"):
            first = model.compile_nll(backend="llvm", cache=tmp_path)
            second = model.compile_nll(backend="llvm", cache=tmp_path)
        x = first.to_vector({"mu": 0.7, "sigma": 1.4})

        assert (first.from_cache, second.from_cache) == (False, False)
        assert list(tmp_path.iterdir()) == []
        assert "without the on-disk cache" in caplog.text
        assert first.value(x) == pytest.approx(_reference_nll(0.7, 1.4), rel=1e-8)

    def test_hessian_is_not_cached(self, model, tmp_path):
        nll = model.compile_nll(backend="llvm", cache=tmp_path)
        point = {"mu": 0.7, "sigma": 1.4}

        hessian = nll.hessian(nll.to_vector(point), method="autodiff")

        np.testing.assert_allclose(hessian, _reference_hessian(nll, **point), rtol=1e-7)
        assert list(tmp_path.iterdir()) == []

    def test_an_llvm_mode_passed_to_the_c_backend_is_not_cached(self, model, tmp_path):
        nll = model.compile_nll(mode="LLVM", cache=tmp_path)

        assert not nll.from_cache
        assert list(tmp_path.iterdir()) == []

    def test_the_c_backend_still_caches(self, model, tmp_path):
        model.compile_nll(cache=tmp_path)
        assert len(list(tmp_path.iterdir())) == 1


class TestLLVMBackend:
    pytestmark = requires_llvm

    def test_value_and_gradient_match_the_c_backend(self, model):
        c_nll = model.compile_nll()
        llvm_nll = model.compile_nll(backend="llvm")
        x = c_nll.to_vector({"mu": 0.7, "sigma": 1.4})

        value, grad = llvm_nll.value_and_grad(x)

        assert llvm_nll.parameter_names == c_nll.parameter_names
        assert value == pytest.approx(c_nll.value(x), rel=1e-10)
        np.testing.assert_allclose(grad, c_nll.grad(x), rtol=1e-8)

    def test_gradient_matches_finite_differences(self, model):
        nll = model.compile_nll(backend="llvm")
        x = nll.to_vector({"mu": -0.3, "sigma": 2.2})
        step = 1e-6

        grad = nll.grad(x)

        for i in range(len(x)):
            up, down = x.copy(), x.copy()
            up[i] += step
            down[i] -= step
            fd = (nll.value(up) - nll.value(down)) / (2 * step)
            assert grad[i] == pytest.approx(fd, rel=1e-6)

    def test_hessian_matches_finite_differences(self, model):
        nll = model.compile_nll(backend="llvm")
        x = nll.to_vector({"mu": -0.3, "sigma": 2.2})

        hessian = nll.hessian(x, method="autodiff")

        assert hessian.shape == (2, 2)
        np.testing.assert_allclose(
            hessian, _finite_difference_hessian(nll, x), rtol=1e-6
        )

    def test_default_method_is_gradient_differences(self, model):
        nll = model.compile_nll(backend="llvm")
        assert nll.hessian_method == "gradient-differences"

    def test_cache_is_skipped(self, model, tmp_path):
        nll = model.compile_nll(backend="llvm", cache=tmp_path)
        nll.hessian(nll.initial, method="autodiff")

        assert not nll.from_cache
        assert list(tmp_path.iterdir()) == []

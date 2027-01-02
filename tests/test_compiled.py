"""Tests for Model.compile_nll and CompiledNLL."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.graph.traversal import explicit_graph_inputs
from scipy.optimize import minimize
from scipy.stats import truncnorm

import pyhs3
from pyhs3 import Workspace
from pyhs3 import _nll_build as nll_build
from pyhs3 import compiled as compiled_module
from pyhs3.base import stack_columns
from pyhs3.compiled import CompiledNLL, default_nll_mode

_EVENTS = [0.4, 1.1, 1.9, 2.3, 2.8, 3.6]


def _workspace(extra_parameters: list[dict] | None = None) -> Workspace:
    """Unbinned Gaussian with free mean and width on [-10, 10]."""
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            {
                "name": "g",
                "type": "gaussian_dist",
                "x": "x_obs",
                "mean": "mu",
                "sigma": "sigma",
            }
        ],
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                "axes": [
                    {"name": "mu", "min": -5.0, "max": 5.0},
                    {"name": "sigma", "min": 0.1, "max": 10.0},
                ],
            }
        ],
        data=[
            {
                "name": "d",
                "type": "unbinned",
                "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                "entries": [[x] for x in _EVENTS],
            }
        ],
        likelihoods=[{"name": "L", "distributions": ["g"], "data": ["d"]}],
        analyses=[
            {"name": "A", "likelihood": "L", "domains": ["main"], "init": "init"}
        ],
        parameter_points=[
            {
                "name": "init",
                "parameters": [
                    {"name": "mu", "value": 1.0},
                    {"name": "sigma", "value": 2.0},
                    *(extra_parameters or []),
                ],
            }
        ],
    )


def _reference_nll(mu: float, sigma: float) -> float:
    a, b = (-10.0 - mu) / sigma, (10.0 - mu) / sigma
    return -float(np.sum(truncnorm.logpdf(_EVENTS, a, b, loc=mu, scale=sigma)))


@pytest.fixture
def model():
    ws = _workspace()
    return ws.model("A", progress=False)


class TestCompiledNLLInterface:
    def test_returns_compiled_nll(self, model):
        assert isinstance(model.compile_nll(), CompiledNLL)

    def test_parameters_initial_and_bounds(self, model):
        """Free parameters come in a fixed order with initial values and bounds."""
        nll = model.compile_nll()

        assert set(nll.parameter_names) == {"mu", "sigma"}
        point = dict(zip(nll.parameter_names, nll.initial, strict=True))
        assert point == {"mu": 1.0, "sigma": 2.0}
        bounds = dict(zip(nll.parameter_names, nll.bounds, strict=True))
        assert bounds == {"mu": (-5.0, 5.0), "sigma": (0.1, 10.0)}
        assert nll.initial.shape == (2,)

    def test_vector_and_dict_round_trip(self, model):
        nll = model.compile_nll()
        point = {"mu": 0.3, "sigma": 1.7}

        x = nll.to_vector(point)

        assert x.shape == (2,)
        assert nll.to_dict(x) == point

    def test_to_vector_rejects_unknown_or_missing_names(self, model):
        nll = model.compile_nll()
        with pytest.raises(KeyError, match="sigma"):
            nll.to_vector({"mu": 0.3})
        with pytest.raises(KeyError, match="nope"):
            nll.to_vector({"mu": 0.3, "sigma": 1.0, "nope": 2.0})

    def test_length_is_the_number_of_free_parameters(self, model):
        assert len(model.compile_nll()) == 2

    def test_no_free_parameters(self):
        """With every parameter const the vector is empty and the gradient (0,)."""
        ws = _workspace()
        for name in ("mu", "sigma"):
            ws.parameter_points["init"][name].const = True
        nll = ws.model("A", progress=False).compile_nll()
        empty = np.array([])

        value, grad = nll.value_and_grad(empty)

        assert nll.parameter_names == ()
        assert value == pytest.approx(_reference_nll(1.0, 2.0), rel=1e-8)
        assert grad.shape == (0,)

    def test_wrong_length_vector_raises(self, model):
        nll = model.compile_nll()
        with pytest.raises(ValueError, match="expected 2"):
            nll.value(np.array([1.0, 2.0, 3.0]))


class TestCompiledNLLValues:
    def test_value_matches_reference(self, model):
        """value(x) is the NLL -sum(log_prob) with data baked in."""
        nll = model.compile_nll()
        x = nll.to_vector({"mu": 0.7, "sigma": 1.4})

        assert nll.value(x) == pytest.approx(_reference_nll(0.7, 1.4), rel=1e-8)

    def test_value_matches_log_prob(self, model):
        nll = model.compile_nll()
        inputs = [v for v in explicit_graph_inputs([model.log_prob]) if v.name]
        log_prob = pytensor.function(inputs, model.log_prob)
        point = {"mu": -0.4, "sigma": 2.5}

        expected = -float(np.sum(log_prob(**{**model.data, **point})))

        assert nll.value(nll.to_vector(point)) == pytest.approx(expected, rel=1e-12)

    def test_value_and_grad_matches_finite_differences(self, model):
        nll = model.compile_nll()
        x = nll.to_vector({"mu": 0.7, "sigma": 1.4})
        step = 1e-6

        value, grad = nll.value_and_grad(x)

        assert value == pytest.approx(nll.value(x), rel=1e-14)
        assert grad.shape == (2,)
        for i in range(2):
            up, down = x.copy(), x.copy()
            up[i] += step
            down[i] -= step
            fd = (nll.value(up) - nll.value(down)) / (2 * step)
            assert grad[i] == pytest.approx(fd, rel=1e-6)

    def test_grad_matches_value_and_grad(self, model):
        nll = model.compile_nll()
        x = nll.to_vector({"mu": 0.2, "sigma": 3.0})
        np.testing.assert_array_equal(nll.grad(x), nll.value_and_grad(x)[1])

    def test_without_gradient(self, model):
        nll = model.compile_nll(gradient=False)
        x = nll.initial
        assert np.isfinite(nll.value(x))
        with pytest.raises(RuntimeError, match="gradient=False"):
            nll.value_and_grad(x)


class TestCompiledNLLBackend:
    def test_unknown_backend_is_rejected(self, model):
        with pytest.raises(ValueError, match="backend"):
            model.compile_nll(backend="numba")

    @pytest.mark.skipif(
        importlib.util.find_spec("jax") is not None, reason="JAX is installed"
    )
    def test_jax_backend_without_jax_raises(self, model):
        with pytest.raises(ImportError, match="JAX"):
            model.compile_nll(backend="jax")


class TestDefaultNLLMode:
    @pytest.mark.parametrize("fuse", [False, True])
    def test_uses_the_c_rewrite_set(self, fuse):
        """Rewrites come from the C mode, not the Numba mode "FAST_RUN" resolves to by default."""
        query = default_nll_mode(fuse=fuse).provided_optimizer
        assert "fast_run" in query.include
        assert "numba" not in query.include

    @pytest.mark.parametrize("fuse", [False, True])
    def test_excludes_the_incsubtensor_serialize_rewrite(self, fuse):
        query = default_nll_mode(fuse=fuse).provided_optimizer
        assert "pre_local_IncSubtensor_serialize" in query.exclude


class TestCompilerOptimization:
    """The C backend compiles the likelihood's modules with ``-O1``."""

    @pytest.mark.parametrize(
        ("cxxflags", "expected"),
        [
            ("", "-O1"),
            ("-fbracket-depth=4096", "-fbracket-depth=4096 -O1"),
            ("-O3", "-O3"),
            ("-g -O0", "-g -O0"),
            ("-Os", "-Os"),
        ],
    )
    def test_appends_o1_unless_an_optimization_level_is_set(self, cxxflags, expected):
        assert compiled_module.nll_cxxflags(cxxflags) == expected

    @pytest.fixture
    def flags_seen(self, monkeypatch):
        """The ``gcc__cxxflags`` in effect at each compile and cache load."""
        seen = []
        compile_function = nll_build.function
        load = nll_build.pickle.loads

        def recording_function(*args, **kwargs):
            seen.append(pytensor.config.gcc__cxxflags)
            return compile_function(*args, **kwargs)

        def recording_load(data):
            seen.append(pytensor.config.gcc__cxxflags)
            return load(data)

        monkeypatch.setattr(nll_build, "function", recording_function)
        monkeypatch.setattr(nll_build.pickle, "loads", recording_load)
        return seen

    @pytest.mark.slow
    def test_compile_cache_load_and_hessian_use_o1(self, flags_seen, tmp_path):
        ws = _workspace()
        nll = ws.model("A", progress=False).compile_nll(cache=tmp_path)
        nll.hessian(nll.initial, method="autodiff")
        ws.model("A", progress=False).compile_nll(cache=tmp_path)
        assert len(flags_seen) == 3
        assert all(flags.split()[-1] == "-O1" for flags in flags_seen)

    def test_global_flags_are_unchanged(self, flags_seen):
        before = pytensor.config.gcc__cxxflags
        _workspace().model("A", progress=False).compile_nll()
        assert flags_seen == [compiled_module.nll_cxxflags(before)]
        assert pytensor.config.gcc__cxxflags == before

    def test_a_user_optimization_level_wins(self, flags_seen):
        with pytensor.config.change_flags(gcc__cxxflags="-O2"):
            _workspace().model("A", progress=False).compile_nll()
        assert flags_seen == ["-O2"]


class TestCompiledNLLFuse:
    def test_fuse_gives_the_same_value_and_gradient(self, model):
        """Fusion changes how the graph is compiled, not what it computes."""
        unfused = model.compile_nll()
        fused = model.compile_nll(fuse=True)
        x = unfused.to_vector({"mu": 0.7, "sigma": 1.4})

        value, grad = fused.value_and_grad(x)

        assert value == pytest.approx(unfused.value(x), rel=1e-12)
        np.testing.assert_allclose(grad, unfused.grad(x), rtol=1e-10)

    def test_fuse_cannot_be_combined_with_mode(self, model):
        with pytest.raises(ValueError, match="fuse=True"):
            model.compile_nll(fuse=True, mode="FAST_RUN")


class TestCompiledNLLModelMode:
    @pytest.fixture
    def compile_modes(self, monkeypatch):
        """Modes passed to PyTensor's ``function`` while compiling the NLL."""
        modes = []
        real_function = nll_build.function

        def recording_function(*args, **kwargs):
            modes.append(kwargs["mode"])
            return real_function(*args, **kwargs)

        monkeypatch.setattr(nll_build, "function", recording_function)
        return modes

    def test_model_mode_is_used(self, compile_modes):
        ws = _workspace()
        model = ws.model("A", progress=False, mode="FAST_COMPILE")

        model.compile_nll()

        assert compile_modes == ["FAST_COMPILE"]

    def test_default_model_mode_keeps_the_nll_default(self, model, compile_modes):
        model.compile_nll()

        (mode,) = compile_modes
        assert not isinstance(mode, str)
        assert "fast_run" in mode.provided_optimizer.include

    def test_explicit_mode_overrides_the_model_mode(self, compile_modes):
        ws = _workspace()
        model = ws.model("A", progress=False, mode="FAST_COMPILE")

        model.compile_nll(mode="FAST_RUN")

        assert compile_modes == ["FAST_RUN"]

    def test_fuse_uses_the_fused_default_mode(self, compile_modes):
        ws = _workspace()
        model = ws.model("A", progress=False, mode="FAST_COMPILE")

        model.compile_nll(fuse=True)

        (mode,) = compile_modes
        assert not isinstance(mode, str)


class TestCompiledNLLErrors:
    def test_batched_free_parameter_is_rejected(self):
        ws = _workspace()
        model = ws.model("A", vectorize=["mu"], progress=False)
        with pytest.raises(ValueError, match="mu"):
            model.compile_nll()

    def test_requires_a_likelihood(self):
        ws = _workspace()
        model = ws.model(domain="main", progress=False)
        with pytest.raises(RuntimeError, match="likelihood"):
            model.compile_nll()


class TestFunctionBuilder:
    """Every builder compile_nll uses shares one abstract interface."""

    @pytest.mark.parametrize("builder", [nll_build.CBuilder, nll_build.JaxBuilder])
    def test_builders_subclass_function_builder(self, builder):
        assert issubclass(builder, nll_build.FunctionBuilder)
        assert isinstance(builder.suffix, str)

    def test_function_builder_is_abstract(self):
        assert nll_build.FunctionBuilder.__abstractmethods__ == {
            "build",
            "dump",
            "load",
        }
        with pytest.raises(TypeError, match="abstract"):
            nll_build.FunctionBuilder()  # type: ignore[abstract]


class TestCompiledNLLCache:
    def test_cache_round_trip(self, tmp_path):
        ws = _workspace()
        first = ws.model("A", progress=False).compile_nll(cache=tmp_path)
        assert not first.from_cache
        assert len(list(tmp_path.iterdir())) == 1

        second = ws.model("A", progress=False).compile_nll(cache=tmp_path)

        assert second.from_cache
        x = first.to_vector({"mu": 0.7, "sigma": 1.4})
        assert second.value(x) == first.value(x)
        np.testing.assert_array_equal(second.grad(x), first.grad(x))

    def test_cache_key_depends_on_options_and_model(self, tmp_path):
        ws = _workspace()
        ws.model("A", progress=False).compile_nll(cache=tmp_path)
        ws.model("A", progress=False).compile_nll(cache=tmp_path, gradient=False)
        ws.model("A", progress=False).compile_nll(cache=tmp_path, fuse=True)
        other = _workspace()
        other.parameter_points["init"]["sigma"].const = True
        other.model("A", progress=False).compile_nll(cache=tmp_path)

        assert len(list(tmp_path.iterdir())) == 4


class TestCompiledNLLCacheLocations:
    def test_default_cache_directory(self, tmp_path, monkeypatch):
        """cache=True writes under $XDG_CACHE_HOME/pyhs3."""
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        ws = _workspace()

        nll = ws.model("A", progress=False).compile_nll(cache=True)

        assert not nll.from_cache
        assert len(list((tmp_path / "pyhs3").iterdir())) == 1

    @pytest.mark.parametrize(
        "mode",
        [
            pytest.param("FAST_RUN", id="mode_name"),
            pytest.param(None, id="mode_object"),
        ],
    )
    def test_cache_with_explicit_mode(self, tmp_path, mode):
        """A named mode and a Mode object each get a reusable cache entry."""
        mode = default_nll_mode(fuse=True) if mode is None else mode
        ws = _workspace()
        first = ws.model("A", progress=False).compile_nll(cache=tmp_path, mode=mode)
        second = ws.model("A", progress=False).compile_nll(cache=tmp_path, mode=mode)

        assert (first.from_cache, second.from_cache) == (False, True)
        assert len(list(tmp_path.iterdir())) == 1

    def test_failed_cache_write_leaves_no_files(self, tmp_path, monkeypatch):
        """If pickling fails, the writer removes its own temporary file."""

        def fail(*_args, **_kwargs):
            msg = "cannot pickle"
            raise RuntimeError(msg)

        monkeypatch.setattr(nll_build.pickle, "dump", fail)
        ws = _workspace()

        with pytest.raises(RuntimeError, match="cannot pickle"):
            ws.model("A", progress=False).compile_nll(cache=tmp_path)

        assert list(tmp_path.iterdir()) == []


class TestCompiledNLLFit:
    def test_scipy_fit_recovers_the_maximum_likelihood_estimate(self, model):
        """End to end: L-BFGS-B with the analytic gradient finds the MLE."""
        nll = model.compile_nll()

        result = minimize(
            nll.value_and_grad,
            nll.initial,
            jac=True,
            bounds=nll.bounds,
            method="L-BFGS-B",
        )

        assert result.success
        fitted = nll.to_dict(result.x)
        # The data sit far inside [-10, 10], so the truncated-Gaussian MLE is
        # the sample mean and the (biased) sample standard deviation.
        assert fitted["mu"] == pytest.approx(np.mean(_EVENTS), abs=1e-4)
        assert fitted["sigma"] == pytest.approx(np.std(_EVENTS), abs=1e-4)


def _poi_model(pois: list[str], **const: bool):
    """The _workspace model with the analysis listing ``pois`` as parameters of interest."""
    ws = _workspace()
    ws.analyses["A"].parameters_of_interest = pois
    for name, flag in const.items():
        ws.parameter_points["init"][name].const = flag
    return ws.model("A", progress=False)


class TestCompiledNLLParametersOfInterest:
    def test_names_and_indices_from_the_analysis(self):
        nll = _poi_model(["sigma", "mu"]).compile_nll()

        assert nll.parameters_of_interest == ("sigma", "mu")
        assert tuple(nll.parameter_names[i] for i in nll.poi_indices) == (
            "sigma",
            "mu",
        )

    def test_no_parameters_of_interest(self, model):
        nll = model.compile_nll()

        assert nll.parameters_of_interest == ()
        assert nll.poi_indices == ()

    def test_const_parameter_of_interest_is_not_free(self):
        """A POI held const is baked into the function, so it has no index."""
        nll = _poi_model(["mu"], mu=True).compile_nll()

        assert nll.parameter_names == ("sigma",)
        assert nll.parameters_of_interest == ()
        assert nll.poi_indices == ()

    def test_kept_when_loaded_from_cache(self, tmp_path):
        _poi_model(["mu"]).compile_nll(cache=tmp_path)
        nll = _poi_model(["mu"]).compile_nll(cache=tmp_path)

        assert nll.from_cache
        assert nll.parameters_of_interest == ("mu",)
        assert nll.parameter_names[nll.poi_indices[0]] == "mu"

    def test_compile_nll_function_argument(self, model):
        log_prob = model.log_prob
        mu, sigma, x_obs = sorted(
            (v for v in explicit_graph_inputs([log_prob]) if v.name),
            key=lambda v: v.name,
        )
        nll = compiled_module.compile_nll(
            log_prob,
            [sigma, mu],
            {x_obs: np.asarray(_EVENTS)},
            [2.0, 1.0],
            [(None, None), (None, None)],
            parameters_of_interest=["mu", "lumi"],
        )

        assert nll.parameters_of_interest == ("mu",)
        assert nll.poi_indices == (1,)


def _const_model(**const: float):
    """The _workspace model with each named parameter const at the given value."""
    ws = _workspace()
    for name, value in const.items():
        ws.parameter_points["init"][name].value = value
        ws.parameter_points["init"][name].const = True
    return ws.model("A", progress=False)


class TestCompiledNLLFixed:
    def test_matches_a_model_with_the_parameter_const(self, model):
        nll = model.compile_nll(fixed={"mu": 0.5})
        reference = _const_model(mu=0.5).compile_nll()

        assert nll.parameter_names == reference.parameter_names == ("sigma",)
        for sigma in (0.7, 1.4, 3.0):
            x = np.array([sigma])
            value, grad = nll.value_and_grad(x)
            assert value == pytest.approx(reference.value(x), rel=1e-12)
            np.testing.assert_allclose(grad, reference.grad(x), rtol=1e-10)
            assert value == pytest.approx(_reference_nll(0.5, sigma), rel=1e-8)

    def test_initial_and_bounds_drop_the_fixed_parameter(self, model):
        nll = model.compile_nll(fixed={"sigma": 1.5})

        assert nll.parameter_names == ("mu",)
        assert nll.initial.tolist() == [1.0]
        assert nll.bounds == [(-5.0, 5.0)]

    def test_every_parameter_fixed(self, model):
        nll = model.compile_nll(fixed={"mu": 0.3, "sigma": 1.2})

        value, grad = nll.value_and_grad(np.array([]))

        assert nll.parameter_names == ()
        assert value == pytest.approx(_reference_nll(0.3, 1.2), rel=1e-8)
        assert grad.shape == (0,)

    def test_fixed_parameter_of_interest_is_not_listed(self):
        """Like a const one, a fixed POI is baked into the function, so it has no index."""
        nll = _poi_model(["mu"]).compile_nll(fixed={"mu": 0.0})

        assert nll.parameters_of_interest == ()
        assert nll.poi_indices == ()

    def test_the_model_is_unchanged(self, model):
        model.compile_nll(fixed={"mu": 0.5})
        assert set(model.compile_nll().parameter_names) == {"mu", "sigma"}

    def test_value_outside_the_domain_warns(self, model):
        with pytest.warns(UserWarning, match="outside domain"):
            model.compile_nll(fixed={"mu": 7.0})

    def test_unknown_name_is_rejected(self, model):
        with pytest.raises(ValueError, match="nope"):
            model.compile_nll(fixed={"nope": 1.0})

    def test_observable_is_rejected(self, model):
        with pytest.raises(ValueError, match="x_obs"):
            model.compile_nll(fixed={"x_obs": 1.0})

    def test_const_parameter_is_rejected(self):
        model = _const_model(sigma=2.0)
        with pytest.raises(ValueError, match=r"sigma.*const"):
            model.compile_nll(fixed={"sigma": 1.0})

    def test_profile_likelihood_with_scipy(self, model):
        """Profiling sigma at fixed mu gives the closed-form conditional MLE."""
        for mu in (0.5, 1.5, 2.5):
            nll = model.compile_nll(fixed={"mu": mu})

            result = minimize(
                nll.value_and_grad,
                nll.initial,
                jac=True,
                bounds=nll.bounds,
                method="L-BFGS-B",
            )

            assert result.success
            # The data sit far inside [-10, 10], so the truncated-Gaussian
            # conditional MLE of sigma is the RMS deviation from mu.
            expected = np.sqrt(np.mean((np.asarray(_EVENTS) - mu) ** 2))
            assert nll.to_dict(result.x)["sigma"] == pytest.approx(expected, abs=1e-4)


def _reference_hessian(nll: CompiledNLL, mu: float, sigma: float) -> np.ndarray:
    """Hessian of the untruncated Gaussian NLL, shape (2, 2), ordered as ``nll``.

    The events sit far inside [-10, 10], so the truncation changes it by far
    less than the test tolerances.
    """
    residuals = np.asarray(_EVENTS) - mu
    n = len(_EVENTS)
    d2_mu = n / sigma**2
    d2_mu_sigma = 2 * np.sum(residuals) / sigma**3
    d2_sigma = -n / sigma**2 + 3 * np.sum(residuals**2) / sigma**4
    hessian = np.array([[d2_mu, d2_mu_sigma], [d2_mu_sigma, d2_sigma]])
    order = [["mu", "sigma"].index(name) for name in nll.parameter_names]
    return hessian[np.ix_(order, order)]


def _finite_difference_hessian(nll: CompiledNLL, x: np.ndarray, **kwargs) -> np.ndarray:
    """Central differences of the gradient, shape (P, P), row i = d grad / d x_i."""
    step = 1e-6
    rows = []
    for i in range(len(x)):
        up, down = x.copy(), x.copy()
        up[i] += step
        down[i] -= step
        rows.append((nll.grad(up, **kwargs) - nll.grad(down, **kwargs)) / (2 * step))
    return np.array(rows)


class TestCompiledNLLHessian:
    def test_matches_the_analytic_hessian(self, model):
        nll = model.compile_nll()
        point = {"mu": 0.7, "sigma": 1.4}

        hessian = nll.hessian(nll.to_vector(point))

        np.testing.assert_allclose(hessian, _reference_hessian(nll, **point), rtol=1e-7)

    def test_matches_finite_differences_of_the_gradient(self, model):
        nll = model.compile_nll()
        x = nll.to_vector({"mu": -0.3, "sigma": 2.2})

        np.testing.assert_allclose(
            nll.hessian(x), _finite_difference_hessian(nll, x), rtol=1e-6
        )

    def test_shape_dtype_and_symmetry(self, model):
        nll = model.compile_nll()

        hessian = nll.hessian(nll.to_vector({"mu": 0.7, "sigma": 1.4}))

        assert hessian.shape == (2, 2)
        assert hessian.dtype == np.float64
        np.testing.assert_array_equal(hessian, hessian.T)

    def test_inverse_at_the_minimum_is_the_mle_covariance(self, model):
        """For a Gaussian, the inverse Hessian at the MLE is diag(s^2/N, s^2/(2N))."""
        nll = model.compile_nll()
        result = minimize(
            nll.value_and_grad, nll.initial, jac=True, bounds=nll.bounds, tol=1e-12
        )

        covariance = np.linalg.inv(nll.hessian(result.x))

        sigma_hat = np.sqrt(np.mean((np.asarray(_EVENTS) - np.mean(_EVENTS)) ** 2))
        n = len(_EVENTS)
        expected = {"mu": sigma_hat**2 / n, "sigma": sigma_hat**2 / (2 * n)}
        np.testing.assert_allclose(
            np.diag(covariance),
            [expected[name] for name in nll.parameter_names],
            rtol=1e-5,
        )

    def test_compiled_on_first_call_only(self, model, monkeypatch):
        """compile_nll does not build the Hessian; the first hessian() call does."""

        def fail(*_args, **_kwargs):
            msg = "Hessian built"
            raise AssertionError(msg)

        monkeypatch.setattr(nll_build, "jacobian", fail)
        nll = model.compile_nll()
        assert np.isfinite(nll.value(nll.initial))

        with pytest.raises(AssertionError, match="Hessian built"):
            nll.hessian(nll.initial, method="autodiff")

    def test_without_gradient(self, model):
        nll = model.compile_nll(gradient=False)
        x = nll.to_vector({"mu": 0.7, "sigma": 1.4})
        np.testing.assert_allclose(
            nll.hessian(x),
            model.compile_nll().hessian(x, method="autodiff"),
            rtol=1e-12,
        )

    def test_is_not_served_stale(self, model):
        nll = model.compile_nll()
        x = nll.to_vector({"mu": 0.7, "sigma": 1.4})
        y = nll.to_vector({"mu": 0.2, "sigma": 1.2})

        first = nll.hessian(x)
        nll.hessian(y)

        np.testing.assert_array_equal(nll.hessian(x), first)
        np.testing.assert_allclose(
            nll.hessian(y), _reference_hessian(nll, 0.2, 1.2), rtol=1e-7
        )

    def test_repeated_point_reuses_the_result(self, model):
        """A second call at the same point returns the cached matrix as a copy."""
        nll = model.compile_nll()
        x = nll.to_vector({"mu": 0.7, "sigma": 1.4})
        first = nll.hessian(x, method="autodiff")

        calls = []
        evaluate = nll._hessian_fn

        def counting(*args):
            calls.append(args)
            return evaluate(*args)

        nll._hessian_fn = counting
        first[0, 0] = np.nan  # the caller's copy, not the cache
        second = nll.hessian(x, method="autodiff")

        assert calls == []
        assert np.isfinite(second).all()
        np.testing.assert_allclose(second, _reference_hessian(nll, 0.7, 1.4), rtol=1e-7)

    def test_no_free_parameters(self):
        ws = _workspace()
        for name in ("mu", "sigma"):
            ws.parameter_points["init"][name].const = True
        nll = ws.model("A", progress=False).compile_nll()

        assert nll.hessian(np.array([]), method="autodiff").shape == (0, 0)

    def test_wrong_length_vector_raises(self, model):
        nll = model.compile_nll()
        with pytest.raises(ValueError, match="expected 2"):
            nll.hessian(np.array([1.0, 2.0, 3.0]))

    def test_fixed_parameter_drops_its_row_and_column(self, model):
        full = model.compile_nll()
        fixed = model.compile_nll(fixed={"mu": 0.7})
        x = full.to_vector({"mu": 0.7, "sigma": 1.4})
        keep = [full.parameter_names.index("sigma")]

        hessian = fixed.hessian(fixed.to_vector({"sigma": 1.4}))

        np.testing.assert_allclose(
            hessian, full.hessian(x)[np.ix_(keep, keep)], rtol=1e-12
        )

    def test_cache_round_trip(self, tmp_path, monkeypatch):
        ws = _workspace()
        first = ws.model("A", progress=False).compile_nll(cache=tmp_path)
        x = first.to_vector({"mu": 0.7, "sigma": 1.4})
        expected = first.hessian(x, method="autodiff")
        assert len(list(tmp_path.glob("hessian-*"))) == 1

        second = ws.model("A", progress=False).compile_nll(cache=tmp_path)
        # A cache hit loads the Hessian instead of building it.
        monkeypatch.setattr(nll_build, "jacobian", None)

        np.testing.assert_array_equal(second.hessian(x, method="autodiff"), expected)


def _python_nll(fn, bounds: list[tuple[float, float]], **kwargs) -> CompiledNLL:
    """CompiledNLL of a Python ``fn(x) -> [value, grad]``, no PyTensor."""
    names = [f"p{i}" for i in range(len(bounds))]
    return CompiledNLL(
        fn,
        names,
        np.zeros(len(names)),
        bounds,
        "float64",
        has_gradient=True,
        build_hessian=lambda: None,
        hessian_method="gradient-differences",
        **kwargs,
    )


def _quadratic_nll(
    curvature: np.ndarray, bounds: list[tuple[float, float]], **kwargs
) -> CompiledNLL:
    """CompiledNLL of ``0.5 x^T A x`` with the analytic gradient ``A x``."""

    def fn(x):
        return [0.5 * x @ curvature @ x, curvature @ x]

    nll = _python_nll(fn, bounds, **kwargs)
    nll._build_hessian = lambda: lambda _x: [curvature]
    return nll


_CURVATURE = np.array([[4.0, 1.0], [1.0, 3.0]])


class TestHessianMethod:
    def test_default_is_gradient_differences_on_c(self, model):
        assert model.compile_nll().hessian_method == "gradient-differences"

    def test_default_is_autodiff_without_gradient(self, model):
        assert model.compile_nll(gradient=False).hessian_method == "autodiff"

    def test_gradient_differences_compile_no_hessian(self, model, monkeypatch):
        """The default method evaluates the gradient only; nothing new is compiled."""

        def fail(*_args, **_kwargs):
            msg = "Hessian built"
            raise AssertionError(msg)

        monkeypatch.setattr(nll_build, "jacobian", fail)
        nll = model.compile_nll()
        point = {"mu": 0.7, "sigma": 1.4}

        hessian = nll.hessian(nll.to_vector(point))

        np.testing.assert_allclose(hessian, _reference_hessian(nll, **point), rtol=1e-6)
        assert nll._hessian_fn is None

    @pytest.mark.parametrize("method", ["autodiff", "gradient-differences"])
    def test_both_methods_match_the_analytic_hessian(self, model, method):
        nll = model.compile_nll()
        point = {"mu": 0.7, "sigma": 1.4}

        hessian = nll.hessian(nll.to_vector(point), method=method)

        np.testing.assert_allclose(hessian, _reference_hessian(nll, **point), rtol=1e-6)
        np.testing.assert_array_equal(hessian, hessian.T)
        assert hessian.dtype == np.float64

    def test_results_are_cached_per_method(self):
        """The same point with another method is computed, not served from the cache."""
        nll = _quadratic_nll(_CURVATURE, [(-5.0, 5.0)] * 2)
        x = np.array([0.3, -0.2])
        nll.hessian(x, method="autodiff")
        calls = []
        evaluate = nll._fn

        def counting(*args):
            calls.append(args)
            return evaluate(*args)

        nll._fn = counting

        nll.hessian(x, method="gradient-differences")

        assert len(calls) == 4  # two gradient evaluations per parameter

    def test_at_a_bound_differences_stay_inside(self):
        """At a bound the step on that side is dropped; no point outside is evaluated."""
        bounds = [(0.0, 5.0), (-5.0, 5.0)]
        nll = _quadratic_nll(_CURVATURE, bounds)
        seen = []
        evaluate = nll._fn

        def recording(x):
            seen.append(np.array(x))
            return evaluate(x)

        nll._fn = recording

        hessian = nll.hessian(np.array([0.0, 1.0]))

        np.testing.assert_allclose(hessian, _CURVATURE, rtol=1e-8)
        assert min(point[0] for point in seen) >= 0.0

    def test_zero_width_bounds_raise(self):
        nll = _quadratic_nll(_CURVATURE, [(1.0, 1.0), (-5.0, 5.0)])

        with pytest.raises(ValueError, match="p0"):
            nll.hessian(np.array([1.0, 0.0]))

    def test_unknown_method_raises(self, model):
        nll = model.compile_nll()
        with pytest.raises(ValueError, match="nope"):
            nll.hessian(nll.initial, method="nope")

    def test_gradient_differences_need_the_gradient(self, model):
        nll = model.compile_nll(gradient=False)
        with pytest.raises(RuntimeError, match="gradient=False"):
            nll.hessian(nll.initial, method="gradient-differences")

    def test_no_free_parameters(self):
        nll = _quadratic_nll(np.zeros((0, 0)), [])
        assert nll.hessian(np.array([]), method="gradient-differences").shape == (0, 0)

    def test_no_free_parameters_still_need_the_gradient(self):
        ws = _workspace()
        for name in ("mu", "sigma"):
            ws.parameter_points["init"][name].const = True
        nll = ws.model("A", progress=False).compile_nll(gradient=False)

        with pytest.raises(RuntimeError, match="gradient=False"):
            nll.hessian(np.array([]), method="gradient-differences")

    def test_small_scale_parameter(self):
        """The step follows a parameter far smaller than 1 instead of swamping it.

        NLL of a zero-mean Gaussian width s for the observations +-1e-8:
        2 log s + S / (2 s^2), S = 2e-16, with second derivative
        -2 / s^2 + 3 S / s^4 = 4e16 at s = 1e-8.
        """
        total = 2e-16

        def fn(x):
            (width,) = x
            return [
                2 * np.log(width) + total / (2 * width**2),
                np.array([2 / width - total / width**3]),
            ]

        nll = _python_nll(fn, [(1e-9, 1e-6)])

        hessian = nll.hessian(np.array([1e-8]))

        np.testing.assert_allclose(hessian, [[4e16]], rtol=1e-6)

    def test_interior_point_next_to_a_singular_bound(self):
        """No evaluation lands on a bound where the NLL is singular.

        Poisson-like NLL x - log(x) on (0, inf), second derivative 1 / x^2.
        """

        def fn(x):
            return [x[0] - np.log(x[0]), np.array([1.0 - 1.0 / x[0]])]

        nll = _python_nll(fn, [(0.0, np.inf)])

        hessian = nll.hessian(np.array([1e-6]))

        np.testing.assert_allclose(hessian, [[1e12]], rtol=1e-6)

    def test_trial_points_do_not_round_past_a_bound(self):
        bounds = [(-1.0, 1e-12), (-5.0, 5.0)]
        nll = _quadratic_nll(_CURVATURE, bounds)
        seen = []
        evaluate = nll._fn

        def recording(x):
            seen.append(np.array(x))
            return evaluate(x)

        nll._fn = recording

        nll.hessian(np.array([-1e-7, 0.0]))

        assert max(point[0] for point in seen) <= 1e-12


@pytest.mark.slow
def test_hessian_with_more_parameters_than_one_stack_holds():
    """The Hessian stacks the gradient of every free parameter; clang refuses
    one stack of more than 256 entries, so 300 parameters need several."""
    n = 300
    spec = {
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "signal",
                        "data": [10.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None},
                            *(
                                {
                                    "name": f"np_{k}",
                                    "type": "normsys",
                                    "data": {"hi": 1.01, "lo": 0.99},
                                }
                                for k in range(n - 1)
                            ),
                        ],
                    }
                ],
            }
        ],
        "observations": [{"name": "SR", "data": [12.0]}],
        "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    }
    nll = pyhs3.from_hifa(spec).model("meas", progress=False).compile_nll()
    assert len(nll.parameter_names) == n

    hessian = nll.hessian(nll.initial, method="autodiff")

    assert hessian.shape == (n, n)
    np.testing.assert_allclose(hessian, hessian.T, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [1, 128, 129, pytest.param(300, marks=pytest.mark.slow)])
def test_stack_columns(n):
    """(P,) vectors become the columns of a (P, n) matrix, in order."""
    v = pt.dvector("v")
    columns = [v * k for k in range(n)]
    matrix = stack_columns(columns)
    values = np.array([1.0, 2.0, 3.0])
    got = pytensor.function([v], matrix, mode=default_nll_mode())(values)
    np.testing.assert_array_equal(got, np.outer(values, np.arange(n)))

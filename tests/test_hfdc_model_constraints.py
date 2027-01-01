"""HistFactoryDistChannel (HFDC) channels inside a Model.

A channel contributes its Poisson term only: HS3 v0.3 adds a modifier's
constraint terms through the likelihood's ``aux_distributions``, never
through the channel. These tests cover how the Model builds, caches and
releases the channel subgraphs.
"""

from __future__ import annotations

import gc
import math
import weakref

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from pyhs3.context import Context
from pyhs3.data import BinnedData, Data, UnbinnedData
from pyhs3.distributions import Distributions, HistFactoryDistChannel
from pyhs3.domains import Domains, ProductDomain
from pyhs3.likelihoods import Likelihood, Likelihoods
from pyhs3.metadata import Metadata
from pyhs3.model.graph import GraphBuilder
from pyhs3.networks import build_dependency_graph
from pyhs3.parameter_points import ParameterPoint, ParameterPoints, ParameterSet
from pyhs3.workspace import Workspace

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_channel(name: str, contents: list[float], modifiers: list[dict]) -> dict:
    """Return a JSON-like dict for HistFactoryDistChannel constructor.

    The observable axis is named after the channel (e.g., "x_SR") so that
    multi-channel workspaces pass the unique-axis-name validation.
    """
    obs_name = f"x_{name}"
    return {
        "name": name,
        "axes": [{"name": obs_name, "min": 0.0, "max": 10.0, "nbins": len(contents)}],
        "samples": [
            {
                "name": "signal",
                "data": {"contents": contents, "errors": [1.0] * len(contents)},
                "modifiers": modifiers,
            }
        ],
    }


def _simple_workspace(channels: list[dict], params: list[dict]) -> Workspace:
    """Build a minimal Workspace with HFDC channel(s) and BinnedData."""
    distributions = []
    data = []
    likelihood_dists = []
    likelihood_data = []

    for ch in channels:
        dist = HistFactoryDistChannel(**ch)
        distributions.append(dist)
        likelihood_dists.append(dist)

        nbins = len(ch["samples"][0]["data"]["contents"])
        obs_name = ch["axes"][0]["name"]  # already set per-channel by _make_channel
        binned = BinnedData(
            name=f"{ch['name']}_data",
            axes=[{"name": obs_name, "min": 0.0, "max": 10.0, "nbins": nbins}],
            contents=ch["samples"][0]["data"]["contents"],
        )
        data.append(binned)
        likelihood_data.append(binned)

    param_points = [ParameterPoint(name=p["name"], value=p["value"]) for p in params]

    return Workspace(
        metadata=Metadata(hs3_version="0.3"),
        distributions=Distributions(distributions),
        data=Data(data),
        likelihoods=Likelihoods(
            [
                Likelihood(
                    name="L",
                    distributions=likelihood_dists,
                    data=likelihood_data,
                )
            ]
        ),
        domains=Domains([ProductDomain(name="default_domain")]),
        parameter_points=ParameterPoints(
            [
                ParameterSet(
                    name="default",
                    parameters=param_points,
                )
            ]
        ),
    )


# ---------------------------------------------------------------------------
# Unit tests: GraphBuilder._try_bake_binned_observed
# ---------------------------------------------------------------------------


def _graph_builder(ws: Workspace, likelihood: Likelihood) -> GraphBuilder:
    """A GraphBuilder of ``ws``'s distributions for ``likelihood``."""
    return GraphBuilder(
        context=ws.parameter_context(likelihood="L"),
        distributions=ws.distributions,
        functions=ws.functions,
        dependency_graph=build_dependency_graph(ws.functions or [], ws.distributions),
        observables={},
        normalization_ranges={},
        likelihood=likelihood,
        vectorize=frozenset(),
        batch_distributions=True,
    )


class TestTryBakeBinnedObserved:
    """Unit tests for GraphBuilder._try_bake_binned_observed."""

    def test_skips_non_binned_data_entries(self):
        """Non-BinnedData likelihood entries are skipped; matching BinnedData is baked.

        Exercises the ``continue`` branch where a datum is not a BinnedData —
        the search must carry on to find the correct BinnedData for the channel.
        """
        ws = _simple_workspace(
            channels=[_make_channel("SR", [10.0, 20.0], [])],
            params=[],
        )
        sr_channel = next(iter(ws.distributions))
        binned = BinnedData(
            name="SR_data",
            axes=[{"name": "x_SR", "min": 0.0, "max": 10.0, "nbins": 2}],
            contents=[10.0, 20.0],
        )
        unbinned = UnbinnedData(
            name="other_data",
            entries=[[1.0]],
            axes=[{"name": "y", "min": 0.0, "max": 5.0}],
        )
        # Unbinned datum comes first so the loop hits `continue` at least once
        # before finding the matching BinnedData.
        builder = _graph_builder(
            ws,
            Likelihood(
                name="L",
                distributions=["other_dist", sr_channel.name],
                data=[unbinned, binned],
            ),
        )

        result = builder._try_bake_binned_observed("SR_observed")
        assert result is not None
        np.testing.assert_array_equal(result.data, [10.0, 20.0])

    def test_nonmatching_binned_distribution_returns_none(self):
        """Binned data from another distribution is not baked into the parameter."""
        ws = _simple_workspace(
            channels=[_make_channel("SR", [10.0, 20.0], [])],
            params=[],
        )
        sr_channel = next(iter(ws.distributions))
        binned = BinnedData(
            name="SR_data",
            axes=[{"name": "x_SR", "min": 0.0, "max": 10.0, "nbins": 2}],
            contents=[10.0, 20.0],
        )
        builder = _graph_builder(
            ws, Likelihood(name="L", distributions=[sr_channel.name], data=[binned])
        )

        result = builder._try_bake_binned_observed("other_observed")

        assert result is None


# ---------------------------------------------------------------------------
# Integration tests: log_prob includes HFDC Poisson term
# ---------------------------------------------------------------------------


class TestHFDCLogProb:
    """log_prob for HFDC workspaces includes the channels' Poisson terms."""

    def _eval_log_prob(self, ws: Workspace) -> float:
        """Build a model from the first likelihood and evaluate log_prob at nominal params."""
        likelihood = next(iter(ws.likelihoods))
        model = ws.model(likelihood=likelihood.name, progress=False)
        lp = model.log_prob
        inputs = {
            v.name: v
            for v in pytensor.graph.traversal.explicit_graph_inputs([lp])
            if v.name
        }
        fn = pytensor.function(list(inputs.values()), lp)
        return float(fn(**model.data, **model.nominal_params).item())

    def test_log_prob_is_finite_for_hfdc(self):
        """log_prob must be a finite number, not zero (which would mean HFDC was skipped)."""
        ws = _simple_workspace(
            channels=[_make_channel("SR", [10.0, 20.0], [])],
            params=[],
        )
        likelihood = next(iter(ws.likelihoods))
        model = ws.model(likelihood=likelihood.name, progress=False)
        lp = model.log_prob
        inputs = {
            v.name: v
            for v in pytensor.graph.traversal.explicit_graph_inputs([lp])
            if v.name
        }
        fn = pytensor.function(list(inputs.values()), lp)
        val = float(fn(**model.data, **model.nominal_params).item())
        assert math.isfinite(val)
        assert val != 0.0

    def test_log_prob_no_constraint_matches_poisson(self):
        """Single HFDC with no constraints: log_prob equals sum of Poisson log-probs.

        When observed == expected, Poisson log-prob for bin k is
          obs_k * log(exp_k) - exp_k - log(obs_k!)
        """
        contents = [10.0, 20.0]
        ws = _simple_workspace(
            channels=[_make_channel("SR", contents, [])],
            params=[],
        )
        likelihood = next(iter(ws.likelihoods))
        model = ws.model(likelihood=likelihood.name, progress=False)
        lp = model.log_prob
        inputs = {
            v.name: v
            for v in pytensor.graph.traversal.explicit_graph_inputs([lp])
            if v.name
        }
        fn = pytensor.function(list(inputs.values()), lp)
        # Nominal: obs == exp for each bin
        obs = np.array(contents)
        val = float(fn(**model.data, **model.nominal_params).item())
        expected = float(
            np.sum(
                obs * np.log(obs) - obs - np.array([math.lgamma(o + 1) for o in obs])
            )
        )
        assert abs(val - expected) < 1e-6


# ---------------------------------------------------------------------------
# Integration tests: HFDC subgraphs are each built exactly once
# ---------------------------------------------------------------------------


def _single_channel_normsys_workspace() -> Workspace:
    """Single-channel HFDC workspace with one normsys on ``lumi``.

    Shared setup for the HFDC subgraph-build-count regression tests and the
    per-instance cache context-guard test below, all of which only need this
    minimal single-parameter channel.
    """
    return _simple_workspace(
        channels=[
            _make_channel(
                "SR",
                [10.0],
                [
                    {
                        "name": "lumi",
                        "type": "normsys",
                        "interpolation": {"type": "mult", "in": "poly6", "out": "exp"},
                        "parameters": ["lumi"],
                        "data": {"hi": 1.05, "lo": 0.95},
                    }
                ],
            )
        ],
        params=[{"name": "lumi", "value": 0.0}],
    )


class TestHFDCSubgraphBuildCounts:
    """Model construction must build each HFDC subgraph exactly once.

    ``_build_distribution_node`` builds only the log-space expression for a
    channel (summed Poisson log-pmf); the probability-space expression is
    derived as ``pt.exp()`` of it rather than built independently, so
    ``dist.likelihood(context)`` (the probability-space counterpart) is never
    called during model construction -- only ``dist.log_likelihood(context)``
    is.
    """

    def test_compute_expected_rates_called_once_per_channel(self, monkeypatch):
        """``_compute_expected_rates`` must build the expected-rates subgraph
        exactly once per channel during model construction."""
        calls: list[str] = []
        original = HistFactoryDistChannel._compute_expected_rates

        def counted(self: HistFactoryDistChannel, context: Context) -> object:
            calls.append(self.name)
            return original(self, context)

        monkeypatch.setattr(HistFactoryDistChannel, "_compute_expected_rates", counted)

        ws = _single_channel_normsys_workspace()
        likelihood = next(iter(ws.likelihoods))
        ws.model(likelihood=likelihood.name, progress=False)

        assert calls == ["SR"], (
            f"expected exactly one _compute_expected_rates call per channel, got {calls}"
        )

    def test_logpdf_matches_log_pdf_for_hfdc_with_normsys(self):
        """logpdf(channel) must equal log(pdf(channel)) for an HFDC channel with
        a normsys modifier, confirming the probability-space expression
        (pt.exp() of the log-space one) is numerically consistent."""
        ws = _single_channel_normsys_workspace()
        likelihood = next(iter(ws.likelihoods))
        model = ws.model(likelihood=likelihood.name, progress=False)

        pdf_val = float(
            np.asarray(model.pdf_unsafe("SR", lumi=0.1, SR_observed=np.array([10.0])))
        )
        logpdf_val = float(
            np.asarray(
                model.logpdf_unsafe("SR", lumi=0.1, SR_observed=np.array([10.0]))
            )
        )
        assert logpdf_val == pytest.approx(math.log(pdf_val), rel=1e-10)


# ---------------------------------------------------------------------------
# Regression tests: per-instance HFDC caches must be tied to their context
# ---------------------------------------------------------------------------


class TestHFDCContextGuardedCache:
    """``_cached_expected_rates`` must only be reused for the exact
    :class:`Context` object that populated it.

    ``Workspace.model()`` passes the same ``HistFactoryDistChannel`` instances
    into every ``Model`` built from that workspace (distributions are not
    copied), and each ``Model`` build supplies its own fresh ``Context`` with
    new parameter tensors.  ``log_likelihood()``/``expected_rates()`` are
    called back-to-back for the same context during a single ``Model`` build,
    which masks the problem when driven only through ``Workspace.model()`` +
    ``Model.logpdf()`` -- both builds still evaluate correctly because each
    build unconditionally repopulates the cache with its own context right
    before reading it back.  But ``log_likelihood()`` (and ``log_expression()``,
    which calls it) are public methods that can be invoked directly for any
    context, and a shared instance's cache does not know which context it was
    last built for -- so a direct call for a context that never populated the
    cache must not silently reuse a previous build's stale graph.
    """

    def test_two_model_builds_still_evaluate_correctly(self):
        """Sanity check: both Model builds, and re-evaluating the first after
        the second is built, must all match the analytic Poisson
        expectation (the cache-overwrite direction already works)."""
        ws = _single_channel_normsys_workspace()
        likelihood = next(iter(ws.likelihoods))

        expected = 10.0 * math.log(10.0) - 10.0 - math.lgamma(11.0)

        model1 = ws.model(likelihood=likelihood.name, progress=False)
        val1 = float(
            np.asarray(
                model1.logpdf_unsafe("SR", lumi=0.0, SR_observed=np.array([10.0]))
            )
        )
        assert val1 == pytest.approx(expected, rel=1e-10)

        model2 = ws.model(likelihood=likelihood.name, progress=False)
        val2 = float(
            np.asarray(
                model2.logpdf_unsafe("SR", lumi=0.0, SR_observed=np.array([10.0]))
            )
        )
        assert val2 == pytest.approx(expected, rel=1e-10)

        # model1 must still work correctly after model2's build has mutated
        # the shared distribution instance's cache.
        val1_again = float(
            np.asarray(
                model1.logpdf_unsafe("SR", lumi=0.0, SR_observed=np.array([10.0]))
            )
        )
        assert val1_again == pytest.approx(expected, rel=1e-10)

    def test_log_likelihood_rebuilds_for_a_context_that_never_populated_the_cache(self):
        """Calling ``log_likelihood`` directly for a fresh, unpaired context must
        build a graph over *that* context's tensors, not silently reuse a
        previous build's cached graph.

        Without the context-identity guard, the channel would reuse its
        cached graph whenever it was non-``None``, regardless of which
        context built it. Two prior ``Model`` builds leave the shared
        ``HistFactoryDistChannel`` instance's cache populated with the second
        build's tensors; calling ``log_likelihood`` for a brand new context
        must not return a graph wired to those old tensors.
        """
        ws = _single_channel_normsys_workspace()
        likelihood = next(iter(ws.likelihoods))
        # Two builds share the same HistFactoryDistChannel instance (Workspace.model
        # does not copy distributions), leaving its per-instance cache primed by
        # whichever build ran last.
        ws.model(likelihood=likelihood.name, progress=False)
        ws.model(likelihood=likelihood.name, progress=False)

        dist = next(iter(ws.distributions))

        fresh_lumi = pt.dscalar("lumi")
        fresh_observed = pt.dvector("SR_observed")
        fresh_context = Context({"lumi": fresh_lumi, "SR_observed": fresh_observed})

        expr = dist.log_likelihood(fresh_context)
        inputs = set(pytensor.graph.traversal.explicit_graph_inputs([expr]))

        # Before the fix, the returned graph references stale leaves left over
        # from the second Model build, so neither fresh tensor is even present
        # as an input.
        assert fresh_lumi in inputs
        assert fresh_observed in inputs

    def test_log_likelihood_reuses_its_expected_rates_for_the_same_context(
        self, monkeypatch
    ):
        """A second ``log_likelihood`` call for the context that populated the
        cache reuses the cached expected rates instead of rebuilding them."""
        calls: list[str] = []
        original = HistFactoryDistChannel._compute_expected_rates

        def counted(self: HistFactoryDistChannel, context: Context) -> object:
            calls.append(self.name)
            return original(self, context)

        monkeypatch.setattr(HistFactoryDistChannel, "_compute_expected_rates", counted)

        ws = _single_channel_normsys_workspace()
        dist = next(iter(ws.distributions))
        lumi = pt.dscalar("lumi")
        observed = pt.dvector("SR_observed")
        context = Context({"lumi": lumi, "SR_observed": observed})

        dist.log_likelihood(context)
        expr = dist.log_likelihood(context)
        assert calls == ["SR"]

        fn = pytensor.function([lumi, observed], expr)
        expected = 10.0 * math.log(10.0) - 10.0 - math.lgamma(11.0)
        assert float(fn(0.0, np.array([10.0]))) == pytest.approx(expected, rel=1e-10)

    def test_log_likelihood_reuses_cached_expected_rates_after_bin_log_probs_failure(
        self, monkeypatch
    ):
        """A fresh instance's first ``log_likelihood`` call can populate
        ``_cached_expected_rates``/``_cached_context`` and then still fail:
        ``_compute_expected_rates`` only needs ``lumi``, so it succeeds and
        populates the cache, but ``_bin_log_probs`` then raises because
        ``SR_observed`` is missing from the context. A second call for the
        *same* context object -- once the missing observed data is added in
        place via ``Context.add_parameter`` -- passes the cache check
        (``_cached_context is context`` and ``_cached_expected_rates is not
        None``), so the cached expected rates are reused instead of
        recomputed.
        """
        calls: list[str] = []
        original = HistFactoryDistChannel._compute_expected_rates

        def counted(self: HistFactoryDistChannel, context: Context) -> object:
            calls.append(self.name)
            return original(self, context)

        monkeypatch.setattr(HistFactoryDistChannel, "_compute_expected_rates", counted)

        ws = _single_channel_normsys_workspace()
        dist = next(iter(ws.distributions))

        lumi = pt.dscalar("lumi")
        context = Context({"lumi": lumi})

        # First call: _compute_expected_rates succeeds and populates the cache,
        # but _bin_log_probs raises because "SR_observed" is missing.
        with pytest.raises(KeyError, match="SR_observed"):
            dist.log_likelihood(context)
        assert calls == ["SR"]

        # Add the missing observed data to the SAME context object in place.
        observed = pt.dvector("SR_observed")
        context.add_parameter("SR_observed", observed)

        expr = dist.log_likelihood(context)
        # _compute_expected_rates was not called again -- the cached expected
        # rates from the first call were reused.
        assert calls == ["SR"]

        fn = pytensor.function([lumi, observed], expr)
        val = float(fn(0.0, np.array([10.0])))
        expected = 10.0 * math.log(10.0) - 10.0 - math.lgamma(11.0)
        assert val == pytest.approx(expected, rel=1e-10)


class TestHFDCModelGraphRelease:
    """A ``Model`` build must not leave its graph reachable from the workspace.

    ``Workspace.model()`` hands the workspace's own ``HistFactoryDistChannel``
    instances to each ``Model``.  If a channel keeps its per-context cache
    after the build, it keeps the model's ``Context`` (and with it every
    tensor of the model graph) alive for as long as the workspace lives, even
    after the ``Model`` itself is discarded.
    """

    def test_discarded_model_graph_is_released(self):
        ws = _single_channel_normsys_workspace()
        likelihood = next(iter(ws.likelihoods))
        model = ws.model(likelihood=likelihood.name, progress=False)
        channel = next(
            dist
            for dist in ws.distributions
            if isinstance(dist, HistFactoryDistChannel)
        )
        build_context = channel._cached_context  # pylint: disable=protected-access
        context_ref = weakref.ref(build_context) if build_context is not None else None

        del model, build_context
        gc.collect()

        assert context_ref is None or context_ref() is None
        assert channel._cached_context is None  # pylint: disable=protected-access

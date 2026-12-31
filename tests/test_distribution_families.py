"""Unit tests for evaluating many distributions of one type as a batched family."""

from __future__ import annotations

import logging

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.graph.traversal import io_toposort
from pytensor.tensor.basic import Split

from pyhs3.context import Context
from pyhs3.distributions import (
    AsymmetricCrystalBallDist,
    Distributions,
    GaussianDist,
    PolynomialDist,
    RelativisticBreitWignerDist,
    registered_distributions,
)
from pyhs3.distributions.batching import BatchableDistribution
from pyhs3.distributions.core import Distribution
from pyhs3.functions import Functions
from pyhs3.networks import build_dependency_graph, plan_families
from pyhs3.parameter_points import ParameterSet

_EVENTS = np.array([118.0, 122.5, 124.9, 125.2, 127.0, 131.0])


class BatchableBreitWigner(RelativisticBreitWignerDist, BatchableDistribution):
    """RelativisticBreitWignerDist opted into batching, for tests: it has nested fields."""


# HS3 types whose built-in class batches its instances: the math is
# elementwise in every parameter.
_BATCHED_TYPES = {
    "gaussian_dist",
    "normal_dist",
    "exponential_dist",
    "lognormal_dist",
    "landau_dist",
    "generalized_normal_dist",
    "crystalball_dist",
    "crystalball_doublesided_dist",
    "argus_dist",
    "polynomial_dist",
    "chebychev_dist",
    "bernstein_poly_dist",
    "CMS::ggZZ_background_dist",
    "CMS::qqZZ_background_dist",
}


def _observable_context(names=("x",), bounds=(105.0, 160.0)):
    """Context with observables of shape (N, 1) views and their bounds."""
    leaves = {name: pt.dvector(name) for name in names}
    return (
        Context(
            parameters=dict(leaves),
            observables={
                n: (pt.constant(bounds[0]), pt.constant(bounds[1])) for n in names
            },
            views={n: leaf[:, None] for n, leaf in leaves.items()},
        ),
        leaves,
    )


def _crystal_ball(name, m="x"):
    fields = ("m0", "sigma_L", "sigma_R", "alpha_L", "alpha_R", "n_L", "n_R")
    return AsymmetricCrystalBallDist(
        name=name, m=m, **{f: f"{name}_{f}" for f in fields}
    )


_CB_VALUES = {
    "m0": 125.0,
    "sigma_L": 1.6,
    "sigma_R": 1.9,
    "alpha_L": 1.4,
    "alpha_R": 1.7,
    "n_L": 5.0,
    "n_R": 9.0,
}


def _add_crystal_ball_parameters(context, members, rng, free=()):
    """Scalar shape parameters per member: free inputs for names in ``free``."""
    inputs, values = [], {}
    for member in members:
        for field, base in _CB_VALUES.items():
            name = getattr(member, field)
            value = base * (1.0 + 0.05 * rng.standard_normal())
            if field in free:
                var = pt.dscalar(name)
                inputs.append(var)
                values[name] = value
                context.add_parameter(name, var)
            else:
                context.add_parameter(name, pt.constant(value, name=name))
    return inputs, values


def _batched(members, context):
    outputs = type(members[0]).batch_log_expressions(members, context)
    return [outputs[m.name] for m in members]


def _per_member(members, context):
    return [m.log_expression(context) for m in members]


def _has_split(output):
    return any(isinstance(node.op, Split) for node in io_toposort([], [output]))


class TestBatchableDistributionInterface:
    @pytest.mark.parametrize("dist_type", sorted(registered_distributions))
    def test_built_in_distributions_with_elementwise_math_opt_in(self, dist_type):
        """Everything else reduces, indexes, or branches on its structure in Python."""
        cls = registered_distributions[dist_type]
        assert issubclass(cls, BatchableDistribution) == (dist_type in _BATCHED_TYPES)

    @pytest.mark.parametrize("dist_type", sorted(_BATCHED_TYPES))
    def test_batched_built_ins_split_no_normalization_at_breakpoints(self, dist_type):
        """Batched breakpoints are not scalars, which loses the split (bukin_dist)."""
        cls = registered_distributions[dist_type]
        assert cls.breakpoints is Distribution.breakpoints

    def test_a_subclass_opts_in_by_inheritance(self):
        assert issubclass(BatchableBreitWigner, BatchableDistribution)


class TestBatchedDistributionsMatchPerMember:
    def test_crystal_balls_sharing_an_observable(self):
        """Normalised log densities, shape (N, 1) per member, as built one by one."""
        context, leaves = _observable_context()
        members = [_crystal_ball(f"cb{k}") for k in range(3)]
        inputs, values = _add_crystal_ball_parameters(
            context, members, np.random.default_rng(0), free=("m0", "sigma_R")
        )
        fn_inputs = [leaves["x"], *inputs]

        def evaluate(outputs):
            fn = pytensor.function(fn_inputs, outputs, mode="FAST_COMPILE")
            return fn(_EVENTS, *(values[v.name] for v in inputs))

        batched = evaluate(_batched(members, context))
        expected = evaluate(_per_member(members, context))
        for got, want in zip(batched, expected, strict=True):
            assert got.shape == (len(_EVENTS), 1)
            np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_crystal_ball_gradient(self):
        context, leaves = _observable_context()
        members = [_crystal_ball(f"cb{k}") for k in range(2)]
        inputs, values = _add_crystal_ball_parameters(
            context,
            members,
            np.random.default_rng(1),
            free=("m0", "sigma_L", "alpha_R"),
        )

        def gradient(outputs):
            total = pt.sum([pt.sum(o) for o in outputs])
            fn = pytensor.function(
                [leaves["x"], *inputs], pt.grad(total, inputs), mode="FAST_COMPILE"
            )
            return fn(_EVENTS, *(values[v.name] for v in inputs))

        np.testing.assert_allclose(
            gradient(_batched(members, context)),
            gradient(_per_member(members, context)),
            rtol=1e-10,
        )

    def test_scalar_gaussian_constraints_are_built_on_their_own(self):
        """Constraints on parameters stay scalars of their own, for log_prob to stack."""
        alphas = [pt.dscalar(f"alpha_{k}") for k in range(4)]
        context = Context(parameters={a.name: a for a in alphas})
        members = []
        for k, alpha in enumerate(alphas):
            context.add_parameter(f"glob_{k}", pt.constant(0.1 * k, name=f"glob_{k}"))
            members.append(
                GaussianDist(
                    name=f"constr_{k}",
                    x=alpha.name,
                    mean=f"glob_{k}",
                    sigma=1.0 + 0.5 * k,
                )
            )
            for key, tensor in members[-1].constants.items():
                context.add_parameter(key, tensor)
        point = [0.3, -1.2, 2.0, 0.0]

        def evaluate(outputs):
            return pytensor.function(alphas, outputs, mode="FAST_COMPILE")(*point)

        outputs = _batched(members, context)
        assert not any(_has_split(out) for out in outputs)
        batched = evaluate(outputs)
        assert all(np.shape(b) == () for b in batched)
        np.testing.assert_allclose(
            batched, evaluate(_per_member(members, context)), rtol=1e-12
        )

    def test_gaussians_sharing_an_observable(self):
        context, leaves = _observable_context()
        means = [pt.dscalar(f"mu_{k}") for k in range(3)]
        members = []
        for k, mean in enumerate(means):
            context.add_parameter(mean.name, mean)
            context.add_parameter(f"s_{k}", pt.constant(2.0 + k, name=f"s_{k}"))
            members.append(
                GaussianDist(name=f"g{k}", x="x", mean=mean.name, sigma=f"s_{k}")
            )

        def evaluate(outputs):
            fn = pytensor.function([leaves["x"], *means], outputs, mode="FAST_COMPILE")
            return fn(_EVENTS, 124.0, 126.0, 130.0)

        for got, want in zip(
            evaluate(_batched(members, context)),
            evaluate(_per_member(members, context)),
            strict=True,
        ):
            np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_identical_members(self):
        """Members that differ only in name share one expression."""
        context, leaves = _observable_context()
        members = [_crystal_ball("cb0"), _crystal_ball("cb0")]
        members[1] = members[1].model_copy(update={"name": "cb1"})
        _add_crystal_ball_parameters(context, members[:1], np.random.default_rng(2))
        batched = _batched(members, context)
        expected = _per_member(members, context)
        fn = pytensor.function(
            [leaves["x"]], [*batched, *expected], mode="FAST_COMPILE"
        )
        a, b, c, d = fn(_EVENTS)
        np.testing.assert_allclose([a, b], [c, d], rtol=1e-12)


class TestBatchedDistributionFallback:
    def test_different_observables_use_the_per_member_path(self, caplog):
        context, leaves = _observable_context(names=("x", "y"))
        members = [_crystal_ball("cb0", m="x"), _crystal_ball("cb1", m="y")]
        _add_crystal_ball_parameters(context, members, np.random.default_rng(3))
        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)
        assert "cb0" in caplog.text
        fn = pytensor.function(
            [leaves["x"], leaves["y"]],
            [*batched, *_per_member(members, context)],
            mode="FAST_COMPILE",
        )
        a, b, c, d = fn(_EVENTS, _EVENTS + 1.0)
        np.testing.assert_allclose(a, c, rtol=1e-12)
        np.testing.assert_allclose(b, d, rtol=1e-12)

    def test_batched_parameter_uses_the_per_member_path(self, caplog):
        context, leaves = _observable_context()
        members = [_crystal_ball(f"cb{k}") for k in range(2)]
        _add_crystal_ball_parameters(context, members, np.random.default_rng(4))
        scan = pt.dvector("cb0_m0")
        context.add_parameter("cb0_m0", scan[None, :])  # a (1, M) view
        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)
        assert "cb0" in caplog.text
        fn = pytensor.function(
            [leaves["x"], scan],
            [*batched, *_per_member(members, context)],
            mode="FAST_COMPILE",
        )
        a, b, c, d = fn(_EVENTS, np.array([124.0, 125.0, 126.0]))
        np.testing.assert_allclose(a, c, rtol=1e-12)
        np.testing.assert_allclose(b, d, rtol=1e-12)

    def test_a_single_member_is_built_on_its_own(self, caplog):
        context, leaves = _observable_context()
        members = [_crystal_ball("cb0")]
        _add_crystal_ball_parameters(context, members, np.random.default_rng(5))
        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)
        assert "built on its own" not in caplog.text
        fn = pytensor.function(
            [leaves["x"]],
            [*batched, *_per_member(members, context)],
            mode="FAST_COMPILE",
        )
        a, b = fn(_EVENTS)
        np.testing.assert_allclose(a, b, rtol=1e-12)

    def test_nested_fields_use_the_per_member_path(self, caplog):
        context, leaves = _observable_context(bounds=(0.5, 2.0))
        members = [
            BatchableBreitWigner(
                name=f"bw{k}", mass="x", resonance=f"m{k}", channels=[{"Gamma": 0.1}]
            )
            for k in range(2)
        ]
        for k, member in enumerate(members):
            context.add_parameter(f"m{k}", pt.constant(1.0 + 0.1 * k))
            for key, tensor in member.constants.items():
                context.add_parameter(key, tensor)
        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)
        assert "nested fields" in caplog.text
        fn = pytensor.function(
            [leaves["x"]],
            [*batched, *_per_member(members, context)],
            mode="FAST_COMPILE",
        )
        a, b, c, d = fn(np.array([0.8, 1.0, 1.2]))
        np.testing.assert_allclose([a, b], [c, d], rtol=1e-12)

    def test_variates_with_normalization_ranges_use_the_per_member_path(self, caplog):
        """A stacked variate would lose each member's range from the domains."""
        x = pt.dvector("x")
        alphas = [pt.dscalar(f"alpha_{k}") for k in range(2)]
        context = Context(
            parameters={"x": x, **{a.name: a for a in alphas}},
            # An (N, 1) input that is not an observable, so only the
            # variate's range normalizes the members.
            views={"x": x[:, None]},
            normalization_ranges={
                a.name: (pt.constant(-3.0), pt.constant(3.0 + k))
                for k, a in enumerate(alphas)
            },
        )
        # The variate is the ranged parameter; the shared (N, 1) input is the mean.
        members = [
            GaussianDist(name=f"g{k}", x=f"alpha_{k}", mean="x", sigma=1.0 + k)
            for k in range(2)
        ]
        for member in members:
            for key, tensor in member.constants.items():
                context.add_parameter(key, tensor)
        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)
        assert "normalization range from the domains" in caplog.text
        fn = pytensor.function(
            [x, *alphas],
            [*batched, *_per_member(members, context)],
            mode="FAST_COMPILE",
        )
        a, b, c, d = fn(np.array([-1.0, 0.5, 2.0]), 0.3, -0.7)
        np.testing.assert_allclose([a, b], [c, d], rtol=1e-12)

    def test_list_valued_fields_are_stacked_element_by_element(self, caplog):
        context, leaves = _observable_context()
        members = [
            PolynomialDist(name=f"poly{k}", x="x", coefficients=[f"a{k}", f"b{k}"])
            for k in range(2)
        ]
        for k in range(2):
            context.add_parameter(f"a{k}", pt.constant(1.0 + k))
            context.add_parameter(f"b{k}", pt.constant(0.01 * (k + 1)))
        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)
        assert "built on its own" not in caplog.text
        assert all(_has_split(out) for out in batched)
        fn = pytensor.function(
            [leaves["x"]],
            [*batched, *_per_member(members, context)],
            mode="FAST_COMPILE",
        )
        a, b, c, d = fn(_EVENTS)
        np.testing.assert_allclose([a, b], [c, d], rtol=1e-12)

    def test_shared_input_without_a_batch_axis_uses_the_per_member_path(self, caplog):
        """A shared mean of shape (M,) has no length-1 axis to stack members on."""
        context, leaves = _observable_context()
        members = [
            GaussianDist(name=f"g{k}", x="x", mean="mu", sigma=f"s{k}")
            for k in range(2)
        ]
        mu = pt.dvector("mu")
        context.add_parameter("mu", mu)
        for k in range(2):
            context.add_parameter(f"s{k}", pt.constant(2.0 + k))
        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)
        assert "has no length-1 batch axis" in caplog.text
        fn = pytensor.function(
            [leaves["x"], mu],
            [*batched, *_per_member(members, context)],
            mode="FAST_COMPILE",
        )
        a, b, c, d = fn(_EVENTS, np.full(_EVENTS.shape, 125.0))
        np.testing.assert_allclose([a, b], [c, d], rtol=1e-12)


class TestPlanDistributionFamilies:
    def test_distributions_feeding_one_root_form_a_family(self):
        distributions = Distributions(
            [
                GaussianDist(name="g0", x="x", mean="mu0", sigma=1.0),
                GaussianDist(name="g1", x="x", mean="mu1", sigma=2.0),
                {
                    "name": "mix",
                    "type": "mixture_dist",
                    "summands": ["g0", "g1"],
                    "coefficients": ["c0"],
                    "extended": False,
                },
            ]
        )
        functions = Functions([])
        graph, _ = build_dependency_graph(
            ParameterSet(name="p", parameters=[]), functions, distributions
        )
        families = plan_families(graph, [*functions, *distributions], ["mix"])

        assert [sorted(f.members) for f in families] == [["g0", "g1"]]
        assert families[0].kind is GaussianDist
        assert graph.predecessors("g0") == [families[0].name]

    def test_distributions_outside_the_graph_or_any_root_are_left_alone(self):
        distributions = Distributions(
            [
                GaussianDist(name="g0", x="x", mean="mu0", sigma=1.0),
                GaussianDist(name="g1", x="x", mean="mu1", sigma=2.0),
            ]
        )
        functions = Functions([])
        graph, _ = build_dependency_graph(
            ParameterSet(name="p", parameters=[]), functions, distributions
        )
        outside = GaussianDist(name="elsewhere", x="x", mean="mu2", sigma=1.0)

        assert plan_families(graph, [*distributions, outside], ["no_such_root"]) == []
        assert "elsewhere" not in graph


class TestBatchedDistributionSubBatches:
    def test_shapes_batch_and_constraints_of_one_class_stay_scalars(self, caplog):
        """Members using an observable form a batch; members of parameters only do not."""
        context, leaves = _observable_context()
        alphas = [pt.dscalar(f"alpha_{k}") for k in range(2)]
        means = [pt.dscalar(f"mu_{k}") for k in range(2)]
        for var in (*alphas, *means):
            context.add_parameter(var.name, var)
        members = [
            GaussianDist(name=f"shape_{k}", x="x", mean=f"mu_{k}", sigma=2.0 + k)
            for k in range(2)
        ] + [
            GaussianDist(name=f"constr_{k}", x=f"alpha_{k}", mean=0.0, sigma=1.0)
            for k in range(2)
        ]
        for member in members:
            for key, tensor in member.constants.items():
                context.add_parameter(key, tensor)

        with caplog.at_level(logging.DEBUG, logger="pyhs3.distributions.batching"):
            batched = _batched(members, context)

        assert "built on its own" not in caplog.text
        splits = {
            id(node)
            for out in batched
            for node in io_toposort([], [out])
            if isinstance(node.op, Split)
        }
        assert len(splits) == 1  # the shapes' batch
        assert not any(_has_split(out) for out in batched[2:])
        inputs = [leaves["x"], *alphas, *means]
        fn = pytensor.function(
            inputs, [*batched, *_per_member(members, context)], mode="FAST_COMPILE"
        )
        out = fn(_EVENTS, 0.4, -1.1, 124.0, 127.0)
        for got, want in zip(out[:4], out[4:], strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-12)

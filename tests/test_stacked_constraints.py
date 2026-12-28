"""Scalar auxiliary constraints and their joint likelihood."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.graph.basic import equal_computations
from pytensor.graph.traversal import ancestors, applys_between, explicit_graph_inputs
from pytensor.scalar.basic import Log
from pytensor.scalar.math import GammaLn
from pytensor.tensor.elemwise import Elemwise

import pyhs3
from pyhs3.context import Context
from pyhs3.distributions import (
    Distribution,
    GaussianDist,
    LogNormalDist,
    PoissonContinuousDist,
    PoissonDist,
)
from pyhs3.nll_graph import on_parameter_vector, vectorize_stacks


def test_vectorize_matching_expressions():
    a, b, c, d = pt.dscalars("a", "b", "c", "d")
    original = pt.stack([pt.exp(a * b), pt.exp(c * d)])
    expected = pt.exp(pt.stack([a, c]) * pt.stack([b, d]))
    assert equal_computations([vectorize_stacks(original)], [expected])


def test_vectorize_interleaved_groups():
    a, b, c, d = inputs = pt.dscalars("a", "b", "c", "d")
    # Two groups, shared parameters and an unmatched scalar. The
    # permutation is not its own inverse, and the weights make order matter.
    original = pt.stack([pt.exp(a), b * c, a, pt.exp(d), pt.exp(b), a * b])
    result = vectorize_stacks(original)
    assert result.type == original.type
    weights = np.arange(1.0, 7.0)
    reference = pt.grad((original * weights).sum(), inputs)
    gradient = pt.grad((result * weights).sum(), inputs)
    fn = pytensor.function(
        inputs, [original, result, *reference, *gradient], mode="FAST_COMPILE"
    )
    expected, actual, *grads = fn(0.3, 0.6, 0.7, -0.5)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(grads[4:], grads[:4])


def test_parameter_vector_keeps_data_constants_in_a_stack():
    """A stack holding a constant to replace later keeps that constant."""
    mu = pt.dscalar("mu")
    observed = pt.constant(np.float64(2.0))
    nll = pt.sum(
        (pt.stack([mu, mu]) - pt.stack([observed, pt.constant(np.float64(3.0))])) ** 2
    )
    x = pt.tensor("x", shape=(1,), dtype="float64")
    kept = on_parameter_vector(nll, x, [mu], {}, keep=[observed])
    absorbed = on_parameter_vector(nll, x, [mu], {})
    assert observed in set(ancestors([kept]))
    assert observed not in set(ancestors([absorbed]))
    np.testing.assert_allclose(kept.eval({x: [1.0]}), absorbed.eval({x: [1.0]}))


#: Each elementwise constraint type, with a value range per field that keeps
#: its log-density finite.
ELEMENTWISE = {
    GaussianDist: {"x": (-2.0, 2.0), "mean": (-1.0, 1.0), "sigma": (0.5, 2.0)},
    PoissonDist: {"x": (1.0, 30.0), "mean": (1.0, 30.0)},
    PoissonContinuousDist: {"x": (1.0, 30.0), "mean": (1.0, 30.0)},
    LogNormalDist: {"x": (0.5, 3.0), "mu": (-0.5, 0.5), "sigma": (0.5, 2.0)},
}


def members_and_context(
    kind: type[Distribution], k: int
) -> tuple[list[Distribution], Context, list[str]]:
    """``k`` instances of ``kind``, each naming its own scalar inputs."""
    fields = ELEMENTWISE[kind]
    members = [
        kind.model_validate(
            {"name": f"c{i}", **{field: f"{field}_{i}" for field in fields}}
        )
        for i in range(k)
    ]
    names = [f"{field}_{i}" for i in range(k) for field in fields]
    return members, Context(parameters={n: pt.dscalar(n) for n in names}), names


def random_values(kind: type[Distribution], names: list[str], rng) -> list[float]:
    ranges = ELEMENTWISE[kind]
    return [rng.uniform(*ranges[name.rsplit("_", 1)[0]]) for name in names]


@pytest.mark.parametrize("kind", list(ELEMENTWISE), ids=lambda c: c.__name__)
class TestStackedLogLikelihood:
    def test_is_the_sum_of_the_members_log_densities(self, kind):
        members, context, names = members_and_context(kind, 5)
        stacked = kind.stacked_log_likelihood(members, context)
        reference = pt.add(*(m.log_expression(context) for m in members))
        inputs = [context[n] for n in names]
        fn = pytensor.function(
            inputs,
            [
                stacked,
                reference,
                *pt.grad(stacked, inputs),
                *pt.grad(reference, inputs),
            ],
        )
        rng = np.random.default_rng(7)
        for _ in range(3):
            got, want, *grads = fn(*random_values(kind, names, rng))
            assert stacked.ndim == 0
            assert got == pytest.approx(want, rel=1e-12)
            np.testing.assert_allclose(
                grads[: len(names)], grads[len(names) :], rtol=1e-12, atol=1e-14
            )

    def test_is_elementwise(self, kind):
        assert kind.elementwise

    def test_members_with_a_vector_input_are_not_stackable(self, kind):
        members, context, names = members_and_context(kind, 2)
        assert all(m.stackable(context) for m in members)
        context = Context(
            parameters={
                **{n: context[n] for n in names},
                names[0]: pt.dvector(names[0]),
            }
        )
        assert not members[0].stackable(context)
        assert members[1].stackable(context)


def test_a_type_that_is_not_elementwise_is_not_stackable():
    uniform = pyhs3.distributions.UniformDist(name="u", x="x")
    assert not type(uniform).elementwise
    assert not uniform.stackable(Context(parameters={"x": pt.dscalar("x")}))


def hifa_spec(n_normsys: int) -> dict[str, Any]:
    """One channel of 4 bins with ``n_normsys`` normsys and a shapesys."""
    signal = [5.0, 6.0, 7.0, 8.0]
    background = [50.0, 52.0, 54.0, 56.0]
    return {
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "signal",
                        "data": signal,
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None},
                            *(
                                {
                                    "name": f"np_{k}",
                                    "type": "normsys",
                                    "data": {"hi": 1.0 + 0.01 * (k + 1), "lo": 0.98},
                                }
                                for k in range(n_normsys)
                            ),
                        ],
                    },
                    {
                        "name": "background",
                        "data": background,
                        "modifiers": [
                            {
                                "name": "shape",
                                "type": "shapesys",
                                "data": [0.05 * v for v in background],
                            }
                        ],
                    },
                ],
            }
        ],
        "observations": [
            {
                "name": "SR",
                "data": [s + b for s, b in zip(signal, background, strict=True)],
            }
        ],
        "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    }


def hifa_model(n_normsys: int) -> pyhs3.Model:
    return pyhs3.from_hifa(hifa_spec(n_normsys)).model("meas", progress=False)


def elemwise_nodes(output, scalar_op: type) -> int:
    """Number of elementwise ``scalar_op`` operations in ``output``'s graph."""
    return sum(
        isinstance(node.op, Elemwise) and isinstance(node.op.scalar_op, scalar_op)
        for node in applys_between(list(explicit_graph_inputs([output])), [output])
    )


class TestModelStacksConstraints:
    def test_log_prob_is_the_sum_of_the_terms(self):
        model = hifa_model(6)
        aux_names = [
            a if isinstance(a, str) else a.name
            for a in model._likelihood.aux_distributions
        ]
        reference = pt.add(
            *model._hfdc_log_poisson.values(),
            *(model.log_distributions[name] for name in aux_names),
        )
        inputs = list(explicit_graph_inputs([model.log_prob, reference]))
        fn = pytensor.function(inputs, [model.log_prob, reference])
        rng = np.random.default_rng(5)
        for _ in range(3):
            values = [np.asarray(rng.uniform(0.8, 1.2), dtype=v.dtype) for v in inputs]
            got, want = fn(*values)
            assert got == pytest.approx(want, rel=1e-12)

    def test_constraint_graph_does_not_grow_with_the_number_of_constraints(self):
        """The shapesys constraints of 4 bins are one Poisson evaluation, as
        are the Gaussian constraints of 2 or 20 normsys: the graph keeps its
        number of operations of each kind."""
        small, large = hifa_model(2), hifa_model(20)
        # One gammaln in the channel's Poisson term, one for the shapesys
        # constraints.
        assert elemwise_nodes(small.log_prob, GammaLn) == 2
        assert elemwise_nodes(large.log_prob, GammaLn) == 2
        # Each Gaussian evaluation takes one log of its width.
        assert elemwise_nodes(small.log_prob, Log) == elemwise_nodes(
            large.log_prob, Log
        )

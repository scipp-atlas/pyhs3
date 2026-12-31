"""Structure of the graph Model.compile_nll compiles with the C backend.

The C backend compiles one module per distinct operation, and a variadic
operation (``MakeVector``, an elementwise ``Add`` or ``Mul``) is distinct for
each number of inputs. These tests pin the graph shapes that keep the number
of modules, and so the cold compile time, from growing with the number of
parameters and constraint terms.
"""

from __future__ import annotations

import numpy as np
import pytensor.scalar as ps
import pytest
from pytensor.tensor.basic import MakeVector
from pytensor.tensor.elemwise import Elemwise

import pyhs3

NBINS = 200


def wide_channel_model(modifier: str = "staterror") -> pyhs3.Model:
    """One channel of ``NBINS`` bins: a free ``mu`` and one nuisance parameter per bin.

    The channel stacks its ``NBINS + 1`` parameters and the likelihood
    sums ``NBINS`` constraint terms.
    """
    spec = {
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "background",
                        "data": [50.0] * NBINS,
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None},
                            {
                                "name": "stat",
                                "type": modifier,
                                "data": [5.0] * NBINS,
                            },
                        ],
                    }
                ],
            }
        ],
        "observations": [{"name": "SR", "data": [52.0] * NBINS}],
        "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    }
    return pyhs3.from_hifa(spec).model("meas", progress=False)


@pytest.fixture(scope="module")
def model() -> pyhs3.Model:
    return wide_channel_model()


@pytest.fixture(scope="module")
def nll(model):
    return model.compile_nll()


def compiled_nodes(nll):
    # The C backend's compiled function is a PyTensor Function; CompiledNLL
    # exposes no public handle on it.
    return nll._fn.maker.fgraph.apply_nodes


def parameter_stacks(nll):
    """MakeVector nodes of floats; integer ones compute shapes."""
    return [
        node
        for node in compiled_nodes(nll)
        if isinstance(node.op, MakeVector) and node.outputs[0].dtype == "float64"
    ]


class TestParameterVector:
    def test_parameters_are_gathered_not_stacked(self, nll):
        """Each stack of parameters is one gather from the parameter vector,
        and the gradient is taken with respect to that vector, so no
        MakeVector of parameters is left to compile."""
        assert parameter_stacks(nll) == []

    def test_shapesys_means_are_vectorized(self):
        """A shapesys mean is gamma * tau per bin. Compile one vector product."""
        nll = wide_channel_model("shapesys").compile_nll()
        assert parameter_stacks(nll) == []

    def test_fixed_parameters_are_gathered_too(self, model):
        """A fixed parameter in a stack is read from the constants that
        follow the free parameters, not stacked."""
        nll = model.compile_nll(fixed={"mu": 1.1})
        assert parameter_stacks(nll) == []

    def test_fixed_parameter_keeps_the_value(self, model, nll):
        fixed = model.compile_nll(fixed={"mu": 1.1})
        point = {name: 1.0 + 0.001 * i for i, name in enumerate(nll.parameter_names)}
        point["mu"] = 1.1
        free = {name: value for name, value in point.items() if name != "mu"}

        value, grad = fixed.value_and_grad(fixed.to_vector(free))
        full_value, full_grad = nll.value_and_grad(nll.to_vector(point))

        assert value == pytest.approx(full_value, rel=1e-12)
        keep = [nll.parameter_names.index(name) for name in fixed.parameter_names]
        np.testing.assert_allclose(grad, full_grad[keep], rtol=1e-10)

    def test_gradient_matches_finite_differences(self, nll):
        rng = np.random.default_rng(7)
        x = np.asarray(nll.initial) + rng.uniform(-0.05, 0.05, len(nll.initial))
        _, grad = nll.value_and_grad(x)
        step = 1e-6
        for i in rng.choice(len(x), size=5, replace=False):
            shift = np.zeros_like(x)
            shift[i] = step
            numeric = (nll.value(x + shift) - nll.value(x - shift)) / (2 * step)
            assert grad[i] == pytest.approx(numeric, rel=1e-5, abs=1e-6)

    @pytest.mark.slow
    def test_hessian_matches_finite_differences_of_the_gradient(self, nll):
        x = np.asarray(nll.initial, dtype=float)
        hessian = nll.hessian(x)
        assert hessian.shape == (len(x), len(x))
        step = 1e-6
        for i in (0, 1, len(x) - 1):
            shift = np.zeros_like(x)
            shift[i] = step
            numeric = (nll.grad(x + shift) - nll.grad(x - shift)) / (2 * step)
            np.testing.assert_allclose(hessian[:, i], numeric, rtol=1e-5, atol=1e-6)


class TestWideElementwise:
    @pytest.mark.parametrize("scalar_op", [ps.Add, ps.Mul])
    def test_no_sum_or_product_of_more_than_eight_inputs(self, nll, scalar_op):
        """Wide sums are split into a tree of at most eight inputs per node,
        so their compiled modules are shared rather than one per width."""
        widths = [
            len(node.inputs)
            for node in compiled_nodes(nll)
            if isinstance(node.op, Elemwise)
            and isinstance(node.op.scalar_op, scalar_op)
        ]
        assert max(widths) <= 8

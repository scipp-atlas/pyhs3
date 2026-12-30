"""
Vectorised HistFactory yields ("model as data", issue #487).

A channel's expected yields are built from index arrays and coefficient
tables, so the graph does not grow with the number of modifier entries. The
per-entry path, which builds one subgraph per modifier entry, stays the
reference: the vectorised yields must agree with it, in value and in
gradient, to rounding.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.graph.basic import equal_computations
from pytensor.graph.traversal import applys_between, explicit_graph_inputs
from pytensor.tensor.subtensor import AdvancedIncSubtensor

import pyhs3
from pyhs3.base import stack_scalars
from pyhs3.compiled import default_nll_mode
from pyhs3.context import Context
from pyhs3.distributions import HistFactoryDistChannel
from pyhs3.distributions.histfactory import joint_log_likelihood
from pyhs3.distributions.histfactory.kernel import (
    HistFactoryKernel,
    padded_index,
    row_products,
)
from pyhs3.functions import HistFactoryFunction

#: Every descriptor pyhs3 evaluates, keyed by the ROOT interpolation code
#: each reproduces, plus the two whose ``out`` continues their ``in``.
DESCRIPTORS = {
    "code0": {"type": "add", "in": "poly1", "out": None},
    "code1": {"type": "mult", "in": "exp", "out": None},
    "code2": {"type": "add", "in": "poly2", "out": "poly1"},
    "code4": {"type": "add", "in": "poly6", "out": "poly1"},
    "code5": {"type": "mult", "in": "poly6", "out": "exp"},
    "code6": {"type": "mult", "in": "poly6", "out": "poly1"},
    "add-poly1-poly1": {"type": "add", "in": "poly1", "out": "poly1"},
    "mult-exp-exp": {"type": "mult", "in": "exp", "out": "exp"},
}

#: The descriptors of type ``mult``, which make a ``histosys`` multiplicative.
MULTIPLICATIVE = {name: d for name, d in DESCRIPTORS.items() if d["type"] == "mult"}

CODE5 = DESCRIPTORS["code5"]


def normfactor(parameter: str) -> dict[str, Any]:
    return {"type": "normfactor", "parameters": [parameter]}


def normsys(
    parameter: str, hi: float, lo: float, interpolation: dict[str, Any] | None = None
) -> dict[str, Any]:
    modifier: dict[str, Any] = {
        "type": "normsys",
        "parameters": [parameter],
        "data": {"hi": hi, "lo": lo},
    }
    if interpolation is not None:
        modifier["interpolation"] = interpolation
    return modifier


def histosys(
    parameter: str,
    hi: list[float],
    lo: list[float],
    interpolation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    modifier: dict[str, Any] = {
        "type": "histosys",
        "parameters": [parameter],
        "data": {"hi": {"contents": hi}, "lo": {"contents": lo}},
    }
    if interpolation is not None:
        modifier["interpolation"] = interpolation
    return modifier


def per_bin(kind: str, prefix: str, nbins: int) -> dict[str, Any]:
    return {"type": kind, "parameters": [f"{prefix}_{b}" for b in range(nbins)]}


def channel(
    samples: list[dict[str, Any]],
    nbins: int,
    *,
    axes: list[dict[str, Any]] | None = None,
    default_interpolation: dict[str, Any] | None = CODE5,
) -> HistFactoryDistChannel:
    spec: dict[str, Any] = {
        "name": "SR",
        "axes": axes or [{"name": "x", "min": 0.0, "max": 1.0, "nbins": nbins}],
        "samples": samples,
    }
    if default_interpolation is not None:
        spec["default_interpolation"] = default_interpolation
    return HistFactoryDistChannel(**spec)


def scalar_context(dist: HistFactoryDistChannel) -> tuple[list[str], Context]:
    """One float64 scalar input per parameter of ``dist``'s modifiers."""
    names = sorted(p for p in dist.parameters if not p.endswith("_observed"))
    return names, Context(parameters={name: pt.dscalar(name) for name in names})


def random_point(names: list[str], rng: np.random.Generator) -> dict[str, float]:
    """Interpolation parameters across [-2.5, 2.5] (inside, on and outside
    the interpolating region), factors in [0.5, 1.5]."""
    point = {}
    for name in names:
        if name.startswith("alpha"):
            point[name] = float(rng.uniform(-2.5, 2.5))
        else:
            point[name] = float(rng.uniform(0.5, 1.5))
    return point


def boundary_points(names: list[str]) -> list[dict[str, float]]:
    """Every interpolation parameter at 0, +-1 (the piece boundaries) and
    +-1e-3, factors at 1."""
    return [
        {name: (value if name.startswith("alpha") else 1.0) for name in names}
        for value in (0.0, 1.0, -1.0, 1e-3, -1e-3)
    ]


def rates_and_jacobian(rates, names, context, points):
    """Rates, shape (B,), and their Jacobian, shape (B, P), at each point."""
    inputs = [context[name] for name in names]
    outputs = [rates]
    if inputs:
        outputs += pytensor.gradient.jacobian(rates, inputs)
    fn = pytensor.function(inputs, outputs)
    results = []
    for point in points:
        values = fn(*(point[name] for name in names))
        jacobian = np.stack(values[1:], axis=1) if inputs else np.empty((0,))
        results.append((values[0], jacobian))
    return results


def assert_paths_agree(dist: HistFactoryDistChannel, seed: int = 0) -> None:
    """The vectorised yields equal the per-entry yields in value and gradient."""
    names, context = scalar_context(dist)
    total_bins = dist.axes.get_total_bins()
    rng = np.random.default_rng(seed)
    points = boundary_points(names) + [random_point(names, rng) for _ in range(4)]
    vectorised = dist._compute_expected_rates_vectorised(context)
    per_entry = dist._compute_expected_rates_per_entry(context, total_bins)
    got = rates_and_jacobian(vectorised, names, context, points)
    want = rates_and_jacobian(per_entry, names, context, points)
    for (value, jacobian), (ref_value, ref_jacobian) in zip(got, want, strict=True):
        assert value.shape == (total_bins,)
        np.testing.assert_allclose(value, ref_value, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(jacobian, ref_jacobian, rtol=1e-12, atol=1e-14)


def count_nodes(output) -> int:
    return len(list(applys_between(list(explicit_graph_inputs([output])), [output])))


class TestKernelHelpers:
    def test_padded_index_groups_columns_by_row(self):
        index = padded_index([2, 0, 2, 2], [7, 8, 9, 10], n_rows=3, pad=-1)
        # Row 2 has three columns, so the width rounds up to four.
        np.testing.assert_array_equal(
            index,
            [[8, -1, -1, -1], [-1, -1, -1, -1], [7, 9, 10, -1]],
        )

    def test_padded_index_without_columns(self):
        assert padded_index([], [], n_rows=3, pad=0) is None

    @pytest.mark.parametrize("width", [1, 2, 4, 8])
    def test_row_products(self, width):
        rng = np.random.default_rng(width)
        values = rng.uniform(-2.0, 2.0, size=9)
        table = np.append(values, 1.0)  # (10,): the last slot pads
        index = rng.integers(0, 10, size=(5, width))
        got = row_products(pt.as_tensor_variable(table), index).eval()
        np.testing.assert_allclose(got, np.prod(table[index], axis=1), rtol=1e-15)

    @pytest.mark.parametrize("n", [1, 128, 129, 300])
    def test_stack_scalars(self, n):
        scalars = [pt.dscalar(f"x{i}") for i in range(n)]
        values = np.arange(n, dtype=float)
        stacked = stack_scalars(scalars)
        fn = pytensor.function(scalars, stacked, mode=default_nll_mode())
        np.testing.assert_array_equal(fn(*values), values)

    def test_channel_with_hundreds_of_parameters_compiles_with_the_c_backend(self):
        """The kernel gathers 300 parameters; one MakeVector of them would
        exceed clang's limit of 256 nested brackets in the generated C code."""
        nominal = np.linspace(1.0, 30.0, 300)
        dist = channel(
            [
                {
                    "name": "a",
                    "data": {"contents": nominal.tolist()},
                    "modifiers": [per_bin("staterror", "gamma", 300)],
                }
            ],
            nbins=300,
        )
        names, context = scalar_context(dist)
        rates = dist._compute_expected_rates_vectorised(context)
        inputs = [context[name] for name in names]
        fn = pytensor.function(inputs, rates, mode=default_nll_mode())
        # names are sorted, gamma_0, gamma_1, gamma_10, ...: set gamma_b = b.
        gammas = [float(name.removeprefix("gamma_")) for name in names]
        np.testing.assert_allclose(fn(*gammas), nominal * np.arange(300), rtol=1e-15)


@pytest.mark.slow
class TestVectorisedMatchesPerEntry:
    """Values and gradients of both paths agree for every modifier mix."""

    @pytest.mark.parametrize("name", DESCRIPTORS)
    def test_normsys_of_each_descriptor(self, name):
        interpolation = DESCRIPTORS[name]
        dist = channel(
            [
                {
                    "name": "sig",
                    "data": {"contents": [5.0, 8.0, 3.0]},
                    "modifiers": [
                        normfactor("mu"),
                        normsys("alpha_a", 1.1, 0.9, interpolation),
                        normsys("alpha_b", 1.3, 0.85, interpolation),
                        # A one-sided variation: both lie on the same side.
                        normsys("alpha_c", 1.05, 1.02, interpolation),
                    ],
                },
                {
                    "name": "bkg",
                    "data": {"contents": [50.0, 40.0, 30.0]},
                    "modifiers": [
                        normsys("alpha_a", 1.2, 0.7, interpolation),
                        normsys("alpha_d", 0.95, 1.08, interpolation),
                    ],
                },
            ],
            nbins=3,
        )
        assert_paths_agree(dist)

    @pytest.mark.parametrize("name", DESCRIPTORS)
    def test_histosys_of_each_descriptor(self, name):
        interpolation = DESCRIPTORS[name]
        dist = channel(
            [
                {
                    "name": "sig",
                    "data": {"contents": [5.0, 8.0, 3.0]},
                    "modifiers": [
                        normfactor("mu"),
                        histosys(
                            "alpha_a", [6.0, 8.5, 3.1], [4.5, 7.0, 2.0], interpolation
                        ),
                        histosys(
                            "alpha_b", [5.2, 9.0, 2.5], [4.9, 7.9, 3.3], interpolation
                        ),
                    ],
                },
                {
                    "name": "bkg",
                    "data": {"contents": [50.0, 40.0, 30.0]},
                    "modifiers": [
                        histosys(
                            "alpha_a",
                            [55.0, 41.0, 33.0],
                            [44.0, 38.0, 27.0],
                            interpolation,
                        ),
                    ],
                },
            ],
            nbins=3,
            default_interpolation=None,
        )
        assert_paths_agree(dist)

    @pytest.mark.parametrize("name", MULTIPLICATIVE)
    def test_multiplicative_and_additive_histosys_with_zero_nominal_bins(self, name):
        """A mult histosys next to an add histosys and a normsys, on bins
        whose nominal is 0, where the mult factor is 1."""
        dist = channel(
            [
                {
                    "name": "sig",
                    "data": {"contents": [0.0, 8.0, 3.0]},
                    "modifiers": [
                        normfactor("mu"),
                        histosys(
                            "alpha_a",
                            [2.0, 8.5, 3.1],
                            [0.0, 7.0, 2.0],
                            DESCRIPTORS[name],
                        ),
                        histosys(
                            "alpha_b",
                            [0.5, 9.0, 2.5],
                            [0.2, 7.9, 3.3],
                            DESCRIPTORS["code4"],
                        ),
                        normsys("alpha_c", 1.1, 0.9),
                    ],
                },
                {
                    "name": "bkg",
                    "data": {"contents": [50.0, 0.0, 30.0]},
                    "modifiers": [
                        histosys(
                            "alpha_a",
                            [55.0, 0.0, 33.0],
                            [44.0, 0.0, 27.0],
                            DESCRIPTORS[name],
                        ),
                        histosys(
                            "alpha_d",
                            [52.0, 1.0, 31.0],
                            [47.0, 0.0, 29.0],
                            DESCRIPTORS[name],
                        ),
                    ],
                },
            ],
            nbins=3,
        )
        assert_paths_agree(dist)

    def test_every_modifier_type_together(self):
        """normfactor (one twice), normsys of two descriptors, histosys,
        shapefactor, the deprecated shapesys alias and staterror, on a 2D
        binning, with a sample that has no modifiers."""
        axes = [
            {"name": "x", "min": 0.0, "max": 1.0, "nbins": 2},
            {"name": "y", "min": 0.0, "max": 1.0, "nbins": 3},
        ]
        with pytest.warns(FutureWarning, match="shapesys"):
            dist = channel(
                [
                    {
                        "name": "sig",
                        "data": {"contents": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
                        "modifiers": [
                            normfactor("mu"),
                            normfactor("mu"),
                            normsys("alpha_ns", 1.1, 0.92),
                            normsys("alpha_lin", 1.2, 0.9, DESCRIPTORS["code0"]),
                            histosys(
                                "alpha_hs",
                                [1.1, 2.3, 3.0, 4.4, 5.1, 6.6],
                                [0.9, 1.8, 2.9, 3.5, 4.8, 5.7],
                                DESCRIPTORS["code4"],
                            ),
                            per_bin("staterror", "gamma_stat", 6),
                        ],
                    },
                    {
                        "name": "bkg",
                        "data": {"contents": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0]},
                        "modifiers": [
                            normsys("alpha_ns", 1.05, 0.97),
                            per_bin("shapefactor", "sf", 6),
                            per_bin("shapesys", "gamma_shape", 6),
                            per_bin("staterror", "gamma_stat", 6),
                        ],
                    },
                    {"name": "fixed", "data": {"contents": [0.5] * 6}},
                ],
                nbins=6,
                axes=axes,
            )
        assert_paths_agree(dist)

    @pytest.mark.parametrize("entries", [1, 2, 3, 5, 8, 9, 17])
    def test_any_number_of_factors_per_sample(self, entries):
        """The product of a sample's factors pads to a power of two."""
        rng = np.random.default_rng(entries)
        modifiers = [
            normsys(f"alpha_{k}", *rng.uniform([1.01, 0.8], [1.2, 0.99]))
            for k in range(entries)
        ]
        dist = channel(
            [
                {"name": "a", "data": {"contents": [3.0, 4.0]}, "modifiers": modifiers},
                {
                    "name": "b",
                    "data": {"contents": [7.0, 1.0]},
                    "modifiers": modifiers[:1],
                },
            ],
            nbins=2,
        )
        assert_paths_agree(dist)

    @pytest.mark.parametrize("lo", [0.0, -0.2])
    def test_non_positive_normsys_lo(self, lo):
        dist = channel(
            [
                {
                    "name": "sig",
                    "data": {"contents": [5.0, 8.0]},
                    "modifiers": [normsys("alpha_a", 1.3, lo)],
                }
            ],
            nbins=2,
        )
        names, context = scalar_context(dist)
        vectorised = dist._compute_expected_rates_vectorised(context)
        per_entry = dist._compute_expected_rates_per_entry(context, 2)
        # Inside the polynomial region, where both are finite.
        points = [{"alpha_a": value} for value in (-0.7, -0.2, 0.0, 0.4, 1.5)]
        got = rates_and_jacobian(vectorised, names, context, points)
        want = rates_and_jacobian(per_entry, names, context, points)
        for (value, jac), (ref_value, ref_jac) in zip(got, want, strict=True):
            np.testing.assert_allclose(value, ref_value, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(jac, ref_jac, rtol=1e-12, atol=1e-14)

    def test_channel_without_modifiers(self):
        dist = channel(
            [
                {"name": "a", "data": {"contents": [3.0, 4.0]}},
                {"name": "b", "data": {"contents": [1.0, 2.0]}},
            ],
            nbins=2,
        )
        _, context = scalar_context(dist)
        rates = dist._compute_expected_rates_vectorised(context)
        np.testing.assert_array_equal(rates.eval(), [4.0, 6.0])

    def test_histfactory_function_uses_the_same_yields(self):
        """The ``histfactory`` function shares the prediction."""
        spec = {
            "name": "f",
            "axes": [{"name": "x", "min": 0.0, "max": 1.0, "nbins": 2}],
            "default_interpolation": CODE5,
            "samples": [
                {
                    "name": "a",
                    "data": {"contents": [3.0, 4.0]},
                    "modifiers": [normfactor("mu"), normsys("alpha", 1.2, 0.9)],
                }
            ],
        }
        function = HistFactoryFunction(**spec)
        context = Context(
            parameters={"mu": pt.dscalar("mu"), "alpha": pt.dscalar("alpha")}
        )
        value = function.expression(context)
        reference = function._compute_expected_rates_per_entry(context, 2)
        fn = pytensor.function([context["mu"], context["alpha"]], [value, reference])
        got, want = fn(1.3, 0.4)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


class TestPathChoice:
    def test_scalar_parameters_take_the_vectorised_path(self):
        dist = channel(
            [
                {
                    "name": "a",
                    "data": {"contents": [3.0, 4.0]},
                    "modifiers": [normfactor("mu"), normsys("alpha", 1.2, 0.9)],
                }
            ],
            nbins=2,
        )
        _, context = scalar_context(dist)
        chosen = dist._compute_expected_rates(context, 2)
        vectorised = dist._compute_expected_rates_vectorised(context)
        assert equal_computations([chosen], [vectorised])

    def test_non_scalar_parameter_takes_the_per_entry_path(self):
        """A parameter that is not a scalar cannot be gathered into the
        parameter vector of the kernel, so the per-entry path builds it."""
        dist = channel(
            [
                {
                    "name": "a",
                    "data": {"contents": [3.0, 4.0]},
                    "modifiers": [normfactor("mu"), normsys("alpha", 1.2, 0.9)],
                }
            ],
            nbins=2,
        )
        context = Context(
            parameters={"mu": pt.dvector("mu"), "alpha": pt.dscalar("alpha")}
        )
        chosen = dist._compute_expected_rates(context, 2)
        per_entry = dist._compute_expected_rates_per_entry(context, 2)
        assert equal_computations([chosen], [per_entry])

    def test_wrong_number_of_bins_is_an_error(self):
        dist = channel(
            [{"name": "a", "data": {"contents": [3.0, 4.0]}, "modifiers": []}],
            nbins=3,
        )
        _, context = scalar_context(dist)
        with pytest.raises(ValueError, match=r"Sample 'a' has 2 bins, expected 3"):
            dist._compute_expected_rates_vectorised(context)


class TestGraphSize:
    @staticmethod
    def many_normsys(n_parameters: int) -> HistFactoryDistChannel:
        """Three samples of four bins; every normsys acts on every sample."""
        samples = []
        for s in range(3):
            modifiers = [normfactor("mu")]
            modifiers += [
                normsys(
                    f"alpha_{k}", 1.0 + 0.01 * (k % 7 + 1), 1.0 - 0.01 * (k % 5 + 1)
                )
                for k in range(n_parameters)
            ]
            modifiers += [
                histosys(
                    f"alpha_hs_{k}",
                    [11.0 + s, 12.0, 13.0, 14.0],
                    [9.0 - s, 8.0, 7.0, 6.0],
                    DESCRIPTORS["code4"],
                )
                for k in range(n_parameters // 4)
            ]
            modifiers.append(per_bin("staterror", "gamma_stat", 4))
            samples.append(
                {
                    "name": f"s{s}",
                    "data": {"contents": [10.0, 10.0, 10.0, 10.0]},
                    "modifiers": modifiers,
                }
            )
        return channel(samples, nbins=4)

    def test_graph_does_not_grow_with_the_number_of_entries(self):
        sizes = {}
        for n in (4, 40, 400):
            dist = self.many_normsys(n)
            _, context = scalar_context(dist)
            sizes[n] = count_nodes(dist._compute_expected_rates_vectorised(context))
        # Only the balanced product over a sample's factors deepens, by a few
        # nodes for each doubling of the number of factors.
        assert sizes[400] - sizes[4] <= 30
        assert sizes[400] < 120

    def test_multiplicative_histosys_graph_does_not_grow(self):
        """Each bin of a multiplicative histosys is a factor of its cell."""
        sizes = {}
        for n in (4, 40, 400):
            dist = channel(
                [
                    {
                        "name": f"s{s}",
                        "data": {"contents": [10.0, 0.0, 10.0, 10.0]},
                        "modifiers": [
                            histosys(
                                f"alpha_{k}",
                                [10.5 + s, 1.0, 12.0, 13.0],
                                [9.5 - s, 0.0, 8.0, 7.0],
                                DESCRIPTORS["code5"],
                            )
                            for k in range(n)
                        ],
                    }
                    for s in range(3)
                ],
                nbins=4,
            )
            _, context = scalar_context(dist)
            sizes[n] = count_nodes(dist._compute_expected_rates_vectorised(context))
        # Only the balanced product over a cell's factors deepens, by a few
        # nodes for each doubling of the number of factors: 100 times the
        # entries add well under 100 nodes.
        assert sizes[400] - sizes[4] <= 40
        assert sizes[400] < 2 * sizes[4]

    def test_per_entry_graph_grows_with_the_number_of_entries(self):
        dist = self.many_normsys(40)
        _, context = scalar_context(dist)
        per_entry = count_nodes(dist._compute_expected_rates_per_entry(context, 4))
        vectorised = count_nodes(dist._compute_expected_rates_vectorised(context))
        assert per_entry > 10 * vectorised


class TestModelGraphSize:
    """The likelihood graph of a model does not grow with the number of
    modifier entries, only with the number of parameters."""

    @staticmethod
    def log_prob_nodes(n_samples: int) -> int:
        """Nodes of the log-probability graph of one channel whose
        ``n_samples`` samples share the same 20 normsys parameters."""
        samples = [
            {
                "name": f"s{s}",
                "data": [10.0 + s, 20.0, 30.0],
                "modifiers": [
                    {"name": "mu", "type": "normfactor", "data": None},
                    *(
                        {
                            "name": f"alpha_{k}",
                            "type": "normsys",
                            "data": {
                                "hi": 1.0 + 0.01 * (k + 1),
                                "lo": 1.0 - 0.01 * (k + 1),
                            },
                        }
                        for k in range(20)
                    ),
                ],
            }
            for s in range(n_samples)
        ]
        ws = pyhs3.from_hifa(
            {
                "channels": [{"name": "SR", "samples": samples}],
                "observations": [{"name": "SR", "data": [100.0, 200.0, 300.0]}],
                "measurements": [
                    {"name": "meas", "config": {"poi": "mu", "parameters": []}}
                ],
                "version": "1.0.0",
            }
        )
        return count_nodes(ws.model("meas", progress=False).log_prob)

    def test_more_entries_on_the_same_parameters_add_no_nodes(self):
        # 40 and 400 normsys entries on the same 21 parameters.
        assert self.log_prob_nodes(20) - self.log_prob_nodes(2) <= 10


@pytest.mark.slow
class TestSecondDerivatives:
    @pytest.mark.parametrize(
        ("normsys_name", "histosys_name"),
        list(itertools.product(DESCRIPTORS, ["code0", "code2", "code4", "code5"])),
    )
    def test_hessian_is_finite_at_the_nominal_point(self, normsys_name, histosys_name):
        dist = channel(
            [
                {
                    "name": "sig",
                    "data": {"contents": [5.0, 8.0]},
                    "modifiers": [
                        normfactor("mu"),
                        normsys("alpha_ns", 1.1, 0.9, DESCRIPTORS[normsys_name]),
                        histosys(
                            "alpha_hs",
                            [6.0, 8.5],
                            [4.5, 7.0],
                            DESCRIPTORS[histosys_name],
                        ),
                        per_bin("staterror", "gamma", 2),
                    ],
                }
            ],
            nbins=2,
        )
        names, context = scalar_context(dist)
        rates = dist._compute_expected_rates_vectorised(context)
        observed = np.array([6.0, 7.0])
        log_likelihood = pt.sum(observed * pt.log(rates) - rates)
        inputs = [context[name] for name in names]
        gradient = pt.stack(pytensor.grad(log_likelihood, inputs))  # (P,)
        # P rows of the (P, P) Hessian, each of shape (P,).
        hessian = pytensor.gradient.jacobian(gradient, inputs)
        fn = pytensor.function(inputs, hessian)
        nominal = [0.0 if name.startswith("alpha") else 1.0 for name in names]
        assert np.all(np.isfinite(np.array(fn(*nominal))))


# One kernel for every channel of a likelihood (issue #523).


def named_channel(
    name: str, samples: list[dict[str, Any]], nbins: int
) -> HistFactoryDistChannel:
    return HistFactoryDistChannel(
        name=name,
        axes=[{"name": "x", "min": 0.0, "max": 1.0, "nbins": nbins}],
        samples=samples,
        default_interpolation=CODE5,
    )


def sample(name: str, contents: list[float], modifiers: list[dict[str, Any]]):
    return {"name": name, "data": {"contents": contents}, "modifiers": modifiers}


def three_channels() -> list[HistFactoryDistChannel]:
    """Channels of 3, 5 and 2 bins, with different samples and modifiers.

    ``mu`` and ``alpha_lumi`` are shared by every channel, ``alpha_jes`` by
    two of them, with a different descriptor in each.
    """
    return [
        named_channel(
            "SR",
            [
                sample(
                    "signal",
                    [5.0, 8.0, 3.0],
                    [
                        normfactor("mu"),
                        normsys("alpha_lumi", 1.02, 0.98),
                        histosys(
                            "alpha_jes",
                            [5.5, 8.4, 3.1],
                            [4.6, 7.5, 2.8],
                            DESCRIPTORS["code4"],
                        ),
                    ],
                ),
                sample(
                    "background",
                    [50.0, 40.0, 30.0],
                    [
                        normsys("alpha_lumi", 1.02, 0.98),
                        normsys("alpha_xs", 1.1, 0.85, DESCRIPTORS["code1"]),
                        per_bin("staterror", "gamma_SR", 3),
                    ],
                ),
            ],
            3,
        ),
        named_channel(
            "CR",
            [
                sample(
                    "background",
                    [100.0, 90.0, 80.0, 70.0, 60.0],
                    [
                        normfactor("mu_bkg"),
                        normsys("alpha_lumi", 1.02, 0.98),
                        histosys(
                            "alpha_jes",
                            [101.0, 92.0, 79.0, 71.0, 62.0],
                            [98.0, 89.0, 81.0, 69.0, 59.0],
                            DESCRIPTORS["code2"],
                        ),
                        per_bin("shapefactor", "shape_CR", 5),
                    ],
                ),
            ],
            5,
        ),
        named_channel(
            "VR",
            [
                sample("signal", [1.0, 2.0], [normfactor("mu")]),
                sample("other", [7.0, 9.0], []),
                sample(
                    "background",
                    [20.0, 25.0],
                    [normsys("alpha_lumi", 1.02, 0.98), normfactor("mu_bkg")],
                ),
            ],
            2,
        ),
    ]


def joint_context(channels):
    """One float64 scalar input per parameter of any of ``channels``."""
    names = sorted({name for dist in channels for name in scalar_context(dist)[0]})
    return names, Context(parameters={name: pt.dscalar(name) for name in names})


class TestJointYieldsMatchPerChannel:
    @pytest.mark.slow
    def test_joint_yields_are_the_channels_yields_concatenated(self):
        channels = three_channels()
        names, context = joint_context(channels)
        kernel = HistFactoryKernel()
        for dist in channels:
            dist.add_to_kernel(kernel)
        joint = kernel.rates(context)
        per_channel = pt.concatenate(
            [
                dist._compute_expected_rates_per_entry(
                    context, dist.axes.get_total_bins()
                )
                for dist in channels
            ]
        )
        rng = np.random.default_rng(3)
        points = boundary_points(names) + [random_point(names, rng) for _ in range(4)]
        got = rates_and_jacobian(joint, names, context, points)
        want = rates_and_jacobian(per_channel, names, context, points)
        for (value, jacobian), (ref_value, ref_jacobian) in zip(got, want, strict=True):
            assert value.shape == (10,)
            np.testing.assert_allclose(value, ref_value, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(jacobian, ref_jacobian, rtol=1e-12, atol=1e-14)

    def test_a_channel_listed_twice_enters_twice(self):
        channels = three_channels()
        names, context = joint_context(channels)
        kernel = HistFactoryKernel()
        for dist in (channels[2], channels[2]):
            dist.add_to_kernel(kernel)
        fn = pytensor.function(
            [context[n] for n in names], kernel.rates(context), on_unused_input="ignore"
        )
        # Factors at 1 and interpolation parameters at 0 give the nominal yields.
        values = fn(*(0.0 if n.startswith("alpha") else 1.0 for n in names))
        np.testing.assert_allclose(values, [28.0, 36.0, 28.0, 36.0])

    def test_kernel_without_channels_is_empty(self):
        _, context = joint_context(three_channels())
        assert HistFactoryKernel().rates(context).eval().shape == (0,)

    def test_rates_stay_float64_when_floatx_is_float32(self):
        channels = three_channels()
        _, context = joint_context(channels)
        kernel = HistFactoryKernel()
        for dist in channels:
            dist.add_to_kernel(kernel)
        with pytensor.config.change_flags(floatX="float32"):
            rates = kernel.rates(context)
        assert rates.dtype == "float64"

    def test_observed_counts_must_match_each_channels_bins(self):
        """SR (3 bins) with 4 counts and VR (2 bins) with 1 count: the totals
        agree, but the counts of one channel would meet the other's rates."""
        sr, _, vr = three_channels()
        names, context = joint_context([sr, vr])
        observed = {
            f"{sr.name}_observed": pt.constant(np.ones(4)),
            f"{vr.name}_observed": pt.constant(np.ones(1)),
        }
        context = Context(parameters={**{n: context[n] for n in names}, **observed})
        with pytest.raises(ValueError, match=f"{sr.name}.*3 bins.*4"):
            joint_log_likelihood([sr, vr], context)


def hifa_spec(nbins: list[int]) -> dict[str, Any]:
    """A pyhf workspace with one channel per entry of ``nbins``.

    Every channel has a signal scaled by ``mu`` with a normsys and a
    histosys, and a background with a staterror; the normsys and ``mu`` are
    shared by all channels.
    """
    channels, observations = [], []
    for c, n in enumerate(nbins):
        signal = [2.0 + b for b in range(n)]
        background = [30.0 + 3 * b for b in range(n)]
        channels.append(
            {
                "name": f"ch{c}",
                "samples": [
                    {
                        "name": "signal",
                        "data": signal,
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None},
                            {
                                "name": "lumi_sys",
                                "type": "normsys",
                                "data": {"hi": 1.05, "lo": 0.95},
                            },
                            {
                                "name": f"shape_{c}",
                                "type": "histosys",
                                "data": {
                                    "hi_data": [1.1 * v for v in signal],
                                    "lo_data": [0.9 * v for v in signal],
                                },
                            },
                        ],
                    },
                    {
                        "name": "background",
                        "data": background,
                        "modifiers": [
                            {
                                "name": f"stat_{c}",
                                "type": "staterror",
                                "data": [0.1 * v for v in background],
                            },
                        ],
                    },
                ],
            }
        )
        observations.append(
            {
                "name": f"ch{c}",
                "data": [s + b + 1.0 for s, b in zip(signal, background, strict=True)],
            }
        )
    return {
        "channels": channels,
        "observations": observations,
        "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    }


def hifa_model(nbins: list[int]) -> pyhs3.Model:
    return pyhs3.from_hifa(hifa_spec(nbins)).model("meas", progress=False)


class TestJointLikelihood:
    def test_log_prob_ignores_workspace_edits_after_the_model_is_built(self):
        """log_prob, like expected_data, describes the channels as they were
        when the model was built, even if it is first read after an edit."""
        ws = pyhs3.from_hifa(hifa_spec([3, 2]))
        model = ws.model("meas", progress=False)
        untouched = hifa_model([3, 2])
        ws.distributions["model_ch0"].samples[0].data.contents = [20.0, 30.0, 40.0]
        inputs = list(explicit_graph_inputs([model.log_prob]))
        reference = untouched.log_prob
        reference_inputs = {v.name: v for v in explicit_graph_inputs([reference])}
        # Away from 1, where a histosys gives its hi_data whatever the nominal.
        values = [np.asarray(0.5, dtype=v.dtype) for v in inputs]
        got = pytensor.function(inputs, model.log_prob)(*values)
        want = pytensor.function([reference_inputs[v.name] for v in inputs], reference)(
            *values
        )
        assert got == pytest.approx(want, rel=1e-12)

    def test_log_prob_is_the_sum_of_the_channel_and_constraint_terms(self):
        model = hifa_model([3, 5, 2])
        reference = sum(model._hfdc_log_poisson.values()) + sum(
            model.log_distributions[aux.name]
            for aux in model._likelihood.aux_distributions
        )
        inputs = list(explicit_graph_inputs([model.log_prob, reference]))
        fn = pytensor.function(inputs, [model.log_prob, reference])
        rng = np.random.default_rng(11)
        for _ in range(3):
            values = [
                rng.uniform(0.8, 1.2, size=v.type.shape).astype(v.dtype)
                if v.ndim
                else np.asarray(rng.uniform(0.8, 1.2), dtype=v.dtype)
                for v in inputs
            ]
            got, want = fn(*values)
            assert got == pytest.approx(want, rel=1e-12)

    def test_compiled_nll_matches_the_sum_of_channel_terms(self):
        model = hifa_model([3, 5, 2])
        nll = model.compile_nll()
        reference = -(
            sum(model._hfdc_log_poisson.values())
            + sum(
                model.log_distributions[aux.name]
                for aux in model._likelihood.aux_distributions
            )
        )
        inputs = list(explicit_graph_inputs([reference]))
        fn = pytensor.function(inputs, reference)
        x = np.asarray(nll.initial) * 1.03
        point = dict(zip(nll.parameter_names, x, strict=True))
        assert nll.value(x) == pytest.approx(
            float(fn(*(point[v.name] for v in inputs))), rel=1e-12
        )

    @pytest.mark.parametrize(("kind", "joint"), [(None, 2), (pt.vector, 0)])
    def test_only_channels_with_scalar_parameters_are_joined(
        self, monkeypatch, kind, joint
    ):
        """A channel whose parameter is a vector stays out of the joint
        kernel and keeps its own Poisson term."""
        joined = []
        build = pyhs3.model.joint_log_likelihood

        def recording(channels, context):
            joined.extend(channels)
            return build(channels, context)

        monkeypatch.setattr(pyhs3.model, "joint_log_likelihood", recording)
        ws = pyhs3.from_hifa(hifa_spec([3, 2]))
        if kind is None:
            model = ws.model("meas", progress=False)
        else:
            ws.parameter_points[0]["mu"].kind = kind
            with pytest.warns(UserWarning, match="kind override vector"):
                model = ws.model("meas", progress=False)
        assert model.log_prob is not None
        assert len(joined) == joint

    def test_observed_data_can_still_be_replaced(self):
        """compile_nll(data_inputs=True) replaces each channel's counts."""
        model = hifa_model([3, 5])
        nll = model.compile_nll(data_inputs=True)
        spec = hifa_spec([3, 5])
        for observation in spec["observations"]:
            observation["data"] = [v + 2.0 for v in observation["data"]]
        shifted = pyhs3.from_hifa(spec).model("meas", progress=False).compile_nll()
        data = {
            f"model_{o['name']}": np.asarray(o["data"]) for o in spec["observations"]
        }
        x = np.asarray(nll.initial) * 1.02
        assert nll.value(x, data=data) == pytest.approx(shifted.value(x), rel=1e-12)


def compiled_ops(model, op_type):
    nll = model.compile_nll()
    return [
        node
        for node in nll._fn.maker.fgraph.apply_nodes
        if isinstance(node.op, op_type)
    ]


class TestJointGraph:
    def test_scatters_do_not_grow_with_the_number_of_channels(self):
        """The histosys deltas and the cell yields are each scattered once
        for the whole likelihood, whatever the channels' shapes."""
        one = compiled_ops(hifa_model([4]), AdvancedIncSubtensor)
        four = compiled_ops(hifa_model([4, 7, 2, 5]), AdvancedIncSubtensor)
        assert len(four) == len(one)

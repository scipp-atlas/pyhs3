"""
Interpolations with constant variations, precomputed in NumPy at build time.

When the nominal and both variations of an interpolation are constants, the
coefficients of its response depend on nothing else, so pyhs3 computes them
once in NumPy instead of building them into the graph entry by entry (issue
#523, P2). The symbolic helpers (``interpolate_lin`` and friends) stay the
reference: every precomputed response must agree with them, in value and in
gradient, to rounding.
"""

from __future__ import annotations

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.graph.traversal import io_toposort
from pytensor.tensor.elemwise import Elemwise

import pyhs3
from pyhs3.context import Context
from pyhs3.distributions.histfactory.interpolations import (
    Interpolation,
    _precomputed_code4,
    _precomputed_exp,
    _precomputed_lin,
    _precomputed_parabolic,
    _precomputed_poly6,
    interpolate_code4,
    interpolate_exp,
    interpolate_lin,
    interpolate_parabolic,
    interpolate_poly6,
)
from pyhs3.distributions.histfactory.modifiers import (
    HistoSysModifier,
    NormSysModifier,
)
from pyhs3.functions import InterpolationFunction

#: HS3 v0.3 descriptors keyed by the ROOT interpolation code each reproduces.
CODES = {
    0: {"type": "add", "in": "poly1", "out": None},
    1: {"type": "mult", "in": "exp", "out": None},
    2: {"type": "add", "in": "poly2", "out": "poly1"},
    4: {"type": "add", "in": "poly6", "out": "poly1"},
    5: {"type": "mult", "in": "poly6", "out": "exp"},
    6: {"type": "mult", "in": "poly6", "out": "poly1"},
}

#: Every descriptor pyhs3 evaluates: the six codes and the two descriptors
#: whose ``out`` continues their ``in``.
DESCRIPTORS = [
    *CODES.values(),
    {"type": "add", "in": "poly1", "out": "poly1"},
    {"type": "mult", "in": "exp", "out": "exp"},
]

#: Parameter values inside, at the edges of, and outside [-1, 1].
ALPHAS = [-2.5, -1.5, -1.0, -0.999, -0.5, -1e-3, 0.0, 1e-3, 0.3, 0.999, 1.0, 1.7, 3.0]

#: ``(nom, hi, lo)`` triplets: generic, hi == nom, lo == nom, both equal,
#: asymmetric (both on one side of the nominal).
TRIPLETS = {
    "generic": (2.0, 2.4, 1.7),
    "hi_equals_nom": (2.0, 2.0, 1.7),
    "lo_equals_nom": (2.0, 2.4, 2.0),
    "no_variation": (2.0, 2.0, 2.0),
    "one_sided": (2.0, 2.4, 2.1),
}

#: Triplets meaningful only for additive responses: a zero nominal and
#: negative values.
ADDITIVE_TRIPLETS = {
    "zero_nom": (0.0, 0.3, -0.2),
    "negative": (-1.0, -0.5, -3.0),
}

#: Triplets for multiplicative responses with a zero or negative variation.
#: The response stays finite inside [-1, 1] (the HS3 log t := 0 convention for
#: code 5) and is NaN or infinite outside wherever the symbolic one is.
MULTIPLICATIVE_EDGE_TRIPLETS = {
    "zero_lo": (2.0, 2.4, 0.0),
    "negative_lo": (2.0, 2.4, -0.4),
}

#: The symbolic reference and its precomputed counterpart, with the ``mult``
#: helpers flagged so that triplets which only make sense for ``add`` are
#: skipped for them.
PAIRS = {
    "lin": (interpolate_lin, _precomputed_lin, False),
    "exp": (interpolate_exp, _precomputed_exp, True),
    "parabolic": (interpolate_parabolic, _precomputed_parabolic, False),
    "poly6": (interpolate_poly6, _precomputed_poly6, False),
    "code4": (interpolate_code4, _precomputed_code4, True),
}

RTOL = 1e-12
#: Inputs are O(1), so a value that is itself the result of cancellation (a
#: derivative close to zero where hi == nom, for example) carries rounding of
#: about 1e-16 in absolute terms whatever its size; such values are held to an
#: absolute tolerance instead of a relative one.
ATOL = 1e-14


def _value_and_grad(output, alpha):
    """Compiled ``(value, d sum(value) / d alpha)`` of ``output``."""
    grad = pytensor.grad(pt.sum(output), alpha)
    return pytensor.function([alpha], [output, grad])


def _assert_agree(reference, candidate):
    """Values agree to rel 1e-12 (abs 1e-14 near zero); NaN must be NaN in both."""
    np.testing.assert_allclose(
        candidate, reference, rtol=RTOL, atol=ATOL, equal_nan=True
    )


def _triplets(multiplicative):
    cases = dict(TRIPLETS)
    cases.update(MULTIPLICATIVE_EDGE_TRIPLETS if multiplicative else ADDITIVE_TRIPLETS)
    return cases


def _pair_cases():
    for name, (symbolic, precomputed, multiplicative) in PAIRS.items():
        for label, triplet in _triplets(multiplicative).items():
            yield pytest.param(symbolic, precomputed, triplet, id=f"{name}-{label}")


@pytest.fixture(autouse=True)
def _float64():
    with pytensor.config.change_flags(floatX="float64"):
        yield


class TestPrecomputedMatchesSymbolic:
    """Each precomputed helper agrees with its symbolic reference."""

    @pytest.mark.parametrize(
        ("symbolic", "precomputed", "triplet"), list(_pair_cases())
    )
    def test_scalar_values_and_gradients(self, symbolic, precomputed, triplet):
        nom, hi, lo = (np.float64(v) for v in triplet)
        alpha = pt.dscalar("alpha")
        reference = _value_and_grad(
            symbolic(alpha, pt.constant(nom), pt.constant(hi), pt.constant(lo)), alpha
        )
        candidate = _value_and_grad(precomputed(alpha, nom, hi, lo), alpha)
        with np.errstate(all="ignore"):
            for value in ALPHAS:
                ref_value, ref_grad = reference(value)
                got_value, got_grad = candidate(value)
                _assert_agree(ref_value, got_value)
                _assert_agree(ref_grad, got_grad)

    @pytest.mark.parametrize(
        "name", ["lin", "exp", "parabolic", "poly6", "code4"], ids=str
    )
    def test_scalar_parameter_with_binned_variations(self, name):
        """A scalar parameter against (B,) variations, as in a histosys."""
        symbolic, precomputed, _ = PAIRS[name]
        nom = np.array([10.0, 20.0, 5.0, 8.0])
        hi = np.array([12.0, 20.0, 6.5, 9.0])
        lo = np.array([9.0, 18.0, 5.0, 7.5])
        alpha = pt.dscalar("alpha")
        reference = _value_and_grad(
            symbolic(alpha, pt.constant(nom), pt.constant(hi), pt.constant(lo)), alpha
        )
        candidate = _value_and_grad(precomputed(alpha, nom, hi, lo), alpha)
        for value in ALPHAS:
            for ref, got in zip(reference(value), candidate(value), strict=True):
                _assert_agree(ref, got)

    @pytest.mark.parametrize(
        "name", ["lin", "exp", "parabolic", "poly6", "code4"], ids=str
    )
    def test_stacked_parameters_against_batched_variations(self, name):
        """(K, M) parameters against (K, 1) variations and an (M,) nominal."""
        symbolic, precomputed, _ = PAIRS[name]
        nom = np.array([1.0, 2.0, 4.0])  # (M,)
        hi = np.array([[1.2], [1.05]])  # (K, 1)
        lo = np.array([[0.9], [0.8]])  # (K, 1)
        alpha = pt.dmatrix("alpha")  # (K, M)
        reference = _value_and_grad(
            symbolic(alpha, pt.constant(nom), pt.constant(hi), pt.constant(lo)), alpha
        )
        candidate = _value_and_grad(precomputed(alpha, nom, hi, lo), alpha)
        values = np.array([ALPHAS[:3], ALPHAS[5:8]])  # (K, M) = (2, 3)
        for ref, got in zip(reference(values), candidate(values), strict=True):
            assert ref.shape == got.shape == (2, 3)
            _assert_agree(ref, got)


def _descriptor_cases():
    for descriptor in DESCRIPTORS:
        multiplicative = descriptor["type"] == "mult"
        for label, triplet in _triplets(multiplicative).items():
            yield pytest.param(
                descriptor,
                triplet,
                id=f"{descriptor['type']}-{descriptor['in']}-{descriptor['out']}-{label}",
            )


def _symbolic_response(interpolation, alpha, nom, hi, lo):
    """The response with variable inputs, which keeps the symbolic path, as a function of alpha."""
    inputs = [pt.dscalar(name) for name in ("nom", "hi", "lo")]
    response = interpolation.response(alpha, *inputs)
    grad = pytensor.grad(response, alpha)
    compiled = pytensor.function([alpha, *inputs], [response, grad])
    return lambda value: compiled(value, nom, hi, lo)


class TestResponseUsesPrecomputedCoefficients:
    """``Interpolation.response`` precomputes for constants and agrees with the symbolic path."""

    @pytest.mark.parametrize(("descriptor", "triplet"), list(_descriptor_cases()))
    def test_constant_response_matches_symbolic(self, descriptor, triplet):
        interpolation = Interpolation.model_validate(descriptor)
        alpha = pt.dscalar("alpha")
        reference = _symbolic_response(interpolation, alpha, *triplet)
        response = interpolation.response(
            alpha, *(pt.constant(v, dtype="float64") for v in triplet)
        )
        candidate = pytensor.function(
            [alpha], [response, pytensor.grad(response, alpha)]
        )
        with np.errstate(all="ignore"):
            for value in ALPHAS:
                for ref, got in zip(reference(value), candidate(value), strict=True):
                    _assert_agree(ref, got)

    def test_constant_code5_builds_no_logarithm(self):
        """The coefficients' logarithms are taken in NumPy, not in the graph."""
        interpolation = Interpolation.model_validate(CODES[5])
        response = interpolation.response(
            pt.dscalar("alpha"), pt.constant(1.0), pt.constant(1.1), pt.constant(0.9)
        )
        assert _count_ops(response, "Log") == 0

    @pytest.mark.parametrize("varying", ["nom", "hi", "lo"])
    def test_a_variable_input_keeps_the_symbolic_path(self, varying):
        """One non-constant of nominal, hi and lo builds the coefficients in the graph."""
        interpolation = Interpolation.model_validate(CODES[5])
        inputs = {
            "nom": pt.constant(1.0),
            "hi": pt.constant(1.1),
            "lo": pt.constant(0.9),
        }
        inputs[varying] = pt.dscalar(varying)
        response = interpolation.response(pt.dscalar("alpha"), **inputs)
        assert _count_ops(response, "Log") == 2

    @pytest.mark.parametrize("code", sorted(CODES))
    def test_precomputed_response_is_smaller(self, code):
        """The precomputed response has fewer nodes than the symbolic one."""
        interpolation = Interpolation.model_validate(CODES[code])
        alpha = pt.dscalar("alpha")
        constants = [pt.constant(v, dtype="float64") for v in (2.0, 2.4, 1.7)]
        precomputed = interpolation.response(alpha, *constants)
        symbolic = interpolation.response(alpha, *(pt.dscalar() for _ in range(3)))
        assert len(io_toposort([], [precomputed])) < len(io_toposort([], [symbolic]))

    def test_precomputed_response_is_float64(self):
        """Constants given as float32 (as pt.constant(1.0) is) still give float64."""
        interpolation = Interpolation.model_validate(CODES[5])
        response = interpolation.response(
            pt.dscalar("alpha"),
            pt.constant(1.0, dtype="float32"),
            pt.constant(1.1),
            pt.constant(0.9),
        )
        assert response.dtype == "float64"


def _count_ops(output, scalar_op_name):
    return sum(
        isinstance(node.op, Elemwise)
        and type(node.op.scalar_op).__name__ == scalar_op_name
        for node in io_toposort([], [output])
    )


class TestModifiers:
    """normsys and histosys agree with their symbolic references."""

    @pytest.mark.parametrize("code", sorted(CODES))
    @pytest.mark.parametrize(
        ("hi", "lo"), [(1.1, 0.9), (1.0, 0.8), (1.2, 1.0), (1.3, 1.05)]
    )
    def test_normsys(self, code, hi, lo):
        modifier = NormSysModifier(
            name="ns",
            parameters=["alpha"],
            interpolation=CODES[code],
            data={"hi": hi, "lo": lo},
        )
        alpha = pt.dscalar("alpha")
        factor = modifier.expression(Context({"alpha": alpha}))
        candidate = pytensor.function([alpha], [factor, pytensor.grad(factor, alpha)])
        interpolation = modifier.effective_interpolation
        reference = _symbolic_response(interpolation, alpha, 1.0, hi, lo)
        offset = 1.0 if interpolation.is_additive else 0.0
        for value in ALPHAS:
            (ref_value, ref_grad), (got_value, got_grad) = (
                reference(value),
                candidate(value),
            )
            _assert_agree(ref_value + offset, got_value)
            _assert_agree(ref_grad, got_grad)

    @pytest.mark.parametrize("code", [0, 2, 4])
    def test_histosys(self, code):
        """Per-bin agreement, including a zero-nominal bin and negative variations."""
        nominal = np.array([10.0, 0.0, 5.0, 8.0])
        hi = [12.0, 0.5, 5.0, -1.0]
        lo = [9.0, -0.25, 4.0, 8.0]
        modifier = HistoSysModifier(
            name="hs",
            parameters=["alpha"],
            interpolation=CODES[code],
            data={"hi": {"contents": hi}, "lo": {"contents": lo}},
        )
        alpha = pt.dscalar("alpha")
        rates = modifier.apply(
            Context({"alpha": alpha}), pt.as_tensor_variable(nominal)
        )
        candidate = pytensor.function(
            [alpha], [rates, pytensor.grad(pt.sum(rates), alpha)]
        )
        inputs = [pt.dvector(name) for name in ("nom", "hi", "lo")]
        response = modifier.effective_interpolation.response(alpha, *inputs)
        reference = pytensor.function(
            [alpha, *inputs],
            [inputs[0] + response, pytensor.grad(pt.sum(response), alpha)],
        )
        for value in ALPHAS:
            for ref, got in zip(
                reference(value, nominal, hi, lo), candidate(value), strict=True
            ):
                _assert_agree(ref, got)


def _interpolation_function(codes, nominal, highs, lows):
    return InterpolationFunction(
        name="f",
        high=[f"hi{i}" for i in range(len(codes))],
        low=[f"lo{i}" for i in range(len(codes))],
        nom="nom",
        interpolations=[CODES[c] for c in codes],
        positiveDefinite=False,
        vars=[f"a{i}" for i in range(len(codes))],
    ), {
        "nom": nominal,
        **{f"hi{i}": v for i, v in enumerate(highs)},
        **{f"lo{i}": v for i, v in enumerate(lows)},
    }


#: Entries of one InterpolationFunction: two descriptors per kind, each used twice.
FUNCTION_CASES = {
    "mult": ([5, 5, 1, 6], [1.2, 1.1, 1.3, 0.9], [0.85, 1.0, 0.7, 0.8]),
    "add": ([4, 4, 0, 2], [0.4, 0.3, 0.5, 0.0], [-0.3, 0.0, -0.4, -0.2]),
}


class TestInterpolationFunction:
    """InterpolationFunction agrees with its symbolic reference on every path."""

    @staticmethod
    def _reference(function, values, alphas):
        """The expression with every nominal and variation a variable: the symbolic path."""
        inputs = {name: pt.dscalar(name) for name in values}
        output = function.expression(Context({**alphas, **inputs}))
        compiled = pytensor.function(
            [*alphas.values(), *inputs.values()],
            [output, *pytensor.grad(pt.sum(output), list(alphas.values()))],
        )
        return lambda point: compiled(*point, *values.values())

    @pytest.mark.parametrize("kind", sorted(FUNCTION_CASES))
    def test_per_entry_expression(self, kind):
        codes, highs, lows = FUNCTION_CASES[kind]
        function, values = _interpolation_function(codes, 2.0, highs, lows)
        alphas = {f"a{i}": pt.dscalar(f"a{i}") for i in range(len(codes))}
        constants = {k: pt.constant(v, dtype="float64") for k, v in values.items()}
        output = function.expression(Context({**alphas, **constants}))
        assert _count_ops(output, "Log") == 0
        candidate = pytensor.function(
            list(alphas.values()),
            [output, *pytensor.grad(output, list(alphas.values()))],
        )
        reference = self._reference(function, values, alphas)
        for point in ([0.0] * 4, [1.0, -1.0, 0.5, -0.3], [2.0, -1.7, -3.0, 1.4]):
            for ref, got in zip(reference(point), candidate(*point), strict=True):
                _assert_agree(ref, got)

    @pytest.mark.slow
    def test_per_entry_expression_with_batched_parameter(self):
        """A batched (M,) parameter beside scalar ones, with constant variations."""
        codes, highs, lows = FUNCTION_CASES["mult"]
        function, values = _interpolation_function(codes, 2.0, highs, lows)
        alphas = {f"a{i}": pt.dscalar(f"a{i}") for i in range(1, len(codes))}
        alphas = {"a0": pt.dvector("a0"), **alphas}
        constants = {k: pt.constant(v, dtype="float64") for k, v in values.items()}
        output = function.expression(Context({**alphas, **constants}))
        candidate = pytensor.function(list(alphas.values()), output)
        reference = self._reference(function, values, alphas)
        point = [np.array([-2.0, -0.4, 0.0, 1.0, 1.5]), 0.3, -1.0, 2.0]
        got = candidate(*point)
        assert got.shape == (5,)
        _assert_agree(reference(point)[0], got)

    def test_per_entry_expression_with_variable_variation(self):
        """A free-parameter variation keeps the symbolic path and its gradient."""
        codes, highs, lows = FUNCTION_CASES["mult"]
        function, values = _interpolation_function(codes, 2.0, highs, lows)
        alphas = {f"a{i}": pt.dscalar(f"a{i}") for i in range(len(codes))}
        constants = {k: pt.constant(v, dtype="float64") for k, v in values.items()}
        lo0 = pt.dscalar("lo0")
        constants["lo0"] = lo0
        output = function.expression(Context({**alphas, **constants}))
        assert _count_ops(output, "Log") > 0
        grad = pytensor.grad(output, lo0)
        value = pytensor.function([*alphas.values(), lo0], grad)(
            -0.5, 0.0, 0.0, 0.0, lows[0]
        )
        assert value != 0.0

    @pytest.mark.slow
    def test_batched_family(self):
        """batch_expressions over several members agrees with the symbolic path."""
        functions, all_values = [], []
        for k, kind in enumerate(("mult", "add", "mult")):
            codes, highs, lows = FUNCTION_CASES[kind]
            function, values = _interpolation_function(codes, 2.0 + k, highs, lows)
            renamed = {f"f{k}_{name}": v for name, v in values.items()}
            functions.append(
                function.model_copy(
                    update={
                        "name": f"f{k}",
                        "nom": f"f{k}_nom",
                        "high": [f"f{k}_{n}" for n in function.high],
                        "low": [f"f{k}_{n}" for n in function.low],
                    }
                )
            )
            all_values.append(renamed)
        alphas = {f"a{i}": pt.dscalar(f"a{i}") for i in range(4)}
        values = {k: v for d in all_values for k, v in d.items()}
        constants = {k: pt.constant(v, dtype="float64") for k, v in values.items()}
        outputs = InterpolationFunction.batch_expressions(
            functions, Context({**alphas, **constants}), {}
        )
        total = pt.add(*outputs.values())
        assert _count_ops(total, "Log") == 0
        candidate = pytensor.function(
            list(alphas.values()),
            [total, *pytensor.grad(total, list(alphas.values()))],
        )
        inputs = {name: pt.dscalar(name) for name in values}
        reference_outputs = InterpolationFunction.batch_expressions(
            functions, Context({**alphas, **inputs}), {}
        )
        reference_total = pt.add(*reference_outputs.values())
        reference = pytensor.function(
            [*alphas.values(), *inputs.values()],
            [reference_total, *pytensor.grad(reference_total, list(alphas.values()))],
        )
        for point in ([0.0] * 4, [1.0, -1.0, 0.5, -0.3], [2.0, -1.7, -3.0, 1.4]):
            for ref, got in zip(
                reference(*point, *values.values()), candidate(*point), strict=True
            ):
                _assert_agree(ref, got)


N_BINS = 4
AXIS = {"name": "x", "min": 0.0, "max": 1.0, "nbins": N_BINS}


def _histfactory_workspace(modifiers, parameters):
    """One channel, one sample with a normfactor and the given modifiers."""
    return pyhs3.Workspace(
        metadata={"hs3_version": "0.3"},
        parameter_points=[
            {
                "name": "pp",
                "parameters": [
                    {"name": p, "value": 1.0 if p == "mu" else 0.0}
                    for p in ["mu", *parameters]
                ],
            }
        ],
        distributions=[
            {
                "name": "SR",
                "type": "histfactory_dist",
                "axes": [AXIS],
                "samples": [
                    {
                        "name": "s",
                        "data": {"contents": [10.0] * N_BINS},
                        "modifiers": [
                            {"type": "normfactor", "name": "mu", "parameters": ["mu"]},
                            *modifiers,
                        ],
                    }
                ],
            }
        ],
        data=[
            {
                "name": "obs",
                "type": "binned",
                "axes": [AXIS],
                "contents": [10.0] * N_BINS,
            }
        ],
        likelihoods=[{"name": "L", "distributions": ["SR"], "data": ["obs"]}],
        domains=[
            {
                "name": "d",
                "type": "product_domain",
                "axes": [
                    {"name": p, "min": -5.0, "max": 5.0} for p in ["mu", *parameters]
                ],
            }
        ],
        analyses=[{"name": "A", "likelihood": "L", "domains": ["d"]}],
    )


def _nodes(workspace):
    log_prob = workspace.model("A", parameter_set="pp", progress=False).log_prob
    return len(io_toposort([], [log_prob]))


class TestNodeCount:
    """Constant variations no longer put their coefficients into the graph.

    Each modifier has its own variations, so the merge of duplicate nodes
    cannot share coefficient subgraphs between them. The bounds sit between
    the per-modifier counts with symbolic coefficients (about 50 for code 5
    normsys and 34 for code 4 histosys) and with precomputed ones, so an
    unrelated change in PyTensor's graph construction does not break them.
    """

    N = 10

    def _per_modifier(self, make):
        parameters = [f"a{i}" for i in range(self.N)]
        base = _nodes(_histfactory_workspace([], []))
        loaded = _nodes(
            _histfactory_workspace(
                [make(i, p) for i, p in enumerate(parameters)], parameters
            )
        )
        return (loaded - base) / self.N

    def test_normsys_code5(self):
        per_modifier = self._per_modifier(
            lambda i, p: {
                "type": "normsys",
                "name": f"ns{i}",
                "parameters": [p],
                "interpolation": CODES[5],
                "data": {"hi": 1.1 + 0.01 * i, "lo": 0.9 - 0.01 * i},
            }
        )
        assert per_modifier <= 25

    def test_histosys_code4(self):
        per_modifier = self._per_modifier(
            lambda i, p: {
                "type": "histosys",
                "name": f"hs{i}",
                "parameters": [p],
                "interpolation": CODES[4],
                "data": {
                    "hi": {"contents": [11.0 + 0.1 * i + b for b in range(N_BINS)]},
                    "lo": {"contents": [9.0 - 0.1 * i] * N_BINS},
                },
            }
        )
        assert per_modifier <= 22

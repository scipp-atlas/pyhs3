"""
Shape of the graph :func:`pyhs3.compiled.compile_nll` compiles.

Before differentiation, ``vectorize_stacks`` moves matching operations
outside stacks of scalar expressions so that ``on_parameter_vector`` can
gather the underlying parameters together.

The C backend compiles one module per distinct operation, and a variadic
operation (a ``MakeVector``, an elementwise sum or product) is distinct for
each number of inputs.  On a large workspace those modules dominate the cold
compile time.  ``on_parameter_vector`` turns stacks of parameters into
gathers from the parameter vector, and ``SPLIT_WIDE_ELEMWISE`` splits
wide sums and products into trees of narrow ones, so that a few modules
serve the whole graph.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from itertools import batched
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.basic import Apply, Constant, Variable
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.basic import node_rewriter, out2in
from pytensor.graph.traversal import io_toposort
from pytensor.tensor.basic import MakeVector
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.special import XLogY

from pyhs3.typing.aliases import TensorVar

#: Most inputs of an elementwise sum or product in a compiled NLL.
MAX_ELEMWISE_INPUTS = 8

#: Clang limits bracket nesting to 256. MakeVector opens a block per input.
MAX_VECTOR_INPUTS = 128


def split_wide_elemwise(
    _fgraph: FunctionGraph, node: Apply[Any]
) -> list[Variable[Any, Any]] | None:
    """Split a sum or product of many inputs into a tree of narrower ones.

    The C backend compiles one module per number of inputs of a variadic
    elementwise operation, at a cost that grows with that number; a
    likelihood summing hundreds of constraint terms is one such node.  As a
    tree of nodes of at most ``MAX_ELEMWISE_INPUTS`` inputs, the sum
    reuses the modules of narrow sums instead.
    """
    if not isinstance(node.op.scalar_op, (ps.Add, ps.Mul)):
        return None
    terms = list(node.inputs)
    if len(terms) <= MAX_ELEMWISE_INPUTS:
        return None
    while len(terms) > MAX_ELEMWISE_INPUTS:
        chunks = [
            terms[i : i + MAX_ELEMWISE_INPUTS]
            for i in range(0, len(terms), MAX_ELEMWISE_INPUTS)
        ]
        terms = [node.op(*chunk) if len(chunk) > 1 else chunk[0] for chunk in chunks]
    return [node.op(*terms)]


def split_wide_make_vector(
    _fgraph: FunctionGraph, node: Apply[Any]
) -> list[TensorVar] | None:
    """Split a wide MakeVector into a Join of shorter vectors for Clang.

    Run after canonicalization, which would otherwise merge the chunks.
    """
    if len(node.inputs) <= MAX_VECTOR_INPUTS:
        return None
    chunks = [node.op(*args) for args in batched(node.inputs, MAX_VECTOR_INPUTS)]
    return [pt.concatenate(chunks)]  # type: ignore[no-untyped-call]


# The compiled function pickles its mode, so the rewriter wraps the function
# rather than replacing it under its name, which pickle looks it up by.
SPLIT_WIDE_ELEMWISE = node_rewriter([Elemwise])(split_wide_elemwise)
SPLIT_WIDE_MAKE_VECTOR = node_rewriter([MakeVector])(split_wide_make_vector)


def _stack_group(values: Sequence[Variable[Any, Any]]) -> TensorVar:
    """Apply one common Op to the stacked operands, preserving shared inputs."""
    rows = [cast(Apply[Any], v.owner) for v in values]
    columns = list(zip(*(row.inputs for row in rows), strict=True))
    stacked = {column: pt.stack(column) for column in dict.fromkeys(columns)}
    return cast(TensorVar, rows[0].op(*(stacked[column] for column in columns)))


def local_make_vector_elemwise(
    _fgraph: FunctionGraph, node: Apply[Any]
) -> list[TensorVar] | None:
    """Lift matching elementwise operations out of a stack of scalars.

    ``stack([f(a, b), f(c, d)]) -> f(stack([a, c]), stack([b, d]))``

    Group matching calls even when they are interleaved with other values::

        stack([a * b, x, c * d])
        -> concatenate([stack([a, c]) * stack([b, d]), stack([x])])[[0, 2, 1]]

    The argument types in each group must agree so stacking cannot promote
    inputs before applying the Op. The traversal revisits the new stacks.
    """
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, value in enumerate(node.inputs):
        op = value.owner_op
        # Poisson uses XLogY, an elementwise symbolic Op with a custom gradient.
        if not isinstance(op, Elemwise | XLogY):
            continue
        row = value.owner
        if op.destroy_map or row.nout != 1 or not row.inputs:
            continue
        key = op, tuple(arg.type for arg in row.inputs)
        groups.setdefault(key, []).append(i)

    batches = [indices for indices in groups.values() if len(indices) > 1]
    if not batches:
        return None
    if len(batches[0]) == len(node.inputs):
        return [_stack_group(node.inputs)]

    # Leave unmatched scalars in one stack. Join in first-appearance order
    # so only interleaved groups require an extra gather.
    parts = [
        (indices, _stack_group([node.inputs[i] for i in indices]))
        for indices in batches
    ]
    used = {i for indices in batches for i in indices}
    rest = [i for i in range(len(node.inputs)) if i not in used]
    if rest:
        parts.append((rest, pt.stack([node.inputs[i] for i in rest])))
    parts.sort(key=lambda part: part[0][0])
    joined = pt.concatenate([part for _, part in parts])  # type: ignore[no-untyped-call]
    order = [i for indices, _ in parts for i in indices]
    if order != list(range(len(order))):
        joined = joined[np.argsort(order)]
    return [joined]


LOCAL_MAKE_VECTOR_ELEMWISE = node_rewriter([MakeVector])(local_make_vector_elemwise)


def vectorize_stacks(output: TensorVar) -> TensorVar:
    """Batch matching scalar operations before packing parameters and autodiff."""
    # Clone apply nodes only. Individual model expressions must be unchanged,
    # and later substitutions need the original parameters and data constants.
    graph = FunctionGraph(outputs=[output], copy_inputs=False)
    out2in(LOCAL_MAKE_VECTOR_ELEMWISE).rewrite(graph)
    return cast(TensorVar, graph.outputs[0])


def on_parameter_vector(
    nll: TensorVar,
    x: TensorVar,
    free: Sequence[TensorVar],
    fixed: Mapping[TensorVar, npt.ArrayLike],
    keep: Collection[Variable[Any, Any]] = (),
) -> TensorVar:
    """``nll`` as a function of the ``(P,)`` parameter vector ``x``.

    Free parameter ``i`` becomes ``x[i]``.  The ``fixed`` values, and the
    scalar constants stacked together with parameters, follow ``x`` in a
    constant vector: ``ext = concatenate([x, constants])``.  Each
    ``MakeVector`` whose entries are all parameters or scalar constants (a
    stack of parameters, such as a HistFactory channel's) becomes one
    gather ``ext[index]``. A stack of constants alone stays constant.
    The C backend compiles one module per ``MakeVector`` width, but one
    module serves every gather.
    Differentiating with respect to ``x`` likewise gives the gradient as a
    vector, rather than as a ``MakeVector`` of the ``P`` scalar derivatives.
    A ``MakeVector`` with an entry in ``keep`` stays as it is, so that the
    caller can still replace those constants (observed data, say).
    """
    slots: dict[Variable[Any, Any], int] = {
        var: index for index, var in enumerate(free)
    }
    constants: list[float] = []
    for var, value in fixed.items():
        slots[var] = len(free) + len(constants)
        constants.append(float(np.asarray(value)))
    # Slots of the scalar constants found in stacks, by value.
    constant_slots: dict[float, int] = {}

    def slot(var: Variable[Any, Any]) -> int:
        if var in slots:
            return slots[var]
        value = float(cast(Constant[Any], var).data)
        if value not in constant_slots:
            constant_slots[value] = len(free) + len(constants)
            constants.append(value)
        return constant_slots[value]

    kept = set(keep)
    replace: dict[Variable[Any, Any], Variable[Any, Any]] = {}
    stacks: dict[Variable[Any, Any], list[int]] = {}
    for node in io_toposort([], [nll]):
        if (
            isinstance(node.op, MakeVector)
            and cast(TensorVar, node.outputs[0]).dtype == x.dtype
            and all(var in slots or isinstance(var, Constant) for var in node.inputs)
            and not any(var in kept for var in node.inputs)
        ):
            if all(isinstance(var, Constant) for var in node.inputs):
                # A constant column has no gradient. Gathering it from ext
                # would make it depend on x and introduce a spurious scatter.
                replace[node.outputs[0]] = pt.constant(
                    [cast(Constant[Any], var).data for var in node.inputs],
                    dtype=x.dtype,
                )
            else:
                stacks[node.outputs[0]] = [slot(var) for var in node.inputs]

    ext = x
    if constants:
        ext = cast(
            TensorVar,
            pt.concatenate([x, pt.constant(np.asarray(constants, dtype=x.dtype))]),  # type: ignore[no-untyped-call]
        )
    replace.update(
        (var, ext[index])  # pylint: disable=unsubscriptable-object
        for var, index in slots.items()
    )
    replace.update(
        (out, ext[np.asarray(index, dtype=np.int64)])  # pylint: disable=unsubscriptable-object
        for out, index in stacks.items()
    )
    return cast(TensorVar, graph_replace(nll, replace, strict=False))

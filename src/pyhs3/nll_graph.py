"""
Shape of the graph :func:`pyhs3.compiled.compile_nll` compiles.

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
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.basic import Apply, Constant, Variable
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.graph.traversal import io_toposort
from pytensor.tensor.basic import MakeVector
from pytensor.tensor.elemwise import Elemwise

from pyhs3.typing.aliases import TensorVar

#: Most inputs of an elementwise sum or product in a compiled NLL.
MAX_ELEMWISE_INPUTS = 8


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


# The compiled function pickles its mode, so the rewriter wraps the function
# rather than replacing it under its name, which pickle looks it up by.
SPLIT_WIDE_ELEMWISE = node_rewriter([Elemwise])(split_wide_elemwise)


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
    gather ``ext[index]``.  The C backend compiles one module per number of
    entries of a ``MakeVector``, but one module serves every gather.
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
    stacks: dict[Variable[Any, Any], list[int]] = {}
    for node in io_toposort([], [nll]):
        if (
            isinstance(node.op, MakeVector)
            and cast(TensorVar, node.outputs[0]).dtype == x.dtype
            and all(var in slots or isinstance(var, Constant) for var in node.inputs)
            and not any(var in kept for var in node.inputs)
        ):
            stacks[node.outputs[0]] = [slot(var) for var in node.inputs]

    ext = x
    if constants:
        ext = cast(
            TensorVar,
            pt.concatenate([x, pt.constant(np.asarray(constants, dtype=x.dtype))]),  # type: ignore[no-untyped-call]
        )
    replace: dict[Variable[Any, Any], Variable[Any, Any]] = {
        var: ext[index]  # pylint: disable=unsubscriptable-object
        for var, index in slots.items()
    }
    replace.update(
        (out, ext[np.asarray(index, dtype=np.int64)])  # pylint: disable=unsubscriptable-object
        for out, index in stacks.items()
    )
    return cast(TensorVar, graph_replace(nll, replace, strict=False))

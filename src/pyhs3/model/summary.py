"""
Summaries of a built :class:`~pyhs3.model.Model`.

The bodies of :meth:`pyhs3.Model.__repr__`, :meth:`pyhs3.Model.entity_type`
and :meth:`pyhs3.Model.graph_summary`, which document what each returns.
"""

from __future__ import annotations

from collections.abc import Mapping

from pytensor.graph.traversal import applys_between, explicit_graph_inputs

from pyhs3.typing.aliases import EntityType, TensorVar


def model_repr(
    mode: str,
    parameters: Mapping[str, TensorVar],
    distributions: Mapping[str, TensorVar],
    functions: Mapping[str, TensorVar],
) -> str:
    """Concise overview of a model's structure, for :meth:`pyhs3.Model.__repr__`."""
    param_names = list(parameters.keys())
    dist_names = list(distributions.keys())
    func_names = list(functions.keys())

    param_display = ", ".join(param_names[:5]) + ("..." if len(param_names) > 5 else "")
    dist_display = ", ".join(dist_names[:3]) + ("..." if len(dist_names) > 3 else "")
    func_display = ", ".join(func_names[:3]) + ("..." if len(func_names) > 3 else "")

    mode_status = mode

    return f"""Model(
    mode: {mode_status}
    parameters: {len(param_names)} ({param_display})
    distributions: {len(dist_names)} ({dist_display})
    functions: {len(func_names)} ({func_display})
)"""


def entity_type(entity_types: Mapping[str, EntityType], name: str) -> EntityType:
    """The entity type of ``name`` in ``entity_types``, for :meth:`pyhs3.Model.entity_type`.

    Raises:
        ValueError: If ``entity_types`` has no entry for ``name``.
    """
    try:
        return entity_types[name]
    except KeyError:
        msg = f"Entity '{name}' not found in model"
        raise ValueError(msg) from None


def graph_summary(
    distributions: Mapping[str, TensorVar], name: str, mode: str, compiled: bool
) -> str:
    """Summary of the graph of ``distributions[name]``, for :meth:`pyhs3.Model.graph_summary`.

    ``compiled`` says whether the model has compiled the distribution's pdf.

    Raises:
        ValueError: If ``distributions`` has no entry for ``name``.
    """
    if name not in distributions:
        msg = f"Distribution '{name}' not found in model"
        raise ValueError(msg)

    dist = distributions[name]
    inputs = list(explicit_graph_inputs([dist]))

    # Count different types of operations
    applies = list(applys_between(inputs, [dist]))

    op_types: dict[str, int] = {}
    for apply in applies:
        op_name = type(apply.op).__name__
        op_types[op_name] = op_types.get(op_name, 0) + 1

    compile_info = f"\n    Mode: {mode}\n    Compiled: {'Yes' if compiled else 'No'}"

    return f"""Distribution '{name}':
    Input variables: {len(inputs)}
    Graph operations: {len(applies)}
    Operation types: {dict(sorted(op_types.items()))}{compile_info}
"""

"""
Dependency graph utilities for PyHS3.

Provides classes and utilities for building and managing dependency graphs
between parameters, functions, and distributions in HS3 models.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import rustworkx as rx

from pyhs3.base import Evaluable, HasDependencies, HasInternalNodes
from pyhs3.distributions.batching import BatchableDistribution
from pyhs3.distributions.core import Distribution
from pyhs3.exceptions import (
    DuplicateEntityError,
    WorkspaceValidationError,
    object_label,
)
from pyhs3.functions.core import BatchableFunction, Function
from pyhs3.typing.aliases import EntityType, TensorVar

T = TypeVar("T")

log = logging.getLogger(__name__)


class NamedDiGraph:
    """
    A directed graph with named nodes for easier dependency management.

    Wraps rustworkx.PyDiGraph to provide convenient access to nodes by name
    rather than numeric indices, simplifying dependency graph construction
    and traversal.
    """

    def __init__(self) -> None:
        """Initialize a new NamedDiGraph with an empty graph."""
        self.graph = rx.PyDiGraph()
        self.name_to_index: dict[str, int] = {}

    def add_named_node(self, name: str, node_data: dict[str, Any]) -> int:
        """
        Add a node with a name identifier.

        Args:
            name: Unique name for the node
            node_data: Dictionary of node attributes

        Returns:
            The node index in the underlying graph

        Raises:
            ValueError: If a node with this name already exists
        """
        if name in self.name_to_index:
            msg = f"Node with name '{name}' already exists"
            raise ValueError(msg)

        idx = self.graph.add_node(node_data)
        self.name_to_index[name] = idx
        return idx

    def add_named_edge(
        self, from_name: str, to_name: str, edge_data: Any = None
    ) -> None:
        """
        Add an edge between two named nodes.

        Args:
            from_name: Name of the source node
            to_name: Name of the target node
            edge_data: Optional edge attributes

        Raises:
            KeyError: If either node name doesn't exist
        """
        try:
            from_idx = self.name_to_index[from_name]
            to_idx = self.name_to_index[to_name]
        except KeyError as e:
            msg = f"Node '{e.args[0]}' not found in graph"
            raise KeyError(msg) from e

        self.graph.add_edge(from_idx, to_idx, edge_data)

    def __getitem__(self, key: str | int) -> dict[str, Any]:
        """
        Get node data by name or index using dictionary-style access.

        Args:
            key: Name of the node (str) or index (int)

        Returns:
            Node data dictionary

        Raises:
            KeyError: If node name/index doesn't exist
            TypeError: If key is not str or int
        """
        if isinstance(key, str):
            # Access by name
            try:
                idx = self.name_to_index[key]
                return cast(dict[str, Any], self.graph[idx])
            except KeyError:
                msg = f"Node '{key}' not found in graph"
                raise KeyError(msg) from None
        if isinstance(key, int):
            # Access by index
            return cast(dict[str, Any], self.graph[key])

        # This should never happen due to type annotations, but kept for runtime safety
        msg = f"Key must be str (name) or int (index), got {type(key)}"
        raise TypeError(msg)

    def get(
        self, key: str | int, default: T | None = None
    ) -> dict[str, Any] | T | None:
        """
        Get node data by name or index with optional default.

        Args:
            key: Name of the node (str) or index (int)
            default: Value to return if node doesn't exist

        Returns:
            Node data dictionary or default value

        Raises:
            TypeError: If key is not str or int
        """
        try:
            return self[key]
        except KeyError:
            return default

    def get_node_index(self, name: str) -> int:
        """
        Get the underlying graph index for a named node.

        Args:
            name: Name of the node

        Returns:
            The node index

        Raises:
            KeyError: If node name doesn't exist
        """
        try:
            return self.name_to_index[name]
        except KeyError:
            msg = f"Node '{name}' not found in graph"
            raise KeyError(msg) from None

    def topological_sort(self) -> list[int]:
        """
        Get nodes in topological order.

        Returns:
            List of node indices in topological order

        Raises:
            ValueError: If the graph contains cycles; the message names one.
        """
        try:
            result = rx.topological_sort(self.graph)
            return list(result)
        except rx.DAGHasCycle as e:
            # Edges point from a dependency to its consumer, so the cycle read
            # backwards lists each name followed by the name it depends on.
            cycle = [
                self.graph[idx]["name"]
                for idx in reversed(next(iter(rx.simple_cycles(self.graph))))
            ]
            first, *rest = [f"'{name}'" for name in [*cycle, cycle[0]]]
            msg = (
                f"Circular dependency detected in graph: {first} depends on "
                f"{', which depends on '.join(rest)}"
            )
            raise ValueError(msg) from e

    def ancestor_closure(self, names: Iterable[str]) -> set[int]:
        """Return named nodes and every dependency reachable upstream.

        Dependency graph edges point from a dependency to the entity that
        consumes it.  The ancestors of a root entity are therefore exactly
        the parameters, constants, functions, modifiers, and component
        distributions required to build that entity.
        """
        closure: set[int] = set()
        for name in names:
            node_idx = self.get_node_index(name)
            closure.add(node_idx)
            closure.update(rx.ancestors(self.graph, node_idx))
        return closure

    def predecessors(self, name: str) -> list[str]:
        """Names of the nodes with an edge into ``name`` (its direct dependencies)."""
        return [
            self.graph[idx]["name"]
            for idx in self.graph.predecessor_indices(self.get_node_index(name))
        ]

    def ancestors(self, name: str) -> set[str]:
        """Names of every node ``name`` depends on, directly or transitively."""
        return {
            self.graph[idx]["name"]
            for idx in rx.ancestors(self.graph, self.get_node_index(name))
        }

    def descendants(self, name: str) -> set[str]:
        """Names of every node that depends on ``name``, directly or transitively."""
        return {
            self.graph[idx]["name"]
            for idx in rx.descendants(self.graph, self.get_node_index(name))
        }

    def remove_named_edge(self, from_name: str, to_name: str) -> None:
        """Remove the edge from ``from_name`` to ``to_name``."""
        self.graph.remove_edge(
            self.get_node_index(from_name), self.get_node_index(to_name)
        )

    def __contains__(self, name: str) -> bool:
        """Check if a named node exists."""
        return name in self.name_to_index

    def __len__(self) -> int:
        """Number of nodes in the graph."""
        return len(self.name_to_index)

    @property
    def node_names(self) -> list[str]:
        """List of all node names."""
        return list(self.name_to_index.keys())


def _collect_all_entities(functions: Any, distributions: Any) -> list[Any]:
    """
    Collect functions, distributions, and any internal nodes they expose.

    Calls ``get_internal_nodes()`` exactly once per ``HasInternalNodes``
    function or distribution, so callers that need the internal nodes for
    more than one purpose (e.g. both entity-type mapping and edge building)
    should collect them once here and reuse the result, rather than looping
    over the entities again.

    Args:
        functions: Collection of function definitions
        distributions: Collection of distribution definitions

    Returns:
        List of functions, distributions, and their internal nodes (e.g. modifiers).
    """
    all_entities = list(functions) + list(distributions)
    for entity in [*functions, *distributions]:
        if isinstance(entity, HasInternalNodes):
            all_entities.extend(entity.get_internal_nodes())
    return all_entities


def _duplicate_entity_error(name: str, first: str, second: str) -> DuplicateEntityError:
    """The error for ``name`` defined as both a ``first`` and a ``second``."""
    msg = (
        f"Duplicate entity name '{name}': defined as both a {first} and a "
        f"{second}. Distributions, functions, parameters, and modifiers share a "
        f"single name namespace; each name must be unique."
    )
    return DuplicateEntityError(msg)


def _map_entities(
    all_entities: list[Any],
) -> tuple[dict[str, EntityType], dict[str, TensorVar]]:
    """
    Build entity-type and constants mappings from a pre-collected entity list.

    Args:
        all_entities: Functions, distributions, and internal nodes, as
            returned by :func:`_collect_all_entities`.

    Returns:
        Tuple of (entity_types mapping, constants mapping)
    """
    entity_types: dict[str, EntityType] = {}
    constants_map: dict[str, TensorVar] = {}

    # Track the kind of each "hard" entity (distribution / function / modifier),
    # i.e. one that owns a graph node, so genuine name collisions can be flagged.
    # Implicit parameters inferred from a dependency reference are not tracked
    # (they share the same logical name as the entity they feed and are added
    # via setdefault); the entries of a parameter point are checked against the
    # built graph (DependencyGraph.check_parameter_points).
    declared_kinds: dict[str, str] = {}

    def _claim(name: str, kind: str) -> None:
        """Register a named hard entity, raising on a collision with a distinct one."""
        existing = declared_kinds.get(name)
        if existing is not None:
            raise _duplicate_entity_error(name, existing, kind)
        declared_kinds[name] = kind

    entity_type: EntityType
    # Map all entity names and their dependencies
    for entity in all_entities:
        # Get dependencies and determine entity type based on inheritance
        if isinstance(entity, HasDependencies):
            # Modifiers use 'dependencies' property
            deps = entity.dependencies
            entity_type = "modifier"
        else:
            # Functions and distributions use 'parameters' property
            deps = entity.parameters

            # Determine type based on class inheritance
            # We need to import these here to avoid circular imports

            if isinstance(entity, Distribution):
                entity_type = "distribution"
            else:  # isinstance(entity, Function):
                entity_type = "function"

        # deps is a set, whose order changes with string hashing; sorting
        # keeps the node order, and so a model's build order, reproducible.
        for param_name in sorted(deps):
            entity_types.setdefault(param_name, "parameter")
        _claim(entity.name, entity_type)
        entity_types[entity.name] = entity_type

        # Also map any constants generated by this entity. Constant names are
        # derived from f"constant_{entity.name}_{field}", which is ambiguous
        # when names contain underscores (e.g. entity "a_b" field "c" and
        # entity "a" field "b_c" both yield "constant_a_b_c"). Route through
        # _claim so a genuine collision raises instead of silently
        # overwriting the earlier constant's value in constants_map.
        if isinstance(entity, Evaluable):
            for constant_name, constant_tensor in entity.constants.items():
                _claim(constant_name, "constant")
                entity_types[constant_name] = "constant"
                constants_map[constant_name] = constant_tensor

    return entity_types, constants_map


@dataclass(frozen=True)
class DependencyGraph:
    """The structural dependency graph of a model's functions and distributions.

    Built once per operation by :func:`build_dependency_graph`, and never
    modified afterwards: every consumer of one operation sees the same graph,
    and one that needs to change it (family planning) works on a copy from
    :meth:`pruned`.  Edges point from a dependency to the entity that
    consumes it.  A name that an entity references but no function,
    distribution or modifier defines is a ``"parameter"`` node; the entries
    of a parameter point add no node (see :meth:`check_parameter_points`).

    Attributes:
        graph: The graph; each node's data holds its ``"name"`` and
            ``"type"``.
        order: The node indices in topological order.
        constants: The constant tensor of each ``"constant"`` node, by name.
        entities: Each function, distribution and internal node (such as a
            HistFactory modifier or an ``array_dist`` factor) by name, in the
            order of the collections the graph was built from.
    """

    graph: NamedDiGraph
    order: tuple[int, ...]
    constants: Mapping[str, TensorVar]
    entities: Mapping[str, Any]

    def __contains__(self, name: str) -> bool:
        """Whether ``name`` is a node of the graph."""
        return name in self.graph

    def entity(self, name: str) -> Any | None:
        """The function, distribution or internal node named ``name``; None for any other name."""
        return self.entities.get(name)

    def closure(self, roots: Iterable[str]) -> set[int]:
        """The indices of ``roots`` and of every node they depend on."""
        return self.graph.ancestor_closure(roots)

    def parameters_of(self, roots: Iterable[str]) -> set[str]:
        """Names of the ``"parameter"`` nodes that ``roots`` depend on."""
        return {
            self.graph[idx]["name"]
            for idx in self.closure(roots)
            if self.graph[idx]["type"] == "parameter"
        }

    def pruned(self, roots: Iterable[str] | None = None) -> NamedDiGraph:
        """A copy of the graph holding ``roots`` and their dependencies; every node if None.

        The copy keeps the nodes' relative order, and its node data are
        copies, so changing it leaves this graph as it is.
        """
        source = self.graph.graph
        if roots is None:
            subgraph = source.copy()
        else:
            # subgraph() keeps the nodes in the order of their indices.
            subgraph = source.subgraph(list(self.closure(roots)))
        copy = NamedDiGraph()
        copy.graph = subgraph
        for idx in subgraph.node_indices():
            subgraph[idx] = dict(subgraph[idx])
            copy.name_to_index[subgraph[idx]["name"]] = idx
        return copy

    def check_parameter_points(self, parameterset: Iterable[Any]) -> None:
        """Reject a parameter point entry named like an entity that is not a parameter.

        An entry sets the value of a parameter, so a name that the graph
        holds as a function, distribution, modifier or constant is a
        collision.  An entry no entity references is not.

        Raises:
            DuplicateEntityError: For the first such entry.
        """
        for point in parameterset:
            node = self.graph.get(point.name)
            if node is not None and node["type"] != "parameter":
                raise _duplicate_entity_error(point.name, "parameter", node["type"])

    def check_references_defined(
        self, parameters: Iterable[str], defined: Container[str]
    ) -> None:
        """Reject a parameter that nothing the model is built from defines.

        A ``"parameter"`` node is a name that entities reference and no
        function, distribution or modifier defines.  ``parameters`` are the
        parameter nodes a model uses (those its roots depend on), and
        ``defined`` the names its parameter point, domain and data axes
        define.  A variate of a distribution of the graph is an observable,
        and a name ending in ``_observed`` the observed data of a binned
        distribution, so both are defined too.  Any other name would become
        a free parameter of unknown range, which hides a misspelt reference.

        Raises:
            WorkspaceValidationError: Naming, for each such name, every field
                of a function or distribution that refers to it.
        """
        undefined = {
            name
            for name in parameters
            if name not in defined and not name.endswith("_observed")
        }
        if undefined:
            undefined -= {
                name
                for entity in self.entities.values()
                if isinstance(entity, Distribution)
                for name in entity.variate_names()
            }
        if not undefined:
            return
        lines = []
        # A modifier's references are listed by the prediction that holds it,
        # with the sample and modifier in the location.
        for entity in self.entities.values():
            if not isinstance(entity, Evaluable):
                continue
            label = object_label(
                "functions" if isinstance(entity, Function) else "distributions",
                entity.name,
                entity.type,
            )
            lines.extend(
                f"  - {label}{where} references '{name}', which no parameter "
                "point or domain defines"
                for where, name in entity.references.items()
                if name in undefined
            )
        msg = "Model has unresolved references:\n" + "\n".join(lines)
        raise WorkspaceValidationError(msg)


def build_dependency_graph(functions: Any, distributions: Any) -> DependencyGraph:
    """
    Build the dependency graph of a model's functions and distributions.

    Creates a directed graph representing dependencies between parameters,
    functions, and distributions, with the constants mapping for lookup
    during graph evaluation.  A name that an entity references and no
    function, distribution or modifier defines is a parameter node; whether
    the parameter point, domain or data of a model defines it is checked when
    the model is built (:meth:`DependencyGraph.check_references_defined`).
    The graph does not depend on a parameter point, so one graph serves every
    parameter point of an operation.

    Args:
        functions: Collection of function definitions
        distributions: Collection of distribution definitions

    Returns:
        DependencyGraph: The graph, its topological order, its constants and
        its entities.

    Raises:
        DuplicateEntityError: If two entities share a name.
        ValueError: If the graph has a circular dependency; the message names
            the names on one cycle.
    """
    # Collect functions, distributions, and internal nodes (e.g. modifiers)
    # exactly once; both the entity-type mapping below and the edge-building
    # loop further down reuse this same list instead of each re-deriving it
    # (which would call get_internal_nodes() on every distribution twice).
    all_entities = _collect_all_entities(functions, distributions)

    # Build entity mappings
    entity_types, constants_map = _map_entities(all_entities)

    # Create graph and add nodes
    graph = NamedDiGraph()
    for entity_name, entity_type in entity_types.items():
        graph.add_named_node(entity_name, {"type": entity_type, "name": entity_name})

    # Add edges for dependencies
    for entity in all_entities:
        # Get dependencies (either 'dependencies' property or 'parameters' property)
        if isinstance(entity, HasDependencies):
            # Modifiers use 'dependencies' property
            deps = entity.dependencies
        else:
            # Functions and distributions use 'parameters' property
            deps = entity.parameters

        for param_name in sorted(deps):
            # Add edge: dependency -> entity (param/func/dist feeds into entity)
            graph.add_named_edge(param_name, entity.name, None)

    return DependencyGraph(
        graph=graph,
        order=tuple(graph.topological_sort()),
        constants=constants_map,
        entities={entity.name: entity for entity in all_entities},
    )


@dataclass(frozen=True)
class Family:
    """Batchable entities of one type built together, as one dependency-graph node.

    Attributes:
        name: Name of the family's node in the dependency graph.
        kind: The batchable function or distribution class of every member.
        members: Member names, in build order.
    """

    name: str
    kind: type[BatchableFunction | BatchableDistribution]
    members: tuple[str, ...]


def plan_families(
    graph: NamedDiGraph, entities: Iterable[Any], roots: Sequence[str]
) -> list[Family]:
    """Group batchable functions and distributions into families and rewire ``graph``.

    Entities of a :class:`~pyhs3.functions.BatchableFunction` or
    :class:`~pyhs3.distributions.BatchableDistribution` type are grouped
    by their exact class and by the first of ``roots`` (typically the
    likelihood's distributions, in order) that depends on them, so each family
    serves one channel and a single distribution's graph only evaluates its own
    channel's family; a root itself is never a member.  For each group of two
    or more, a ``"family"`` node is added whose inputs are the union of its
    members' inputs, and each member is rewired to depend on the family node
    alone; building the family node builds every member (see
    :meth:`~pyhs3.functions.BatchableFunction.batch_expressions` and
    :meth:`~pyhs3.distributions.BatchableDistribution.batch_log_expressions`).

    An entity that depends on another entity of its group stays out of the
    family (the family would depend on itself) and is logged at debug level;
    entities no root depends on are left alone.  Each group is checked
    against the graph as already rewired by the families planned before it:
    that is what keeps families of different types from forming a cycle
    through each other (one type's family feeding the other's members and
    back), so the ancestry must not be computed once up front.

    Args:
        graph: A copy of a dependency graph (:meth:`DependencyGraph.pruned`);
            modified in place.
        entities: The model's functions and distributions.
        roots: Names of the root distributions, in order of precedence.

    Returns:
        list[Family]: The families added to ``graph``.
    """
    root_names = [name for name in roots if name in graph]
    groups: dict[tuple[type[Any], str], list[str]] = defaultdict(list)
    for entity in entities:
        if not isinstance(entity, BatchableFunction | BatchableDistribution):
            continue
        if entity.name not in graph:
            continue
        consumers = graph.descendants(entity.name)
        root = next((name for name in root_names if name in consumers), None)
        if root is not None:
            groups[(type(entity), root)].append(entity.name)

    families = []
    for (kind, root), names in groups.items():
        group = set(names)
        members = []
        for name in names:
            needs = graph.ancestors(name) & group
            if needs:
                log.debug(
                    "%s '%s' is built on its own, not in the family for '%s': "
                    "it depends on %s",
                    kind.__name__,
                    name,
                    root,
                    sorted(needs),
                )
            else:
                members.append(name)
        if len(members) < 2:
            continue
        family = Family(
            name=f"family:{kind.__name__}:{root}", kind=kind, members=tuple(members)
        )
        graph.add_named_node(family.name, {"type": "family", "name": family.name})
        inputs = dict.fromkeys(dep for m in members for dep in graph.predecessors(m))
        for dep in inputs:
            graph.add_named_edge(dep, family.name)
        for member in members:
            for dep in graph.predecessors(member):
                graph.remove_named_edge(dep, member)
            graph.add_named_edge(family.name, member)
        families.append(family)
    return families

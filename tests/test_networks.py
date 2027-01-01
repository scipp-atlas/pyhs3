"""
Unit tests for the networks module.

Tests for NamedDiGraph class and dependency graph utilities.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Literal

import pytest

from pyhs3.base import Evaluable
from pyhs3.context import Context
from pyhs3.distributions import GaussianDist
from pyhs3.exceptions import DuplicateEntityError
from pyhs3.functions import GenericFunction, ProductFunction
from pyhs3.networks import (
    HasDependencies,
    HasInternalNodes,
    NamedDiGraph,
    build_dependency_graph,
)
from pyhs3.parameter_points import ParameterPoint, ParameterSet
from pyhs3.typing.aliases import TensorVar


class TestNamedDiGraph:
    """Test NamedDiGraph implementation."""

    def test_named_digraph_creation(self):
        """Test NamedDiGraph can be created."""
        graph = NamedDiGraph()
        assert len(graph) == 0
        assert graph.node_names == []

    def test_add_named_node(self):
        """Test adding named nodes."""
        graph = NamedDiGraph()

        # Add first node
        idx1 = graph.add_named_node("node1", {"type": "parameter", "value": 1.0})
        assert idx1 == 0
        assert len(graph) == 1
        assert "node1" in graph
        assert graph.node_names == ["node1"]

        # Add second node
        idx2 = graph.add_named_node("node2", {"type": "function", "value": 2.0})
        assert idx2 == 1
        assert len(graph) == 2
        assert "node2" in graph
        assert set(graph.node_names) == {"node1", "node2"}

    def test_add_duplicate_named_node_raises_error(self):
        """Test that adding duplicate node names raises ValueError."""
        graph = NamedDiGraph()
        graph.add_named_node("node1", {"type": "parameter"})

        with pytest.raises(ValueError, match="Node with name 'node1' already exists"):
            graph.add_named_node("node1", {"type": "function"})

    def test_add_named_edge(self):
        """Test adding edges between named nodes."""
        graph = NamedDiGraph()
        graph.add_named_node("node1", {"type": "parameter"})
        graph.add_named_node("node2", {"type": "function"})

        # Add edge with no data
        graph.add_named_edge("node1", "node2")

        # Add edge with data
        graph.add_named_edge("node1", "node2", {"weight": 1.5})

    def test_add_named_edge_nonexistent_node_raises_error(self):
        """Test that adding edge to nonexistent node raises KeyError."""
        graph = NamedDiGraph()
        graph.add_named_node("node1", {"type": "parameter"})

        with pytest.raises(KeyError, match="Node 'nonexistent' not found in graph"):
            graph.add_named_edge("node1", "nonexistent")

        with pytest.raises(KeyError, match="Node 'nonexistent' not found in graph"):
            graph.add_named_edge("nonexistent", "node1")

    def test_getitem_by_name(self):
        """Test accessing node data by name."""
        graph = NamedDiGraph()
        node_data = {"type": "parameter", "value": 42}
        graph.add_named_node("test_node", node_data)

        retrieved_data = graph["test_node"]
        assert retrieved_data == node_data

    def test_getitem_by_index(self):
        """Test accessing node data by index."""
        graph = NamedDiGraph()
        node_data = {"type": "parameter", "value": 42}
        idx = graph.add_named_node("test_node", node_data)

        retrieved_data = graph[idx]
        assert retrieved_data == node_data

    def test_getitem_nonexistent_name_raises_error(self):
        """Test that accessing nonexistent node by name raises KeyError."""
        graph = NamedDiGraph()

        with pytest.raises(KeyError, match="Node 'nonexistent' not found in graph"):
            _ = graph["nonexistent"]

    def test_getitem_invalid_type_raises_error(self):
        """Test that accessing with invalid key type raises TypeError."""
        graph = NamedDiGraph()

        with pytest.raises(
            TypeError, match="Key must be str \\(name\\) or int \\(index\\)"
        ):
            _ = graph[3.14]  # float is not allowed

    def test_get_with_default(self):
        """Test get method with default values."""
        graph = NamedDiGraph()
        node_data = {"type": "parameter", "value": 42}
        idx = graph.add_named_node("test_node", node_data)

        # Test successful get by name
        assert graph.get("test_node") == node_data

        # Test successful get by index
        assert graph.get(idx) == node_data

        # Test get with default for nonexistent name
        assert graph.get("nonexistent", "default") == "default"

        # Test get with None default for nonexistent name
        assert graph.get("nonexistent") is None

    def test_get_node_index(self):
        """Test getting node index by name."""
        graph = NamedDiGraph()
        idx = graph.add_named_node("test_node", {"type": "parameter"})

        assert graph.get_node_index("test_node") == idx

        with pytest.raises(KeyError, match="Node 'nonexistent' not found in graph"):
            graph.get_node_index("nonexistent")

    def test_topological_sort_simple(self):
        """Test topological sort on simple graph."""
        graph = NamedDiGraph()
        graph.add_named_node("A", {"type": "parameter"})
        graph.add_named_node("B", {"type": "function"})
        graph.add_named_node("C", {"type": "distribution"})

        # A -> B -> C
        graph.add_named_edge("A", "B")
        graph.add_named_edge("B", "C")

        sorted_nodes = graph.topological_sort()
        assert len(sorted_nodes) == 3

        # Verify ordering: A should come before B, B should come before C
        a_idx = graph.get_node_index("A")
        b_idx = graph.get_node_index("B")
        c_idx = graph.get_node_index("C")

        a_pos = sorted_nodes.index(a_idx)
        b_pos = sorted_nodes.index(b_idx)
        c_pos = sorted_nodes.index(c_idx)

        assert a_pos < b_pos < c_pos

    def test_topological_sort_cycle_raises_error(self):
        """Test that topological sort raises error on cyclic graph."""
        graph = NamedDiGraph()
        graph.add_named_node("A", {"type": "function", "name": "A"})
        graph.add_named_node("B", {"type": "function", "name": "B"})

        # Create cycle: A -> B -> A
        graph.add_named_edge("A", "B")
        graph.add_named_edge("B", "A")

        with pytest.raises(
            ValueError,
            match=r"Circular dependency detected in graph: '(A|B)' depends on",
        ):
            graph.topological_sort()

    def test_ancestor_closure_includes_only_transitive_dependencies(self):
        """Ancestor closure excludes unrelated branches of the graph."""
        graph = NamedDiGraph()
        for name in ("parameter", "function", "distribution", "unrelated"):
            graph.add_named_node(name, {"name": name})
        graph.add_named_edge("parameter", "function")
        graph.add_named_edge("function", "distribution")

        closure = graph.ancestor_closure(["distribution"])

        assert closure == {
            graph.get_node_index("parameter"),
            graph.get_node_index("function"),
            graph.get_node_index("distribution"),
        }

    def test_ancestor_closure_combines_multiple_roots(self):
        """All roots and their shared dependencies are retained."""
        graph = NamedDiGraph()
        for name in ("shared", "main", "aux"):
            graph.add_named_node(name, {"name": name})
        graph.add_named_edge("shared", "main")
        graph.add_named_edge("shared", "aux")

        closure = graph.ancestor_closure(["main", "aux"])

        assert closure == {
            graph.get_node_index("shared"),
            graph.get_node_index("main"),
            graph.get_node_index("aux"),
        }

    def test_contains(self):
        """Test __contains__ method."""
        graph = NamedDiGraph()
        graph.add_named_node("test_node", {"type": "parameter"})

        assert "test_node" in graph
        assert "nonexistent" not in graph

    def test_len(self):
        """Test __len__ method."""
        graph = NamedDiGraph()
        assert len(graph) == 0

        graph.add_named_node("node1", {"type": "parameter"})
        assert len(graph) == 1

        graph.add_named_node("node2", {"type": "function"})
        assert len(graph) == 2

    def test_node_names_property(self):
        """Test node_names property."""
        graph = NamedDiGraph()
        assert graph.node_names == []

        graph.add_named_node("node1", {"type": "parameter"})
        graph.add_named_node("node2", {"type": "function"})

        names = graph.node_names
        assert set(names) == {"node1", "node2"}
        assert len(names) == 2


class TestBuildDependencyGraphEntities:
    """Test the nodes and constants build_dependency_graph records per entity."""

    def test_entity_nodes_basic(self):
        """Test basic entity mapping building."""
        # Create test data
        func = ProductFunction(name="test_func", factors=["mu"])
        functions = [func]

        # Use numeric sigma to create a constant
        dist = GaussianDist(name="test_dist", mean="mu", sigma=1.0, x="mu")
        distributions = [dist]

        # Build the graph
        dependency_graph = build_dependency_graph(functions, distributions)
        graph, constants_map = dependency_graph.graph, dependency_graph.constants

        # Check entity types
        assert graph["mu"]["type"] == "parameter"
        assert graph["test_func"]["type"] == "function"
        assert graph["test_dist"]["type"] == "distribution"

        # Should have sigma constant from distribution (numeric sigma creates constant)
        assert "constant_test_dist_sigma" in graph
        assert graph["constant_test_dist_sigma"]["type"] == "constant"

        # Also check x parameter got mapped
        assert graph["mu"]["type"] == "parameter"  # x parameter is also mu

        # Check constants map
        assert "constant_test_dist_sigma" in constants_map
        assert constants_map["constant_test_dist_sigma"] is not None

    def test_entity_nodes_with_numeric_parameters(self):
        """Test entity mapping with numeric parameters in distributions."""
        functions = []

        # Distribution with numeric sigma
        dist = GaussianDist(name="test_dist", mean="mu", sigma=2.0, x="obs")
        distributions = [dist]

        dependency_graph = build_dependency_graph(functions, distributions)
        graph, constants_map = dependency_graph.graph, dependency_graph.constants

        # Should map parameter dependencies
        assert graph["mu"]["type"] == "parameter"
        assert graph["obs"]["type"] == "parameter"
        assert graph["test_dist"]["type"] == "distribution"

        # Should create constant for numeric sigma
        assert "constant_test_dist_sigma" in graph
        assert graph["constant_test_dist_sigma"]["type"] == "constant"
        assert "constant_test_dist_sigma" in constants_map

    def test_entity_nodes_empty_collections(self):
        """Test entity mapping with empty collections."""
        functions = []
        distributions = []

        dependency_graph = build_dependency_graph(functions, distributions)
        graph, constants_map = dependency_graph.graph, dependency_graph.constants

        assert len(graph) == 0
        assert constants_map == {}

    def test_function_distribution_name_collision_raises(self):
        """A function and a distribution sharing a name is a genuine collision."""
        func = ProductFunction(name="shared", factors=["mu"])
        dist = GaussianDist(name="shared", mean="mu", sigma=1.0, x="x")

        with pytest.raises(
            DuplicateEntityError, match=r"shared.*function.*distribution"
        ):
            build_dependency_graph([func], [dist])

    def test_two_distributions_same_name_raises(self):
        """Two distributions with the same name collide (last-wins is silent)."""
        dist1 = GaussianDist(name="model", mean="mu", sigma=1.0, x="x")
        dist2 = GaussianDist(name="model", mean="nu", sigma=2.0, x="y")

        with pytest.raises(DuplicateEntityError, match="'model'"):
            build_dependency_graph([], [dist1, dist2])

    def test_function_shadowing_declared_parameter_raises(self):
        """A function shadowing a declared parameter is a genuine collision."""
        param = ParameterPoint(name="mu", value=0.0)
        parameterset = ParameterSet(name="params", parameters=[param])
        func = ProductFunction(name="mu", factors=["nu"])
        dependency_graph = build_dependency_graph([func], [])

        with pytest.raises(
            DuplicateEntityError, match=r"'mu'.*parameter and a function"
        ):
            dependency_graph.check_parameter_points(parameterset)

    def test_parameter_dependency_matching_declared_parameter_ok(self):
        """A declared parameter also referenced as a dependency is not a collision."""
        param = ParameterPoint(name="mu", value=0.0)
        parameterset = ParameterSet(name="params", parameters=[param])
        # The distribution depends on 'mu' (declared) — same logical entity.
        dist = GaussianDist(name="gauss", mean="mu", sigma=1.0, x="x")

        dependency_graph = build_dependency_graph([], [dist])
        dependency_graph.check_parameter_points(parameterset)
        assert dependency_graph.graph["mu"]["type"] == "parameter"
        assert dependency_graph.graph["gauss"]["type"] == "distribution"

    def test_constant_name_collision_across_entities_raises(self):
        """Two distinct (entity, field) pairs must not silently map to the
        same auto-generated constant name.

        ``constant_{name}_{field}`` is ambiguous when names contain
        underscores: entity "a_b" field "c" and entity "a" field "b_c" both
        produce "constant_a_b_c". Today this silently overwrites one
        constant's value with the other's in ``constants_map`` (last-wins);
        it must instead raise, mirroring how other entity-name collisions
        are handled by ``_claim``.
        """

        class EntityWithC(Evaluable):
            type: Literal["test"] = "test"
            c: float

            def _expression(self, _: Context) -> TensorVar:
                """Dummy implementation; not evaluated in this test."""
                raise NotImplementedError

        class EntityWithBC(Evaluable):
            type: Literal["test"] = "test"
            b_c: float

            def _expression(self, _: Context) -> TensorVar:
                """Dummy implementation; not evaluated in this test."""
                raise NotImplementedError

        entity_ab = EntityWithC(name="a_b", c=1.0)
        entity_a = EntityWithBC(name="a", b_c=2.0)

        with pytest.raises(DuplicateEntityError, match="constant_a_b_c"):
            build_dependency_graph([entity_ab, entity_a], [])

    def test_modifier_shadowing_distribution_raises(self):
        """A modifier whose name collides with a distribution is flagged as duplicate."""

        # Minimal HasDependencies stub — behaves like a HistFactory modifier.
        class DummyModifier(HasDependencies):
            """Minimal modifier stub for testing _claim with modifier entity type."""

            def __init__(self, name: str) -> None:
                """Create a modifier with the given name."""
                self.name = name

            @property
            def dependencies(self) -> set[str]:
                """Return an empty dependency set."""
                return set()

        # Distribution that exposes a modifier as an internal node, mimicking
        # how HistFactoryDistChannel surfaces its modifier nodes.
        class DistWithModifier(GaussianDist, HasInternalNodes):
            """Distribution that exposes a modifier as an internal node."""

            def get_internal_nodes(self) -> list[object]:
                """Return a modifier whose name collides with the outer distribution."""
                return [DummyModifier("shared")]

        dist = GaussianDist(name="shared", mean="mu", sigma=1.0, x="x")
        collision_dist = DistWithModifier(name="outer", mean="mu", sigma=1.0, x="x")

        with pytest.raises(DuplicateEntityError, match="'shared'"):
            build_dependency_graph([], [dist, collision_dist])


class TestBuildDependencyGraph:
    """Test build_dependency_graph function."""

    def test_build_dependency_graph_basic(self):
        """Test basic dependency graph building."""
        # Create test data
        func = ProductFunction(name="test_func", factors=["mu"])
        functions = [func]

        dist = GaussianDist(name="test_dist", mean="test_func", sigma=1.0, x="mu")
        distributions = [dist]

        # Build graph
        dependency_graph = build_dependency_graph(functions, distributions)
        graph, constants_map = dependency_graph.graph, dependency_graph.constants

        # Check nodes exist
        assert "mu" in graph
        assert "test_func" in graph
        assert "test_dist" in graph
        assert "constant_test_dist_sigma" in graph

        # Check node types
        assert graph["mu"]["type"] == "parameter"
        assert graph["test_func"]["type"] == "function"
        assert graph["test_dist"]["type"] == "distribution"
        assert graph["constant_test_dist_sigma"]["type"] == "constant"

        # Check constants map
        assert "constant_test_dist_sigma" in constants_map

        # Test topological sort works (no cycles)
        sorted_nodes = graph.topological_sort()
        assert len(sorted_nodes) == 4

    def test_build_dependency_graph_with_unknown_entity_creates_parameter(self):
        """Test that unknown entity references auto-create parameter nodes."""

        # Function referencing unknown parameter that's not in parameterset or other functions
        func = GenericFunction(name="test_func", expression="unknown_param * 2")
        functions = [func]

        distributions = []

        # Should succeed - unknown entities are auto-created as parameters
        dependency_graph = build_dependency_graph(functions, distributions)
        graph, _constants_map = dependency_graph.graph, dependency_graph.constants

        # Verify the unknown parameter was auto-created
        assert "unknown_param" in graph
        assert graph["unknown_param"]["type"] == "parameter"
        assert "test_func" in graph
        assert graph["test_func"]["type"] == "function"

    def test_build_dependency_graph_circular_dependency(self):
        """A circular dependency fails the build, naming the names on the cycle."""
        # Create circular dependency: func1 -> func2 -> func1
        func1 = GenericFunction(name="func1", expression="func2 + 1")
        func2 = GenericFunction(name="func2", expression="func1 * 2")
        functions = [func1, func2]

        distributions = []

        with pytest.raises(
            ValueError,
            match=r"Circular dependency detected in graph: '(func1|func2)' depends on "
            r"'(func1|func2)', which depends on '\1'",
        ):
            build_dependency_graph(functions, distributions)

    def test_build_dependency_graph_complex_dependencies(self):
        """Test complex dependency graph with multiple levels."""
        # Create multi-level dependencies: param -> func1 -> func2 -> dist
        func1 = GenericFunction(name="func1", expression="base_param * 2")
        func2 = GenericFunction(name="func2", expression="func1 + 1")
        functions = [func1, func2]

        dist = GaussianDist(name="test_dist", mean="func2", sigma=1.0, x="base_param")
        distributions = [dist]

        dependency_graph = build_dependency_graph(functions, distributions)

        graph, _constants_map = dependency_graph.graph, dependency_graph.constants

        # Verify all nodes exist
        expected_nodes = {
            "base_param",
            "func1",
            "func2",
            "test_dist",
            "constant_test_dist_sigma",
        }
        actual_nodes = set(graph.node_names)
        assert expected_nodes == actual_nodes

        # Verify topological ordering respects dependencies
        sorted_nodes = graph.topological_sort()

        # base_param should come before func1
        base_pos = next(
            i
            for i, idx in enumerate(sorted_nodes)
            if graph[idx]["name"] == "base_param"
        )
        func1_pos = next(
            i for i, idx in enumerate(sorted_nodes) if graph[idx]["name"] == "func1"
        )
        func2_pos = next(
            i for i, idx in enumerate(sorted_nodes) if graph[idx]["name"] == "func2"
        )
        dist_pos = next(
            i for i, idx in enumerate(sorted_nodes) if graph[idx]["name"] == "test_dist"
        )

        assert base_pos < func1_pos < func2_pos < dist_pos

    def test_get_internal_nodes_called_once_per_entity(self):
        """build_dependency_graph must call get_internal_nodes() exactly once
        per distribution, not once while building entity mappings and again
        while building edges.
        """
        call_counts: dict[str, int] = defaultdict(int)

        class CountedDist(GaussianDist, HasInternalNodes):
            """Distribution with no internal nodes that counts how many
            times get_internal_nodes() is invoked, keyed by distribution name.
            """

            def get_internal_nodes(self) -> list[object]:
                """Record a call and report no internal nodes."""
                call_counts[self.name] += 1
                return []

        dist1 = CountedDist(name="dist1", mean="mu", sigma=1.0, x="x")
        dist2 = CountedDist(name="dist2", mean="mu", sigma=1.0, x="y")

        build_dependency_graph([], [dist1, dist2])

        assert call_counts == {"dist1": 1, "dist2": 1}


def _chain_graph():
    """``mu -> f -> main`` and ``nu -> aux``, with main's constant sigma."""
    functions = [ProductFunction(name="f", factors=["mu"])]
    distributions = [
        GaussianDist(name="main", mean="f", sigma=1.0, x="x"),
        GaussianDist(name="aux", mean="nu", sigma="s", x="y"),
    ]
    return build_dependency_graph(functions, distributions), functions, distributions


class TestDependencyGraph:
    """The graph build_dependency_graph returns, and what it answers."""

    def test_is_frozen(self):
        dependency_graph, _, _ = _chain_graph()
        with pytest.raises(dataclasses.FrozenInstanceError):
            dependency_graph.order = ()  # type: ignore[misc]

    def test_order_is_topological(self):
        dependency_graph, _, _ = _chain_graph()
        graph = dependency_graph.graph
        position = {
            graph[idx]["name"]: i for i, idx in enumerate(dependency_graph.order)
        }
        assert sorted(position) == sorted(graph.node_names)
        assert position["mu"] < position["f"] < position["main"]
        assert position["nu"] < position["aux"]

    def test_self_reference_fails_the_build(self):
        with pytest.raises(
            ValueError,
            match=r"Circular dependency detected in graph: 'f' depends on 'f'$",
        ):
            build_dependency_graph([GenericFunction(name="f", expression="f + 1")], [])

    def test_entity(self):
        dependency_graph, functions, distributions = _chain_graph()
        assert dependency_graph.entity("f") is functions[0]
        assert dependency_graph.entity("aux") is distributions[1]
        assert dependency_graph.entity("mu") is None
        assert list(dependency_graph.entities) == ["f", "main", "aux"]

    def test_contains(self):
        dependency_graph, _, _ = _chain_graph()
        assert "mu" in dependency_graph
        assert "nope" not in dependency_graph

    def test_parameters_of(self):
        dependency_graph, _, _ = _chain_graph()
        assert dependency_graph.parameters_of(["main"]) == {"mu", "x"}
        assert dependency_graph.parameters_of(["main", "aux"]) == {
            "mu",
            "x",
            "nu",
            "s",
            "y",
        }

    def test_pruned_keeps_the_closure_and_leaves_the_graph(self):
        dependency_graph, _, _ = _chain_graph()
        graph = dependency_graph.graph
        nodes, edges = len(graph), graph.graph.num_edges()

        pruned = dependency_graph.pruned(["main"])

        assert set(pruned.node_names) == {
            "mu",
            "f",
            "x",
            "main",
            "constant_main_sigma",
        }
        assert pruned.predecessors("f") == ["mu"]
        assert pruned.ancestors("main") == {"mu", "f", "x", "constant_main_sigma"}
        # Changing the copy leaves the graph as it is.
        pruned.add_named_node("extra", {"name": "extra", "type": "family"})
        pruned.add_named_edge("extra", "main")
        pruned["main"]["type"] = "changed"
        assert (len(graph), graph.graph.num_edges()) == (nodes, edges)
        assert graph["main"]["type"] == "distribution"

    def test_pruned_keeps_the_relative_node_order(self):
        dependency_graph, _, _ = _chain_graph()
        full = dependency_graph.graph.node_names
        pruned = dependency_graph.pruned(["aux"]).node_names
        assert pruned == [name for name in full if name in set(pruned)]

    def test_pruned_without_roots_copies_every_node(self):
        dependency_graph, _, _ = _chain_graph()
        graph = dependency_graph.graph
        nodes, edges = len(graph), graph.graph.num_edges()

        copy = dependency_graph.pruned()

        assert copy.node_names == graph.node_names
        assert copy.graph.num_edges() == edges
        copy.add_named_node("extra", {"name": "extra", "type": "family"})
        copy["mu"]["type"] = "changed"
        assert (len(graph), graph.graph.num_edges()) == (nodes, edges)
        assert graph["mu"]["type"] == "parameter"

    def test_parameter_points_add_no_nodes(self):
        """The graph is that of the entities alone: no parameter point enters it."""
        dependency_graph, _, _ = _chain_graph()
        assert {
            name
            for name in dependency_graph.graph.node_names
            if dependency_graph.graph[name]["type"] == "parameter"
        } == {"mu", "x", "nu", "s", "y"}

    def test_check_parameter_points_accepts_unreferenced_entries(self):
        dependency_graph, _, _ = _chain_graph()
        parameterset = ParameterSet(
            name="p",
            parameters=[
                ParameterPoint(name="mu", value=1.0),
                ParameterPoint(name="unused", value=2.0),
            ],
        )
        dependency_graph.check_parameter_points(parameterset)
        assert "unused" not in dependency_graph

    @pytest.mark.parametrize(
        ("name", "kind"),
        [
            ("f", "function"),
            ("main", "distribution"),
            ("constant_main_sigma", "constant"),
        ],
    )
    def test_check_parameter_points_rejects_an_entity_name(self, name, kind):
        dependency_graph, _, _ = _chain_graph()
        parameterset = ParameterSet(
            name="p", parameters=[ParameterPoint(name=name, value=1.0)]
        )
        with pytest.raises(
            DuplicateEntityError,
            match=rf"'{name}': defined as both a parameter and a {kind}",
        ):
            dependency_graph.check_parameter_points(parameterset)

    def test_node_and_edge_order_do_not_depend_on_string_hashing(self):
        """An entity's references enter the graph in sorted order.

        ``parameters`` is a set, whose order changes with PYTHONHASHSEED;
        the order of the nodes and edges sets the build order of a model,
        and so the order of ``Model.parameters``.
        """
        dependency_graph = build_dependency_graph(
            [], [GaussianDist(name="g", x="x", mean="mu", sigma="sigma")]
        )
        graph = dependency_graph.graph
        assert graph.node_names == ["mu", "sigma", "x", "g"]
        assert sorted(graph.predecessors("g")) == ["mu", "sigma", "x"]
        assert [graph[idx]["name"] for idx in dependency_graph.order] == [
            "x",
            "sigma",
            "mu",
            "g",
        ]

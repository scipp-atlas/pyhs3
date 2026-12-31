"""
Context class for HS3 parameter resolution.

Provides a dictionary-like interface that can handle both single parameter names
and lists of parameter names for accessing PyTensor variables.
"""

from __future__ import annotations

from collections.abc import ItemsView, KeysView, Mapping, ValuesView
from types import MappingProxyType
from typing import cast

import pytensor.tensor as pt

from pyhs3.typing.aliases import TensorVar


class Context:
    """
    Context for parameter resolution in HS3 expressions.

    Provides access to both user-provided parameters and model-computed values
    (such as auxiliary parameters used by constraints). Distinguishes between
    parameters and computed values while providing a unified access interface.
    """

    def __init__(
        self,
        parameters: Mapping[str, TensorVar],
        auxiliaries: Mapping[str, TensorVar] | None = None,
        observables: Mapping[str, tuple[TensorVar, TensorVar]] | None = None,
        views: Mapping[str, TensorVar] | None = None,
        normalization_ranges: Mapping[str, tuple[TensorVar, TensorVar]] | None = None,
    ) -> None:
        """
        Initialize context with parameter data.

        Args:
            parameters: Dictionary of user-provided parameters (1-D leaves for vectors)
            auxiliaries: Dictionary of model-computed auxiliary values
            observables: Dictionary mapping observable names to (lower, upper) bound tuples
            views: ExpandDims views for broadcasting — observable leaves are (N, 1),
                   non-observable vector overrides are (1, N).  When present, looking up
                   an observable name via ``context[name]`` returns the view so that
                   distribution expressions get the right broadcast shape.
                   ``context.parameters[name]`` always returns the raw leaf.
            normalization_ranges: Dictionary mapping variate names that are not
                   observables to the (lower, upper) bounds a distribution with
                   that variate is normalized over (HS3 v0.3 section 2.1); unlike
                   observables, these names are not fed in event by event.

        Raises:
            ValueError: If there's any overlap between parameter and auxiliary names
        """
        self._parameters = dict(parameters)
        self._auxiliaries = dict(auxiliaries) if auxiliaries else {}
        self._observables = dict(observables) if observables else {}
        self._views = dict(views) if views else {}
        self._normalization_ranges = (
            dict(normalization_ranges) if normalization_ranges else {}
        )
        # Log-space tensors of built distributions, keyed like the
        # probability-space values; see add_log_density()/log_density().
        self._log_densities: dict[str, TensorVar] = {}

        # Validate no key duplication between parameters and auxiliaries
        parameter_keys = set(self._parameters.keys())
        auxiliary_keys = set(self._auxiliaries.keys())
        overlap = parameter_keys & auxiliary_keys

        if overlap:
            msg = f"Parameter names cannot overlap between parameters and auxiliaries. Overlapping names: {sorted(overlap)}"
            raise ValueError(msg)

    def __getitem__(self, key: str) -> TensorVar:
        """
        Get parameter value from context.

        Returns the ExpandDims view if one is registered for ``key`` (so that
        distribution expressions receive the correct broadcast shape), otherwise
        falls through to parameters then auxiliaries.

        Args:
            key: Parameter name (str)

        Returns:
            TensorVar: The view (if registered), or the raw parameter/auxiliary value

        Raises:
            KeyError: If parameter is not found in views, parameters, or auxiliaries
        """
        if key in self._views:
            return self._views[key]
        if key in self._parameters:
            return self._parameters[key]
        if key in self._auxiliaries:
            return self._auxiliaries[key]
        msg = f"Parameter '{key}' not found in context"
        raise KeyError(msg)

    def __contains__(self, key: str) -> bool:
        """Check if parameter name exists in context."""
        return key in self._parameters or key in self._auxiliaries

    def add_parameter(self, key: str, value: TensorVar) -> None:
        """Insert a single resolved parameter tensor into the context in place.

        Used by the model builder to grow one long-lived context incrementally
        as nodes are built in topological order, rather than reconstructing a
        fresh context per node.  Preserves the parameter/auxiliary overlap
        invariant enforced in :meth:`__init__`.

        Args:
            key: Parameter name to insert.
            value: Resolved PyTensor variable for the parameter.

        Raises:
            ValueError: If ``key`` already exists among the auxiliaries.
        """
        if key in self._auxiliaries:
            msg = (
                "Parameter names cannot overlap between parameters and "
                f"auxiliaries. Overlapping names: ['{key}']"
            )
            raise ValueError(msg)
        self._parameters[key] = value

    def add_view(self, key: str, view: TensorVar) -> None:
        """Register a broadcasting view for ``key`` on this context in place.

        Mirrors the ``views`` argument of :meth:`__init__` but lets the model
        builder add the ExpandDims view of a vector parameter at the moment that
        parameter node is built, so subsequent nodes see the correct broadcast
        shape via ``context[key]``.

        Args:
            key: Parameter name the view belongs to.
            view: ExpandDims view tensor (observable leaves are (N, 1),
                non-observable vector overrides are (1, N)).
        """
        self._views[key] = view

    def add_log_density(self, key: str, log_value: TensorVar) -> None:
        """Register the log-space tensor of the distribution or function ``key`` in place.

        The model builder records each built distribution's log-space
        expression here alongside its probability-space value
        (``context[key]``, which is ``pt.exp`` of it), so that composite
        distributions can combine their components in log space via
        :meth:`log_density`.  It records a function's
        :meth:`~pyhs3.functions.Function.log_density_expression` the same
        way, for a function that stands in for a density.

        Args:
            key: Distribution or function name.
            log_value: Log-space tensor of that entity, with the same
                shape as ``context[key]``.
        """
        self._log_densities[key] = log_value

    def log_density(self, key: str) -> TensorVar:
        """Log-space tensor of the distribution or function ``key``.

        Returns the tensor registered with :meth:`add_log_density`.  A name
        without one (e.g. a context assembled by hand rather than by the
        model builder) gives ``pt.log(context[key])``, which is the same
        value wherever ``context[key]`` does not underflow to 0.0.

        Args:
            key: Distribution or function name.

        Returns:
            TensorVar: The log-space tensor.

        Raises:
            KeyError: If ``key`` is neither registered nor in the context.
        """
        if key in self._log_densities:
            return self._log_densities[key]
        return cast(TensorVar, pt.log(self[key]))

    @property
    def parameters(self) -> Mapping[str, TensorVar]:
        """Get read-only view of parameters."""
        # A view rather than a copy: the model builder grows this store with
        # every built node and reads it several times per distribution.
        return MappingProxyType(self._parameters)

    @property
    def auxiliaries(self) -> dict[str, TensorVar]:
        """Get read-only view of auxiliaries."""
        return self._auxiliaries.copy()

    @property
    def observables(self) -> Mapping[str, tuple[TensorVar, TensorVar]]:
        """Observable names mapped to (lower, upper) bound PyTensor expressions."""
        return MappingProxyType(self._observables)

    @property
    def normalization_ranges(self) -> Mapping[str, tuple[TensorVar, TensorVar]]:
        """Variate names that are not observables mapped to (lower, upper) normalization bounds."""
        return MappingProxyType(self._normalization_ranges)

    def keys(self) -> KeysView[str]:
        """Get all parameter names (both parameters and auxiliaries)."""
        # Create a view of combined keys
        combined = {**self._parameters, **self._auxiliaries}
        return combined.keys()

    def values(self) -> ValuesView[TensorVar]:
        """Get all parameter values (both parameters and auxiliaries)."""
        # Create a view of combined values
        combined = {**self._parameters, **self._auxiliaries}
        return combined.values()

    def items(self) -> ItemsView[str, TensorVar]:
        """Get all parameter name-value pairs (both parameters and auxiliaries)."""
        # Create a view of combined items
        combined = {**self._parameters, **self._auxiliaries}
        return combined.items()

    def copy(self) -> Context:
        """Create a copy of this context."""
        copied = Context(
            parameters=self._parameters.copy(),
            auxiliaries=self._auxiliaries.copy(),
            observables=self._observables.copy(),
            views=self._views.copy(),
            normalization_ranges=self._normalization_ranges.copy(),
        )
        for key, log_value in self._log_densities.items():
            copied.add_log_density(key, log_value)
        return copied

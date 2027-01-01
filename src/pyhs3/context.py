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

    Maps parameter names to the PyTensor variables a model builds, together
    with the observables, broadcasting views and normalization ranges that
    distribution expressions read.
    """

    def __init__(
        self,
        parameters: Mapping[str, TensorVar],
        observables: Mapping[str, tuple[TensorVar, TensorVar]] | None = None,
        views: Mapping[str, TensorVar] | None = None,
        normalization_ranges: Mapping[str, tuple[TensorVar, TensorVar]] | None = None,
    ) -> None:
        """
        Initialize context with parameter data.

        Args:
            parameters: Dictionary of user-provided parameters (1-D leaves for vectors)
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
        """
        self._parameters = dict(parameters)
        self._observables = dict(observables) if observables else {}
        self._views = dict(views) if views else {}
        self._normalization_ranges = (
            dict(normalization_ranges) if normalization_ranges else {}
        )
        # Log-space tensors of built distributions, keyed like the
        # probability-space values; see add_log_density()/log_density().
        self._log_densities: dict[str, TensorVar] = {}

    def __getitem__(self, key: str) -> TensorVar:
        """
        Get parameter value from context.

        Returns the ExpandDims view if one is registered for ``key`` (so that
        distribution expressions receive the correct broadcast shape), otherwise
        falls through to parameters.

        Args:
            key: Parameter name (str)

        Returns:
            TensorVar: The view (if registered), or the raw parameter value

        Raises:
            KeyError: If parameter is not found in views or parameters
        """
        if key in self._views:
            return self._views[key]
        if key in self._parameters:
            return self._parameters[key]
        msg = f"Parameter '{key}' not found in context"
        raise KeyError(msg)

    def __contains__(self, key: str) -> bool:
        """Check if parameter name exists in context."""
        return key in self._parameters

    def add_parameter(self, key: str, value: TensorVar) -> None:
        """Insert a single resolved parameter tensor into the context in place.

        Used by the model builder to grow one long-lived context incrementally
        as nodes are built in topological order, rather than reconstructing a
        fresh context per node.

        Args:
            key: Parameter name to insert.
            value: Resolved PyTensor variable for the parameter.
        """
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
    def observables(self) -> Mapping[str, tuple[TensorVar, TensorVar]]:
        """Observable names mapped to (lower, upper) bound PyTensor expressions."""
        return MappingProxyType(self._observables)

    @property
    def normalization_ranges(self) -> Mapping[str, tuple[TensorVar, TensorVar]]:
        """Variate names that are not observables mapped to (lower, upper) normalization bounds."""
        return MappingProxyType(self._normalization_ranges)

    def range_of(self, name: str) -> tuple[TensorVar, TensorVar] | None:
        """``(lower, upper)`` range of ``name``: its data axis, else its analysis domain axis.

        A data axis (:attr:`observables`) takes precedence over the range the
        analysis domains give (:attr:`normalization_ranges`), as in HS3 v0.3
        section 2.1, "Normalization range"
        (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1_distributions.md).

        Args:
            name: Name of the variable.

        Returns:
            The bounds, or ``None`` if ``name`` has neither.
        """
        bounds = self._observables.get(name)
        if bounds is None:
            bounds = self._normalization_ranges.get(name)
        return bounds

    def keys(self) -> KeysView[str]:
        """Get all parameter names."""
        return self._parameters.keys()

    def values(self) -> ValuesView[TensorVar]:
        """Get all parameter values."""
        return self._parameters.values()

    def items(self) -> ItemsView[str, TensorVar]:
        """Get all parameter name-value pairs."""
        return self._parameters.items()

    def copy(self) -> Context:
        """Create a copy of this context."""
        copied = Context(
            parameters=self._parameters.copy(),
            observables=self._observables.copy(),
            views=self._views.copy(),
            normalization_ranges=self._normalization_ranges.copy(),
        )
        for key, log_value in self._log_densities.items():
            copied.add_log_density(key, log_value)
        return copied

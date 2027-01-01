"""
Parameter context of a model.

A :class:`ParameterContext` is everything a :class:`~pyhs3.Model` needs to know
about its parameters, derived from one analysis (or from an explicit parameter
set and domain): the referenced parameter point (starting values and which
parameters are ``const``), the domain bounds, and the parameters of interest.
Build one with :meth:`pyhs3.Workspace.parameter_context`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cached_property
from typing import TypeVar

from pyhs3.axes import Axis, CategoricalAxis, FixedAxis
from pyhs3.domains import Domain, ProductDomain
from pyhs3.parameter_points import ParameterSet

AxisT = TypeVar("AxisT", bound=Axis)


@dataclass(frozen=True)
class ParameterContext:
    """Resolved parameter context: starting values, ``const`` set, bounds and POIs.

    The context is fixed when a model is built: ``const`` parameters become
    graph constants, every other parameter a graph input.  A parameter with
    a fixed axis (``{"name": ..., "value": ...}``) in the domain is ``const``
    at that value, whether or not the parameter point lists it; a parameter
    point that gives it a different value is rejected, see
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.5_domains.md.

    Attributes:
        parameter_set: The referenced parameter point (an analysis ``init``
            or an explicit override); gives the starting values and the
            ``const`` flags.
        domain: The domain giving the parameter bounds (for an analysis, its
            domains merged into one).
        parameters_of_interest: Names of the parameters of interest, in the
            order the analysis lists them; empty when there is no analysis or
            it lists none.

    Raises:
        ValueError: If the parameter point assigns a parameter with a fixed
            axis a different value, gives a string value that is not one of
            the ``categories`` of a categorical axis of that name in the
            domain, or gives a number to a parameter with a categorical axis.

    Examples:
        >>> from pyhs3.domains import ProductDomain
        >>> from pyhs3.parameter_points import ParameterPoint, ParameterSet
        >>> context = ParameterContext(
        ...     parameter_set=ParameterSet(
        ...         name="init",
        ...         parameters=[
        ...             ParameterPoint(name="mu", value=1.0),
        ...             ParameterPoint(name="lumi", value=1.0, const=True),
        ...         ],
        ...     ),
        ...     domain=ProductDomain(
        ...         name="dom", axes=[{"name": "mu", "min": 0.0, "max": 5.0}]
        ...     ),
        ...     parameters_of_interest=("mu",),
        ... )
        >>> context.values
        {'mu': 1.0, 'lumi': 1.0}
        >>> sorted(context.const)
        ['lumi']
        >>> context.bounds
        {'mu': (0.0, 5.0)}
    """

    parameter_set: ParameterSet
    domain: Domain = field(default_factory=lambda: ProductDomain(name="default"))
    parameters_of_interest: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        fixed = self.fixed
        categories = self.categories
        for point in self.parameter_set:
            # A categorical parameter takes one of its category names, and only
            # a categorical parameter takes a string.
            if (point.name in categories or isinstance(point.value, str)) and (
                point.value not in categories.get(point.name, [])
            ):
                msg = (
                    f"Parameter point '{self.name}': {point.value!r} for "
                    f"'{point.name}' is not one of the categories "
                    f"{categories.get(point.name, [])} of a categorical axis "
                    f"'{point.name}' in domain '{self.domain.name}'"
                )
                raise ValueError(msg)
            if point.name in fixed and float(point.value) != fixed[point.name]:
                msg = (
                    f"Parameter point '{self.name}' sets '{point.name}' to "
                    f"{point.value}, but '{point.name}' is fixed at "
                    f"{fixed[point.name]} by domain '{self.domain.name}'"
                )
                raise ValueError(msg)

    @property
    def name(self) -> str:
        """Name of the referenced parameter point."""
        return self.parameter_set.name

    @property
    def values(self) -> dict[str, float]:
        """Starting value of every numeric parameter, ``const`` ones and fixed axes included.

        Categorical parameters, whose values are category names, are left out.
        """
        values = {
            point.name: float(point.value)
            for point in self.parameter_set
            if not isinstance(point.value, str)
        }
        values.update(self.fixed)
        return values

    @cached_property
    def const(self) -> frozenset[str]:
        """Names of the parameters that are ``const`` in the parameter point or have a fixed axis."""
        return frozenset(
            point.name for point in self.parameter_set if point.const
        ) | frozenset(self.fixed)

    @cached_property
    def defined(self) -> frozenset[str]:
        """Names the parameter point sets or the domain has an axis for, of any kind."""
        return frozenset(point.name for point in self.parameter_set) | frozenset(
            axis.name for axis in self._domain_axes(Axis)
        )

    def _domain_axes(self, cls: type[AxisT]) -> list[AxisT]:
        """Axes of type ``cls`` of the domain; none if it is not a product domain."""
        if not isinstance(self.domain, ProductDomain):
            return []
        return [axis for axis in self.domain.axes if isinstance(axis, cls)]

    @cached_property
    def fixed(self) -> dict[str, float]:
        """``value`` of every fixed axis of the domain, keyed by parameter name."""
        return {axis.name: axis.value for axis in self._domain_axes(FixedAxis)}

    @cached_property
    def categories(self) -> dict[str, list[str]]:
        """``categories`` of every categorical axis of the domain, keyed by parameter name."""
        return {
            axis.name: axis.categories for axis in self._domain_axes(CategoricalAxis)
        }

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        """``(lower, upper)`` of every continuous axis of the domain; ``-inf``/``inf`` for an open side.

        Fixed and categorical axes have no bounds and are left out.
        """
        if not isinstance(self.domain, ProductDomain):
            return {}
        return self.domain.bounds

    def warn_outside_domain(
        self, name: str, value: float, held: str, *, stacklevel: int = 1
    ) -> None:
        """Warn if a parameter baked in at ``value`` lies outside its domain.

        Args:
            name: The parameter's name.
            value: The value it is baked in at.
            held: How it is baked in, e.g. ``"has const=True with value"``.
            stacklevel: As for :func:`warnings.warn`, counted from the caller
                of this method: ``1`` attributes the warning to the caller.
        """
        lower, upper = self.domain.get(name, (None, None))
        if (lower is not None and value < lower) or (
            upper is not None and value > upper
        ):
            warnings.warn(
                f"Parameter '{name}' {held}"
                f" {value} outside domain [{lower}, {upper}];"
                f" using the specified value as-is.",
                stacklevel=stacklevel + 1,
            )

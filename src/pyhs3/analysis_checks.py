"""Checks an analysis must pass before :meth:`pyhs3.Workspace.model` builds its model.

HS3 v0.3 section 2.7
(https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.7_analyses.md)
requires every parameter of an analysis's likelihood to be listed in one of
its domains or be ``const`` in its parameter point; a model also needs a
starting value for every free parameter, and every parameter of interest must
be a parameter of the likelihood.  Each check takes the likelihood's
parameters from the structural dependency graph, so it fails before any
expression is built.
"""

from __future__ import annotations

from collections.abc import Iterable

from pyhs3.analyses import Analysis
from pyhs3.domains import Domain
from pyhs3.exceptions import (
    MissingInitialValueError,
    UnknownParameterOfInterestError,
    UnlistedParameterError,
    object_label,
)
from pyhs3.likelihoods import Likelihood
from pyhs3.parameter_context import ParameterContext
from pyhs3.parameter_points import ParameterSet


def check_initial_values(
    analysis: Analysis,
    likelihood: Likelihood,
    context: ParameterContext,
    likelihood_parameters: set[str],
    observables: Iterable[str],
) -> None:
    """Require a starting value for every free parameter of an analysis.

    A free parameter is a likelihood parameter that is neither ``const`` in
    ``context`` (``const`` in the referenced parameter point, or given by
    a fixed axis of the domains) nor an observable or observed-data input
    of a binned channel.  ``likelihood_parameters`` are the parameters in
    the dependency closure of ``likelihood``, and ``observables`` its data
    axes.

    Raises:
        MissingInitialValueError: naming the free parameters that
            the parameter point of ``context`` does not set.
    """
    parameterset = context.parameter_set
    free = (
        likelihood_parameters
        - set(observables)
        - set(likelihood.binned_observed_inputs())
        - context.const
    )
    missing = sorted(free - {point.name for point in parameterset})
    if not missing:
        return
    msg = (
        f"{object_label('analyses', analysis.name)}: {len(missing)} free "
        "parameter(s) with no "
        f"starting value in the parameter point '{parameterset.name}': "
        f"{', '.join(missing)}. Every free parameter needs a value in the "
        f"analysis init, or in the parameter point passed as parameter_set=."
    )
    raise MissingInitialValueError(msg, missing)


def check_parameters_of_interest(
    analysis: Analysis,
    likelihood: Likelihood,
    likelihood_parameters: set[str],
) -> None:
    """Require every parameter of interest to be a parameter of the likelihood.

    A ``const`` parameter of interest is accepted.  ``likelihood_parameters``
    are the parameters in the dependency closure of ``likelihood``.

    Raises:
        UnknownParameterOfInterestError: naming the parameters of interest
            that the likelihood does not use.
    """
    unknown = sorted(set(analysis.parameters_of_interest or ()) - likelihood_parameters)
    if not unknown:
        return
    msg = (
        f"{object_label('analyses', analysis.name)}: names parameter(s) of "
        "interest that its "
        f"likelihood '{likelihood.name}' does not use: {', '.join(unknown)}."
    )
    raise UnknownParameterOfInterestError(msg, unknown)


def check_analysis_parameters(
    analysis: Analysis,
    likelihood: Likelihood,
    domain: Domain,
    parameterset: ParameterSet,
    likelihood_parameters: set[str],
    observables: Iterable[str],
    parameter_points: Iterable[ParameterSet],
) -> None:
    """Enforce HS3 section 2.7 for an analysis before building its model.

    Every parameter of the likelihood's distributions must be listed in one of
    the analysis domains or be ``const`` in the referenced parameter point
    (``parameterset``: the analysis ``init``, or the caller's override).
    Observables and the observed-data inputs of binned channels are data, not
    parameters. ``likelihood_parameters`` are the parameters in the dependency
    closure of ``likelihood``, from the structural dependency graph only, so
    the check fails before any expression is built; ``observables`` are the
    likelihood's data axes, and ``parameter_points`` the workspace's parameter
    points, among which the error suggests those that would pass.

    Raises:
        UnlistedParameterError: naming the offending parameters, and any
            parameter points in which every parameter outside the domains
            and data is ``const``.
    """
    # Parameters the domains and data do not account for: each must be const
    # in the referenced parameter point.
    unlisted = (
        likelihood_parameters
        - {axis.name for axis in getattr(domain, "axes", [])}
        - set(observables)
        - set(likelihood.binned_observed_inputs())
    )
    offending = sorted(unlisted - {point.name for point in parameterset if point.const})
    if not offending:
        return

    shown = ", ".join(offending[:5])
    if len(offending) > 5:
        shown += f", ... ({len(offending) - 5} more)"
    referenced = (
        f"the referenced parameter point '{parameterset.name}'"
        if parameterset.parameters
        else "a referenced parameter point (the analysis has no init)"
    )
    msg = (
        f"{object_label('analyses', analysis.name)}: violates HS3 section 2.7: "
        "every parameter of "
        f"the likelihood must be listed in one of the analysis domains or be const "
        f"in the referenced parameter point. {len(offending)} parameter(s) are "
        f"neither in the domains nor const in {referenced}: {shown}."
    )
    # A selected parameter set replaces init entirely, so a suggestion must hold
    # every unlisted parameter const, not only the ones init leaves free.
    candidates = [
        pset.name
        for pset in parameter_points
        if {point.name for point in pset if point.const}.issuperset(unlisted)
    ]
    if candidates:
        options = " or ".join(f"parameter_set='{name}'" for name in candidates)
        msg += (
            f" Every parameter outside the domains is const in "
            f"{', '.join(repr(c) for c in candidates)}: "
            f"pass ws.model({analysis.name!r}, {options}) to use it."
        )
    raise UnlistedParameterError(msg, offending, candidates)

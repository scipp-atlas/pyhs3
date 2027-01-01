"""
Expected and toy data of a :class:`~pyhs3.Model`.

The work of :meth:`pyhs3.Model.expected_data` and
:meth:`pyhs3.Model.sample_data`, which document the results.  Each compiles
its outputs as one function of the free parameters on the model's first
call; the model keeps the compiled function and passes it back on later
calls.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from pytensor.compile.maker import function
from pytensor.graph.traversal import explicit_graph_inputs

from pyhs3.context import Context
from pyhs3.distributions import BinCountsDistribution, Distributions
from pyhs3.exceptions import object_label
from pyhs3.typing.aliases import TensorVar

if TYPE_CHECKING:
    from pyhs3.model.log_prob import AuxdataTerm

# A function compiled by compile_parameter_function, with the names of its
# inputs in positional order.
ParameterFunction = tuple[Callable[..., list[npt.NDArray[np.float64]]], list[str]]

# A ParameterFunction for the expected bin rates, with the names of its
# outputs' channels in output order.
ExpectedDataFunction = tuple[
    Callable[..., list[npt.NDArray[np.float64]]], list[str], list[str]
]


def expected_bin_rates(
    distributions: Distributions,
    hfdc_expected_rates: Mapping[str, TensorVar],
    log_distributions: Mapping[str, TensorVar],
    context: Context,
) -> dict[str, TensorVar]:
    """Expected Poisson mean of every bin of each binned channel built in the model.

    Keyed by distribution name in the order of the workspace's
    distributions (the build order is the dependency graph's); each
    entry has shape ``(B,)``.  A HistFactory channel's rates are recorded
    when it is built (``hfdc_expected_rates``); a bin-count distribution's
    are built here, in ``context``, the context the graph was built in.
    """
    rates: dict[str, TensorVar] = {}
    for dist in distributions:
        if dist.name in hfdc_expected_rates:
            rates[dist.name] = hfdc_expected_rates[dist.name]
        elif isinstance(dist, BinCountsDistribution) and dist.name in log_distributions:
            counts = dist.expected_counts(context)
            # (B,), or (B, 1) for a density on an observable's (N, 1)
            # view; reshaping to (B,) fails at evaluation for parameters
            # batched over M > 1 points, which expected_data does not take.
            rates[dist.name] = cast(TensorVar, counts.reshape((counts.shape[0],)))
    return rates


def compile_parameter_function(
    outputs: Sequence[TensorVar], name: str, mode: str
) -> ParameterFunction:
    """Compile ``outputs`` as a function of the free parameters they depend on.

    Returns the function and the names of its inputs in positional
    order.  Every ``const`` parameter is baked in.
    """
    inputs = [var for var in explicit_graph_inputs(outputs) if var.name is not None]
    compiled = function(
        inputs=inputs,
        outputs=list(outputs),
        mode=mode,
        on_unused_input="ignore",
        name=name,
    )
    return (
        cast(Callable[..., list[npt.NDArray[np.float64]]], compiled),
        [cast(str, var.name) for var in inputs],
    )


def call_parameter_function(
    compiled_function: Callable[..., list[npt.NDArray[np.float64]]],
    names: Sequence[str],
    parametervalues: Mapping[str, float | npt.NDArray[np.float64]],
) -> list[npt.NDArray[np.float64]]:
    """Evaluate a function of :func:`compile_parameter_function` at a parameter point."""
    if missing := sorted(set(names) - parametervalues.keys()):
        msg = f"No value for free parameter(s): {', '.join(missing)}."
        raise ValueError(msg)
    return compiled_function(
        *[np.asarray(parametervalues[name], dtype=np.float64) for name in names]
    )


def compile_expected_data(
    distributions: Distributions,
    hfdc_expected_rates: Mapping[str, TensorVar],
    log_distributions: Mapping[str, TensorVar],
    context: Context,
    mode: str,
) -> ExpectedDataFunction:
    """Compile the :func:`expected_bin_rates` of every binned channel as one function.

    Raises:
        ValueError: If the model has no HistFactory channel or bin-count
            distribution.
    """
    rates = expected_bin_rates(
        distributions, hfdc_expected_rates, log_distributions, context
    )
    if not rates:
        msg = (
            "The model has no HistFactory channel or bin-count "
            "distribution; expected data is defined only for the bins "
            "of those channels."
        )
        raise ValueError(msg)
    return (
        *compile_parameter_function(list(rates.values()), "expected_data", mode),
        list(rates),
    )


def expected_data(
    expected_data_function: ExpectedDataFunction,
    parametervalues: Mapping[str, float | npt.NDArray[np.float64]],
) -> dict[str, npt.NDArray[np.float64]]:
    """Evaluate a function of :func:`compile_expected_data`, keyed by channel."""
    compiled_function, names, channels = expected_data_function
    values = call_parameter_function(compiled_function, names, parametervalues)
    return dict(zip(channels, values, strict=True))


def poisson_toys(
    expected: Mapping[str, npt.NDArray[np.float64]],
    n: int,
    rng: np.random.Generator,
) -> dict[str, npt.NDArray[np.float64]]:
    """Draw ``n`` Poisson toys of each channel's ``(B,)`` expected bin counts.

    Returns, keyed like ``expected``, float64 arrays of shape ``(n, B)``.

    Raises:
        ValueError: If an expected bin count is negative or NaN.
    """
    toys = {}
    for name, rates in expected.items():
        # NaN >= 0 is False, so this rejects NaN as well as negative means.
        if not np.all(rates >= 0):
            msg = (
                f"{object_label('distributions', name)}: has expected bin counts "
                f"{rates}; a "
                "Poisson mean must be non-negative and not NaN."
            )
            raise ValueError(msg)
        # rates has shape (B,); size (n, B) draws each row around it.
        toys[name] = rng.poisson(rates, size=(n, rates.shape[0])).astype(np.float64)
    return toys


def sampling_layout(
    auxdata_terms: Mapping[str, AuxdataTerm],
) -> dict[str, dict[str, TensorVar]]:
    """One dict of symbolic sampling parameters per term of ``auxdata_terms``.

    Its tensors, flattened in order, are the outputs of the function
    :func:`compile_auxdata_parameters` compiles.
    """
    return {
        name: term.distribution.sampling_parameters(term.context, term.field_name)
        for name, term in auxdata_terms.items()
    }


def compile_auxdata_parameters(
    auxdata_terms: Mapping[str, AuxdataTerm],
    unsampleable_auxdata_terms: Mapping[str, str],
    mode: str,
) -> ParameterFunction:
    """Compile one function of the sampling parameters of ``auxdata_terms``.

    Raises:
        NotImplementedError: If ``unsampleable_auxdata_terms`` is not empty.
    """
    if unsampleable_auxdata_terms:
        terms = ", ".join(
            f"'{name}' ({kind})" for name, kind in unsampleable_auxdata_terms.items()
        )
        msg = (
            f"Cannot draw the auxiliary data of the constraint term(s) {terms}: "
            "pyhs3 draws only a Gaussian, Poisson or log-normal term whose "
            "global observable is a constant held by no other term. Use "
            "include_auxdata=False for toys conditional on the observed "
            "auxiliary data."
        )
        raise NotImplementedError(msg)
    outputs = [
        tensor
        for parameters in sampling_layout(auxdata_terms).values()
        for tensor in parameters.values()
    ]
    return compile_parameter_function(outputs, "auxdata_parameters", mode)


def sample_auxdata(
    auxdata_terms: Mapping[str, AuxdataTerm],
    parameters_function: ParameterFunction,
    n: int,
    rng: np.random.Generator,
    parametervalues: Mapping[str, float | npt.NDArray[np.float64]],
) -> dict[str, npt.NDArray[np.float64]]:
    """Draw ``n`` values of the global observable of each term of ``auxdata_terms``.

    Each is drawn from its constraint distribution, whose parameters
    are evaluated at ``parametervalues`` by ``parameters_function``, from
    :func:`compile_auxdata_parameters`.  Returns draws of shape ``(n,)``
    or ``(n, B')``.

    Raises:
        ValueError: If a constraint distribution's parameters are not
            finite or outside its domain.
    """
    layout = sampling_layout(auxdata_terms)
    values = iter(call_parameter_function(*parameters_function, parametervalues))
    toys = {}
    for name, parameters in layout.items():
        term = auxdata_terms[name]
        evaluated = {key: np.asarray(next(values)) for key in parameters}
        try:
            if not all(np.all(np.isfinite(v)) for v in evaluated.values()):
                msg = f"parameters {evaluated} are not all finite"
                raise ValueError(msg)
            # Shape (n,) for a scalar observable, (n, B') per bin.
            toys[name] = term.distribution.sample(
                rng, evaluated, (n, *np.shape(term.observable.data))
            )
        except ValueError as err:
            msg = f"Cannot draw the auxiliary data of '{name}': {err}"
            raise ValueError(msg) from err
    return toys

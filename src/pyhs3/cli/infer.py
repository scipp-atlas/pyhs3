"""Inference-level pyhs3 CLI commands: ``nll``.

Builds a computation graph from the workspace and evaluates the negative
log-likelihood at a chosen point in parameter space.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from pytensor.compile.maker import function
from pytensor.graph.traversal import explicit_graph_inputs
from rich.console import Console
from rich.markup import escape

from pyhs3.analyses import Analysis
from pyhs3.cli._shared import load_workspace, parse_param
from pyhs3.exceptions import MissingInitialValueError, UnlistedParameterError
from pyhs3.likelihoods import Likelihood
from pyhs3.model import Model
from pyhs3.workspace import Workspace

_err_console = Console(stderr=True)


def _select_target(ws: Workspace, name: str | None) -> Analysis | Likelihood:
    """Choose the analysis or likelihood to evaluate.

    With *name*, look it up in analyses first, then likelihoods. Without a
    name, use the sole analysis if there is exactly one, else the sole
    likelihood; ambiguity (more than one, none) is an error the caller must
    resolve with ``--analysis``.
    """
    if name is not None:
        if ws.analyses and name in ws.analyses:
            return ws.analyses[name]
        if ws.likelihoods and name in ws.likelihoods:
            return ws.likelihoods[name]
        msg = f"no analysis or likelihood named {name!r} in the workspace"
        raise typer.BadParameter(msg)

    if ws.analyses and len(ws.analyses) == 1:
        return ws.analyses[0]
    if ws.analyses and len(ws.analyses) > 1:
        names = ", ".join(a.name for a in ws.analyses)
        msg = f"workspace has multiple analyses ({names}); choose one with --analysis"
        raise typer.BadParameter(msg)
    if ws.likelihoods and len(ws.likelihoods) == 1:
        return ws.likelihoods[0]
    if ws.likelihoods and len(ws.likelihoods) > 1:
        names = ", ".join(lk.name for lk in ws.likelihoods)
        msg = (
            f"workspace has multiple likelihoods ({names}); choose one with --analysis"
        )
        raise typer.BadParameter(msg)

    msg = "workspace has no analyses or likelihoods to evaluate"
    raise typer.BadParameter(msg)


def _check_parameter_set(ws: Workspace, name: str | None) -> None:
    """Reject a ``--parameter-set`` name that the workspace does not define."""
    if name is None:
        return
    available = [pset.name for pset in ws.parameter_points or []]
    if name not in available:
        listed = ", ".join(available) if available else "none"
        msg = f"no parameter set named {name!r} in the workspace (available: {listed})"
        raise typer.BadParameter(msg)


def _build_model(
    ws: Workspace, target: Analysis | Likelihood, parameter_set: str | None
) -> Model:
    """Build the model for *target*, turning an HS3 section 2.7 or missing-start violation into a CLI error.

    The library error suggests ``ws.model(..., parameter_set=...)``; from the
    command line the same fix is ``--parameter-set``, so that is appended.
    """
    try:
        if isinstance(target, Analysis):
            return ws.model(target.name, parameter_set=parameter_set, progress=False)
        return ws.model(
            likelihood=target.name, parameter_set=parameter_set, progress=False
        )
    except UnlistedParameterError as exc:
        msg = str(exc)
        if exc.const_parameter_sets:
            options = " or ".join(
                f"--parameter-set {name}" for name in exc.const_parameter_sets
            )
            msg += f" From the command line: {options}."
        raise typer.BadParameter(msg) from exc
    except MissingInitialValueError as exc:
        msg = f"{exc} From the command line: --parameter-set NAME."
        raise typer.BadParameter(msg) from exc


def _compute_nll(
    ws: Workspace,
    target: Analysis | Likelihood,
    overrides: dict[str, float],
    parameter_set: str | None = None,
) -> float:
    """Compile the joint log-prob and evaluate ``NLL = -2 * log_prob``.

    Parameter values are layered, later layers winning: the workspace's own
    ``parameter_points`` (a convenience base for targets that select no
    parameter set, such as a likelihood or distribution name; an analysis must
    give every free parameter a value in its ``init`` or via ``--parameter-set``),
    then the model's free (non-const) parameter values,
    then the caller's *overrides*. Observable data is taken from the likelihood
    the model was built from, and always wins over an override of the same
    name: ``--param`` overrides a free parameter, never the observed data.
    """
    model = _build_model(ws, target, parameter_set)
    log_prob = model.log_prob
    data = model.data

    # Free symbolic inputs: observable data arrays plus the non-const parameters.
    inputs_map = {
        var.name: var
        for var in explicit_graph_inputs([log_prob])
        if var.name is not None
    }

    # Base layer: every value declared in the workspace's parameter_points.
    # A model built from a likelihood or distribution name may have no
    # parameter set, so this base makes it evaluable from the workspace's
    # nominal values (an analysis must set every free parameter). When
    # multiple sets declare the same name, the last one seen wins; the model's
    # own set (applied next) takes precedence for names it defines.
    params: dict[str, float] = {}
    for pset in ws.parameter_points or []:
        for point in pset:
            # A string is a category name of a categorical parameter, not a number.
            if not isinstance(point.value, str):
                params[point.name] = float(point.value)
    params.update(model.free_params)

    for name, value in overrides.items():
        if name in data:
            _err_console.print(
                f"[yellow]warning:[/yellow] --param {escape(repr(name))} names observable data, not a free parameter; ignoring"
            )
            continue
        if name not in inputs_map:
            _err_console.print(
                f"[yellow]warning:[/yellow] --param {escape(repr(name))} is not a free parameter of this model; ignoring"
            )
            continue
        params[name] = value

    call_kwargs: dict[str, Any] = {
        **{name: value for name, value in params.items() if name in inputs_map},
        **data,
    }
    missing = [name for name in inputs_map if name not in call_kwargs]
    if missing:
        msg = "no value available for model input(s): " + ", ".join(sorted(missing))
        raise typer.BadParameter(msg)

    fn = function(list(inputs_map.values()), log_prob)
    # log_prob is 0-d here: the CLI binds every parameter to a scalar.
    log_prob_value = float(fn(**call_kwargs).item())
    return -2.0 * log_prob_value


def nll(
    workspace: Annotated[
        str | None,
        typer.Argument(
            metavar="WORKSPACE",
            help="Path to an HS3 workspace JSON file. Use '-' or omit to read from stdin.",
        ),
    ] = None,
    param: Annotated[
        list[str] | None,
        typer.Option(
            "--param",
            "-p",
            metavar="NAME=VALUE",
            help="Override a parameter value. Repeatable.",
        ),
    ] = None,
    params_file: Annotated[
        Path | None,
        typer.Option(
            "--params-file",
            help="JSON file mapping parameter names to values.",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    analysis: Annotated[
        str | None,
        typer.Option(
            "--analysis",
            help="Name of the analysis (or likelihood) to evaluate. Defaults to the sole one.",
        ),
    ] = None,
    parameter_set: Annotated[
        str | None,
        typer.Option(
            "--parameter-set",
            help="Parameter set whose values and const flags to use, instead of the analysis init.",
        ),
    ] = None,
) -> None:
    """Compute the negative log-likelihood at a point in parameter space.

    The printed value is ``-2 * log_prob`` -- twice the negated joint
    log-probability -- not the plain ``-log_prob`` some other tools
    (including RooFit's own ``createNLL()``) report under the same name.
    Compare against a RooFit/combine-side number with that factor of two in
    mind.

    Parameter values are layered, later layers winning: the workspace's own
    ``parameter_points`` (so an analysis without an ``init`` set is still
    evaluable), then the model's free (non-const) parameter values, then
    ``--params-file``, then repeated ``--param name=value`` (a name given
    both in the file and on the command line takes the command-line value).
    A ``--param`` naming an observable, or naming something that is neither
    an observable nor a free parameter of the model (a typo, for example),
    is rejected with a warning and ignored -- it can never override the
    workspace's actual observed data -- and the command still exits 0. A
    free parameter with no value available anywhere in this layering raises
    a fatal error naming it, exiting non-zero.

    ``--analysis`` accepts either an analysis name or a likelihood name
    directly. With neither given, the workspace's sole analysis is used, or,
    absent any analyses, its sole likelihood; having more than one of either
    without ``--analysis`` is a fatal error.

    ``--parameter-set`` builds the model with the named parameter set in place
    of the analysis ``init``: its values seed the free parameters and its
    ``const`` flags hold parameters constant. HS3 requires every likelihood
    parameter of an analysis to be in one of its domains or const in that set;
    ROOT exports, which give their analyses no ``init``, usually need this
    option, and the error for a violating analysis names the sets that work.
    """
    overrides: dict[str, float] = {}
    if params_file is not None:
        raw = json.loads(params_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"--params-file {params_file} must contain a JSON object mapping names to values"
            raise typer.BadParameter(msg)
        overrides.update({str(name): float(value) for name, value in raw.items()})
    for item in param or []:
        name, value = parse_param(item)
        overrides[name] = value

    ws = load_workspace(workspace)
    target = _select_target(ws, analysis)
    _check_parameter_set(ws, parameter_set)
    value = _compute_nll(ws, target, overrides, parameter_set)
    typer.echo(f"{value!r}")

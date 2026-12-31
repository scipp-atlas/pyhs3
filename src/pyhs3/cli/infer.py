"""Inference-level pyhs3 CLI commands: ``nll``.

Builds a computation graph from the workspace and evaluates the negative
log-likelihood at a chosen point in parameter space.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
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
    """Evaluate ``NLL = -2 * log_prob`` with :meth:`~pyhs3.Model.compile_nll`.

    Parameter values come from the parameter set the model is built with
    (*parameter_set*, else the analysis's ``init``, else for a likelihood
    the workspace's first parameter point), then the caller's *overrides*.
    No other parameter point of the workspace gives values. Observable data is taken
    from the likelihood the model was built from, and always wins over an
    override of the same name: ``--param`` overrides a free parameter, never
    the observed data.
    """
    model = _build_model(ws, target, parameter_set)
    data = model.data

    # Free symbolic inputs: observable data arrays plus the non-const parameters.
    inputs = {
        var.name
        for var in explicit_graph_inputs([model.log_prob])
        if var.name is not None
    }

    params = dict(model.free_params)
    for name, value in overrides.items():
        if name in data:
            _err_console.print(
                f"[yellow]warning:[/yellow] --param {escape(repr(name))} names observable data, not a free parameter; ignoring"
            )
            continue
        if name not in inputs:
            _err_console.print(
                f"[yellow]warning:[/yellow] --param {escape(repr(name))} is not a free parameter of this model; ignoring"
            )
            continue
        params[name] = value

    missing = sorted(inputs - data.keys() - params.keys())
    if missing:
        available = ", ".join(pset.name for pset in ws.parameter_points or []) or "none"
        msg = (
            f"no value for free parameter(s): {', '.join(missing)}. Give the "
            f"model a parameter set with --parameter-set NAME (available: "
            f"{available}), or set each with --param NAME=VALUE."
        )
        raise typer.BadParameter(msg)

    # compile_nll starts from the parameter set's values, so a free parameter
    # only an override gives a value is held at that value instead.
    fixed = {
        name: value
        for name, value in params.items()
        if name in inputs and name not in model.free_params
    }
    compiled = model.compile_nll(gradient=False, fixed=fixed)
    # One entry per remaining free parameter, ordered as parameter_names.
    x = np.array([params[name] for name in compiled.parameter_names])
    return 2.0 * compiled.value(x)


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

    Parameter values are layered, later layers winning: the parameter set
    the model is built with (``--parameter-set``, else the analysis ``init``,
    else for a likelihood the workspace's first parameter point), then
    ``--params-file``, then repeated ``--param name=value`` (a name given
    both in the file and on the command line takes the command-line value).
    No other parameter point of the workspace gives values.
    A ``--param`` naming an observable, or naming something that is neither
    an observable nor a free parameter of the model (a typo, for example),
    is rejected with a warning and ignored -- it can never override the
    workspace's actual observed data -- and the command still exits 0. A
    free parameter with no value in this layering raises a fatal error
    naming it and the workspace's parameter sets, exiting non-zero.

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

"""pyhs3 command-line interface.

Wires the individual subcommands into a single Typer application exposed as the
``pyhs3`` console script (see ``[project.scripts]`` in ``pyproject.toml``).
Commands are split by concern, mirroring pyhf's CLI layout: :mod:`pyhs3.cli.spec`
holds spec-level operations (``validate``, ``inspect``), :mod:`pyhs3.cli.infer`
holds inference operations (``nll``), :mod:`pyhs3.cli.graph` and
:mod:`pyhs3.cli.plot` hold the ``graph`` and ``plot`` renderers, and
:mod:`pyhs3.cli.convert` holds the ``convert`` group (``to-hs3``, ``to-pyhf``),
with shared helpers in :mod:`pyhs3.cli._shared`.
"""

from __future__ import annotations

import typer

from pyhs3.cli import convert, graph, infer, plot, spec
from pyhs3.logging import setup

app = typer.Typer(
    name="pyhs3",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="markdown",
)


@app.callback()
def main() -> None:
    """Command-line tools for HS3 workspaces: validate, inspect, evaluate the NLL, graph, plot, and convert."""
    # The command-line tool is an application, so it shows pyhs3's log
    # records on the console; importing pyhs3 as a library does not.
    setup()


app.command()(graph.graph)
app.command()(spec.validate)
app.command()(spec.inspect)
app.command()(infer.nll)
app.command()(plot.plot)
app.add_typer(convert.app)


__all__ = ["app"]

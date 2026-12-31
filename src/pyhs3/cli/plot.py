"""Plot pyhs3 CLI command: render a workspace's observed data as a figure.

Follows the same matplotlib idioms already documented in
``docs/howto/plot_histograms.rst``: a ``hist.Hist.plot()`` bar/step histogram for a 1D
:class:`~pyhs3.data.BinnedData` entry, ``pcolormesh`` for a 2D one, and a
binned histogram of raw entries (via :meth:`~pyhs3.data.UnbinnedData.to_hist`)
for :class:`~pyhs3.data.UnbinnedData`. Requires the ``plot`` optional extra
(``pip install 'pyhs3[plot]'``), since matplotlib is not a core dependency.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Annotated

import typer

from pyhs3.cli._shared import load_workspace
from pyhs3.data import Data, Datum

#: Output formats matplotlib's ``savefig`` can write directly.
_SUPPORTED_FORMATS = ("png", "pdf", "svg")


def plot(
    workspace: Annotated[
        str | None,
        typer.Argument(
            metavar="WORKSPACE",
            help="Path to an HS3 workspace JSON file. Use '-' or omit to read from stdin.",
        ),
    ] = None,
    *,
    data_name: Annotated[
        str,
        typer.Option(
            "--data-name",
            help="Name of the entry in the workspace's data list to plot.",
        ),
    ],
    outfile: Annotated[
        Path | None,
        typer.Option(
            "--outfile",
            help="Output file path. Defaults to '{data-name}.{fmt}' in the current directory.",
        ),
    ] = None,
    fmt: Annotated[
        str,
        typer.Option("--fmt", help="Output image format: 'png', 'pdf', or 'svg'."),
    ] = "png",
) -> None:
    """Render one named data entry from a workspace as a matplotlib figure.

    Requires the ``plot`` extra (``pip install 'pyhs3[plot]'``), which
    installs ``hist[plot]`` -- matplotlib **and** ``mplhep``, since plotting a
    ``hist.Hist`` needs both; matplotlib alone is not enough. If matplotlib
    itself is missing, this reports a clean error rather than a raw
    traceback; if matplotlib is present but ``mplhep`` specifically is
    missing (an unusual partial install), plotting can still raise a raw
    ``ModuleNotFoundError`` -- installing the ``plot`` extra as documented
    avoids this case entirely.

    Only 1D ``BinnedData``/``UnbinnedData`` and 2D ``BinnedData`` are
    supported; other shapes raise a clear error rather than a misleading plot.
    """
    if fmt not in _SUPPORTED_FORMATS:
        msg = (
            f"unsupported --fmt {fmt!r}; choose one of {', '.join(_SUPPORTED_FORMATS)}"
        )
        raise typer.BadParameter(msg)

    # The drawing module imports matplotlib, so it loads only when this
    # command runs; every other command stays free of the matplotlib import.
    figures = importlib.import_module("pyhs3.cli._figures")

    ws = load_workspace(workspace)
    data_collection = ws.data if ws.data is not None else Data([])
    if data_name not in data_collection:
        names = ", ".join(datum.name for datum in data_collection) or "<none>"
        msg = f"no data named {data_name!r} in the workspace (available: {names})"
        raise typer.BadParameter(msg)

    datum: Datum = data_collection[data_name]
    destination = outfile if outfile is not None else Path(f"{data_name}.{fmt}")

    figures.render(datum, destination, fmt)

    typer.echo(str(destination))

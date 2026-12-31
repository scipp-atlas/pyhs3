"""Drawing code for the ``pyhs3 plot`` command.

Kept apart from :mod:`pyhs3.cli.plot` so that importing the CLI, which every
``pyhs3`` command does, does not import matplotlib: :func:`pyhs3.cli.plot.plot`
loads this module only when the ``plot`` command runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

from pyhs3.data import BinnedData, Datum, UnbinnedData

try:  # matplotlib is an optional dependency, needed only for ``pyhs3 plot``.
    from matplotlib import figure as mpl_figure
except ImportError:  # pragma: no cover - exercised without the plot extra
    mpl_figure = None

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _plot_binned(fig: Figure, data: BinnedData) -> None:
    """Draw *data* onto *fig*: bar/step histogram (1D) or heatmap (2D)."""
    ndim = len(data.axes)
    h = data.to_hist()
    if ndim == 1:
        ax = fig.add_subplot()
        h.plot(ax=ax, histtype="fill", alpha=0.7, label=data.name)
        ax.set_xlabel(data.axes[0].name)
        ax.set_ylabel("Events")
        ax.legend()
    elif ndim == 2:
        ax = fig.add_subplot()
        # h.axes.edges has shape (naxes, nbins+1, 1); .T aligns it with
        # pcolormesh's (x_edges, y_edges) signature. h.values() is (nx, ny),
        # transposed to (ny, nx) to match pcolormesh's (row=y, col=x) convention.
        mesh = ax.pcolormesh(*h.axes.edges.T, h.values().T, cmap="viridis")
        fig.colorbar(mesh, ax=ax, label="Events")
        ax.set_xlabel(data.axes[0].name)
        ax.set_ylabel(data.axes[1].name)
    else:
        msg = (
            f"plotting binned data with {ndim} axes is not yet supported "
            "(only 1D and 2D)"
        )
        raise typer.BadParameter(msg)
    ax.set_title(data.name)


def _plot_unbinned(fig: Figure, data: UnbinnedData) -> None:
    """Draw *data* onto *fig*: a binned histogram of its raw entries (1D only)."""
    ndim = len(data.axes)
    if ndim != 1:
        msg = f"plotting unbinned data with {ndim} axes is not yet supported (only 1D)"
        raise typer.BadParameter(msg)
    h = data.to_hist(nbins=50)
    ax = fig.add_subplot()
    h.plot(ax=ax, histtype="fill", alpha=0.6, label=data.name)
    ax.set_xlabel(data.axes[0].name)
    ax.set_ylabel("Entries")
    ax.legend()
    ax.set_title(data.name)


def render(datum: Datum, destination: Path, fmt: str) -> None:
    """Draw *datum* and save it to *destination* in format *fmt*."""
    if mpl_figure is None:
        msg = (
            "pyhs3 plot requires matplotlib: install it with "
            "`pip install 'pyhs3[plot]'`"
        )
        raise typer.BadParameter(msg)
    # A Figure made without pyplot saves through matplotlib's file canvas for
    # the format, whatever GUI backend is configured, so this works headlessly
    # (no display) in CI and other server environments; pyplot holds no
    # reference to it, so there is nothing to close.
    fig = mpl_figure.Figure()
    if isinstance(datum, BinnedData):
        _plot_binned(fig, datum)
    elif isinstance(datum, UnbinnedData):
        _plot_unbinned(fig, datum)
    else:
        msg = f"plotting data of type {type(datum).__name__!r} is not yet supported"
        raise typer.BadParameter(msg)
    fig.savefig(destination, format=fmt)

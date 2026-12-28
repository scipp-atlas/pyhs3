"""
The expected yields of HistFactory channels, built from arrays.

A :class:`HistFactoryKernel` holds the samples and modifiers of any number of
channels as data: the nominal yields of every cell (a bin of a sample of a
channel), one index array per kind of modifier, and the interpolation
variations grouped by interpolation descriptor. Each channel registers
through its :class:`ChannelKernel`. The graph has the same few dozen nodes
however many modifier entries and channels there are: each operation appears
once for all channels, whatever their numbers of samples and bins, where
building each entry as its own subgraph (:meth:`Modifier.apply
<pyhs3.distributions.histfactory.modifiers.ParameterModifier.apply>`) grows
the graph, and the time to compile it, with the number of entries. As in
pyhf, each kind of modifier is evaluated once for the whole model, and the
results combine the same way whichever modifiers each channel has.

Shapes used throughout:

- ``S_c``, ``B_c``: samples and bins (all axes) of channel ``c``.
- ``G``: samples of all channels, ``sum_c S_c``.
- ``N``: cells of all channels, ``sum_c S_c * B_c``, channel by channel,
  then sample by sample, then bin by bin.
- ``B``: bins of all channels, ``sum_c B_c``, channel by channel.
- ``P``: distinct parameters of the modifiers.
- ``E``: ``normsys`` entries of one interpolation descriptor.
- ``K``: bins of all ``histosys`` entries of one interpolation descriptor.
- ``F``: length of the factor table, ``P`` parameters, then every
  ``normsys`` factor, then every bin of every multiplicative ``histosys``,
  then one constant 1 that pads the index arrays.

The yield of sample ``s`` in bin ``b`` is the HistFactory formula of
:class:`~pyhs3.distributions.histfactory.HistFactoryPrediction`,

.. code-block:: text

    rate[s, b] = (nominal[s, b] + sum_h delta_h[s, b])
                 * prod(sample factors of s) * prod(bin factors of s, b)

where the sum runs over the additive ``histosys`` (type ``add``), the
sample factors are the ``normfactor`` parameters and the ``normsys`` factors
of sample ``s``, and the bin factors the ``shapefactor`` and ``staterror``
parameters and the multiplicative ``histosys`` (type ``mult``) factors of bin
``b`` of sample ``s``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt

from pyhs3.base import stack_scalars
from pyhs3.context import Context
from pyhs3.distributions.histfactory.interpolations import Interpolation
from pyhs3.typing.aliases import TensorVar

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def padded_index(
    rows: Sequence[int], columns: Sequence[int], n_rows: int, pad: int
) -> IntArray | None:
    """Group ``columns`` by ``rows`` into an ``(n_rows, W)`` index array.

    Row ``r`` lists, in input order, every column whose row is ``r``; the
    remaining slots hold ``pad``. ``W`` is the largest number of columns of
    any row, rounded up to a power of two for :func:`row_products`.

    Returns:
        The index array, or ``None`` if there are no columns at all.
    """
    if not rows:
        return None
    row_array = np.asarray(rows, dtype=np.int64)
    counts = np.bincount(row_array, minlength=n_rows)  # (n_rows,)
    width = 1 << (int(counts.max()) - 1).bit_length()
    index = np.full((n_rows, width), pad, dtype=np.int64)
    order = np.argsort(row_array, kind="stable")
    sorted_rows = row_array[order]
    # Slot of each entry within its row: its rank minus the number of
    # entries of the rows before it.
    slots = np.arange(len(sorted_rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    index[sorted_rows, slots] = np.asarray(columns, dtype=np.int64)[order]
    return index


def row_products(table: TensorVar, index: IntArray) -> TensorVar:
    """Product of ``table[index[r, :]]`` for each row ``r``.

    Args:
        table: The factors, shape ``(F,)``.
        index: Positions in ``table``, shape ``(R, W)`` with ``W`` a power of
            two; padding slots point at a 1 in ``table``.

    Returns:
        The products, shape ``(R,)``.

    The ``W`` columns are multiplied pairwise, halving the width
    ``log2(W)`` times, rather than with ``pt.prod``: PyTensor has neither
    the second derivative of ``pt.prod`` nor its gradient on the JAX
    backend. A product of logarithms would need every factor to be positive,
    which a ``normfactor`` or an additive ``normsys`` need not be.
    """
    n_rows, width = index.shape
    # (R * W,) gather reshaped to (R, W).
    factors = table[index.reshape(-1)].reshape((n_rows, width))
    while width > 1:
        width //= 2
        factors = factors[:, :width] * factors[:, width:]
    return cast(TensorVar, factors[:, 0])


class HistFactoryKernel:
    """The modifiers of the samples of any number of channels as index arrays and tables.

    Each channel is added with :meth:`add_channel`, and its modifiers
    register with the :class:`ChannelKernel` it returns; :meth:`rates` then
    builds the expected yields of every channel at once.
    """

    def __init__(self) -> None:
        """Start a kernel without channels."""
        #: Index of each parameter in the parameter vector, in order of first use.
        self.parameters: dict[str, int] = {}
        # Per channel, in order: the (S_c * B_c,) nominal yields of its cells,
        # and the sample row (in 0..G) and bin (in 0..B) of each cell.
        self._nominal: list[FloatArray] = []
        self._sample_of_cell: list[IntArray] = []
        self._bin_of_cell: list[IntArray] = []
        self.n_samples = 0  # G
        self.n_cells = 0  # N
        self.n_bins = 0  # B
        # Sample factors that are parameters: (sample row, parameter index) pairs.
        self._sample_parameters: list[tuple[int, int]] = []
        # normsys entries by descriptor: (sample row, parameter index, hi, lo).
        self._normsys: dict[Interpolation, list[tuple[int, int, float, float]]] = (
            defaultdict(list)
        )
        # histosys entries by descriptor: (cells, parameter index, nominal,
        # hi, lo), the cells, nominal, hi and lo of shape (B_c,).
        self._histosys: dict[
            Interpolation,
            list[tuple[IntArray, int, FloatArray, FloatArray, FloatArray]],
        ] = defaultdict(list)
        # Multiplicative histosys entries by descriptor: (cells, parameter
        # index, hi / nominal, lo / nominal), each of shape (B_c,).
        self._histosys_factors: dict[
            Interpolation, list[tuple[IntArray, int, FloatArray, FloatArray]]
        ] = defaultdict(list)
        # Bin factors: (cell, parameter index) pairs.
        self._bin_parameters: list[tuple[int, int]] = []

    def add_channel(self, nominal: FloatArray) -> ChannelKernel:
        """Add a channel whose samples have the nominal yields ``nominal``, shape ``(S_c, B_c)``.

        A channel added twice enters the yields twice.
        """
        n_samples, n_bins = nominal.shape
        channel = ChannelKernel(self, nominal, self.n_samples, self.n_cells)
        self._nominal.append(nominal.reshape(-1))
        # (S_c, B_c) sample rows and bins of the channel's cells, flattened.
        self._sample_of_cell.append(
            np.repeat(np.arange(self.n_samples, self.n_samples + n_samples), n_bins)
        )
        self._bin_of_cell.append(
            np.tile(np.arange(self.n_bins, self.n_bins + n_bins), n_samples)
        )
        self.n_samples += n_samples
        self.n_cells += n_samples * n_bins
        self.n_bins += n_bins
        return channel

    def _parameter(self, name: str) -> int:
        return self.parameters.setdefault(name, len(self.parameters))

    def add_sample_factor(self, row: int, parameter: str) -> None:
        """Scale the sample of row ``row`` (in ``0..G``) by ``parameter``."""
        self._sample_parameters.append((row, self._parameter(parameter)))

    def add_normsys(
        self,
        row: int,
        parameter: str,
        interpolation: Interpolation,
        hi: float,
        lo: float,
    ) -> None:
        """Scale the sample of row ``row`` by the factor of the triplet ``(lo, 1, hi)``."""
        self._normsys[interpolation].append((row, self._parameter(parameter), hi, lo))

    def add_histosys(
        self,
        cells: IntArray,
        parameter: str,
        interpolation: Interpolation,
        variations: tuple[FloatArray, FloatArray, FloatArray],
    ) -> None:
        """Add the response of ``(lo, nominal, hi)`` to ``cells``, element by element.

        ``variations`` is ``(nominal, hi, lo)``, each of the shape of
        ``cells``; ``interpolation`` must have type ``add``.
        """
        self._histosys[interpolation].append(
            (cells, self._parameter(parameter), *variations)
        )

    def add_histosys_factors(
        self,
        cells: IntArray,
        parameter: str,
        interpolation: Interpolation,
        ratios: tuple[FloatArray, FloatArray],
    ) -> None:
        """Scale ``cells`` by the response of ``(lo / nominal, 1, hi / nominal)``, element by element.

        ``ratios`` is ``(hi / nominal, lo / nominal)``, each of the shape of
        ``cells``; ``interpolation`` must have type ``mult``.
        """
        self._histosys_factors[interpolation].append(
            (cells, self._parameter(parameter), *ratios)
        )

    def add_bin_factors(self, cells: IntArray, parameters: Sequence[str]) -> None:
        """Scale cell ``cells[i]`` by ``parameters[i]``."""
        self._bin_parameters.extend(
            (int(cell), self._parameter(name))
            for cell, name in zip(cells, parameters, strict=True)
        )

    def rates(self, context: Context) -> TensorVar:
        """The expected yields of every bin of every channel, shape ``(B,)``.

        Every parameter in ``context`` must be a scalar.
        """
        nominal = (
            np.concatenate(self._nominal) if self._nominal else np.zeros(0)
        )  # (N,)
        bin_of_cell = (
            np.concatenate(self._bin_of_cell)
            if self._bin_of_cell
            else np.zeros(0, dtype=np.int64)
        )  # (N,)
        if not self.parameters:
            return cast(
                TensorVar,
                pt.as_tensor_variable(
                    np.bincount(bin_of_cell, weights=nominal, minlength=self.n_bins)
                ),
            )
        names = list(self.parameters)
        theta = stack_scalars([context[name] for name in names])  # (P,)

        # The factor table, shape (F,): theta, the normsys factors of each
        # descriptor in turn, and a 1 for the padding slots.
        pieces = [theta]
        sample_rows = [g for g, _ in self._sample_parameters]
        sample_columns = [p for _, p in self._sample_parameters]
        offset = len(names)
        for interpolation, entries in self._normsys.items():
            rows = np.array([e[0] for e in entries])  # (E,)
            parameters = np.array([e[1] for e in entries])  # (E,)
            # Each response is evaluated for the triplet (lo, 1, hi): the
            # nominal of a normsys factor is 1. With constant variations,
            # Interpolation.response computes its coefficients in NumPy.
            response = interpolation.response(
                theta[parameters],  # (E,)
                pt.as_tensor_variable(np.ones(len(entries))),
                pt.as_tensor_variable(
                    np.array([e[2] for e in entries], dtype=np.float64)
                ),
                pt.as_tensor_variable(
                    np.array([e[3] for e in entries], dtype=np.float64)
                ),
            )
            pieces.append(1.0 + response if interpolation.is_additive else response)
            sample_rows.extend(rows.tolist())
            sample_columns.extend(range(offset, offset + len(entries)))
            offset += len(entries)
        bin_rows = [c for c, _ in self._bin_parameters]
        bin_columns = [p for _, p in self._bin_parameters]
        for interpolation, factor_entries in self._histosys_factors.items():
            # Every bin of every entry is one factor of its cell, (K,).
            cells = np.concatenate([e[0] for e in factor_entries])
            parameters = np.concatenate(
                [np.full(len(e[0]), e[1]) for e in factor_entries]
            )
            # Evaluated in ratio space, for the triplet (lo / nominal, 1,
            # hi / nominal), where the mult response is the factor itself.
            pieces.append(
                interpolation.response(
                    theta[parameters],
                    pt.as_tensor_variable(np.ones(len(cells))),
                    pt.as_tensor_variable(
                        np.concatenate([e[2] for e in factor_entries])
                    ),
                    pt.as_tensor_variable(
                        np.concatenate([e[3] for e in factor_entries])
                    ),
                )
            )
            bin_rows.extend(cells.tolist())
            bin_columns.extend(range(offset, offset + len(cells)))
            offset += len(cells)
        pad = offset
        pieces.append(pt.ones((1,)))
        table = cast(TensorVar, pt.concatenate(pieces))  # type: ignore[no-untyped-call]  # (F,)

        rates: TensorVar = cast(TensorVar, pt.as_tensor_variable(nominal))  # (N,)
        if self._histosys:
            deltas = []
            delta_cells = []
            for interpolation, histo_entries in self._histosys.items():
                # Every bin of every entry is one element, (K,).
                cells = np.concatenate([e[0] for e in histo_entries])
                parameters = np.concatenate(
                    [np.full(len(e[0]), e[1]) for e in histo_entries]
                )
                deltas.append(
                    interpolation.response(
                        theta[parameters],
                        pt.as_tensor_variable(
                            np.concatenate([e[2] for e in histo_entries])
                        ),
                        pt.as_tensor_variable(
                            np.concatenate([e[3] for e in histo_entries])
                        ),
                        pt.as_tensor_variable(
                            np.concatenate([e[4] for e in histo_entries])
                        ),
                    )
                )
                delta_cells.append(cells)
            # Each element adds to its cell; elements of one cell accumulate.
            rates = cast(
                TensorVar,
                pt.inc_subtensor(  # type: ignore[no-untyped-call]
                    rates[np.concatenate(delta_cells)],
                    deltas[0] if len(deltas) == 1 else pt.concatenate(deltas),  # type: ignore[no-untyped-call]
                ),
            )

        sample_index = padded_index(sample_rows, sample_columns, self.n_samples, pad)
        if sample_index is not None:
            # (G,) products, one per sample row, gathered to the (N,) cells.
            rates = (
                rates
                * row_products(table, sample_index)[
                    np.concatenate(self._sample_of_cell)
                ]
            )
        bin_index = padded_index(bin_rows, bin_columns, self.n_cells, pad)
        if bin_index is not None:
            rates = rates * row_products(table, bin_index)  # (N,)
        # Each cell adds to its bin; the cells of a bin's samples accumulate.
        return cast(
            TensorVar,
            pt.inc_subtensor(  # type: ignore[no-untyped-call]
                pt.zeros(self.n_bins, dtype=rates.dtype)[bin_of_cell], rates
            ),
        )


class ChannelKernel:
    """One channel's part of a :class:`~.HistFactoryKernel`.

    Each modifier of the channel registers itself with :meth:`add_normfactor`,
    :meth:`add_normsys`, :meth:`add_histosys` or :meth:`add_bin_factors`
    (see :meth:`Modifier.add_to_kernel
    <pyhs3.distributions.histfactory.modifiers.Modifier.add_to_kernel>`),
    naming samples by their position in the channel.
    """

    def __init__(
        self,
        kernel: HistFactoryKernel,
        nominal: FloatArray,
        first_sample: int,
        first_cell: int,
    ) -> None:
        """Hold the channel's place in ``kernel``.

        Args:
            kernel: The kernel the channel belongs to.
            nominal: The samples' nominal yields, shape ``(S_c, B_c)``.
            first_sample: Sample row of the channel's first sample.
            first_cell: Cell of the channel's first sample's first bin.
        """
        self._kernel = kernel
        self.nominal = nominal  # (S_c, B_c)
        self._first_sample = first_sample
        self._first_cell = first_cell

    def _cells(self, sample: int) -> IntArray:
        """The cells of the bins of sample ``sample``, shape ``(B_c,)``."""
        n_bins = self.nominal.shape[1]
        start = self._first_cell + sample * n_bins
        return np.arange(start, start + n_bins)

    def add_normfactor(self, sample: int, parameter: str) -> None:
        """Scale sample ``sample`` by ``parameter``."""
        self._kernel.add_sample_factor(self._first_sample + sample, parameter)

    def add_normsys(
        self,
        sample: int,
        parameter: str,
        interpolation: Interpolation,
        hi: float,
        lo: float,
    ) -> None:
        """Scale sample ``sample`` by the factor of the triplet ``(lo, 1, hi)``."""
        self._kernel.add_normsys(
            self._first_sample + sample, parameter, interpolation, hi, lo
        )

    def add_histosys(
        self,
        sample: int,
        parameter: str,
        interpolation: Interpolation,
        hi: FloatArray,
        lo: FloatArray,
    ) -> None:
        """Apply the response of ``(lo, nominal, hi)`` to sample ``sample``, bin by bin.

        The response adds to the sample for an ``interpolation`` of type
        ``add`` and scales it for type ``mult``. A ``mult`` response is 1 in
        a bin whose nominal is 0, as in :meth:`HistoSysModifier.response
        <pyhs3.distributions.histfactory.modifiers.HistoSysModifier.response>`.
        """
        nominal = self.nominal[sample]  # (B_c,)
        if interpolation.is_additive:
            self._kernel.add_histosys(
                self._cells(sample), parameter, interpolation, (nominal, hi, lo)
            )
            return
        # hi / nominal and lo / nominal, with ratios 1 where the nominal is 0.
        empty = nominal == 0.0
        safe_nominal = np.where(empty, 1.0, nominal)
        self._kernel.add_histosys_factors(
            self._cells(sample),
            parameter,
            interpolation,
            (
                np.where(empty, 1.0, hi / safe_nominal),
                np.where(empty, 1.0, lo / safe_nominal),
            ),
        )

    def add_bin_factors(self, sample: int, parameters: Sequence[str]) -> None:
        """Scale bin ``b`` of sample ``sample`` by ``parameters[b]``."""
        self._kernel.add_bin_factors(self._cells(sample), parameters)

"""
The expected yields of a HistFactory channel, built from arrays.

:class:`ChannelKernel` holds a channel's samples and modifiers as data: the
nominal yields, one index array per kind of modifier, and the interpolation
variations grouped by interpolation descriptor. Its graph has the same few
dozen nodes however many modifier entries the channel has, where building
each entry as its own subgraph (:meth:`Modifier.apply
<pyhs3.distributions.histfactory.modifiers.ParameterModifier.apply>`) grows
the graph, and the time to compile it, with the number of entries.

Shapes used throughout:

- ``S``: samples of the channel; ``B``: bins of the channel (all axes).
- ``P``: distinct parameters of the channel's modifiers.
- ``E``: ``normsys`` entries of one interpolation descriptor.
- ``H``: ``histosys`` entries of one interpolation descriptor.
- ``F``: length of the factor table, ``P`` parameters, then every
  ``normsys`` factor, then one constant 1 that pads the index arrays.

The yield of sample ``s`` in bin ``b`` is the HistFactory formula of
:class:`~pyhs3.distributions.histfactory.HistFactoryPrediction`,

.. code-block:: text

    rate[s, b] = (nominal[s, b] + sum_h delta_h[s, b])
                 * prod(sample factors of s) * prod(bin factors of s, b)

where the sample factors are the ``normfactor`` parameters and the
``normsys`` factors of sample ``s``, and the bin factors the ``shapefactor``
and ``staterror`` parameters of bin ``b`` of sample ``s``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt

from pyhs3.context import Context
from pyhs3.distributions.histfactory.interpolations import Interpolation
from pyhs3.typing.aliases import TensorVar

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

#: Most scalars one ``MakeVector`` gathers. Its generated C code opens one
#: nested block for each input, and clang refuses more than 256 nested
#: brackets, so a channel with a few hundred parameters would not compile.
_STACK_CHUNK = 128


def stack_scalars(scalars: Sequence[TensorVar]) -> TensorVar:
    """Stack 0-d tensors into a vector of shape ``(len(scalars),)``.

    More than :data:`_STACK_CHUNK` scalars are stacked as the rows of a
    ``(rows, _STACK_CHUNK)`` matrix (the last row padded with zeros) and
    flattened. Concatenating chunked vectors instead would not help:
    PyTensor rewrites a ``Join`` of ``MakeVector`` into a single
    ``MakeVector``, but leaves a stack of rows (a 2-d ``Join``) alone.
    """
    n = len(scalars)
    if n <= _STACK_CHUNK:
        return cast(TensorVar, pt.stack(list(scalars)))
    zero = pt.constant(0.0, dtype=scalars[0].dtype)
    padded = [*scalars, *([zero] * (-n % _STACK_CHUNK))]
    rows = [
        pt.stack(padded[i : i + _STACK_CHUNK])
        for i in range(0, len(padded), _STACK_CHUNK)
    ]
    return cast(TensorVar, pt.stack(rows).reshape((-1,))[:n])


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


class ChannelKernel:
    """The modifiers of one channel's samples as index arrays and tables.

    Each modifier registers itself with :meth:`add_normfactor`,
    :meth:`add_normsys`, :meth:`add_histosys` or :meth:`add_bin_factors`
    (see :meth:`Modifier.add_to_kernel
    <pyhs3.distributions.histfactory.modifiers.Modifier.add_to_kernel>`);
    :meth:`rates` then builds the channel's expected yields.
    """

    def __init__(self, nominal: FloatArray) -> None:
        """Start an empty kernel for one channel.

        Args:
            nominal: The samples' nominal yields, shape ``(S, B)``.
        """
        self.nominal = nominal  # (S, B)
        #: Index of each parameter in the parameter vector, in order of first use.
        self.parameters: dict[str, int] = {}
        # Sample factors that are parameters: (sample, parameter index) pairs.
        self._sample_parameters: list[tuple[int, int]] = []
        # normsys entries by descriptor: (sample, parameter index, hi, lo).
        self._normsys: dict[Interpolation, list[tuple[int, int, float, float]]] = (
            defaultdict(list)
        )
        # histosys entries by descriptor: (sample, parameter index, hi, lo),
        # hi and lo of shape (B,).
        self._histosys: dict[
            Interpolation, list[tuple[int, int, FloatArray, FloatArray]]
        ] = defaultdict(list)
        # Bin factors: (flat cell s * B + b, parameter index) pairs.
        self._bin_parameters: list[tuple[int, int]] = []

    def _parameter(self, name: str) -> int:
        return self.parameters.setdefault(name, len(self.parameters))

    def add_normfactor(self, sample: int, parameter: str) -> None:
        """Scale sample ``sample`` by ``parameter``."""
        self._sample_parameters.append((sample, self._parameter(parameter)))

    def add_normsys(
        self,
        sample: int,
        parameter: str,
        interpolation: Interpolation,
        hi: float,
        lo: float,
    ) -> None:
        """Scale sample ``sample`` by the factor of the triplet ``(lo, 1, hi)``."""
        self._normsys[interpolation].append(
            (sample, self._parameter(parameter), hi, lo)
        )

    def add_histosys(
        self,
        sample: int,
        parameter: str,
        interpolation: Interpolation,
        hi: FloatArray,
        lo: FloatArray,
    ) -> None:
        """Add the response of ``(lo, nominal, hi)`` to sample ``sample``, bin by bin.

        ``interpolation`` must have type ``add``.
        """
        self._histosys[interpolation].append(
            (sample, self._parameter(parameter), hi, lo)
        )

    def add_bin_factors(self, sample: int, parameters: Sequence[str]) -> None:
        """Scale bin ``b`` of sample ``sample`` by ``parameters[b]``."""
        n_bins = self.nominal.shape[1]
        self._bin_parameters.extend(
            (sample * n_bins + b, self._parameter(name))
            for b, name in enumerate(parameters)
        )

    def rates(self, context: Context) -> TensorVar:
        """The channel's expected yields, shape ``(B,)``.

        Every parameter in ``context`` must be a scalar.
        """
        n_samples, n_bins = self.nominal.shape
        if not self.parameters:
            return cast(TensorVar, pt.as_tensor_variable(self.nominal.sum(axis=0)))
        names = list(self.parameters)
        theta = stack_scalars([context[name] for name in names])  # (P,)

        # The factor table, shape (F,): theta, the normsys factors of each
        # descriptor in turn, and a 1 for the padding slots.
        pieces = [theta]
        sample_rows = [s for s, _ in self._sample_parameters]
        sample_columns = [p for _, p in self._sample_parameters]
        offset = len(names)
        for interpolation, entries in self._normsys.items():
            samples = np.array([e[0] for e in entries])  # (E,)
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
            sample_rows.extend(samples.tolist())
            sample_columns.extend(range(offset, offset + len(entries)))
            offset += len(entries)
        pad = offset
        pieces.append(pt.ones((1,)))
        table = cast(TensorVar, pt.concatenate(pieces))  # type: ignore[no-untyped-call]  # (F,)

        rates: TensorVar = cast(TensorVar, pt.as_tensor_variable(self.nominal))
        if self._histosys:
            deltas = []
            delta_samples = []
            for interpolation, histo_entries in self._histosys.items():
                samples = np.array([e[0] for e in histo_entries])  # (H,)
                parameters = np.array([e[1] for e in histo_entries])  # (H,)
                hi = np.stack([e[2] for e in histo_entries])  # (H, B)
                lo = np.stack([e[3] for e in histo_entries])  # (H, B)
                # alpha (H, 1) broadcasts over the bins of hi and lo, (H, B).
                deltas.append(
                    interpolation.response(
                        theta[parameters][:, None],
                        pt.as_tensor_variable(self.nominal[samples]),
                        pt.as_tensor_variable(hi),
                        pt.as_tensor_variable(lo),
                    )
                )
                delta_samples.append(samples)
            # Each (B,) row of the (H_total, B) deltas adds to its sample's row
            # of the (S, B) nominal; rows of one sample accumulate.
            rates = cast(
                TensorVar,
                pt.inc_subtensor(  # type: ignore[no-untyped-call]
                    rates[np.concatenate(delta_samples)],
                    deltas[0] if len(deltas) == 1 else pt.concatenate(deltas),  # type: ignore[no-untyped-call]
                ),
            )

        sample_index = padded_index(sample_rows, sample_columns, n_samples, pad)
        if sample_index is not None:
            # (S,) products broadcast over the bins as (S, 1).
            rates = rates * row_products(table, sample_index)[:, None]
        bin_index = padded_index(
            [c for c, _ in self._bin_parameters],
            [p for _, p in self._bin_parameters],
            n_samples * n_bins,
            pad,
        )
        if bin_index is not None:
            # (S * B,) products reshaped to the (S, B) cells.
            rates = rates * row_products(table, bin_index).reshape(  # type: ignore[no-untyped-call]
                (n_samples, n_bins)
            )
        return cast(TensorVar, pt.sum(rates, axis=0))  # type: ignore[no-untyped-call]  # (B,)

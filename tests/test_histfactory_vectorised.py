"""
Vectorised HistFactory yields ("model as data", issue #487).

A channel's expected yields are built from index arrays and coefficient
tables, so the graph does not grow with the number of modifier entries. The
per-entry path, which builds one subgraph per modifier entry, stays the
reference: the vectorised yields must agree with it, in value and in
gradient, to rounding.
"""

from __future__ import annotations

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from pyhs3.compiled import default_nll_mode
from pyhs3.distributions.histfactory.kernel import (
    padded_index,
    row_products,
    stack_scalars,
)


class TestKernelHelpers:
    def test_padded_index_groups_columns_by_row(self):
        index = padded_index([2, 0, 2, 2], [7, 8, 9, 10], n_rows=3, pad=-1)
        # Row 2 has three columns, so the width rounds up to four.
        np.testing.assert_array_equal(
            index,
            [[8, -1, -1, -1], [-1, -1, -1, -1], [7, 9, 10, -1]],
        )

    def test_padded_index_without_columns(self):
        assert padded_index([], [], n_rows=3, pad=0) is None

    @pytest.mark.parametrize("width", [1, 2, 4, 8])
    def test_row_products(self, width):
        rng = np.random.default_rng(width)
        values = rng.uniform(-2.0, 2.0, size=9)
        table = np.append(values, 1.0)  # (10,): the last slot pads
        index = rng.integers(0, 10, size=(5, width))
        got = row_products(pt.as_tensor_variable(table), index).eval()
        np.testing.assert_allclose(got, np.prod(table[index], axis=1), rtol=1e-15)

    @pytest.mark.parametrize("n", [1, 128, 129, 300])
    def test_stack_scalars(self, n):
        scalars = [pt.dscalar(f"x{i}") for i in range(n)]
        values = np.arange(n, dtype=float)
        stacked = stack_scalars(scalars)
        fn = pytensor.function(scalars, stacked, mode=default_nll_mode())
        np.testing.assert_array_equal(fn(*values), values)

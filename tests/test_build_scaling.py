"""How the Python work of loading and building a model grows with its size.

Wall-clock timings are too noisy for CI, but the number of Python and
builtin function calls a build makes is exact and repeatable. Building a
HistFactory workspace with ``K``, ``2K`` and ``4K`` nuisance parameters, the
calls added by each doubling must double as well: a step that loops over
every parameter once per parameter (quadratic work) makes them quadruple
instead, whichever module that step lives in.
"""

from __future__ import annotations

import sys
from types import FrameType
from typing import Any

from test_stacked_constraints import hifa_spec

import pyhs3


def build_calls(n_normsys: int) -> int:
    """Calls made to convert, load and build a model with ``n_normsys`` normsys.

    Each normsys adds one parameter, one domain axis and one constraint.
    Counts Python calls and builtin (C) calls, since a per-parameter loop
    over the axes may run entirely in builtins such as ``isinstance``.
    """
    calls = 0

    def count(_frame: FrameType, event: str, _arg: Any) -> None:
        nonlocal calls
        if event in ("call", "c_call"):
            calls += 1

    spec = hifa_spec(n_normsys)
    sys.setprofile(count)
    try:
        model = pyhs3.from_hifa(spec).model("meas", progress=False)
        _ = model.log_prob
    finally:
        sys.setprofile(None)
    return calls


def test_model_build_work_is_linear_in_the_number_of_parameters():
    # Warm up caches (imports, lru caches, PyTensor op registries) so that
    # every measured build does the same one-off work, if any.
    build_calls(8)
    # Large enough that a quadratic step of well under one call per pair of
    # parameters shows next to the thousands of linear calls per parameter.
    k = 250
    small, medium, large = (build_calls(n) for n in (k, 2 * k, 4 * k))
    # Added calls per doubling: 2 for linear work, 4 for quadratic; the
    # constant cost of a build cancels in both differences.  A linear build
    # gives 2.00 here; a scan of the earlier constraint terms per
    # constraint gave 2.10, and building every domain bound per parameter
    # gave 2.52.
    growth = (large - medium) / (medium - small)
    assert growth < 2.05, (small, medium, large)

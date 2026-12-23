"""pyhs3 backend for the HS3TestSuite runner (HS3TestSuiteCode)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pyhs3 import Workspace

MODE = "FAST_COMPILE"


class PyHS3Backend:
    """The backend interface the runner calls: load, list the structure, scan."""

    name = "pyhs3"

    @staticmethod
    def load_workspace(path: Path) -> Workspace:
        """Load the fixture's HS3 document."""
        return Workspace.load(path)

    @staticmethod
    def structure(workspace: Workspace) -> dict[str, list[str]]:
        """Names of the distributions, functions and data sets."""
        return {
            "pdfs": [item.name for item in workspace.distributions or []],
            "functions": [item.name for item in workspace.functions or []],
            "data": [item.name for item in workspace.data or []],
        }

    @staticmethod
    def run_twice_delta_nll_scan(
        workspace: Workspace, check: Mapping[str, Any], hs3_path: Path
    ) -> list[float]:
        """2ΔNLL at each scan point, relative to the reference point."""
        target = check["target"]
        if "likelihood" in target:
            likelihood = target["likelihood"]
        else:
            workspace, likelihood = _with_pair_likelihood(target, hs3_path)
        model = workspace.model(likelihood=likelihood, progress=False, mode=MODE)
        nll = model.compile_nll(gradient=False, mode=MODE)

        # A const parameter is built into the graph, so a reference point that
        # moves it would silently have no effect.
        reference = check["reference_point"]
        moved = sorted(
            name
            for name in model.context.const
            if name in reference and reference[name] != model.nominal_params[name]
        )
        if moved:
            msg = f"reference point moves const parameters {moved}"
            raise AssertionError(msg)

        # The reference point also lists observables, which are not free
        # parameters; to_vector rejects a scan parameter that isn't free.
        start = {
            name: reference.get(name, model.free_params[name])
            for name in nll.parameter_names
        }

        def twice_nll(values: Mapping[str, float]) -> float:
            return 2.0 * nll.value(nll.to_vector(values))

        at_reference = twice_nll(start)
        return [
            twice_nll(start | dict(zip(check["scan_parameters"], point, strict=True)))
            - at_reference
            for point in check["scan_points"]
        ]


def _with_pair_likelihood(
    target: Mapping[str, str], hs3_path: Path
) -> tuple[Workspace, str]:
    """The fixture's workspace with one added likelihood for a PDF/data pair.

    ``Workspace.model`` builds a likelihood by name, and a fixture that targets
    a PDF/data pair need not define one. The document is reloaded with the
    likelihood added; the fixture file itself is never rewritten.
    """
    name = f"hs3suite_{target['pdf']}_{target['data']}"
    document = json.loads(hs3_path.read_text(encoding="utf-8"))
    # ``likelihoods`` may be absent or null.
    document["likelihoods"] = [
        *(document.get("likelihoods") or []),
        {"name": name, "distributions": [target["pdf"]], "data": [target["data"]]},
    ]
    return Workspace(**document), name

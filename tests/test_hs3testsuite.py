"""Run pyhs3 against the pinned HS3TestSuite fixtures.

The fixtures (HS3TestSuite) and the runner (HS3TestSuiteCode) are two
repositories; set ``HS3TESTSUITE_ROOT`` and ``HS3TESTSUITE_RUNNER_ROOT`` to
checkouts of the commits in ``hs3testsuite/pin.json``. Each check is one test,
and a check in ``hs3testsuite/known_failures.json`` is a strict expected
failure, so a fix shows up as well as a regression.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CONFIG_DIR = Path(__file__).with_name("hs3testsuite")
PIN = json.loads((CONFIG_DIR / "pin.json").read_text(encoding="utf-8"))
KNOWN_FAILURES: dict[str, str] = json.loads(
    (CONFIG_DIR / "known_failures.json").read_text(encoding="utf-8")
)

if (
    "HS3TESTSUITE_ROOT" not in os.environ
    or "HS3TESTSUITE_RUNNER_ROOT" not in os.environ
):
    pytest.skip(
        "set HS3TESTSUITE_ROOT and HS3TESTSUITE_RUNNER_ROOT to run the HS3TestSuite",
        allow_module_level=True,
    )

SUITE_ROOT = Path(os.environ["HS3TESTSUITE_ROOT"])
RUNNER_ROOT = Path(os.environ["HS3TESTSUITE_RUNNER_ROOT"])

sys.path.insert(0, str(RUNNER_ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from hs3suite.runner import CheckResult, run_suite
from hs3testsuite_pyhs3_backend import PyHS3Backend

MANIFEST = json.loads((SUITE_ROOT / "manifest.json").read_text(encoding="utf-8"))
CHECKS = [
    f"{fixture['test_id']}::{check_id}"
    for fixture in MANIFEST["fixtures"]
    for check_id in fixture["checks"]
]


def _commit(root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture(scope="session")
def results() -> dict[str, CheckResult]:
    return {
        f"{result.test_id}::{result.check_id}": result
        for result in run_suite(SUITE_ROOT, backend=PyHS3Backend())
    }


@pytest.mark.parametrize(
    ("root", "pin"),
    [(SUITE_ROOT, PIN["fixtures"]), (RUNNER_ROOT, PIN["runner"])],
    ids=["fixtures", "runner"],
)
def test_checkout_matches_pin(root: Path, pin: dict[str, str]) -> None:
    assert _commit(root) == pin["commit"]


def test_runner_accepts_the_fixtures(results: dict[str, CheckResult]) -> None:
    # A schema or hash failure of the fixtures is reported as a "<suite>"
    # result, and then no fixture runs.
    assert [r.message for r in results.values() if r.test_id == "<suite>"] == []


def test_known_failures_are_checks_of_the_suite() -> None:
    assert sorted(set(KNOWN_FAILURES) - set(CHECKS)) == []


@pytest.mark.parametrize(
    "check",
    [
        pytest.param(
            check,
            marks=pytest.mark.xfail(reason=KNOWN_FAILURES[check], strict=True)
            if check in KNOWN_FAILURES
            else (),
            id=check,
        )
        for check in CHECKS
    ],
)
def test_check(check: str, results: dict[str, CheckResult]) -> None:
    assert check in results, f"the runner returned no result for {check}"
    assert results[check].status == "passed", results[check].message

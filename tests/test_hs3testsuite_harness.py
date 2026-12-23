from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[1]


def _clean_env() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("GIT_", "HS3TESTSUITE_"))
    }


def _committed_repository(root: Path, files: dict[str, str]) -> Path:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    env = _clean_env()
    git = [
        "git",
        "-C",
        str(root),
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
    ]
    subprocess.run([*git, "init", "-q"], check=True, env=env)
    subprocess.run([*git, "add", "."], check=True, env=env)
    subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True, env=env)
    return root


@pytest.fixture
def unpinned_checkouts(tmp_path: Path) -> dict[str, str]:
    """Environment naming two clean checkouts at commits that are not the pin."""
    suite = _committed_repository(tmp_path / "suite", {"manifest.json": "{}"})
    runner = _committed_repository(tmp_path / "runner", {"hs3suite/runner.py": ""})
    env = _clean_env()
    env["HS3TESTSUITE_ROOT"] = str(suite)
    env["HS3TESTSUITE_RUNNER_ROOT"] = str(runner)
    return env


def _collect_harness(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "--collect-only",
            "-q",
            "tests/test_hs3testsuite.py",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_checkout_queries_ignore_inherited_git_dir(
    unpinned_checkouts: dict[str, str], tmp_path: Path
) -> None:
    # A GIT_DIR exported for another repository must not redirect the
    # queries, so collection reaches the pin comparison.
    env = dict(unpinned_checkouts)
    env["GIT_DIR"] = str(tmp_path / "elsewhere.git")

    completed = _collect_harness(env)

    assert completed.returncode != 0
    assert "Invalid pinned HS3TestSuite checkout" in completed.stdout
    assert "CalledProcessError" not in completed.stdout


def test_invalid_checkout_removes_stale_reports(
    unpinned_checkouts: dict[str, str], tmp_path: Path
) -> None:
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    stale = [report_dir / "hs3suite-results.json", report_dir / "hs3suite-summary.md"]
    for path in stale:
        path.write_text("from an earlier run", encoding="utf-8")
    env = dict(unpinned_checkouts)
    env["HS3TESTSUITE_REPORT_DIR"] = str(report_dir)

    completed = _collect_harness(env)

    assert completed.returncode != 0
    assert "Invalid pinned HS3TestSuite checkout" in completed.stdout
    assert not any(path.exists() for path in stale)

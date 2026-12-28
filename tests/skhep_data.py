"""Paths to scikit-hep-testdata files, downloaded with retries.

``skhep_testdata.data_path`` downloads a file that the installed package does
not ship from raw.githubusercontent.com on first use, and makes one attempt.
GitHub answers shared CI runners with HTTP 503 when it throttles them, so a
single attempt fails a test for a reason unrelated to pyhs3.  Run as a
script, this module downloads every file the tests use; CI does so before the
tests start.

Under pytest-xdist, workers that download the same file at once race on its
rename into the cache, which fails on Windows.  ``download_before_workers``
lets the controller download every file before any worker starts.

Without the network, ``python tests/skhep_data.py --from DIR`` copies the files
from ``DIR`` (e.g. a clone of scikit-hep-testdata, or files fetched on another
machine) into the cache, where ``skhep_testdata.data_path`` then finds them.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import pytest
import requests
import skhep_testdata
import skhep_testdata.data

#: The scikit-hep-testdata files the tests use.
FILES = (
    "test_hs3_unbinned_pyhs3_validation_issue41.json",
    "pyhf-ins1748602-probability-models.tar.gz",
)

#: Download attempts per file, waiting 2 s, 4 s, 8 s, ... between them.
ATTEMPTS = 5


def data_path(name: str) -> str:
    """Return the local path of the scikit-hep-testdata file ``name``.

    Retries a failed download; a file the package does not know raises
    :class:`FileNotFoundError` at once.
    """
    for attempt in range(ATTEMPTS - 1):
        try:
            return str(skhep_testdata.data_path(name))
        except (requests.HTTPError, requests.ConnectionError):
            time.sleep(2.0 * 2**attempt)
    # The last attempt lets its error through.
    return str(skhep_testdata.data_path(name))


def download_all() -> list[str]:
    """Download every file the tests use and return their local paths."""
    return [data_path(file) for file in FILES]


def fill_from(directory: Path, cache: Path) -> list[Path]:
    """Copy every file the tests use from ``directory`` into ``cache``.

    Raises :class:`FileNotFoundError` naming the first file ``directory``
    lacks, before copying anything.
    """
    for name in FILES:
        if not (directory / name).is_file():
            msg = f"{name} is not in {directory}"
            raise FileNotFoundError(msg)
    return [Path(shutil.copy2(directory / name, cache / name)) for name in FILES]


def download_before_workers(config: pytest.Config) -> None:
    """Download every file in the xdist controller, before workers start.

    A single-process run, or an xdist worker, downloads lazily instead, so a
    run that needs none of the files does not need the network.  A failed
    download prints a warning and lets the run go on: only the tests that
    need a missing file fail.  The warning is a line of the terminal report
    rather than a Python warning, which the ``error`` filter of the test
    configuration would turn into a failure of the whole session.
    """
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return
    if config.getoption("dist", "no") == "no":
        return
    try:
        download_all()
    except (requests.RequestException, OSError) as error:
        cache = skhep_testdata.data.cache_path()
        reporter = config.pluginmanager.get_plugin("terminalreporter")
        reporter.write_line(
            f"WARNING: could not download the scikit-hep-testdata files "
            f"({error}); the tests that need them will fail.  To fill the "
            f"cache {cache} without the network, put {', '.join(FILES)} in a "
            f"directory and run: python tests/skhep_data.py --from <directory>",
            yellow=True,
        )


def main(argv: list[str] | None = None) -> None:
    """Fill the cache, from the network or with ``--from`` from a directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--from",
        dest="directory",
        type=Path,
        help="copy the files from this directory instead of downloading them",
    )
    args = parser.parse_args(argv)
    if args.directory is None:
        paths = download_all()
    else:
        paths = fill_from(args.directory, skhep_testdata.data.cache_path())
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()

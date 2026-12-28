"""Paths to scikit-hep-testdata files, downloaded with retries.

``skhep_testdata.data_path`` downloads a file that the installed package does
not ship from raw.githubusercontent.com on first use, and makes one attempt.
GitHub answers shared CI runners with HTTP 503 when it throttles them, so a
single attempt fails a test for a reason unrelated to pyhs3.  Run as a
script, this module downloads every file the tests use; CI does so before the
tests start.
"""

from __future__ import annotations

import time

import requests
import skhep_testdata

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


if __name__ == "__main__":
    for file in FILES:
        print(data_path(file))

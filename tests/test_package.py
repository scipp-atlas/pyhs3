from __future__ import annotations

import importlib.metadata
import subprocess
import sys

import pyhs3 as m


def test_version():
    assert importlib.metadata.version("pyhs3") == m.__version__


def test_import_does_not_load_matplotlib():
    """matplotlib is an optional extra, needed only by ``pyhs3 plot``."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import pyhs3, sys; assert 'matplotlib' not in sys.modules",
        ],
        check=True,
    )

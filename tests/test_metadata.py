"""
The HS3 version gate of the workspace metadata.

pyhs3 reads documents of HS3 v0.3, which identify themselves with
``"hs3_version": "0.3"``. Versions before 0.3 used three components, such as
``0.2.9``; v0.3 documents must use the two-component form (HS3 v0.3, Metadata,
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.8_metadata.md).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pyhs3 import Workspace
from pyhs3.hifa import from_hifa
from pyhs3.metadata import HS3_VERSION, Metadata


def test_hs3_version_is_0_3():
    assert HS3_VERSION == "0.3"


def test_metadata_accepts_hs3_v0_3():
    assert Metadata(hs3_version="0.3").hs3_version == "0.3"


@pytest.mark.parametrize("version", ["0.2", "0.2.9", "0.3.0", "0.1.0", "1.0", "0.30"])
def test_metadata_rejects_other_versions(version):
    with pytest.raises(ValidationError, match=r"pyhs3 reads HS3 v0\.3") as excinfo:
        Metadata(hs3_version=version)
    message = str(excinfo.value)
    assert f"declares hs3_version '{version}'" in message
    assert "pyhs3 0.5.0 and earlier read HS3 v0.2" in message


def test_workspace_rejects_a_v0_2_document():
    with pytest.raises(ValidationError, match=r"pyhs3 reads HS3 v0\.3"):
        Workspace(metadata={"hs3_version": "0.2"})


def test_from_hifa_writes_the_version_pyhs3_reads():
    spec = {
        "channels": [
            {
                "name": "c",
                "samples": [
                    {
                        "name": "s",
                        "data": [5.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None}
                        ],
                    }
                ],
            }
        ],
        "observations": [{"name": "c", "data": [5.0]}],
        "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    }
    assert from_hifa(spec).metadata.hs3_version == HS3_VERSION

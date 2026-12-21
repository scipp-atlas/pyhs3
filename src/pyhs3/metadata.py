"""
HS3 Metadata implementations.

Provides Pydantic classes for handling HS3 metadata specifications including
package information, authorship, and publication details following the HS3 specification.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

#: The HS3 version pyhs3 reads and writes (`HS3 v0.3, Metadata
#: <https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.8_metadata.md>`_).
HS3_VERSION = "0.3"


class PackageInfo(BaseModel):
    """
    Package information for tracking software dependencies.

    Represents a software package with its name and version that was used
    in the creation or analysis of the HS3 specification.

    Parameters:
        name: Name of the package/software
        version: Version string of the package
    """

    name: str = Field(repr=True)
    version: str = Field(repr=False)


class Metadata(BaseModel):
    """
    HS3 metadata containing version information and optional attribution.

    Contains required HS3 version information along with optional details about
    packages used, authors, publications, and descriptions following the HS3
    metadata specification.

    Parameters:
        hs3_version: Version of the HS3 specification used (required). pyhs3
            reads only ``"0.3"``; a document declaring any other version
            fails validation.
        packages: List of software packages used (optional)
        authors: List of authors or collaborations (optional)
        publications: List of publication identifiers (optional)
        description: Short description or abstract (optional)
    """

    hs3_version: str = Field(..., repr=False)
    packages: list[PackageInfo] | None = Field(default=None, repr=False)
    authors: list[str] | None = Field(default=None, repr=False)
    publications: list[str] | None = Field(default=None, repr=False)
    description: str | None = Field(default=None, repr=False)

    @field_validator("hs3_version")
    @classmethod
    def _check_hs3_version(cls, value: str) -> str:
        # HS3 v0.3 documents declare exactly "0.3": the version has no patch
        # level, and versions before 0.3 used three components such as 0.2.9.
        if value != HS3_VERSION:
            msg = (
                f"pyhs3 reads HS3 v{HS3_VERSION}; this document declares "
                f"hs3_version '{value}'. pyhs3 0.5.0 and earlier read HS3 v0.2."
            )
            raise ValueError(msg)
        return value

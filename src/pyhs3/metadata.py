"""
HS3 Metadata implementations.

Provides Pydantic classes for handling HS3 metadata specifications including
package information, authorship, and publication details following the HS3 specification.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, Field, field_validator

#: The HS3 versions pyhs3 reads, oldest first. A document's ``hs3_version``
#: must equal one of them exactly: HS3 versions from 0.3 on are
#: ``"MAJOR.MINOR"`` with no patch level (`HS3 v0.3, Metadata
#: <https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.8_metadata.md>`_),
#: so ``"0.30"`` is not ``"0.3"``.
SUPPORTED_HS3_VERSIONS = ("0.3",)

#: The HS3 version pyhs3 writes, the newest version it reads.
HS3_VERSION = SUPPORTED_HS3_VERSIONS[-1]


def hs3_version_key(version: str) -> tuple[int, ...]:
    """Order HS3 versions by their components as integers, so ``0.10`` follows ``0.9``."""
    return tuple(int(part) for part in version.split("."))


def declared_hs3_version(metadata: object) -> str | None:
    """Return the version a document's ``metadata`` declares, if pyhs3 reads it.

    ``metadata`` is a mapping, a :class:`Metadata`, or another object with an
    ``hs3_version`` attribute, unvalidated. Anything else, or a version that is
    not a string in ``SUPPORTED_HS3_VERSIONS``, gives ``None``: validating the
    metadata reports that error.
    """
    if isinstance(metadata, Mapping):
        version = metadata.get("hs3_version")
    else:
        version = getattr(metadata, "hs3_version", None)
    if isinstance(version, str) and version in SUPPORTED_HS3_VERSIONS:
        return version
    return None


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
            reads the versions in ``pyhs3.metadata.SUPPORTED_HS3_VERSIONS``;
            a document declaring any other version fails validation.
        packages: List of software packages used (optional)
        authors: List of authors or collaborations (optional)
        publications: List of publication identifiers (optional)
        description: Short description or abstract (optional)
    """

    # Strict, so bytes are not decoded into a version string: the workspace
    # reads the version from the raw input and only recognizes a str.
    hs3_version: str = Field(..., repr=False, strict=True)
    packages: list[PackageInfo] | None = Field(default=None, repr=False)
    authors: list[str] | None = Field(default=None, repr=False)
    publications: list[str] | None = Field(default=None, repr=False)
    description: str | None = Field(default=None, repr=False)

    @field_validator("hs3_version")
    @classmethod
    def _check_hs3_version(cls, value: str) -> str:
        # HS3 v0.3 documents declare exactly "0.3": the version has no patch
        # level, and versions before 0.3 used three components such as 0.2.9.
        if value not in SUPPORTED_HS3_VERSIONS:
            versions = ", ".join(f"v{version}" for version in SUPPORTED_HS3_VERSIONS)
            msg = (
                f"pyhs3 reads HS3 {versions}; this document declares "
                f"hs3_version '{value}'. pyhs3 0.5.0 and earlier read HS3 v0.2."
            )
            raise ValueError(msg)
        return value

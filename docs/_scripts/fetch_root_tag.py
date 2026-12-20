#!/usr/bin/env python3
"""Download and extract ROOT Doxygen tag file."""

# ruff: noqa: T201

from __future__ import annotations

import gzip
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen

# The ROOT Doxygen version is set in one file, read here, by docs/conf.py and
# by the docs CI workflow, which caches the tag file per version.
ROOT_VERSION = (
    (Path(__file__).parent / "ROOT_DOXYGEN_VERSION").read_text(encoding="utf-8").strip()
)

# Paths: the tag file is named after the version, so a checkout that still has
# the tag of an older version downloads the current one.
DOCS_DIR = Path(__file__).parent.parent
TAG_FILE = DOCS_DIR / f"ROOT-{ROOT_VERSION}.tag"
TAG_URL = f"https://root.cern/doc/{ROOT_VERSION}/ROOT.tag.gz"


def main():
    """Download and extract the ROOT tag file if it doesn't exist."""
    # Skip if already exists (idempotent)
    if TAG_FILE.exists():
        print(f"✓ {TAG_FILE} already exists, skipping download")
        return 0

    # Validate URL uses HTTPS for security
    if not TAG_URL.startswith("https://"):
        print(f"✗ URL must start with 'https://': {TAG_URL}", file=sys.stderr)
        return 1

    print(f"Downloading {TAG_URL}...")
    # Extract to a temporary file and rename it only once the copy completes,
    # so a failed download never leaves a partial tag file that the existence
    # check above would then treat as complete.
    partial_file = TAG_FILE.with_name(f"{TAG_FILE.name}.part")
    try:
        with urlopen(TAG_URL) as response:
            if response.status != 200:
                print(f"✗ Failed to download: HTTP {response.status}", file=sys.stderr)
                return 1

            # Decompress gzip directly to file
            with (
                gzip.open(response, "rb") as gz_file,
                partial_file.open("wb") as out_file,
            ):
                shutil.copyfileobj(gz_file, out_file)

        partial_file.replace(TAG_FILE)
        print(f"✓ Downloaded and extracted to {TAG_FILE}")
        return 0

    except Exception as e:  # noqa: BLE001
        partial_file.unlink(missing_ok=True)
        print(f"✗ Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

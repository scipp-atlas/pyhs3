"""Write the CI cache keys that depend on installed packages to $GITHUB_OUTPUT."""

from __future__ import annotations

import os
from pathlib import Path

import pytensor
import skhep_testdata

# newline="\n" keeps Windows from writing "\r\n", which would end up in the
# values.
with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8", newline="\n") as out:
    out.write(f"skhep-testdata={skhep_testdata.__version__}\n")
    out.write(f"pytensor={pytensor.__version__}\n")
    out.write(f"compiledir={pytensor.config.compiledir}\n")

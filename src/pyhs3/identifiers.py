"""
Names that generic expressions can refer to.

HS3 v0.3 requires the names of parameters, variables, functions and
distributions to be identifiers that the generic expression grammar does not
reserve
(https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/1_introduction.md,
"Identifiers").
"""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import AfterValidator

from pyhs3.generic_parse import RESERVED_NAMES

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def check_identifier(name: str) -> str:
    """Require ``name`` to be a name that an expression can refer to.

    The name must match ``[A-Za-z_][A-Za-z0-9_]*`` and be none of
    :data:`~pyhs3.generic_parse.RESERVED_NAMES`.

    >>> from pyhs3.identifiers import check_identifier
    >>> check_identifier("mu_1")
    'mu_1'

    Raises:
        ValueError: If ``name`` is not an identifier or is reserved.
    """
    if _IDENTIFIER.fullmatch(name) is None:
        msg = (
            f"'{name}' is not an identifier: the name of a parameter, variable, "
            f"function or distribution must match {_IDENTIFIER.pattern}"
        )
        raise ValueError(msg)
    if name in RESERVED_NAMES:
        msg = (
            f"'{name}' is reserved by the generic expression grammar and cannot "
            "name a parameter, variable, function or distribution"
        )
        raise ValueError(msg)
    return name


#: A name that generic expressions can refer to, see :func:`check_identifier`.
type Identifier = Annotated[str, AfterValidator(check_identifier)]

__all__ = ("Identifier", "check_identifier")

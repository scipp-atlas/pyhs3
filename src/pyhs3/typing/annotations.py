"""Type annotations for foreign key relationships in HS3 models.

Provides Pydantic v2 validators and serializers for FK fields that:
- Accept string references from JSON
- Accept model instances from Python
- Reject embedded dicts
- Serialize back to strings for JSON output
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, PlainSerializer, WithJsonSchema, WrapValidator
from pydantic_core import core_schema


def _validate_fk(v: Any, handler: core_schema.ValidatorFunctionWrapHandler) -> Any:
    """Accept string references or model instances. Reject dicts.

    Uses handler (Pydantic's core validator) for model instances, providing
    type-specific validation based on the Annotated type.
    """
    if isinstance(v, str):
        return v  # Skip core validation for strings
    if isinstance(v, dict):
        msg = "Embedded objects not allowed in JSON - use string reference"
        raise TypeError(msg)
    return handler(v)  # Validates against the annotated type (e.g. Likelihood)


def ref_name(ref: Any) -> str:
    """Name of an FK reference: the string itself, or a resolved object's ``name``."""
    if isinstance(ref, str):
        return ref
    # Assume it's a BaseModel with a name attribute
    return str(ref.name)


def _serialize_fk(v: Any) -> str | None:
    """Serialize FK to string name."""
    if v is None:
        return None
    return ref_name(v)


def _serialize_fk_list(v: Any) -> list[str | float]:
    """Serialize FK list to list of string names, keeping in-line numbers."""
    return [item if isinstance(item, float) else ref_name(item) for item in v or []]


def make_fk_list_validator(
    model_type: type[BaseModel], *, numbers: bool = False
) -> WrapValidator:
    """Create a type-specific WrapValidator for list FK fields.

    Unlike the single FK validator which delegates to handler for type checking,
    list validators handle items individually and need an explicit type parameter
    since handler validates list[T], not individual T items.

    With ``numbers=True`` an item may also be a finite number given in-line,
    as an entry of a likelihood's ``data`` may (HS3 v0.3, section 2.4).
    """
    expected = "string reference, number or" if numbers else "string reference or"

    def _validate(
        v: Any, _handler: core_schema.ValidatorFunctionWrapHandler
    ) -> list[str | float | BaseModel]:
        if not isinstance(v, list):
            msg = "Expected a list"
            raise TypeError(msg)
        result: list[str | float | BaseModel] = []
        for item in v:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                msg = "Embedded objects not allowed in JSON - use string reference"
                raise TypeError(msg)
            elif isinstance(item, model_type):
                result.append(item)
            elif (
                numbers
                # bool is an int, but JSON true/false is not a number.
                and isinstance(item, int | float)
                and not isinstance(item, bool)
                and math.isfinite(item)
            ):
                result.append(float(item))
            else:
                msg = f"Expected {expected} {model_type.__name__}, got {type(item)}"
                raise TypeError(msg)
        return result

    return WrapValidator(_validate)


# Pre-built annotation components for single FK fields
FKValidator = WrapValidator(_validate_fk)
FKSerializer = PlainSerializer(_serialize_fk)
FKSchema = WithJsonSchema({"type": "string"})

# Pre-built annotation components for list FK fields (validator created per-field via factory)
FKListSerializer = PlainSerializer(_serialize_fk_list)
FKListSchema = WithJsonSchema({"type": "array", "items": {"type": "string"}})

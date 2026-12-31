"""
Exception classes for pyhs3.

Custom exception hierarchy for better error handling and debugging.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import (
    ValidationError,
    ValidationInfo,
    WrapValidator,
)
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError


class HS3Exception(Exception):
    """
    Base exception class for all pyhs3-related errors.

    This serves as the root exception that all other pyhs3 exceptions inherit from,
    allowing users to catch all pyhs3-specific errors with a single except clause.
    """


class ExpressionParseError(HS3Exception):
    """
    Exception raised when a mathematical expression cannot be parsed.

    This typically occurs when:
    - The expression contains invalid syntax
    - Unsupported mathematical operations are used
    - Variable names are malformed
    """


class ExpressionEvaluationError(HS3Exception):
    """
    Exception raised when a parsed expression cannot be evaluated.

    This typically occurs when:
    - Required variables are missing from the evaluation context
    - The expression results in mathematical errors (division by zero, etc.)
    - PyTensor conversion fails
    """


class WorkspaceValidationError(HS3Exception):
    """
    Raised when a workspace fails to validate.

    This typically occurs when:

    - Foreign key references cannot be resolved (e.g. a likelihood references
      a distribution that doesn't exist in the workspace)
    - A JSON file cannot be parsed into a valid workspace
    """


class UnlistedParameterError(WorkspaceValidationError):
    """
    Raised when an analysis violates HS3 section 2.7.

    Every parameter of an analysis's likelihood must be listed in one of the
    analysis domains or be ``const`` in the referenced parameter point. ROOT
    exports commonly reference no parameter point (no ``init``) while marking
    parameters such as ``Lumi`` const in every parameter point.

    Attributes:
        parameters: The offending parameter names, sorted.
        const_parameter_sets: Names of the workspace parameter points in which
            every parameter outside the analysis domains and data is ``const``;
            selecting one of them as the parameter set (which replaces ``init``)
            makes the analysis valid.
    """

    def __init__(
        self, message: str, parameters: list[str], const_parameter_sets: list[str]
    ) -> None:
        """Store the message and the data a caller needs to fix the analysis.

        Args:
            message: Human-readable description of the violation.
            parameters: The offending parameter names, sorted.
            const_parameter_sets: Parameter points in which every parameter
                outside the analysis domains and data is ``const``.
        """
        super().__init__(message)
        self.parameters = parameters
        self.const_parameter_sets = const_parameter_sets


class AnalysisParameterError(WorkspaceValidationError):
    """
    Base for errors that name parameters an analysis must fix before its model builds.

    Attributes:
        parameters: The offending parameter names, sorted.
    """

    def __init__(self, message: str, parameters: list[str]) -> None:
        """Store the message and the names a caller needs to fix the analysis.

        Args:
            message: Human-readable description of the violation.
            parameters: The offending parameter names, sorted.
        """
        super().__init__(message)
        self.parameters = parameters


class MissingInitialValueError(AnalysisParameterError):
    """
    Raised when a free parameter of an analysis has no starting value.

    Every free (non-``const``) parameter of an analysis's likelihood needs a
    value in the referenced parameter point (the analysis ``init``, or the
    caller's override). HS3 does not define a starting value for a parameter
    that only its domain lists.

    Attributes:
        parameters: The free parameter names with no starting value, sorted.
    """


class UnknownParameterOfInterestError(AnalysisParameterError):
    """
    Raised when an analysis names a parameter of interest its likelihood does not use.

    The check runs when a model is built from the analysis, not when the
    workspace loads: a workspace can hold analyses for different signal
    hypotheses, such as a background-only analysis whose parameter of interest
    only a signal patch introduces.

    Attributes:
        parameters: The parameters of interest the likelihood does not use, sorted.
    """


class DuplicateEntityError(HS3Exception):
    """
    Raised when two distinct entities share a single name in the dependency graph.

    Distributions, functions, parameters, constants, and HistFactory modifiers
    all live in one shared name namespace when the computation graph is built.
    Two distinct entities with the same name (for example a function and a
    distribution both named ``shared``, or two distributions named ``model``)
    would silently shadow one another — only the last one built would survive,
    and references to that name would be wired to the wrong node.  This error is
    raised instead so the collision surfaces loudly at model-construction time.

    A parameter declared in ``parameter_points`` that also appears as a graph
    parameter is the *same* logical entity and is not a collision.
    """


def object_label(
    collection: str,
    name: str | None,
    kind: str | None = None,
    index: int | None = None,
    parameters: Sequence[str] | None = None,
) -> str:
    """The label error messages give one object of a collection.

    An object is named by its collection, its name and its ``type``; an
    object without a name, such as an unnamed HistFactory sample, by its
    position in the collection. An unnamed object that names
    ``parameters``, such as a HistFactory modifier, also shows them, which
    tells it apart from its neighbours more readily than its position.

    >>> object_label("distributions", "g", "gaussian_dist")
    "distributions['g'] (gaussian_dist)"
    >>> object_label("samples", None, index=0)
    'samples[0]'
    >>> object_label("modifiers", None, "normfactor", index=1, parameters=["mu"])
    "modifiers[1] (normfactor on 'mu')"
    """
    label = f"{collection}[{name!r}]" if name is not None else f"{collection}[{index}]"
    details = kind or ""
    if name is None and parameters:
        shown = ", ".join(repr(parameter) for parameter in parameters)
        details = f"{details} on {shown}".strip()
    return f"{label} ({details})" if details else label


#: The value of a key or position an input does not have.
_ABSENT = object()


def _child(value: Any, key: str | int) -> Any:
    """The entry of ``value`` at ``key``, or :data:`_ABSENT`.

    ``value`` is part of a document being validated, a mapping or a list as
    the JSON gives them. An object given already validated passes validation
    unchanged, so no error leads into it, and it is not entered.
    """
    if isinstance(key, int):
        if isinstance(value, Sequence) and not isinstance(value, str):
            return value[key] if 0 <= key < len(value) else _ABSENT
        return _ABSENT
    if isinstance(value, Mapping):
        return value.get(key, _ABSENT)
    return _ABSENT


def _string_field(value: Any, key: str) -> str | None:
    """The string ``value`` holds at ``key``, or ``None``."""
    field = _child(value, key)
    return field if isinstance(field, str) else None


def _string_list_field(value: Any, key: str) -> list[str] | None:
    """The list of strings ``value`` holds at ``key``, or ``None``."""
    field = _child(value, key)
    if isinstance(field, list) and all(isinstance(item, str) for item in field):
        return field
    return None


def object_path(loc: tuple[str | int, ...], data: Any) -> str:
    """The location ``loc`` in the document ``data``, its objects named.

    Each object in a list is named by :func:`object_label` from its own
    ``name`` and ``type``, and nested objects are joined by ``" > "``; a
    field follows its object after a dot. A key of the location the
    document does not have is the tag pydantic adds for the branch of a
    union, such as ``normfactor`` or ``str``, and is left out.

    >>> data = {"distributions": [{"name": "g", "type": "gaussian_dist", "sigma": [1]}]}
    >>> object_path(("distributions", 0, "sigma"), data)
    "distributions['g'] (gaussian_dist).sigma"
    """
    segments: list[str] = []
    # The label of the innermost object reached, and the fields and
    # positions after it.
    current = ""
    parts: list[str | int] = []
    value = data
    for key in loc:
        child = _child(value, key)
        if isinstance(key, str) and child is _ABSENT:
            continue
        if (
            isinstance(key, int)
            and isinstance(child, Mapping)
            and parts
            and isinstance(parts[-1], str)
        ):
            # The key before the position names the collection of the object.
            collection = cast(str, parts.pop())
            if current or parts:
                segments.append(_join(current, parts))
            current = object_label(
                collection,
                _string_field(child, "name"),
                _string_field(child, "type"),
                key,
                _string_list_field(child, "parameters"),
            )
            parts = []
        else:
            parts.append(key)
        value = child
    if current or parts:
        segments.append(_join(current, parts))
    return " > ".join(segments)


def _join(label: str, parts: list[str | int]) -> str:
    """``label`` followed by fields after a dot and positions in brackets."""
    text = label
    for part in parts:
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else part
    return text


def _problem(error: ErrorDetails) -> tuple[tuple[str | int, ...], str]:
    """The location of the object ``error`` is about, and what is wrong with it.

    A key the object should not have, or lacks, is named in the problem
    rather than in the location.
    """
    loc = tuple(error["loc"])
    if error["type"] == "extra_forbidden":
        return loc[:-1], f"unknown key {loc[-1]!r}"
    if error["type"] == "missing":
        return loc[:-1], f"missing required key {loc[-1]!r}"
    if error["type"] == "value_error":
        # pydantic prefixes "Value error, " to the message of the ValueError.
        return loc, str(error.get("ctx", {})["error"])
    return loc, error["msg"]


def named_validation_error(exc: ValidationError, data: Any) -> ValidationError:
    """``exc`` with each message naming the objects of ``data`` it is about.

    Each message becomes ``"<path>: <problem>"``, the path as
    :func:`object_path` gives it, such as
    ``distributions['g'] (gaussian_dist): unknown key 'width'``. The type,
    location and input of each error are kept, so code reading them is
    unaffected; the context of each error is dropped, as the rewritten
    message is final.

    A ``duplicate_name`` error of a :class:`~pyhs3.collections.NamedCollection`
    names each duplicated object instead of the collection.
    """
    line_errors: list[InitErrorDetails] = []
    for error in exc.errors():
        if error["type"] == "duplicate_name":
            path = object_path(tuple(error["loc"]), data)
            names = ", ".join(
                object_label(path, name) for name in error.get("ctx", {})["duplicates"]
            )
            message = (
                f"{names}: duplicate name; names must be unique within a collection"
            )
        else:
            loc, problem = _problem(error)
            path = object_path(loc, data)
            message = f"{path}: {problem}" if path else problem
        line_errors.append(
            InitErrorDetails(
                # No context, so pydantic leaves the braces of the message as
                # they are.
                type=PydanticCustomError(
                    error["type"],  # ty: ignore[invalid-argument-type]
                    message,  # ty: ignore[invalid-argument-type]
                ),
                loc=error["loc"],
                input=error["input"],
            )
        )
    return ValidationError.from_exception_data(title=exc.title, line_errors=line_errors)


def custom_error_msg(custom_messages: dict[str, str]) -> Any:
    r"""
    Customize an error message for pydantic validation errors.

    See https://github.com/pydantic/pydantic/discussions/8468.

    Example:

    >>> from typing import Annotated
    >>> from pydantic import BaseModel
    >>> from pydantic.types import StringConstraints
    >>> NameString = Annotated[
    ...     str,
    ...     StringConstraints(pattern=r"^[a-zA-Z0-9]*$"),
    ...     custom_error_msg({"string_pattern_mismatch": "The field {field_name} can only contain letters and numbers."}),
    ... ]
    >>> class Model(BaseModel):
    ...     name: NameString
    >>> Model(name="dog@123")  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ...
    pydantic_core._pydantic_core.ValidationError: 1 validation error for Model
    name
      The field name can only contain letters and numbers. ...
    """

    def _validator(v: Any, next_: Any, ctx: ValidationInfo) -> Any:
        try:
            return next_(v, ctx)
        except ValidationError as exc:
            new_errors: list[InitErrorDetails | ErrorDetails] = []
            for error in exc.errors():
                error["loc"] = error["loc"][1:]  # to skip current location
                custom_message = custom_messages.get(error["type"])
                # Only an error of the value itself, or of an item of it, is
                # rewritten; one from a field inside (e.g. a modifier's type
                # inside a histfactory_dist) keeps the message of its own type.
                own = all(isinstance(key, int) for key in error["loc"])

                if custom_message and own:
                    err_ctx = error.get("ctx", {}).copy()

                    # Add input and ValidationInfo data to context
                    err_ctx["input"] = error["input"]
                    if ctx.data:
                        err_ctx.update(ctx.data)

                    new_error = InitErrorDetails(
                        type=PydanticCustomError(
                            error["type"],  # ty: ignore[invalid-argument-type]
                            custom_message,  # ty: ignore[invalid-argument-type]
                            err_ctx,
                        ),
                        loc=error["loc"],
                        input=error["input"],
                    )

                    new_errors.append(new_error)
                elif custom_message:
                    # Rebuilt from its type alone, pydantic would render the
                    # standard message again and lose one a wrapper inside
                    # gave it; without context its text is kept as it is.
                    new_errors.append(
                        InitErrorDetails(
                            type=PydanticCustomError(
                                error["type"],  # ty: ignore[invalid-argument-type]
                                error["msg"],  # ty: ignore[invalid-argument-type]
                            ),
                            loc=error["loc"],
                            input=error["input"],
                        )
                    )
                else:
                    new_errors.append(error)

            raise ValidationError.from_exception_data(
                title=exc.title,
                line_errors=new_errors,  # ty: ignore[invalid-argument-type]
            ) from None

    return WrapValidator(_validator)

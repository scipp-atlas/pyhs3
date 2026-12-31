"""Generic collection classes for named items."""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from typing import Any, ClassVar, TypeVar

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    RootModel,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from pyhs3.metadata import hs3_version_key

#: The HS3 version of the document being validated. A
#: :class:`~pyhs3.Workspace` sets it while it validates, and only to a version
#: pyhs3 reads; it is ``None`` otherwise.
DOCUMENT_HS3_VERSION: ContextVar[str | None] = ContextVar(
    "DOCUMENT_HS3_VERSION", default=None
)


class HS3Item(BaseModel):
    """Base of the component types an HS3 document can contain.

    Each type records in :attr:`hs3_since` the HS3 version that introduced it.
    A document may use only the types its ``metadata.hs3_version`` defines, so
    a type newer than the document fails validation. The check runs as
    pydantic builds each object, against ``DOCUMENT_HS3_VERSION``, which
    is set only while a :class:`~pyhs3.Workspace` validates. A component built
    on its own is not checked.

    The version is held in a context variable rather than pydantic's
    validation ``context``: ``Workspace(**spec)`` validates with no context,
    and a context the caller passes reaches the components unchanged.
    """

    #: The HS3 version that introduced this type, or ``None`` for a type the
    #: HS3 standard does not define, which is not checked.
    hs3_since: ClassVar[str | None] = None

    #: The label of this type's section in the HS3 standard's Sphinx
    #: inventory, such as ``"hs3.sec:array-distribution"``, or ``None``.
    hs3_ref: ClassVar[str | None] = None

    @model_validator(mode="after")
    def _check_hs3_since(self) -> HS3Item:
        declared = DOCUMENT_HS3_VERSION.get()
        since = type(self).hs3_since
        if declared is None or since is None:
            return self
        if hs3_version_key(since) > hs3_version_key(declared):
            # The document's own name for the type, where it has one.
            label = dict(self).get("type", type(self).__name__)
            msg = f"{label} was added in HS3 {since}; this document declares {declared}"
            raise ValueError(msg)
        return self


class OptionallyNamedModel(HS3Item, ABC):
    """ABC for objects whose ``name`` HS3 makes optional.

    An absent name is ``None`` and is left out when the object is dumped.
    """

    name: str | None = Field(default=None, repr=True, exclude_if=lambda v: v is None)


class NamedModel(OptionallyNamedModel, ABC):
    """ABC for objects that have a name attribute."""

    name: str = Field(..., repr=True)


T = TypeVar("T", bound=OptionallyNamedModel)


def dispatch_on_type(
    base: type[BaseModel], registry: Mapping[str, type[BaseModel]]
) -> WrapValidator:
    """Validate a mapping as the class that ``registry`` names for its ``type``.

    The registry is read at validation time, so a class added to it after
    import is loadable from JSON without redefining any type alias. Instances of
    ``base`` pass through unchanged.

    An unknown ``type`` raises a ``union_tag_invalid`` error carrying ``tag``
    and ``expected_tags``, the same error a pydantic discriminated union raises,
    so :func:`~pyhs3.exceptions.custom_error_msg` can reword it.

    The selected class is validated with the caller's validation ``context``.
    Pydantic does not tell validators whether the caller asked for
    ``strict=True``, so the selected class validates in its own configured
    mode.
    """

    def _validator(
        value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
    ) -> Any:
        if isinstance(value, base):
            return value
        if isinstance(value, Mapping):
            tag = value.get("type")
            cls = registry.get(tag) if isinstance(tag, str) else None
            if cls is None:
                error_type = "union_tag_invalid"
                raise PydanticCustomError(
                    error_type,
                    "Input tag '{tag}' found using 'type' does not match any of the expected tags: {expected_tags}",
                    {"tag": tag, "expected_tags": ", ".join(map(repr, registry))},
                )
            return cls.model_validate(value, context=info.context)
        return handler(value)

    return WrapValidator(_validator)


class NamedCollection(RootModel[list[T]]):
    """Generic collection providing dict-like access to named items.

    Wraps a list of items with a .name attribute. Builds an internal
    name-to-item mapping once at init for O(1) lookups. An item without a
    name is in the list, reachable by position, but not in the mapping.
    """

    _map: dict[str, T] = PrivateAttr(default_factory=dict)

    #: Subclasses set this to ``True`` to reject duplicate item names at
    #: validation time (instead of the default silent last-wins behaviour).
    #: Left ``False`` on the base class so collections that perform their own,
    #: more specific duplicate handling (e.g. :class:`~pyhs3.domains.ProductDomain`
    #: axes) keep their existing error messages.
    _enforce_unique_names: bool = False

    def model_post_init(self, __context: Any, /) -> None:
        """Initialize computed collections after Pydantic validation.

        Raises:
            ValueError: A ``duplicate_name`` ``PydanticCustomError``, if
                ``_enforce_unique_names`` is set and two items share a
                name. Duplicate names would otherwise silently shadow one another
                (last-wins), so collections that opt in fail loudly instead.
                Items without a name never clash.
        """
        named = [(item.name, item) for item in self.root if item.name is not None]
        if self._enforce_unique_names:
            seen: set[str] = set()
            duplicates: list[str] = []
            for name, _ in named:
                if name in seen and name not in duplicates:
                    duplicates.append(name)
                seen.add(name)
            if duplicates:
                # A ``duplicate_name`` error carrying the names, so a
                # workspace can name each duplicated object
                # (:func:`~pyhs3.exceptions.named_validation_error`).
                error_type = "duplicate_name"
                raise PydanticCustomError(
                    error_type,
                    "{collection} contains duplicate item name(s): {names}. "
                    "Names must be unique within a collection.",
                    {
                        "collection": type(self).__name__,
                        "names": ", ".join(repr(name) for name in duplicates),
                        "duplicates": duplicates,
                    },
                )
        self._map = dict(named)

    def __getitem__(self, item: str | int) -> T:
        if isinstance(item, int):
            return self.root[item]
        return self._map[item]

    def get(self, name: str, default: T | None = None) -> T | None:
        """Get an item by name, returning default if not found."""
        return self._map.get(name, default)

    def __contains__(self, name: str) -> bool:
        return name in self._map

    def __iter__(self) -> Iterator[T]:  # ty: ignore[incompatible-method-override]
        return iter(self.root)

    def __len__(self) -> int:
        return len(self.root)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({[item.name for item in self]})"

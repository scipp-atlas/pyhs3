from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import numpy as np
import pytensor.tensor as pt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    RootModel,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pytensor.configdefaults import config
from pytensor.graph.traversal import ancestors

from pyhs3.base import HasDependencies
from pyhs3.collections import OptionallyNamedModel
from pyhs3.context import Context
from pyhs3.distributions.histfactory import interpolations
from pyhs3.exceptions import custom_error_msg
from pyhs3.typing.aliases import TensorVar

if TYPE_CHECKING:
    from pyhs3.distributions.histfactory.kernel import ChannelKernel


class ModifierData(BaseModel):
    """Base class for modifier data."""


class NormSysData(ModifierData):
    """Data for normsys modifier."""

    # An interpolation given in ``data`` instead of on the modifier would
    # otherwise be dropped silently, leaving the channel default in place.
    model_config = ConfigDict(extra="forbid")

    hi: float
    lo: float


class HistoSysDataContents(BaseModel):
    """Contents data for histosys modifier."""

    contents: list[float]


class HistoSysData(ModifierData):
    """Data for histosys modifier."""

    # As for NormSysData: an interpolation in ``data`` is an error.
    model_config = ConfigDict(extra="forbid")

    hi: HistoSysDataContents
    lo: HistoSysDataContents

    @model_validator(mode="after")
    def validate_lengths(self) -> HistoSysData:
        """Validate that hi and lo contents have the same length."""
        if len(self.hi.contents) != len(self.lo.contents):
            msg = f"histosys data contents for hi ({len(self.hi.contents)}) and lo ({len(self.lo.contents)}) must have same length"
            raise ValueError(msg)
        return self


# base modifier
class Modifier(OptionallyNamedModel, HasDependencies, ABC):
    """Base class for modifier effects (multiplicative or additive).

    HS3 v0.3
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md)
    names the ``parameters`` controlling a modifier and, in ``constraints``,
    one constraint distribution (or ``null``) for each of them. The
    constraints add no term to the likelihood: a likelihood containing the
    prediction lists them itself. The ``name`` is optional, "unique within
    this sample"; modifiers that share a parameter are correlated through it.
    """

    # A key the modifier does not define is an error. Ignoring it would change
    # the likelihood silently, e.g. a constraint given under a key pyhs3 does
    # not read would leave the parameter unconstrained.
    model_config = ConfigDict(extra="forbid")

    type: str
    parameters: list[str]
    constraints: list[str | None] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    application: Literal["additive", "multiplicative"] = Field(exclude=True)

    @model_validator(mode="after")
    def _one_constraint_per_parameter(self) -> Modifier:
        if self.constraints is not None and len(self.constraints) != len(
            self.parameters
        ):
            msg = (
                f"{self.type} modifier {self.label} has {len(self.constraints)} "
                f"constraints for {len(self.parameters)} parameters; HS3 needs one "
                "entry per parameter"
            )
            raise ValueError(msg)
        return self

    @property
    def label(self) -> str:
        """The modifier as messages refer to it, by its quoted name or else its parameters.

        >>> NormFactorModifier(parameters=["mu"]).label
        "on 'mu'"
        """
        if self.name is not None:
            return repr(self.name)
        return "on " + ", ".join(repr(parameter) for parameter in self.parameters)

    @property
    def is_multiplicative(self) -> bool:
        """Whether this modifier applies multiplicatively to rates."""
        return self.application == "multiplicative"

    @property
    def is_additive(self) -> bool:
        """Whether this modifier applies additively to rates."""
        return self.application == "additive"

    @property
    def dependencies(self) -> set[str]:
        """Return parameter names this modifier depends on."""
        return set(self.parameters)

    @abstractmethod
    def expression(self, context: Context) -> TensorVar:
        """Return the modifier's contribution (additive term or multiplicative factor)."""

    @abstractmethod
    def add_to_kernel(self, kernel: ChannelKernel, sample: int) -> None:
        """Register this modifier of sample number ``sample`` with ``kernel``.

        The vectorised counterpart of ``apply``: the kernel holds the
        modifier as data and evaluates it with every other modifier of the
        channel (see :class:`~pyhs3.distributions.histfactory.kernel.ChannelKernel`).
        """


# Parameterized modifier base (single parameter)
class ParameterModifier(Modifier, ABC):
    """Base for the modifiers controlled by a single parameter.

    HS3: "For modifiers controlling a single parameter (``histosys``,
    ``normsys``, ``normfactor``), the array ``parameters`` holds a single
    entry, and so does ``constraints`` when present."
    """

    parameters: list[str] = Field(min_length=1, max_length=1)

    @property
    def parameter(self) -> str:
        """The modifier's one parameter."""
        return self.parameters[0]

    @abstractmethod
    def apply(self, context: Context, rates: TensorVar) -> TensorVar:
        """Apply this modifier to the given rates tensor."""


class InterpolatedModifier(ParameterModifier, ABC):
    """Base for the modifiers whose response is set by an interpolation descriptor.

    ``histosys`` and ``normsys`` take an optional ``interpolation``; one that
    omits it uses the ``default_interpolation`` of its channel, which the
    channel hands over with :meth:`resolve_interpolation`. The HS3 v0.3
    HistFactory chapter
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md)
    gives no default of its own: "Implementations must not assume a default
    interpolation of their own".
    """

    interpolation: interpolations.Interpolation | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    _default_interpolation: interpolations.Interpolation | None = PrivateAttr(
        default=None
    )

    def resolve_interpolation(
        self, default: interpolations.Interpolation | None
    ) -> interpolations.Interpolation:
        """Take the channel's ``default_interpolation`` for a modifier without its own.

        Returns:
            The interpolation that applies, :attr:`effective_interpolation`.

        Raises:
            ValueError: If neither this modifier nor its channel gives an
                interpolation.
        """
        self._default_interpolation = default
        return self.effective_interpolation

    @property
    def effective_interpolation(self) -> interpolations.Interpolation:
        """The modifier's own interpolation, else its channel's default.

        Raises:
            ValueError: If neither is given.
        """
        if self.interpolation is not None:
            return self.interpolation
        if self._default_interpolation is None:
            msg = (
                f"{self.type} modifier {self.label} has no 'interpolation' and "
                "its channel has no 'default_interpolation'; HS3 v0.3 requires one"
            )
            raise ValueError(msg)
        return self._default_interpolation


# Multi-parameter modifier base (per-bin parameters)
class ParametersModifier(Modifier, ABC):
    """Base for the modifiers with one parameter per bin, which scales that bin."""

    application: Literal["multiplicative"] = Field("multiplicative", exclude=True)

    def expression(self, context: Context) -> TensorVar:
        """Return stacked tensor of per-bin parameter values."""
        return cast("TensorVar", pt.stack([context[name] for name in self.parameters]))

    def apply(self, context: Context, rates: TensorVar) -> TensorVar:
        """Scale each bin of ``rates``, shape (B,), by its parameter."""
        return cast("TensorVar", rates * self.expression(context))

    def add_to_kernel(self, kernel: ChannelKernel, sample: int) -> None:
        """Register one factor per bin of the sample."""
        kernel.add_bin_factors(sample, self.parameters)


class NormFactorModifier(ParameterModifier):
    """Normalization factor modifier (simple scaling by parameter value)."""

    hs3_since = "0.2"

    type: Literal["normfactor"] = "normfactor"
    application: Literal["multiplicative"] = Field("multiplicative", exclude=True)

    def expression(self, context: Context) -> TensorVar:
        """Return multiplicative factor for normfactor."""
        return context[self.parameter]

    def apply(self, context: Context, rates: TensorVar) -> TensorVar:
        """Apply normfactor modifier (simple scaling by parameter)."""
        return cast("TensorVar", rates * self.expression(context))

    def add_to_kernel(self, kernel: ChannelKernel, sample: int) -> None:
        """Register the parameter as a factor of the sample."""
        kernel.add_normfactor(sample, self.parameter)


class NormSysModifier(InterpolatedModifier):
    """Normalization systematic modifier (with hi/lo interpolation)."""

    hs3_since = "0.2"

    type: Literal["normsys"] = "normsys"
    application: Literal["multiplicative"] = Field("multiplicative", exclude=True)
    data: NormSysData
    _nominal_factor: TensorVar = PrivateAttr()
    _hi_factor_tensor: TensorVar = PrivateAttr()
    _lo_factor_tensor: TensorVar = PrivateAttr()

    def model_post_init(self, __context: Any, /) -> None:
        """Initialize computed collections after Pydantic validation."""
        # Built without creation tracebacks, like the rest of the model's
        # graph (see pyhs3.model.Model.__init__).
        with config.change_flags(traceback__limit=0):
            self._nominal_factor = pt.constant(1.0)
            # PyTensor infers float32 for a float that float32 represents exactly
            # (0.5, 1.5); the interpolation coefficients are built from these
            # constants alone, so they must be float64 to keep float64 precision.
            self._hi_factor_tensor = pt.constant(self.data.hi, dtype="float64")
            self._lo_factor_tensor = pt.constant(self.data.lo, dtype="float64")

    def expression(self, context: Context) -> TensorVar:
        """Return multiplicative factor for normsys.

        The response :math:`I` has the triplet ``(lo, 1, hi)``; the factor is
        :math:`I` for an interpolation of type ``mult`` and :math:`1 + I` for
        type ``add``.
        """
        alpha = context[self.parameter]
        interpolation = self.effective_interpolation
        response = interpolation.response(
            alpha,
            self._nominal_factor,
            self._hi_factor_tensor,
            self._lo_factor_tensor,
        )
        if interpolation.is_additive:
            return cast("TensorVar", self._nominal_factor + response)
        return response

    def apply(self, context: Context, rates: TensorVar) -> TensorVar:
        """Apply normsys modifier (systematic with hi/lo interpolation)."""
        return cast("TensorVar", rates * self.expression(context))

    def add_to_kernel(self, kernel: ChannelKernel, sample: int) -> None:
        """Register the factor of ``(lo, 1, hi)`` as a factor of the sample."""
        kernel.add_normsys(
            sample,
            self.parameter,
            self.effective_interpolation,
            self.data.hi,
            self.data.lo,
        )


class HistoSysModifier(InterpolatedModifier):
    r"""Correlated shape systematic modifier, with hi/lo interpolation bin by bin.

    HS3 v0.3, HistFactory
    (https://hep-statistics-serialization-standard.github.io/chapters/3.3_histfactory/#sec:histfactory):
    in each bin :math:`i` the modifier "is the response function :math:`I`
    for the triplet :math:`(y_-, y_0, y_+) = (\texttt{lo}_i, y_{s,i},
    \texttt{hi}_i)`", and "a response with ``type="add"`` on a ``histosys``
    modifier is an additive modifier :math:`\delta = I` and a response with
    ``type="mult"`` a multiplicative modifier :math:`\kappa = I`". Which of
    the two it is follows the type of :attr:`effective_interpolation`.

    For ``mult``, :math:`I` is anchored at :math:`I(\pm 1) = y_\pm / y_0`,
    which is undefined in a bin with :math:`y_0 = 0`. The spec gives no rule
    for such a bin, and ROOT's ``PiecewiseInterpolation`` evaluates it to NaN
    away from :math:`\alpha = 0`; pyhs3 takes :math:`\kappa = 1` there (see
    :meth:`response`).
    """

    hs3_since = "0.2"

    type: Literal["histosys"] = "histosys"
    # Unused: is_additive and is_multiplicative follow the interpolation's type.
    application: Literal["additive"] = Field("additive", exclude=True)
    data: HistoSysData

    @property
    def is_multiplicative(self) -> bool:
        """Whether the interpolation that applies has type ``mult`` (:math:`\\kappa = I`)."""
        return not self.effective_interpolation.is_additive

    @property
    def is_additive(self) -> bool:
        """Whether the interpolation that applies has type ``add`` (:math:`\\delta = I`)."""
        return self.effective_interpolation.is_additive

    def expression(self, context: Context) -> TensorVar:
        """Return the histosys parameter value for dependency graph evaluation.

        For histosys modifiers, the actual variation calculation happens in
        response() since it depends on the nominal rates. This method returns
        just the parameter value for the dependency graph to track parameter
        dependencies correctly.
        """
        return context[self.parameter]

    def response(self, context: Context, nominal: TensorVar) -> TensorVar:
        r"""The response :math:`I` in each bin: :math:`\delta` for ``add``, :math:`\kappa` for ``mult``.

        Args:
            context: Mapping of names to PyTensor variables.
            nominal: The sample's nominal contents :math:`y_{s,i}`, shape (B,).

        Returns:
            :math:`I` for ``(lo_i, nominal_i, hi_i)``, shape (B,) (or the
            broadcast shape with a non-scalar parameter).

        In a bin with ``nominal_i = 0`` a ``mult`` response is 1: the ratios
        ``hi_i / nominal_i`` and ``lo_i / nominal_i`` it is anchored at are
        undefined there, and 1 leaves the bin's other modifiers as they are.
        """
        alpha = context[self.parameter]
        interpolation = self.effective_interpolation

        # Get hi/lo absolute values, shape (B,)
        hi_absolute = pt.as_tensor_variable(self.data.hi.contents)
        lo_absolute = pt.as_tensor_variable(self.data.lo.contents)

        if interpolation.is_additive:
            return interpolation.response(alpha, nominal, hi_absolute, lo_absolute)
        # In a bin with y_0 = 0, the triplet (1, 1, 1) gives ratios 1, for
        # which every mult response is 1. Replacing all three, not only the
        # ratio, keeps hi / 0 out of the graph, so neither the value nor a
        # gradient through the unselected branch of the switch is NaN.
        empty = pt.eq(nominal, 0.0)
        return interpolation.response(
            alpha,
            pt.switch(empty, 1.0, nominal),
            pt.switch(empty, 1.0, hi_absolute),
            pt.switch(empty, 1.0, lo_absolute),
        )

    def apply(self, context: Context, rates: TensorVar) -> TensorVar:
        """Apply the histosys modifier to the sample's nominal.

        ``rates`` is the sample's nominal, shape (B,): the result is
        ``rates + I`` for ``add`` and ``rates * I`` for ``mult``, with
        :math:`I` from :meth:`response`.
        """
        variation = self.response(context, rates)
        if self.is_additive:
            return cast("TensorVar", rates + variation)
        return cast("TensorVar", rates * variation)

    def add_to_kernel(self, kernel: ChannelKernel, sample: int) -> None:
        """Register the per-bin response to the sample's nominal."""
        kernel.add_histosys(
            sample,
            self.parameter,
            self.effective_interpolation,
            np.asarray(self.data.hi.contents, dtype=np.float64),
            np.asarray(self.data.lo.contents, dtype=np.float64),
        )


class ShapeFactorModifier(ParametersModifier):
    """Shape factor: scales each bin by its own parameter.

    HS3 v0.3: the parameters "are constrained by the distributions named in
    ``constraints``, if given, and free otherwise". The type ``shapesys`` "is
    a deprecated alias of ``shapefactor``"; parsing it warns, and the type a
    document uses is kept when the modifier is dumped.
    """

    hs3_since = "0.2"

    type: Literal["shapefactor", "shapesys"] = "shapefactor"

    @model_validator(mode="after")
    def _warn_deprecated_shapesys(self) -> ShapeFactorModifier:
        if self.type == "shapesys":
            # FutureWarning, not DeprecationWarning: the document's author,
            # not a library developer, is the one who must change it.
            warnings.warn(
                f"Modifier {self.label} uses the type 'shapesys', which HS3 "
                "deprecates; use 'shapefactor' instead",
                FutureWarning,
                stacklevel=2,
            )
        return self


class StatErrorModifier(ParametersModifier):
    """Statistical uncertainty of the templates (Barlow-Beeston lite).

    HS3 v0.3: "It is evaluated exactly like a ``shapefactor``", and its
    ``constraints`` "are authoritative": an implementation "must not derive
    the constraint of a gamma_i, or whether a gamma_i is fixed, from the
    ``errors`` of the samples".
    """

    hs3_since = "0.2"

    type: Literal["staterror"] = "staterror"


class CustomModifier(Modifier):
    """Scales the sample by the value of a function of the workspace.

    HS3 v0.3: "A ``custom`` modifier is a multiplicative modifier that scales
    the sample with the value of an arbitrary function f defined in the
    top-level component ``functions``. The ``name`` of the modifier is the
    name of f. If f depends on the observables, it acts as a shape factor,
    otherwise as a normalization factor. Its parameters are the parameters of
    f; the components ``parameters``, ``data`` and ``constraints`` are not
    used for this type." Only the normalization factor is supported: a
    function of the observables raises :class:`NotImplementedError`.
    """

    hs3_since = "0.3"

    type: Literal["custom"] = "custom"
    # Required here, unlike for the other types: it names the function.
    name: str
    # The function's parameters are the modifier's, so the document gives
    # neither parameters nor constraints; either key is rejected.
    parameters: list[str] = Field(default_factory=list, exclude=True, frozen=True)
    constraints: None = Field(default=None, exclude=True, frozen=True)
    application: Literal["multiplicative"] = Field("multiplicative", exclude=True)

    @field_validator("parameters", "constraints", mode="before")
    @classmethod
    def _reject_unused_keys(cls, _value: Any, info: ValidationInfo) -> Any:
        msg = (
            f"a custom modifier gives {info.field_name}, which HS3 does not use "
            "for this type: its parameters are those of its function"
        )
        raise ValueError(msg)

    @property
    def dependencies(self) -> set[str]:
        """The function this modifier scales its sample by."""
        return {self.name}

    def expression(self, context: Context) -> TensorVar:
        """Return the function's value, the factor of the sample.

        Raises:
            NotImplementedError: If the function depends on an observable,
                the shape-factor case of HS3.
        """
        value = context[self.name]
        graph = set(ancestors([value]))
        leaves = context.parameters
        observables = sorted(
            name
            for name in context.observables
            if name in leaves and leaves[name] in graph
        )
        if observables:
            msg = (
                f"custom modifier {self.name!r} depends on the observable "
                f"{', '.join(observables)}; pyhs3 supports custom modifiers "
                "whose function scales the whole sample only"
            )
            raise NotImplementedError(msg)
        return value

    def apply(self, context: Context, rates: TensorVar) -> TensorVar:
        """Scale ``rates``, shape (B,), by the function's value."""
        return cast("TensorVar", rates * self.expression(context))

    def add_to_kernel(self, kernel: ChannelKernel, sample: int) -> None:
        """Register the function as a factor of the sample."""
        kernel.add_normfactor(sample, self.name)


# Discriminated union of all modifier types.
ModifierType = Annotated[
    NormFactorModifier
    | NormSysModifier
    | HistoSysModifier
    | ShapeFactorModifier
    | StatErrorModifier
    | CustomModifier,
    Field(discriminator="type"),
    custom_error_msg(
        {
            "union_tag_invalid": "Unknown modifier type '{tag}' does not match any of the expected modifier types: {expected_tags}"
        }
    ),
]


class Modifiers(RootModel[list[ModifierType]]):
    """
    Collection of modifiers for a HistFactory sample.

    Manages a set of modifier instances, providing list-like access and
    validation. Handles modifier creation from configuration dictionaries
    and maintains type safety through discriminated unions.
    """

    root: list[ModifierType] = Field(default_factory=list)

    def __iter__(self) -> Iterator[ModifierType]:  # ty: ignore[incompatible-method-override]
        return iter(self.root)

    def __len__(self) -> int:
        return len(self.root)

    def __getitem__(self, index: int) -> ModifierType:
        return self.root[index]

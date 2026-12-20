"""
HS3 Likelihood implementations.

Provides Pydantic classes for handling HS3 likelihood specifications
including likelihood mappings between distributions and data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import numpy.typing as npt
from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    WithJsonSchema,
    model_serializer,
    model_validator,
)

from pyhs3.collections import NamedCollection, NamedModel
from pyhs3.data import BinnedData, DataType, Datum

if TYPE_CHECKING:
    from pyhs3.workspace import Workspace
from pyhs3.distributions.core import Distribution
from pyhs3.typing.annotations import (
    FKListSchema,
    FKListSerializer,
    make_fk_list_validator,
)


class Likelihood(NamedModel):
    """
    Likelihood specification mapping distributions to observations.

    Represents a likelihood function that combines parameterized distributions
    with observations to generate a likelihood function L(θ₁, θ₂, ...).
    The likelihood consists of exactly the terms it lists: one per entry of
    ``distributions``, evaluated on the entry of ``data`` at the same
    position, and one per entry of ``aux_distributions``
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.4_likelihoods.md).

    Attributes:
        name: Custom string identifier for the likelihood
        distributions: Array of strings referencing distributions
        data: Array of strings referencing data or numbers given in-line, one
            per distribution; ``None`` for a pure model, whose distributions
            are paired with no data and contribute no term until data is
            supplied
        aux_distributions: Optional array of distributions that enter without
            paired data, such as constraint terms
    """

    distributions: Annotated[
        list[str] | list[Distribution],
        make_fk_list_validator(Distribution),
        FKListSerializer,
        FKListSchema,
    ] = Field(..., repr=False)
    data: (
        Annotated[
            list[str | float] | list[DataType | float],
            make_fk_list_validator(Datum, numbers=True),
            FKListSerializer,
            WithJsonSchema({"type": "array", "items": {"type": ["string", "number"]}}),
        ]
        | None
    ) = Field(..., repr=False)
    aux_distributions: Annotated[
        list[str] | list[Distribution] | None,
        make_fk_list_validator(Distribution),
        FKListSerializer,
        FKListSchema,
    ] = Field(default=None, repr=False)

    @model_serializer(mode="wrap")
    def _write_data(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Write ``data`` even when it is null and the dump excludes ``None``.

        ``data: null`` marks a pure model; dropping it would write a
        likelihood without its required ``data`` component.
        """
        dumped: dict[str, Any] = handler(self)
        dumped.setdefault("data", self.data)
        return dumped

    def validate_unique_axis_names(self, workspace: Workspace | None = None) -> None:
        """Raise ValueError if any observable axis name appears more than once.

        When *workspace* is provided, unresolved string FK references in ``data``
        are resolved via ``workspace.data`` before checking.  Without a workspace,
        string entries are skipped.
        """
        seen: dict[str, str] = {}
        duplicates: list[str] = []
        for entry in self.data or []:
            if isinstance(entry, str):
                if workspace is None or workspace.data is None:
                    continue
                datum = workspace.data.get(entry)
                if datum is None:
                    continue
            elif isinstance(entry, float):
                # A number given in-line has no axes.
                continue
            else:
                datum = entry
            for axis in datum.axes or []:
                if axis.name in seen:
                    duplicates.append(
                        f"'{axis.name}' in '{datum.name}' and '{seen[axis.name]}'"
                    )
                else:
                    seen[axis.name] = datum.name
        if duplicates:
            msg = (
                f"Likelihood '{self.name}' has duplicate observable axis names: "
                + ", ".join(duplicates)
            )
            raise ValueError(msg)

    def data_arrays(self) -> dict[str, npt.NDArray[np.float64]]:
        """Observable data as numpy arrays keyed by axis name.

        Returns a dict mapping each observable axis name to a 1-D float64 array
        of event values.  Only data entries with both ``axes`` and ``entries``
        are included (i.e. :class:`~pyhs3.data.UnbinnedData`).

        Suitable for passing directly to compiled or JAX functions::

            fn(**likelihood.data_arrays(), **params)
        """
        result: dict[str, npt.NDArray[np.float64]] = {}
        # self.data is guaranteed FK-resolved (no string entries after workspace construction).
        for datum in self.data or []:
            # A number given in-line has no axes.
            if isinstance(datum, str | float) or datum.axes is None:
                continue
            entries = getattr(datum, "entries", None)
            if entries is None:
                continue
            entries_arr = np.asarray(entries, dtype=np.float64)
            n_axes = len(datum.axes)
            if entries_arr.size == 0:
                entries_arr = entries_arr.reshape(0, n_axes)
            for ax_idx, axis in enumerate(datum.axes):
                result[axis.name] = entries_arr[:, ax_idx]
        return result

    def distribution_names(self) -> list[str]:
        """Names of the distributions this likelihood evaluates, auxiliary ones included."""
        return [
            dist if isinstance(dist, str) else dist.name
            for dist in [*self.distributions, *(self.aux_distributions or [])]
        ]

    def binned_observed_inputs(self) -> dict[str, BinnedData]:
        """Binned data keyed by the ``{distribution}_observed`` input it supplies.

        A distribution paired with :class:`~pyhs3.data.BinnedData` (a HistFactory
        channel, for example) reads its observed bin counts from the input named
        ``{distribution}_observed``. These inputs are data, not parameters.
        """
        if self.data is None:
            return {}
        # zip() joins str and Distribution to object for mypy; narrow on the class.
        return {
            f"{dist.name if isinstance(dist, Distribution) else str(dist)}_observed": datum
            for dist, datum in zip(self.distributions, self.data, strict=True)
            if isinstance(datum, BinnedData)
        }

    @model_validator(mode="after")
    def validate_distributions_data_pairing(self) -> Likelihood:
        """Validate that distributions and data are properly paired."""
        if self.data is not None and len(self.distributions) != len(self.data):
            msg = (
                f"Likelihood '{self.name}': distributions and data must have the same length, "
                f"got {len(self.distributions)} distributions and {len(self.data)} data entries"
            )
            raise ValueError(msg)
        if len(self.distributions) == 0 and not self.aux_distributions:
            msg = (
                f"Likelihood '{self.name}': must have at least one distribution/data pair "
                f"or provide aux_distributions"
            )
            raise ValueError(msg)
        return self


class Likelihoods(NamedCollection[Likelihood]):
    """
    Collection of HS3 likelihood specifications.

    Manages a set of likelihood instances that define mappings between
    distributions and observations for statistical inference.
    Provides dict-like access to likelihoods by name.
    """

    root: list[Likelihood] = Field(default_factory=list)

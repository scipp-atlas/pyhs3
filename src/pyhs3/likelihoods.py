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

from pyhs3.axes import Axis
from pyhs3.collections import NamedCollection, NamedModel
from pyhs3.data import BinnedData, CombinedData, DataType, Datum

if TYPE_CHECKING:
    from pyhs3.workspace import Workspace
from pyhs3.distributions.core import Distribution
from pyhs3.exceptions import object_label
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

    hs3_since = "0.2"
    hs3_ref = "hs3.sec:likelihoods"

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
        """Raise ValueError if data sets disagree on an observable axis of the same name.

        A model has one input per observable, so an axis name may occur in
        several data sets only with the same axis and the same observed
        values (:meth:`~pyhs3.data.Datum.axis_values`), as for a data set
        paired twice or for the variates of identical factors of a combined
        distribution (HS3 v0.3, section 2.3,
        https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.3_data.md).

        When *workspace* is provided, unresolved string FK references in ``data``
        are resolved via ``workspace.data`` before checking.  Without a workspace,
        string entries are skipped.
        """
        seen: dict[str, tuple[str, tuple[Axis, tuple[Any, ...]]]] = {}
        duplicates: list[str] = []
        for entry in self.data or []:
            if isinstance(entry, str):
                if workspace is None or workspace.data is None:
                    continue
                datum = workspace.data.get(entry)
                if datum is None:
                    continue
            elif isinstance(entry, int | float):
                # A number given in-line has no axes.
                continue
            else:
                datum = entry
            for name, observed in datum.axis_values().items():
                if name not in seen:
                    seen[name] = (datum.name, observed)
                elif seen[name][1] != observed:
                    duplicates.append(
                        f"'{name}' in '{datum.name}' and '{seen[name][0]}'"
                    )
        if duplicates:
            msg = (
                f"{object_label('likelihoods', self.name)}: has duplicate observable axis names "
                "with different axes or observed values: " + ", ".join(duplicates)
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
            # A number given in-line has no axes, and neither has combined
            # data: Workspace.model pairs its sub-data sets instead.
            if (
                isinstance(datum, str | int | float | CombinedData)
                or datum.axes is None
            ):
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
        return {
            f"{dist.name if isinstance(dist, Distribution) else str(dist)}_observed": datum
            for dist, datum in zip(self.distributions, self.data, strict=True)
            if isinstance(datum, BinnedData)
        }

    @model_validator(mode="after")
    def validate_distributions_data_pairing(self) -> Likelihood:
        """Validate that distributions and data are properly paired."""
        if self.data is not None and len(self.distributions) != len(self.data):
            # A workspace names the likelihood in front of the message.
            msg = (
                "distributions and data must have the same length, "
                f"got {len(self.distributions)} distributions and {len(self.data)} data entries"
            )
            raise ValueError(msg)
        if len(self.distributions) == 0 and not self.aux_distributions:
            msg = (
                "must have at least one distribution/data pair "
                "or provide aux_distributions"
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

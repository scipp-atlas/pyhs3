"""
Batched evaluation of distribution families.

Provides :class:`BatchableDistribution`, the base class of distribution types
whose instances :class:`~pyhs3.Model` builds together as one family, and the
helpers that stack the members' inputs.
"""

from __future__ import annotations

import logging
import re
from abc import ABC
from collections.abc import Sequence
from typing import Self, cast

import pytensor.tensor as pt
from pytensor.tensor.shape import specify_shape

from pyhs3.context import Context
from pyhs3.distributions.core import Distribution
from pyhs3.typing.aliases import TensorVar

log = logging.getLogger(__name__)

# A key of Evaluable._parameters: a field name, or ``field[i]`` for element
# ``i`` of a list-valued field (keys of nested fields match neither).
_FIELD_KEY = re.compile(r"(\w+)(?:\[(\d+)\])?")


class BatchableDistribution(Distribution, ABC):
    """
    A distribution type whose instances can be evaluated together, as one family.

    The distribution counterpart of
    :class:`~pyhs3.functions.BatchableFunction`: :class:`~pyhs3.Model` groups
    the instances of a batchable type that feed the same root distribution into
    one family node and builds all of them with a single call to
    :meth:`batch_log_expressions`.

    Inheriting this class asserts that the type's ``log_likelihood``,
    ``likelihood`` and ``normalization_expression`` are elementwise in every
    parameter: evaluated with each parameter replaced by a stack of the
    members' values along a new leading axis, they return the members' results
    stacked along that axis.  The default :meth:`batch_log_expressions` relies
    on that and needs no code in the subclass.

    The built-in distributions whose math is elementwise inherit this class,
    so :class:`~pyhs3.Model` batches their per-event densities unless it is
    built with ``batch_distributions=False``.  A type whose normalization is
    split at :meth:`~Distribution.breakpoints` does not: batched, its
    breakpoints are no longer scalars and the split falls back to the single
    rule.  See ``docs/explanation/batched_families.rst``.
    """

    @classmethod
    def batch_log_expressions(
        cls, members: Sequence[Self], context: Context
    ) -> dict[str, TensorVar]:
        """
        Build every member's log-space expression with one evaluation of the class's math.

        Fields that name the same input for every member (typically the
        observable) are kept as they are.  Every other field is replaced by a
        stack of the members' scalar inputs placed on the parameter-batch
        axis: an observable enters as an ``(N, 1)`` view whose last axis is
        that batch axis (length 1 for scalar parameters), so the stack has
        shape ``(1, K)`` for ``K`` members and the log density comes out
        ``(N, K)``.  Normalization works unchanged, since Gauss-Legendre
        quadrature also sums over axis 0.  One :meth:`log_expression` of a
        member whose fields name those stacks, normalization included, is
        then split along the last axis into one ``(N, 1)`` expression per
        member.  A list-valued field is stacked element by element.

        Members are first split by the non-scalar inputs their fields name,
        and each such group is batched on its own; a group of one member is
        simply that member's :meth:`log_expression`.  Members whose inputs
        are all scalars (a constraint on parameters) are each built with
        their own :meth:`log_expression`: :attr:`~pyhs3.Model.log_prob` sums
        the scalar constraints of an :attr:`~Distribution.elementwise` type
        from one stack already.  If a shared input of a group is not
        ``(N, 1)``-like (its last axis already batches parameters), each of
        its members is built with its own :meth:`log_expression` and the
        reason is logged at debug level.

        Args:
            members: Instances of this class with the same observables.
            context: Built tensors by name.

        Returns:
            dict[str, TensorVar]: Log-space expression per member name, equal
            to that member's ``log_expression(context)`` up to rounding.
        """
        groups: dict[tuple[tuple[str, str | None], ...], list[Self]] = {}
        for member in members:
            signature = tuple(
                (key, name if context[name].ndim != 0 else None)
                for key, name in member._parameters.items()  # pylint: disable=protected-access
            )
            groups.setdefault(signature, []).append(member)
        outputs: dict[str, TensorVar] = {}
        for signature, group in groups.items():
            if all(name is None for _, name in signature):
                # Constraints on parameters stay scalar expressions of their
                # own, for Model.log_prob to stack by type.
                outputs.update({m.name: m.log_expression(context) for m in group})
                continue
            if len(group) > 1:
                outputs.update(cls._batch_log_expressions_of_one_shape(group, context))
                continue
            if len(members) > 1:
                log.debug(
                    "%s '%s' is built on its own, not batched: no other member "
                    "uses the same non-scalar inputs",
                    cls.__name__,
                    group[0].name,
                )
            outputs[group[0].name] = group[0].log_expression(context)
        return outputs

    @classmethod
    def _family_layout(
        cls, members: Sequence[Self], context: Context
    ) -> tuple[str | None, dict[str, list[str]], int]:
        """Work out how members of one shape stack (see :meth:`_batch_log_expressions_of_one_shape`).

        Returns ``(reason, differing, shared_ndim)``: why the members cannot be
        batched (``None`` if they can), the input names of each field that
        differs between members, and the largest ``ndim`` of their shared inputs.
        """
        keys = list(members[0]._parameters)  # pylint: disable=protected-access
        differing: dict[str, list[str]] = {}
        # Every group has a shared non-scalar input (batch_log_expressions
        # builds the others member by member), so this ends up >= 2.
        shared_ndim = 0
        if not all(_FIELD_KEY.fullmatch(key) for key in keys):
            return "it has nested fields", differing, shared_ndim
        for key in keys:
            names = [m._parameters[key] for m in members]  # pylint: disable=protected-access
            if len(set(names)) > 1:
                differing[key] = names
                continue
            tensor = context[names[0]]
            if tensor.ndim == 1 or (
                tensor.ndim > 1 and not tensor.type.broadcastable[-1]
            ):
                reason = f"its shared '{key}' input has no length-1 batch axis"
                return reason, differing, shared_ndim
            shared_ndim = max(shared_ndim, tensor.ndim)
        # A stacked variate has no name in context.normalization_ranges, so
        # the stand-in would drop the members' ranges from their normalization.
        ranges, variates = context.normalization_ranges, members[0].variates
        if any(name in ranges for key in variates for name in differing.get(key, ())):
            reason = "a variate has a normalization range from the domains"
            return reason, differing, shared_ndim
        return None, differing, shared_ndim

    @classmethod
    def _batch_log_expressions_of_one_shape(
        cls, members: Sequence[Self], context: Context
    ) -> dict[str, TensorVar]:
        """Batch members whose fields name the same non-scalar inputs (see :meth:`batch_log_expressions`)."""
        # batch_log_expressions groups members by their fields and the names of
        # their non-scalar inputs, so every member has the same keys, and a
        # field whose input names differ between members is scalar for each.
        first = members[0]
        reason, differing, shared_ndim = cls._family_layout(members, context)
        if reason is not None:
            for member in members:
                log.debug(
                    "%s '%s' is built on its own, not batched: %s",
                    cls.__name__,
                    member.name,
                    reason,
                )
            return {m.name: m.log_expression(context) for m in members}
        if not differing:
            # Every field names the same inputs: the members are one expression.
            shared = first.log_expression(context)
            return {m.name: shared for m in members}

        batched_context = context.copy()
        fields = first.model_dump()
        for key, names in differing.items():
            placeholder = f"__family__{first.name}__{key}"
            stacked = pt.stack([context[name] for name in names])  # (K,)
            # (1, ..., 1, K): the members ride on the shared inputs' last
            # (parameter-batch) axis.
            stacked = stacked.dimshuffle(*(["x"] * (shared_ndim - 1)), 0)
            batched_context.add_parameter(placeholder, cast(TensorVar, stacked))
            field_name, index = cast(re.Match[str], _FIELD_KEY.fullmatch(key)).groups()
            if index is None:
                fields[field_name] = placeholder
            else:
                fields[field_name][int(index)] = placeholder
        fields["name"] = f"__family__{first.name}"
        batched = type(first).model_validate(fields).log_expression(batched_context)
        k = len(members)
        last = batched.ndim - 1
        pieces = (
            pt.split(batched, [1] * k, n_splits=k, axis=last) if k > 1 else [batched]
        )
        outputs = {}
        for member, piece in zip(members, pieces, strict=True):
            # Restore the member's own (N, 1) shape, length-1 batch axis included.
            outputs[member.name] = cast(
                TensorVar, specify_shape(piece, (None,) * last + (1,))
            )
        return outputs

# pylint: disable=too-many-lines
"""
HS3 Functions implementation.

Provides classes for handling HS3 functions including product functions,
generic functions with mathematical expressions, and interpolation functions.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pydantic import (
    Field,
    model_serializer,
)
from pytensor.gradient import grad, jacobian
from pytensor.graph.traversal import ancestors
from pytensor.scalar import upcast
from pytensor.tensor.shape import specify_shape
from pytensor.tensor.variable import TensorConstant

from pyhs3.base import DecayType, ResolutionModel, balanced_product, balanced_sum
from pyhs3.context import Context
from pyhs3.distributions.histfactory import HistFactoryPrediction
from pyhs3.distributions.histfactory.interpolations import Interpolation
from pyhs3.distributions.histogram import HistogramData
from pyhs3.distributions.mathematical import polynomial
from pyhs3.domains import ProductDomain
from pyhs3.functions.core import BatchableFunction, Function
from pyhs3.generic_parse import GenericExpressionMixin
from pyhs3.normalization import gauss_legendre_integral
from pyhs3.tensorutils import is_scalar_multiplicative_identity
from pyhs3.typing.aliases import TensorVar
from pyhs3.typing.annotations import FKSchema, FKSerializer, FKValidator

log = logging.getLogger(__name__)


def _pad_to_ndim(var: TensorVar, ndim: int) -> TensorVar:
    """Prepend broadcastable axes to ``var`` until it has ``ndim`` dimensions."""
    if var.ndim == ndim:
        return var
    pattern = ("x",) * (ndim - var.ndim) + tuple(range(var.ndim))
    return cast(TensorVar, var.dimshuffle(pattern))


def _constant_to_ndim(var: TensorVar, ndim: int) -> npt.NDArray[np.float64]:
    """The float64 value of the constant ``var`` with axes prepended to ``ndim``."""
    data = np.asarray(cast(TensorConstant[Any], var).data, dtype=np.float64)
    return data.reshape((1,) * (ndim - data.ndim) + data.shape)


def _asym_interpolation(
    theta: TensorVar, kappa_sum: float, kappa_diff: float
) -> TensorVar:
    """
    Implement asymmetric interpolation for ProcessNormalization.

    Based on the jaxfit implementation:
    https://github.com/nsmith-/jaxfit/blob/8479cd73e733ba35462287753fab44c0c560037b/src/jaxfit/roofit/combine.py#L197
    and CMS Combine's ``ProcessNormalization::logKappaForX`` logic.

    The shift is

    .. math::

        \\text{shift} = \\tfrac{1}{2}\\left(
            \\kappa_\\text{diff}\\,\\theta
            + \\kappa_\\text{sum}\\,\\theta\\,\\text{smoothStep}(\\theta)
        \\right)

    where ``smoothStep`` is the CMS smooth-step function

    .. math::

        \\text{smoothStep}(\\theta) = \\begin{cases}
            \\theta\\,(3\\theta^4 - 10\\theta^2 + 15)/8 & |\\theta| < 1 \\\\
            \\operatorname{sign}(\\theta) & |\\theta| \\geq 1
        \\end{cases}

    The factor multiplying ``kappa_sum`` is therefore
    :math:`\\theta\\cdot\\text{smoothStep}(\\theta)`, a smooth approximation of
    :math:`|\\theta|` that is ``0`` at :math:`\\theta=0`, equals ``1`` at
    :math:`|\\theta|=1`, and matches the first derivative of :math:`|\\theta|`
    at the boundary.

    Args:
        theta: The nuisance parameter value
        kappa_sum: logKappaHi + logKappaLo
        kappa_diff: logKappaHi - logKappaLo

    Returns:
        The interpolated shift value
    """
    # smoothStep(theta) for |theta| < 1: theta * (3*theta^4 - 10*theta^2 + 15) / 8
    # The factor multiplying kappa_sum is theta * smoothStep(theta), which for
    # |theta| < 1 equals theta^2 * (3*theta^4 - 10*theta^2 + 15) / 8 and for
    # |theta| >= 1 equals |theta| (a smooth approximation of |theta|).
    theta_sq = theta * theta
    theta_quad = theta_sq * theta_sq
    poly_result = theta_sq * (3.0 * theta_quad - 10.0 * theta_sq + 15.0) / 8.0

    # Linear behaviour for |theta| >= 1: theta * sign(theta) == |theta|
    linear_result = pt.abs(theta)

    # Choose between polynomial and linear based on |theta|
    abs_theta = pt.abs(theta)
    smooth_function = cast(
        TensorVar, pt.switch(abs_theta < 1.0, poly_result, linear_result)
    )

    # Final asymmetric interpolation formula
    return cast(TensorVar, 0.5 * (kappa_diff * theta + kappa_sum * smooth_function))


class SumFunction(Function):
    """Sum function that adds summands together."""

    hs3_since = "0.2"
    hs3_ref = "hs3.sum"

    type: Literal["sum"] = Field(default="sum", repr=False)
    summands: list[int | float | str] = Field(..., repr=False)

    def _expression(self, context: Context) -> TensorVar:
        """
        Evaluate the sum function.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: PyTensor expression representing the sum of all summands.
        """
        terms = self.get_parameter_list(context, "summands")
        return balanced_sum(terms, pt.constant(0.0))


class ProductFunction(Function):
    """Product function that multiplies factors together."""

    hs3_since = "0.2"
    hs3_ref = "hs3.product"

    type: Literal["product"] = Field(default="product", repr=False)
    factors: list[int | float | str] = Field(..., repr=False)

    def _expression(self, context: Context) -> TensorVar:
        """
        Evaluate the product function.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: PyTensor expression representing the product of all factors.
        """
        if not self.factors:
            return pt.constant(1.0)

        # Get list of factors using flattened parameter keys
        factor_values = self.get_parameter_list(context, "factors")
        kept = [factor_values[0]]
        # dtype of the product of the kept factors, as Mul would upcast it
        result_dtype = kept[0].dtype

        for factor_value in factor_values[1:]:
            if (
                is_scalar_multiplicative_identity(factor_value)
                and factor_value.dtype == result_dtype
            ):
                continue

            if (
                len(kept) == 1
                and is_scalar_multiplicative_identity(kept[0])
                and result_dtype == factor_value.dtype
            ):
                kept = [factor_value]
                continue

            kept.append(factor_value)
            result_dtype = upcast(result_dtype, factor_value.dtype)

        return balanced_product(kept, kept[0])


class GenericFunction(GenericExpressionMixin, Function):
    """
    Generic function with custom mathematical expression.

    Evaluates a mathematical expression written in the HS3 generic expression
    grammar (see :mod:`pyhs3.generic_parse`): arithmetic, comparisons, logical
    operators, ``ifelse`` and the grammar's functions and constants.

    The expression is parsed once during initialization and converted to
    a PyTensor computation graph for efficient evaluation.

    Parameters:
        name (str): Name of the function.
        expression (str): Mathematical expression string to evaluate.

    Examples:
        >>> func = GenericFunction(name="quadratic", expression="x^2 + 2*x + 1")
        >>> func = GenericFunction(name="sinusoid", expression="sin(x) * exp(-t)")
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.generic-function"

    type: Literal["generic"] = Field(default="generic", repr=False)

    def _expression(self, context: Context) -> TensorVar:
        """
        Evaluate the generic function expression.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: PyTensor expression representing the parsed mathematical expression.
        """
        return self._eval_expression(context)


class PolynomialFunction(Function):
    r"""
    Polynomial function.

    Evaluates the polynomial of the HS3 ``polynomial`` function, the
    :class:`~pyhs3.distributions.mathematical.PolynomialDist` formula without
    normalization:

    .. math::

        f(x; a_0, a_1, \ldots, a_n) = \sum_{i=0}^n a_i x^i

    Parameters:
        x: Input variable name.
        coefficients: Coefficients :math:`a_0, a_1, \ldots`, starting from
            :math:`a_0`, each a parameter name or a number.

    ROOT Reference:
        :root:`RooPolyVar`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.polynomial-function"

    type: Literal["polynomial"] = Field(default="polynomial", repr=False)
    x: str | float | int = Field(..., repr=False)
    coefficients: list[str | float | int] = Field(..., repr=False)

    def _expression(self, context: Context) -> TensorVar:
        """
        Evaluate the polynomial function.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: PyTensor expression of the polynomial, with the shape of ``x``.
        """
        x = context[self._parameters["x"]]
        return polynomial(x, self.get_parameter_list(context, "coefficients"))


class InterpolationFunction(BatchableFunction):
    r"""
    Piecewise interpolation function implementation.

    Implements ROOT's PiecewiseInterpolation logic to morph between nominal
    and variation distributions based on nuisance parameter values. Each
    entry carries an HS3 v0.3 interpolation descriptor
    (:class:`~pyhs3.distributions.histfactory.interpolations.Interpolation`)
    that sets its response function.

    HS3 Reference:
        Note: Interpolation functions are not explicitly defined in the current HS3 specification.
        Their descriptors are those of the HistFactory ``histosys`` and ``normsys`` modifiers.

    Mathematical Formulations:
        For entries of type ``add``:

        .. math::

            \text{result} = \text{nominal} + \sum_i I_i(\theta_i; \text{low}_i, \text{nominal}, \text{high}_i)

        For entries of type ``mult``:

        .. math::

            \text{result} = \text{nominal} \times \prod_i I_i(\theta_i; \text{low}_i, \text{nominal}, \text{high}_i)

    Parameters:
        name: Name of the function
        high: High variation parameter names
        low: Low variation parameter names
        nom: Nominal parameter name
        interpolations: Interpolation descriptor of each entry
        positiveDefinite: Whether function should be positive definite
        vars: Variable names this function depends on (nuisance parameters)
    """

    type: Literal["interpolation"] = Field(default="interpolation", repr=False)
    high: list[str] = Field(..., repr=False)
    low: list[str] = Field(..., repr=False)
    nom: str = Field(..., repr=False)
    interpolations: list[Interpolation] = Field(..., repr=False)
    positiveDefinite: bool = Field(..., repr=False)
    vars: list[str] = Field(..., repr=False)

    def _expression(self, context: Context) -> TensorVar:
        r"""
        Evaluate the interpolation function.

        Implements ROOT's PiecewiseInterpolation algorithm following the mathematical
        formulations described in the class docstring. The algorithm proceeds as:

        1. Start with nominal value: :math:`\text{result} = \text{nominal}`
        2. For each nuisance parameter :math:`\theta_i`, compute interpolation contribution :math:`I_i(\theta_i)`
        3. Combine contributions based on interpolation mode:
           - **Additive entries** (type ``add``): :math:`\text{result} += I_i(\theta_i)`
           - **Multiplicative entries** (type ``mult``): :math:`\text{result} \times= I_i(\theta_i)`
        4. Apply positive definite constraint: :math:`\text{result} = \max(\text{result}, 0)` if requested

        Args:
            context: Mapping of names to pytensor variables containing:
                - Nominal parameter (referenced by `nom`)
                - High/low variation parameters (referenced by `high`/`low` lists)
                - Nuisance parameters (referenced by `vars` list)

        Returns:
            PyTensor expression representing the interpolated result

        Note:
            The evaluation order ensures that all interpolation contributions are properly
            combined according to their mathematical modes before applying constraints.
        """
        # Start with nominal value
        nominal = context[self.nom]
        result = nominal

        for additive, run in self._entry_runs():
            by_interpolation: dict[Interpolation, list[int]] = {}
            for i in run:
                by_interpolation.setdefault(self.interpolations[i], []).append(i)
            terms = [
                (
                    len(indices),
                    self._stacked_contribution(
                        interpolation, indices, nominal, context
                    ),
                )
                for interpolation, indices in by_interpolation.items()
            ]
            if additive:
                # Each term has shape (K_interp, *batch); summing over the entry
                # axis gives shape (*batch).
                result = balanced_sum(
                    [result, *(pt.sum(term, axis=0) for _, term in terms)],
                    result,
                )
            else:
                # Product over the entry axis of each (K_interp, *batch) factor
                # tensor, giving shape (*batch).  no_zeros_in_input=True makes
                # the gradient the elementwise prod / factor instead of going
                # through ProdWithoutZeros (no JAX dispatch, no second
                # derivative).  Splitting the factors into one row per entry
                # would avoid that too, but autodiff then scatters every row's
                # gradient back with an IncSubtensor, which with thousands of
                # entries makes the gradient graph very slow to compile.  A
                # factor of exactly zero (a multiplicative yield of zero) gives
                # a non-finite gradient.
                # One n-ary Mul per run: the nominal (or running total) times
                # every descriptor group's product.  The Python loop only builds
                # a fixed graph over the few descriptor groups; each pt.prod reduces
                # all of its group's entries in one vectorised op.
                result = pt.mul(
                    result,
                    *(
                        pt.prod(term, axis=0, no_zeros_in_input=True)
                        for _, term in terms
                    ),
                )

        # Apply positive definite constraint if requested
        if self.positiveDefinite:
            result = pt.maximum(result, 0.0)

        return result

    def _entry_runs(self) -> list[tuple[bool, list[int]]]:
        """Group entry indices into consecutive runs of the same kind.

        Entries are applied in order (``add`` entries add to the running total,
        ``mult`` entries scale it), so interleaved additive and
        multiplicative entries do not commute.  Within a consecutive run of the
        same kind they do, so each run is evaluated with one vectorised
        expression per interpolation descriptor instead of one expression per entry.
        This keeps the graph size independent of the number of entries.

        Entries whose index exceeds the ``high``/``low``/``interpolations``
        lists are skipped with a warning.

        Returns:
            ``(additive, indices)`` pairs in entry order.
        """
        runs: list[tuple[bool, list[int]]] = []
        for i in range(len(self.vars)):
            if (
                i >= len(self.high)
                or i >= len(self.low)
                or i >= len(self.interpolations)
            ):
                log.warning(
                    "Parameter index %d exceeds variation lists for function %s",
                    i,
                    self.name,
                )
                continue
            additive = self.interpolations[i].is_additive
            if runs and runs[-1][0] == additive:
                runs[-1][1].append(i)
            else:
                runs.append((additive, [i]))
        return runs

    def _stacked_contribution(
        self,
        interpolation: Interpolation,
        indices: list[int],
        nominal: TensorVar,
        context: Context,
    ) -> TensorVar:
        """Evaluate the contributions of several same-descriptor entries at once.

        Stacks the entries' parameters and variations along a new leading axis
        and evaluates the elementwise interpolation formula once.

        Args:
            interpolation: Interpolation descriptor shared by all ``indices``.
            indices: Entry positions in ``vars``/``high``/``low``.
            nominal: Nominal value, shape ``(*batch)`` or scalar.
            context: Mapping of names to PyTensor variables.

        Returns:
            Contributions of shape ``(K, *batch)`` with ``K = len(indices)``;
            row ``k`` is the response :math:`I` of ``interpolation`` for
            ``indices[k]``.
        """
        columns = [
            [context[names[i]] for i in indices]
            for names in (self.vars, self.low, self.high)
        ]
        # Entries may mix scalars and batched (M,) vectors; give them a common
        # shape before stacking so the leading axis indexes entries only.
        ndim = max(nominal.ndim, *(var.ndim for column in columns for var in column))
        constants = [nominal, *columns[1], *columns[2]]
        if all(isinstance(var, TensorConstant) for var in constants):
            # Constant nominal and variations are stacked in NumPy, so that the
            # response precomputes its coefficients from them; only the
            # parameters are stacked in the graph.  lows/highs: (K, *s) with
            # s broadcasting against the parameters' trailing shape.
            params = [_pad_to_ndim(var, ndim) for var in columns[0]]
            if len({var.type for var in params}) > 1:
                params = [cast(TensorVar, var) for var in pt.broadcast_arrays(*params)]
            lows, highs = (
                np.stack(np.broadcast_arrays(*(_constant_to_ndim(v, ndim) for v in c)))
                for c in columns[1:]
            )
            return interpolation.response(
                cast(TensorVar, pt.stack(params)),
                pt.as_tensor_variable(_constant_to_ndim(nominal, ndim)),
                pt.as_tensor_variable(highs),
                pt.as_tensor_variable(lows),
            )
        padded = [[_pad_to_ndim(var, ndim) for var in column] for column in columns]
        flat = [var for column in padded for var in column]
        if len({var.type for var in flat}) > 1:
            flat = [cast(TensorVar, var) for var in pt.broadcast_arrays(*flat)]
        k = len(indices)
        params, lows, highs = (pt.stack(flat[j * k : (j + 1) * k]) for j in range(3))
        return interpolation.response(params, _pad_to_ndim(nominal, ndim), highs, lows)

    @classmethod
    def batch_expressions(  # pylint: disable=redefined-outer-name
        cls,
        members: Sequence[InterpolationFunction],
        context: Context,
        functions: Mapping[str, Function],
    ) -> dict[str, TensorVar]:
        """
        Evaluate many interpolation functions as one vectorised computation.

        Every entry of every member becomes one element of a flat entry axis
        of length ``E``, and the members one row of a ``(F, E_max)`` table:

        - Each entry's parameter is gathered from one stacked vector: a free
          parameter times a constant (a ``ProductFunction`` of one free
          parameter and constants, or a parameter itself), or else the entry's
          own expression with factor 1.
        - Entries are sorted by interpolation descriptor, so each descriptor's
          responses are one contiguous slice, evaluated once with
          :meth:`~pyhs3.distributions.histfactory.interpolations.Interpolation.response`,
          and the slices are concatenated.
        - Responses are padded into ``(F, E_max)`` with a sentinel (factor
          1 for multiplicative, term 0 for additive members) and reduced over
          the entry axis.
        - The ``(F,)`` result is split into one scalar per member with a
          single ``Split``, so the gradient is one ``Join`` rather than a sum
          of ``F`` scattered ``IncSubtensor`` updates.

        Members whose inputs are not all scalars, or whose entries mix
        ``add`` and ``mult`` descriptors, are built
        with their own :meth:`expression` and logged at debug level.

        Args:
            members: Interpolation functions to evaluate.
            context: Built tensors by name.
            functions: Every function of the model by name, to recognise
                ``ProductFunction`` entries.

        Returns:
            dict[str, TensorVar]: Scalar expression per member name.
        """
        outputs: dict[str, TensorVar] = {}
        rows: list[_InterpolationRow] = []
        for member in members:
            row = member._batch_row(context, functions)  # pylint: disable=protected-access
            if isinstance(row, str):
                log.debug(
                    "Interpolation function '%s' is built on its own, not batched: %s",
                    member.name,
                    row,
                )
                outputs[member.name] = member.expression(context)
            else:
                rows.append(row)
        if rows:
            outputs.update(_batched_interpolation(rows))
        return outputs

    def _batch_row(  # pylint: disable=redefined-outer-name
        self, context: Context, functions: Mapping[str, Function]
    ) -> _InterpolationRow | str:
        """This member's inputs for a batched evaluation, or why it cannot batch."""
        runs = self._entry_runs()
        if len(runs) > 1:
            return "its entries mix additive and multiplicative descriptors"
        nominal = context[self.nom]
        if nominal.ndim != 0:
            return f"its nominal '{self.nom}' is not a scalar"
        entries: list[_InterpolationEntry] = []
        for i in runs[0][1] if runs else []:
            low, high = context[self.low[i]], context[self.high[i]]
            if low.ndim != 0 or high.ndim != 0:
                return f"the variations of entry {i} are not scalars"
            source = _entry_source(self.vars[i], context, functions)
            if source is None:
                return f"entry '{self.vars[i]}' is not a scalar"
            entries.append(
                _InterpolationEntry(self.interpolations[i], low, high, *source)
            )
        return _InterpolationRow(
            name=self.name,
            nominal=nominal,
            additive=bool(runs) and runs[0][0],
            positive_definite=self.positiveDefinite,
            entries=entries,
        )


@dataclass(frozen=True)
class _InterpolationEntry:
    """One entry: its descriptor, variations, and parameter ``tensor * factor``."""

    interpolation: Interpolation
    low: TensorVar
    high: TensorVar
    tensor: TensorVar
    factor: float


@dataclass(frozen=True)
class _InterpolationRow:
    """One member's inputs to :func:`_batched_interpolation`."""

    name: str
    nominal: TensorVar
    additive: bool
    positive_definite: bool
    entries: list[_InterpolationEntry]


def _entry_source(  # pylint: disable=redefined-outer-name
    var: str, context: Context, functions: Mapping[str, Function]
) -> tuple[TensorVar, float] | None:
    """``(tensor, factor)`` with entry parameter ``tensor * factor``; None if not scalar.

    A ``ProductFunction`` of exactly one non-constant factor and constant
    factors gives that factor and the product of the constants, so that many
    entries share one gathered tensor.  Any other scalar entry is its own
    tensor with factor 1.
    """
    product = functions.get(var)
    if isinstance(product, ProductFunction):
        factors = product.get_parameter_list(context, "factors")
        if all(f.ndim == 0 for f in factors):
            free = [f for f in factors if not isinstance(f, TensorConstant)]
            if len(free) == 1:
                constants = [
                    float(f.data) for f in factors if isinstance(f, TensorConstant)
                ]
                return free[0], float(np.prod(constants))
    tensor = context[var]
    return (tensor, 1.0) if tensor.ndim == 0 else None


def _as_vector(tensors: Sequence[TensorVar]) -> npt.NDArray[np.float64] | TensorVar:
    """``(len(tensors),)`` values: a numpy table if every input is a constant, else stacked.

    Tables keep the per-entry bookkeeping (indexing, slicing) in numpy, out of
    the graph.
    """
    if all(isinstance(t, TensorConstant) for t in tensors):
        return np.array(
            [float(t.data) for t in tensors if isinstance(t, TensorConstant)],
            dtype=np.float64,
        )
    return cast(TensorVar, pt.stack(list(tensors)))


def _entry_table(
    row_of: npt.NDArray[np.int64], members: npt.NDArray[np.int64], sentinel: int
) -> npt.NDArray[np.int64]:
    """``(len(members), E_max)`` positions of each member's entries on the entry axis.

    Row ``i`` lists the entry positions of member ``members[i]`` (``row_of``
    gives each entry's member), padded with ``sentinel``; ``E_max`` is the
    largest entry count among ``members`` (at least 1).
    """
    rows = [np.flatnonzero(row_of == member) for member in members]
    table = np.full((len(members), max(1, *(len(r) for r in rows))), sentinel)
    for i, positions in enumerate(rows):
        table[i, : len(positions)] = positions
    return table


def _batched_interpolation(rows: Sequence[_InterpolationRow]) -> dict[str, TensorVar]:
    """The vectorised evaluation described in :meth:`InterpolationFunction.batch_expressions`."""
    n_rows = len(rows)
    nominal = _as_vector([row.nominal for row in rows])  # (F,)
    entries = [(r, entry) for r, row in enumerate(rows) for entry in row.entries]
    # Number the distinct descriptors in order of first appearance and sort the
    # entries by that number, so each descriptor's entries are contiguous.
    group_of: dict[Interpolation, int] = {}
    for _, entry in entries:
        group_of.setdefault(entry.interpolation, len(group_of))
    flat = sorted(entries, key=lambda item: group_of[item[1].interpolation])
    if flat:
        row_of = np.array([r for r, _ in flat])  # (E,) member of each entry
        # (E,) descriptor number of each entry
        groups = np.array([group_of[entry.interpolation] for _, entry in flat])
        # One gather: unique entry tensors stacked once, indexed per entry.
        slots: dict[int, int] = {}
        stacked: list[TensorVar] = []
        index = np.empty(len(flat), dtype=np.int64)
        for e, (_, entry) in enumerate(flat):
            key = id(entry.tensor)
            if key not in slots:
                slots[key] = len(stacked)
                stacked.append(entry.tensor)
            index[e] = slots[key]
        factor = np.array([entry.factor for _, entry in flat])
        params = cast(TensorVar, pt.stack(stacked)[index] * factor)  # (E,)
        lows = _as_vector([entry.low for _, entry in flat])  # (E,)
        highs = _as_vector([entry.high for _, entry in flat])  # (E,)
        entry_nominal = nominal[row_of]  # (E,)
        blocks = []
        for interpolation, group in group_of.items():
            sl = slice(*np.flatnonzero(groups == group)[[0, -1]] + [0, 1])
            blocks.append(
                interpolation.response(
                    params[sl],
                    pt.as_tensor_variable(entry_nominal[sl]),
                    pt.as_tensor_variable(highs[sl]),
                    pt.as_tensor_variable(lows[sl]),
                )
            )
        contributions = cast(TensorVar, pt.concatenate(blocks))  # (E,)
        additive = np.array([row.additive for row in rows])
        results: list[TensorVar] = []
        order: list[int] = []
        # One reduction per kind over only that kind's members, so neither ever
        # reads the other kind's entries (an additive term of 0 is never a
        # zero factor of a product).  The results come out in kind order and
        # are matched back to their members at the split below.
        for is_additive in (False, True):
            members = np.flatnonzero(additive == is_additive)
            if members.size == 0:
                continue
            # (F_kind, E_max_kind) positions on the entry axis; len(flat), one
            # past the end, is the sentinel slot appended to the entry axis.
            table = _entry_table(row_of, members, sentinel=len(flat))
            if is_additive:
                terms = pt.concatenate([contributions, pt.zeros(1)])[table]
                results.append(nominal[members] + pt.sum(terms, axis=1))
            else:
                factors = pt.concatenate([contributions, pt.ones(1)])[table]
                results.append(
                    nominal[members] * pt.prod(factors, axis=1, no_zeros_in_input=True)
                )
            order.extend(members.tolist())
        result = (
            results[0]
            if len(results) == 1
            else cast(TensorVar, pt.concatenate(results))
        )
    else:
        result = pt.as_tensor_variable(nominal)
        order = list(range(n_rows))
    ordered = [rows[i] for i in order]  # rows in the order of result
    positive = np.array([row.positive_definite for row in ordered])
    if positive.any():
        result = pt.switch(positive, pt.maximum(result, 0.0), result)
    # One Split, not F Subtensors: the gradient of Split is one Join.
    pieces = pt.split(result, [1] * n_rows, n_splits=n_rows) if n_rows > 1 else [result]
    return {
        row.name: cast(
            TensorVar,
            specify_shape(piece, (1,)).dimshuffle(()),
        )
        for row, piece in zip(ordered, pieces, strict=True)
    }


class ProcessNormalizationFunction(Function):
    r"""
    Process normalization function with systematic variations.

    Implements the CMS Combine ProcessNormalization class which computes
    a normalization factor based on systematic variations. This matches
    the actual CMS Combine implementation and JSON structure from combine files.

    Mathematical formulation:
        result = nominalValue * exp(symShift + asymShift) * otherFactors

        where:

        - symShift = sum(logKappa[i] * theta[i]) for symmetric variations
        - asymShift = sum(_asym_interpolation(theta[i], kappa_sum[i], kappa_diff[i]))
          for asymmetric variations with kappa_sum = logKappaHi + logKappaLo
          and kappa_diff = logKappaHi - logKappaLo
        - otherFactors = product of all additional multiplicative terms

    Parameters:
        name: Name of the function
        nominalValue: Baseline normalization value (default 1.0)
        thetaList: Names of symmetric variation nuisance parameters
        logKappa: Log-kappa values for symmetric variations (optional, defaults to empty)
        asymmThetaList: Names of asymmetric variation nuisance parameters
        logAsymmKappa: List of [logKappaLo, logKappaHi] pairs for asymmetric variations (optional)
        otherFactorList: Names of additional multiplicative factors
        expression_name: Name ROOT writes for the function as ``expression``
            (optional, unused)
    """

    type: Literal["CMS::process_normalization"] = Field(
        default="CMS::process_normalization", repr=False
    )
    nominalValue: float = Field(
        default=1.0, json_schema_extra={"preprocess": False}, repr=False
    )
    thetaList: list[str] = Field(default_factory=list, repr=False)
    logKappa: list[float] = Field(
        default_factory=list, json_schema_extra={"preprocess": False}, repr=False
    )
    asymmThetaList: list[str] = Field(default_factory=list, repr=False)
    logAsymmKappa: list[list[float]] = Field(
        default_factory=list, json_schema_extra={"preprocess": False}, repr=False
    )
    otherFactorList: list[str] = Field(default_factory=list, repr=False)
    # ROOT writes ``expression``, the function's own name; pyhs3 does not use
    # it. The alias keeps it from shadowing Evaluable.expression.
    expression_name: str | None = Field(
        default=None,
        alias="expression",
        json_schema_extra={"preprocess": False},
        repr=False,
    )

    def _expression(self, context: Context) -> TensorVar:
        """
        Evaluate the process normalization function.

        Implements the full CMS Combine ProcessNormalization logic:
        result = nominalValue * exp(symShift + asymShift) * otherFactors

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: PyTensor expression representing the normalization factor.
        """
        # Start with nominal value; float64 explicitly, since PyTensor infers
        # float32 for a value float32 represents exactly (1.5) and the result
        # is this constant alone when there are no variations or factors.
        result = pt.constant(self.nominalValue, dtype="float64")

        # Symmetric variations: symShift = sum(logKappa[i] * theta[i])
        sym_terms = [
            (self.logKappa[i] if i < len(self.logKappa) else 0.0) * context[theta_name]
            for i, theta_name in enumerate(self.thetaList)
        ]
        symShift = balanced_sum(sym_terms, pt.constant(0.0))

        # Asymmetric variations: use asymmetric interpolation
        asym_terms = []
        for i, theta_name in enumerate(self.asymmThetaList):
            theta = context[theta_name]
            log_kappa_lo, log_kappa_hi = self.logAsymmKappa[i]
            kappa_sum = log_kappa_hi + log_kappa_lo
            kappa_diff = log_kappa_hi - log_kappa_lo
            asym_terms.append(_asym_interpolation(theta, kappa_sum, kappa_diff))
        asymShift = balanced_sum(asym_terms, pt.constant(0.0))

        return balanced_product(
            [
                result,
                # Apply exponential scaling: nominal * exp(symShift + asymShift)
                cast(TensorVar, pt.exp(symShift + asymShift)),
                # Multiply by additional factors
                *(context[factor_name] for factor_name in self.otherFactorList),
            ],
            result,
        )


class CMSAsymPowFunction(Function):
    r"""
    CMS AsymPow function implementation.

    Implements CMS's AsymPow function which provides asymmetric power-law
    variations for systematic uncertainties. Used in CMS combine for
    asymmetric systematic variations.

    .. math::

        f(\theta; \kappa_{low}, \kappa_{high}) = \begin{cases}
        \kappa_{low}^{-\theta}, & \text{if } \theta < 0 \\
        \kappa_{high}^{\theta}, & \text{if } \theta \geq 0
        \end{cases}

    Parameters:
        name: Name of the function
        kappaLow: Low-side variation factor (used for θ < 0)
        kappaHigh: High-side variation factor (used for θ ≥ 0)
        theta: Parameter name for the nuisance parameter
    """

    type: Literal["CMS::asympow"] = Field(default="CMS::asympow", repr=False)
    kappaLow: str | float | int = Field(..., repr=False)
    kappaHigh: str | float | int = Field(..., repr=False)
    theta: str = Field(..., repr=False)

    def _expression(self, context: Context) -> TensorVar:
        """
        Evaluate the AsymPow function.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: PyTensor expression representing the asymmetric power function.
        """
        kappa_low = context[self._parameters["kappaLow"]]
        kappa_high = context[self._parameters["kappaHigh"]]
        theta = context[self._parameters["theta"]]

        # AsymPow: kappaLow^(-theta) for theta < 0, kappaHigh^theta for theta >= 0
        return cast(
            TensorVar,
            pt.switch(
                theta < 0,
                cast(TensorVar, pt.power(kappa_low, -theta)),
                cast(TensorVar, pt.power(kappa_high, theta)),
            ),
        )


# Abstract on purpose: pyhs3 does not evaluate the histogram function, so
# constructing one raises TypeError and a workspace rejects the type.
class HistogramFunction(Function):  # pylint: disable=abstract-method
    r"""
    Histogram function implementation.

    Implements a histogram-based function that provides piecewise constant
    values based on bin lookup. Used for non-parametric functions and
    data-driven backgrounds.

    .. math::

        f(x) = h_i \quad \text{where } x \in \text{bin}_i

    Parameters:
        name: Name of the function
        data: histogram data with binning and contents
    """

    type: Literal["histogram"] = Field(default="histogram", repr=False)
    data: HistogramData = Field(
        ..., json_schema_extra={"preprocess": False}, repr=False
    )


class HistFactoryFunction(HistFactoryPrediction, Function):
    r"""
    The HS3 ``histfactory`` function: the expected yield of each bin.

    HS3 v0.3
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md):
    "The function ``histfactory`` evaluates the expected bin yields
    :math:`\lambda_i(\theta)`". It has the axes, samples and modifiers of a
    ``histfactory_dist`` (see
    :class:`~pyhs3.distributions.histfactory.HistFactoryPrediction`), without
    its Poisson observation model.

    Its value has shape ``(B,)``, ``B`` the total number of bins over all
    axes, when every parameter is a scalar.
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.histfactory-function"

    type: Literal["histfactory"] = Field(default="histfactory", repr=False)

    def _expression(self, context: Context) -> TensorVar:
        """The expected yield of each bin, all modifiers applied."""
        return self._compute_expected_rates(context, self._get_total_bins())


class RooRecursiveFractionFunction(Function):
    r"""
    ROOT RooRecursiveFraction function implementation.

    Implements ROOT's ``RooRecursiveFraction`` which computes a recursive
    fraction. Used for constructing a set of fractions that automatically sum
    to one (e.g. ``RooAddPdf`` with ``recursiveFractions=True``).

    For a coefficient list :math:`(a_0, a_1, \dots, a_{n-1})` ROOT's
    ``RooRecursiveFraction::evaluate()`` returns

    .. math::

        f = a_0 \prod_{i=1}^{n-1} (1 - a_i)

    so that the leading coefficient is scaled by the complement of all the
    remaining ones. A single coefficient returns :math:`a_0` itself
    (empty product).

    Example:
        :math:`(0.2, 0.5, 0.5) \to 0.2 \cdot (1-0.5) \cdot (1-0.5) = 0.05`.

    The non-recursive branch keeps the simple normalization
    :math:`a_0 / \sum_j a_j` for the (rare) flat-fraction convention.

    Parameters:
        name: Name of the function
        coefficients: List of coefficient parameter names
        recursive: Whether to use recursive fraction calculation
    """

    type: Literal["roorecursivefraction_dist"] = Field(
        default="roorecursivefraction_dist", repr=False
    )
    coefficients: list[int | float | str] = Field(alias="list", repr=False)
    recursive: bool = Field(default=True, repr=False)

    def _expression(self, context: Context) -> TensorVar:
        """
        Evaluate the recursive fraction function.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: PyTensor expression representing the recursive fraction.
        """
        if not self.coefficients:
            return cast(TensorVar, pt.constant(0.0))

        coeffs = self.get_parameter_list(context, "coefficients")

        if not self.recursive:
            # Simple normalization: a_0 / sum(all)
            total = balanced_sum(coeffs, coeffs[0])
            return cast(TensorVar, coeffs[0] / total)

        # Recursive fraction (ROOT RooRecursiveFraction::evaluate):
        #   f = a_0 * prod_{i>=1} (1 - a_i)
        # A single coefficient yields a_0 (empty product).
        return balanced_product(
            [coeffs[0], *(cast(TensorVar, 1.0 - coeff) for coeff in coeffs[1:])],
            coeffs[0],
        )


class IntegralFunction(Function):
    r"""
    The definite integral of another function or distribution over one variable.

    .. math::

        \text{Integral}(f, x) = \int_a^b f(x)\,\mathrm{d}x

    ``integrand`` names the entity :math:`f`, a function or a distribution, and
    ``variables`` the one variable :math:`x` it is integrated over. :math:`f` is
    the value the model builds for that name, the same tensor that any other
    entity referencing it receives; for a distribution this is its density,
    normalized over the observables of the model.

    The range :math:`[a, b]` is the axis of :math:`x` in ``domain`` when one is
    named. Without a domain, the range is the full range of :math:`x`: its
    data axis when :math:`x` is an observable, and otherwise its axis in the
    domains of the analysis
    (:attr:`~pyhs3.context.Context.normalization_ranges`, HS3 v0.3 section
    2.1, "Normalization range"). With a ``normalization`` set, which must name
    the integration variable, the integral is divided by the integral of
    :math:`f` over that full range:

    .. math::

        \frac{\int_a^b f(x)\,\mathrm{d}x}{\int_{x_\text{min}}^{x_\text{max}} f(x)\,\mathrm{d}x}

    pyhs3 integrates by 64-point Gauss-Legendre quadrature, the numerical
    fallback of distribution normalization
    (:func:`~pyhs3.normalization.gauss_legendre_integral`).

    Shapes: integrating over a scalar parameter keeps the shape of :math:`f`,
    a scalar when :math:`f` depends only on parameters. Integrating over an
    observable reduces the event axis of :math:`f`: an ``(N, 1)`` density
    gives ``(1,)``, and an ``(N, M)`` density of ``M`` parameter points gives
    ``(M,)``.

    Parameters:
        name: Name of the function.
        integrand: Name of the function or distribution to integrate.
        variables: Names of the integration variables; pyhs3 integrates over
            one.
        domain: Name of the domain whose axis gives the range, or the
            :class:`~pyhs3.domains.ProductDomain` itself.  A
            :class:`~pyhs3.Workspace` resolves the name to its domain.
        normalization: Names of the normalization set.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.2_functions/#integral-function

    ROOT Reference:
        :root:`RooRealIntegral`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.integral-function"

    type: Literal["integral"] = Field(default="integral", repr=False)
    integrand: str = Field(..., repr=False)
    variables: list[str] = Field(..., min_length=1, repr=False)
    domain: Annotated[
        str | ProductDomain | None, FKValidator, FKSerializer, FKSchema
    ] = Field(default=None, json_schema_extra={"preprocess": False}, repr=False)
    normalization: list[str] | None = Field(
        default=None, json_schema_extra={"preprocess": False}, repr=False
    )

    @model_serializer(mode="wrap")
    def serialize_model(self, handler: Callable[[Any], Any]) -> Any:
        """Do not serialize domain or normalization if it is unspecified (None)."""
        data = handler(self)
        for key in ("domain", "normalization"):
            if getattr(self, key) is None:
                # exclude_none / exclude may already have dropped the key.
                data.pop(key, None)
        return data

    def _full_range(
        self, context: Context, variable: str
    ) -> tuple[TensorVar, TensorVar]:
        """The full range of ``variable``: its data axis, else its analysis domain axis."""
        bounds = context.observables.get(variable)
        if bounds is None:
            bounds = context.normalization_ranges.get(variable)
        if bounds is None:
            msg = (
                f"Integral '{self.name}': '{variable}' has no data axis and no "
                f"axis in the analysis domains, so it has no full range. Give "
                f"'{variable}' an axis in the analysis domain, or name a domain "
                f"with an axis for it and no normalization set."
            )
            raise ValueError(msg)
        lower, upper = bounds
        if any(
            isinstance(bound, TensorConstant) and not np.isfinite(bound.data).all()
            for bound in (lower, upper)
        ):
            msg = (
                f"Integral '{self.name}': there is no finite range for "
                f"'{variable}'; give the axis of '{variable}' both min and max."
            )
            raise ValueError(msg)
        return lower, upper

    def _range(self, context: Context, variable: str) -> tuple[TensorVar, TensorVar]:
        """The range of ``variable``: its axis in the domain, else its full range."""
        if self.domain is None:
            return self._full_range(context, variable)
        if isinstance(self.domain, str):
            msg = (
                f"Integral '{self.name}': domain '{self.domain}' is a name; load "
                f"the integral through a Workspace, which resolves it, or pass "
                f"the ProductDomain itself."
            )
            raise TypeError(msg)
        lower, upper = self.domain.get(variable)
        if lower is None or upper is None or not np.isfinite([lower, upper]).all():
            msg = (
                f"Integral '{self.name}': domain '{self.domain.name}' gives no "
                f"finite range for '{variable}'."
            )
            raise ValueError(msg)
        return (
            cast(TensorVar, pt.constant(lower, dtype="float64")),
            cast(TensorVar, pt.constant(upper, dtype="float64")),
        )

    def _expression(self, context: Context) -> TensorVar:
        """
        Integrate ``integrand`` over the variable.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: The integral, shaped as described in the class docstring.

        Raises:
            NotImplementedError: For more than one variable, a normalization
                set other than the variable, or a batched variable.
            TypeError: If the domain is a name, not resolved to its domain.
            ValueError: If the domain gives no finite range for the variable,
                or the variable has no full range (see :meth:`_full_range`).
        """
        if len(self.variables) > 1:
            msg = (
                f"Integral '{self.name}' over {self.variables}: integrals over "
                f"more than one variable need multi-dimensional quadrature, "
                f"which pyhs3 does not support. See "
                f"https://github.com/scipp-atlas/pyhs3/issues/214."
            )
            raise NotImplementedError(msg)
        (variable,) = self.variables
        if self.normalization and self.normalization != self.variables:
            msg = (
                f"Integral '{self.name}': the normalization set "
                f"{self.normalization} differs from the integration variables "
                f"{self.variables}, which pyhs3 does not support."
            )
            raise NotImplementedError(msg)

        # The leaf, not the (N, 1) view of an observable, so that the
        # substitution reaches every view of it in the integrand.
        leaf = context.parameters[variable]
        if leaf.ndim > 0 and variable not in context.observables:
            msg = (
                f"Integral '{self.name}': '{variable}' is batched over "
                f"parameter points, and pyhs3 integrates over a scalar "
                f"parameter or an observable."
            )
            raise NotImplementedError(msg)
        integrand = context[self.integrand]
        # Quadrature substitutes its points for the variable on the event
        # axis, where another observable's events would broadcast against them.
        graph = set(ancestors([integrand]))
        leaves = context.parameters
        # Observables of data this graph never builds have no leaf.
        others = sorted(
            name
            for name in context.observables
            if name != variable and name in leaves and leaves[name] in graph
        )
        if others:
            msg = (
                f"Integral '{self.name}': '{self.integrand}' also depends on the "
                f"observables {others}, and pyhs3 integrates over '{variable}' "
                f"only an integrand without other observables."
            )
            raise NotImplementedError(msg)
        lower, upper = self._range(context, variable)
        integral = gauss_legendre_integral(integrand, leaf, lower, upper)
        if self.normalization:
            full_lower, full_upper = self._full_range(context, variable)
            integral = cast(
                TensorVar,
                integral
                / gauss_legendre_integral(integrand, leaf, full_lower, full_upper),
            )
        return integral


class GaussModelFunction(Function, ResolutionModel):
    r"""
    Gaussian resolution model.

    Evaluated on its own, it is the Gaussian density in the convolution
    variable :math:`x`, as HS3 defines it:

    .. math::

        \text{GaussModel}(x, \mu, \sigma) =
        \frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).

    As the resolution model of a :class:`~pyhs3.distributions.DecayDist`, it
    gives the convolution of the decay basis with this density in closed
    form. With :math:`u = t - \mu` and
    :math:`z = (\sigma/\tau - u/\sigma)/\sqrt{2}`, the single-sided basis gives

    .. math::

        (B_+ * R)(u) = \int_0^\infty e^{-s/\tau}\, R(u - s)\, \mathrm{d}s
        = \tfrac{1}{2} \exp\left(\frac{\sigma^2}{2\tau^2} - \frac{u}{\tau}\right)
          \operatorname{erfc}(z),

    the flipped basis gives :math:`(B_- * R)(u) = (B_+ * R)(-u)`, as
    :math:`R` is symmetric about :math:`\mu`, and the double-sided basis gives
    their sum. This is half what RooFit's ``RooGaussModel`` returns before
    normalization, a constant factor that the normalization of the
    ``decay_dist`` removes.

    Parameters:
        x (str): Name of the convolution variable :math:`x`.
        mean (str | float): Mean :math:`\mu`, a parameter name or a number.
        sigma (str | float): Width :math:`\sigma`, a parameter name or a number.

    HS3 v0.3 marks this type provisional.

    ROOT Reference:
        :root:`RooGaussModel`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.gaussian-resolution-model"

    type: Literal["gauss_model_function"] = "gauss_model_function"
    x: str
    mean: str | float | int
    sigma: str | float | int

    def _expression(self, context: Context) -> TensorVar:
        """The Gaussian density of ``x``, with the shape of ``x``."""
        x = context[self._parameters["x"]]
        mean = context[self._parameters["mean"]]
        sigma = context[self._parameters["sigma"]]
        return cast(
            TensorVar,
            pt.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi)),
        )

    def log_density_expression(self, context: Context) -> TensorVar:
        """The log of the Gaussian density of ``x``, with the shape of ``x``."""
        x = context[self._parameters["x"]]
        mean = context[self._parameters["mean"]]
        sigma = context[self._parameters["sigma"]]
        return cast(
            TensorVar,
            -0.5 * ((x - mean) / sigma) ** 2 - pt.log(sigma * np.sqrt(2.0 * np.pi)),
        )

    @staticmethod
    def _log_single_sided(u: TensorVar, sigma: TensorVar, tau: TensorVar) -> TensorVar:
        r"""
        :math:`\log (B_+ * R)(u)`, finite wherever the convolution is positive.

        Written as above, :math:`\exp(\sigma^2/2\tau^2 - u/\tau)` overflows
        and :math:`\operatorname{erfc}(z)` underflows for :math:`z \gg 0`
        (:math:`u` far below the mean). Since
        :math:`z^2 - u^2/2\sigma^2 = \sigma^2/2\tau^2 - u/\tau`, the same
        value is
        :math:`\tfrac{1}{2}\exp(-u^2/2\sigma^2)\operatorname{erfcx}(z)` with
        the scaled complementary error function
        :math:`\operatorname{erfcx}(z) = e^{z^2}\operatorname{erfc}(z)`,
        which decays like :math:`1/(z\sqrt{\pi})`. That form is used for
        :math:`z \ge 0` and the erfc form, where :math:`\operatorname{erfc}(z)
        \in (1, 2]`, for :math:`z < 0`; both are taken in log space, so
        neither the exponential nor its product with erfc is ever formed.
        Each branch gets its argument clamped to its own side of 0, so the
        branch :func:`pytensor.tensor.switch` discards is finite and adds no
        NaN to the gradient.
        """
        z = (sigma / tau - u / sigma) / np.sqrt(2.0)
        left = z >= 0
        z_left = pt.switch(left, z, 0.0)
        z_right = pt.switch(left, 0.0, z)
        log_left = -0.5 * (u / sigma) ** 2 + pt.log(pt.erfcx(z_left))
        log_right = 0.5 * (sigma / tau) ** 2 - u / tau + pt.log(pt.erfc(z_right))
        return cast(TensorVar, np.log(0.5) + pt.switch(left, log_left, log_right))

    def log_decay_convolution(
        self,
        context: Context,
        t: TensorVar,
        tau: TensorVar,
        decay_type: DecayType,
    ) -> TensorVar:
        r""":math:`\log (B * R)(t)` in closed form (see the class docstring)."""
        u = t - context[self._parameters["mean"]]
        sigma = context[self._parameters["sigma"]]
        if decay_type == DecayType.SINGLE_SIDED:
            return self._log_single_sided(u, sigma, tau)
        if decay_type == DecayType.FLIPPED:
            return self._log_single_sided(-u, sigma, tau)
        plus = self._log_single_sided(u, sigma, tau)
        minus = self._log_single_sided(-u, sigma, tau)
        # log(e^plus + e^minus), shifted by the larger term; both are finite.
        # The shift cancels in the gradient, so it is exact where plus == minus.
        shift = pt.maximum(plus, minus)
        return cast(
            TensorVar, shift + pt.log(pt.exp(plus - shift) + pt.exp(minus - shift))
        )

    def decay_convolution_antiderivative(
        self,
        context: Context,
        t: TensorVar,
        tau: TensorVar,
        decay_type: DecayType,
    ) -> TensorVar:
        r"""
        An antiderivative in ``t`` of :math:`(B * R)(t)`.

        The convolution :math:`c_\pm = B_\pm * R` satisfies
        :math:`c_\pm' = \pm(R - c_\pm/\tau)`, so with the Gaussian CDF
        :math:`\Phi`, :math:`\tau(\Phi - c_+)` and :math:`\tau(\Phi + c_-)`
        are antiderivatives of :math:`c_+` and :math:`c_-`; the double-sided
        basis takes their sum.
        """
        u = t - context[self._parameters["mean"]]
        sigma = context[self._parameters["sigma"]]
        cdf = 0.5 * pt.erfc(-u / (sigma * np.sqrt(2.0)))
        terms = []
        if decay_type != DecayType.FLIPPED:
            terms.append(tau * (cdf - pt.exp(self._log_single_sided(u, sigma, tau))))
        if decay_type != DecayType.SINGLE_SIDED:
            terms.append(tau * (cdf + pt.exp(self._log_single_sided(-u, sigma, tau))))
        return balanced_sum(terms, pt.constant(0.0))

    def convolution_parameters(self) -> list[str]:
        """The mean and the width."""
        return [self._parameters["mean"], self._parameters["sigma"]]


class TruthModelFunction(Function, ResolutionModel):
    r"""
    Truth resolution model: perfect resolution.

    HS3 represents it by the delta function :math:`\delta(x)`, so as the
    resolution model of a :class:`~pyhs3.distributions.DecayDist` the
    convolution is the decay basis itself.

    A delta function has no value as a density. Evaluated on its own, this
    function is 1 where :math:`x = 0` and 0 elsewhere, as RooFit's
    ``RooTruthModel`` evaluates without a basis.

    Parameters:
        x (str): Name of the convolution variable :math:`x`.

    HS3 v0.3 marks this type provisional.

    ROOT Reference:
        :root:`RooTruthModel`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.truth-resolution-model"

    type: Literal["truth_model_function"] = "truth_model_function"
    x: str

    def _expression(self, context: Context) -> TensorVar:
        """1 where ``x`` is 0, else 0, with the shape of ``x``."""
        x = context[self._parameters["x"]]
        return cast(TensorVar, pt.switch(pt.eq(x, 0.0), 1.0, 0.0))

    def log_decay_convolution(  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        _context: Context,
        t: TensorVar,
        tau: TensorVar,
        decay_type: DecayType,
    ) -> TensorVar:
        r""":math:`\log B(t)`: :math:`-|t|/\tau` on the basis' support, :math:`-\infty` off it."""
        log_basis = -pt.abs(t) / tau
        if decay_type == DecayType.SINGLE_SIDED:
            return cast(TensorVar, pt.switch(t >= 0, log_basis, -np.inf))
        if decay_type == DecayType.FLIPPED:
            return cast(TensorVar, pt.switch(t <= 0, log_basis, -np.inf))
        return cast(TensorVar, log_basis)

    def decay_convolution_antiderivative(  # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        _context: Context,
        t: TensorVar,
        tau: TensorVar,
        decay_type: DecayType,
    ) -> TensorVar:
        r"""
        An antiderivative in ``t`` of :math:`B(t)`, 0 at :math:`t \to -\infty`.

        :math:`\tau(1 - e^{-\max(t, 0)/\tau})` for the single-sided basis,
        :math:`\tau e^{\min(t, 0)/\tau}` for the flipped one, and their sum
        for the double-sided one.
        """
        terms = []
        if decay_type != DecayType.FLIPPED:
            terms.append(tau * (1.0 - pt.exp(-pt.maximum(t, 0.0) / tau)))
        if decay_type != DecayType.SINGLE_SIDED:
            terms.append(tau * pt.exp(pt.minimum(t, 0.0) / tau))
        return balanced_sum(terms, pt.constant(0.0))

    def convolution_parameters(self) -> list[str]:
        """None: the convolution reads only ``t`` and ``tau``."""
        return []


class DerivativeFunction(Function):
    r"""
    The n-th derivative of another function or distribution in one variable.

    .. math::

        \text{Derivative}(f, x, n) = \frac{\mathrm{d}^n f}{\mathrm{d} x^n}

    ``function`` names the entity :math:`f`, a function or a distribution, and
    ``x`` the parameter or observable it is differentiated in. :math:`f` is
    the value the model builds for that name, the same tensor that any other
    entity referencing it receives; for a distribution this is its density,
    normalized over the observables of the model.

    pyhs3 differentiates the graph exactly (``pytensor.gradient.grad``,
    applied ``order`` times), so ``eps``, the finite-difference step of
    RooFit's numerical derivative, is kept for serialization only and does not
    enter the value.

    Shapes: for a scalar ``x`` the result has the shape of :math:`f`, each
    entry the derivative of the matching entry of :math:`f`, e.g. ``(N,)``
    for a density evaluated on ``N`` events. For an observable ``x`` of shape
    ``(N,)``, :math:`f` must have shape ``(N,)`` too, and entry ``i`` of the
    result is :math:`\partial f_i / \partial x_i`.

    Parameters:
        name: Name of the function.
        function: Name of the function or distribution to differentiate.
        x: Name of the variable to differentiate in.
        order: Order :math:`n \geq 1` of the derivative.
        eps: RooFit's finite-difference step; not used by pyhs3.
        normalization: Names of the normalization set. Accepted and
            serialized, but building a derivative that sets it raises
            :class:`NotImplementedError`.

    HS3 Reference:
        https://hep-statistics-serialization-standard.github.io/chapters/2.2_functions/#derivative-function

    ROOT Reference:
        :root:`RooDerivative`
    """

    hs3_since = "0.3"
    hs3_ref = "hs3.derivative-function"

    type: Literal["derivative"] = Field(default="derivative", repr=False)
    function: str = Field(..., repr=False)
    x: str = Field(..., repr=False)
    order: int = Field(..., ge=1, json_schema_extra={"preprocess": False}, repr=False)
    eps: float = Field(..., json_schema_extra={"preprocess": False}, repr=False)
    normalization: list[str] | None = Field(
        default=None, json_schema_extra={"preprocess": False}, repr=False
    )

    @model_serializer(mode="wrap")
    def serialize_model(self, handler: Callable[[Any], Any]) -> Any:
        """Do not serialize normalization if it is unspecified (None)."""
        data = handler(self)
        if self.normalization is None:
            # exclude_none / exclude may already have dropped the key.
            data.pop("normalization", None)
        return data

    def _derivative(self, value: TensorVar, x: TensorVar) -> TensorVar:
        """The first derivative of ``value`` in ``x``, entry by entry."""
        if x.ndim == 0:
            # The jacobian of a (N,) value in a scalar has shape (N,), one
            # derivative per entry; a scalar value gives its plain derivative.
            # A value independent of x (e.g. a derivative of order above the
            # degree of a polynomial) has derivative 0 rather than an error.
            return cast(
                TensorVar,
                jacobian(value, x, vectorize=True, disconnected_inputs="ignore"),
            )
        if value.ndim != x.ndim:
            msg = (
                f"Derivative '{self.name}': '{self.function}' has {value.ndim} "
                f"dimension(s) but '{self.x}' has {x.ndim}; a derivative in a "
                "non-scalar variable needs a value of the same shape."
            )
            raise ValueError(msg)
        # Entry i of a value evaluated on a vector of events depends on x only
        # through x[i], since events are independent. The gradient of the sum
        # is then the diagonal of the (N, N) jacobian, d value[i] / d x[i],
        # from one backward pass instead of N.
        total = cast(TensorVar, pt.sum(value))
        return cast(TensorVar, grad(total, x, disconnected_inputs="ignore"))

    def _expression(self, context: Context) -> TensorVar:
        """
        Differentiate ``function`` in ``x``, ``order`` times.

        Args:
            context: Mapping of names to PyTensor variables.

        Returns:
            TensorVar: The ``order``-th derivative, shaped as described in the
            class docstring.
        """
        if self.normalization:
            msg = (
                f"Derivative '{self.name}': a normalization set "
                f"({', '.join(self.normalization)}) is not supported; pyhs3 "
                f"differentiates '{self.function}' as the model builds it."
            )
            raise NotImplementedError(msg)
        value = context[self._parameters["function"]]
        x = context[self._parameters["x"]]
        for _ in range(self.order):
            value = self._derivative(value, x)
        return value


# Registry for functions defined in this module
# NOTE: HistogramFunction is intentionally NOT registered here because it has no
# _expression() implementation. Workspaces referencing "histogram" will get
# the normal clean unknown-type validation error from the discriminated union.
functions: dict[str, type[Function]] = {
    "sum": SumFunction,
    "product": ProductFunction,
    "generic": GenericFunction,
    "interpolation": InterpolationFunction,
    "CMS::process_normalization": ProcessNormalizationFunction,
    "CMS::asympow": CMSAsymPowFunction,
    "roorecursivefraction_dist": RooRecursiveFractionFunction,
    "polynomial": PolynomialFunction,
    "histfactory": HistFactoryFunction,
    "integral": IntegralFunction,
    "gauss_model_function": GaussModelFunction,
    "truth_model_function": TruthModelFunction,
    "derivative": DerivativeFunction,
}

"""
HistFactory Distribution implementation.

Provides the HistFactoryDist class for handling binned statistical models
with samples and modifiers as defined in the HS3 specification.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from pytensor.configdefaults import config
from pytensor.tensor.variable import TensorConstant

from pyhs3.typing.aliases import TensorVar

_CODE4_A_INV = np.asarray(
    [
        [15.0 / 16, -15.0 / 16, -7.0 / 16, -7.0 / 16, 1.0 / 16, -1.0 / 16],
        [3.0 / 2, 3.0 / 2, -9.0 / 16, 9.0 / 16, 1.0 / 16, 1.0 / 16],
        [-5.0 / 8, 5.0 / 8, 5.0 / 8, 5.0 / 8, -1.0 / 8, 1.0 / 8],
        [-3.0 / 2, -3.0 / 2, 7.0 / 8, -7.0 / 8, -1.0 / 8, -1.0 / 8],
        [3.0 / 16, -3.0 / 16, -3.0 / 16, -3.0 / 16, 1.0 / 16, -1.0 / 16],
        [1.0 / 2, 1.0 / 2, -5.0 / 16, 5.0 / 16, 1.0 / 16, 1.0 / 16],
    ]
)


def _code4_coefficient_matrix(alpha0: float) -> npt.NDArray[np.float64]:
    """Inverse boundary-condition matrix for the code4 polynomial.

    Maps the RHS vector [f(+a0), f(-a0), f'(+a0), f'(-a0), f''(+a0), f''(-a0)]
    (values relative to the nominal) to the polynomial coefficients a_1..a_6 of
    ``sum(a_i * alpha**i)``.

    ``_CODE4_A_INV`` inverts the system for alpha0=1.  For general alpha0,
    substitute u = alpha/alpha0: the first-derivative RHS rows pick up a factor
    alpha0 and the second-derivative rows alpha0**2, while the resulting
    u-space coefficients scale back by alpha0**-i to give the alpha-space
    coefficients.  Both scalings are folded into the constant (6, 6) matrix
    here, in numpy, since alpha0 is a compile-time float.
    """
    if alpha0 == 1.0:
        return _CODE4_A_INV
    rhs_scale = np.array([1.0, 1.0, alpha0, alpha0, alpha0**2, alpha0**2])
    coeff_scale = alpha0 ** -np.arange(1.0, 7.0)
    return cast(
        "npt.NDArray[np.float64]",
        coeff_scale[:, None] * _CODE4_A_INV * rhs_scale[None, :],
    )


@lru_cache(maxsize=128)
def _code4_coefficient_tensor(
    alpha0: float,
    dtype: str,
) -> TensorVar:
    """Return a shared immutable code4 coefficient matrix tensor."""
    # Shared by every model in the process, so built without creation
    # tracebacks, like the models' graphs (see pyhs3.model.Model.__init__).
    with config.change_flags(traceback__limit=0):
        return cast(
            TensorVar,
            pt.constant(
                _code4_coefficient_matrix(alpha0),
                dtype=dtype,
            ),
        )


@lru_cache(maxsize=128)
def _code4_exponent_tensor(
    dtype: str,
    alpha_ndim: int,
) -> TensorVar:
    """Return shared broadcast-ready powers 2 through 6."""
    # Shared like _code4_coefficient_tensor, so also built without tracebacks.
    with config.change_flags(traceback__limit=0):
        exponents = pt.constant(
            np.arange(2, 7),
            dtype=dtype,
        )
        pattern = (0,) + ("x",) * alpha_ndim
        return cast(
            TensorVar,
            exponents.dimshuffle(pattern),  # type: ignore[no-untyped-call]
        )


def _log_or_zero(t: TensorVar) -> TensorVar:
    r"""Elementwise :math:`\log t` for :math:`t > 0` and 0 for :math:`t \leq 0`.

    This is the convention the HS3 v0.3 HistFactory chapter sets for the
    coefficients of ``{"type": "mult", "in": "poly6", "out": "exp"}``.
    """
    positive = t > 0
    # The inner switch keeps log away from t <= 0. pt.switch passes a zero
    # gradient to its unselected branch, but the chain rule then multiplies
    # that zero by d log(t)/dt = 1/t, which is infinite at t = 0, and 0 * inf
    # is NaN: without the inner switch the gradient with respect to t would be
    # NaN there although the value is finite.
    return cast(
        TensorVar,
        pt.switch(positive, pt.log(pt.switch(positive, t, 1.0)), 0.0),
    )


def interpolate_lin(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    Linear interpolation between hi/lo values.

    .. math::

        f(\alpha) = \begin{cases}
        \text{nom} + \alpha \cdot (\text{hi} - \text{nom}) & \text{if } \alpha \geq 0 \\
        \text{nom} + \alpha \cdot (\text{nom} - \text{lo}) & \text{if } \alpha < 0
        \end{cases}
    """
    return cast(
        TensorVar,
        pt.where(alpha >= 0, nom + alpha * (hi - nom), nom + alpha * (nom - lo)),  # type: ignore[no-untyped-call]
    )


def interpolate_parabolic(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    Parabolic interpolation between hi/lo values.

    .. math::

        f(\alpha) = \begin{cases}
        \text{nom} + (2s+d)(\alpha-1) + (\text{hi} - \text{nom}) & \text{if } \alpha > 1 \\
        \text{nom} - (2s-d)(\alpha+1) + (\text{lo} - \text{nom}) & \text{if } \alpha < -1 \\
        \text{nom} + s \alpha^2 + d \alpha & \text{otherwise}
        \end{cases}

    where :math:`s = \frac{1}{2}(\text{hi} + \text{lo}) - \text{nom}` and :math:`d = \frac{1}{2}(\text{hi} - \text{lo})`.

    .. note::

        The extrapolation branches include the :math:`\text{hi} - \text{nom}`
        and :math:`\text{lo} - \text{nom}` offsets, making the function
        continuous at :math:`\alpha = \pm 1`. This matches ROOT's
        ``FlexibleInterpVar``/``PiecewiseInterpolation`` code 2
        (``RooFit::Detail::MathFuncs::flexibleInterpSingle``, case 2). pyhf's
        ``code2`` interpolator omits these offsets and is discontinuous at the
        boundary; pyhs3 deliberately diverges from pyhf here in favor of
        continuity -- see https://github.com/scikit-hep/pyhf/issues/2729.
    """
    s = 0.5 * (hi + lo) - nom
    d = 0.5 * (hi - lo)

    # Central parabolic region
    central = nom + s * alpha**2 + d * alpha

    # Linear extensions for |alpha| > 1
    high_ext = nom + (2 * s + d) * (alpha - 1) + (hi - nom)
    low_ext = nom - (2 * s - d) * (alpha + 1) + (lo - nom)

    return cast(
        TensorVar,
        pt.where(alpha > 1, high_ext, pt.where(alpha < -1, low_ext, central)),  # type: ignore[no-untyped-call]
    )


def interpolate_poly6(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    6th-order polynomial interpolation between hi/lo values.

    .. math::

        f(\alpha) = \begin{cases}
        \text{nom} + \alpha (\text{hi} - \text{nom}) & \text{if } \alpha > 1 \\
        \text{nom} + \alpha (\text{nom} - \text{lo}) & \text{if } \alpha < -1 \\
        \text{nom} + \alpha (S + \alpha A (15 + \alpha^2 (3\alpha^2 - 10))) & \text{otherwise}
        \end{cases}

    where :math:`S = \frac{1}{2}(\text{hi} - \text{lo})` and :math:`A = \frac{1}{16}(\text{hi} + \text{lo} - 2\text{nom})`.
    """
    S = 0.5 * (hi - lo)
    A = (1.0 / 16.0) * (hi + lo - 2 * nom)

    # 6th-order polynomial for |alpha| <= 1
    poly_term = S + alpha * A * (15 + alpha**2 * (3 * alpha**2 - 10))
    central = nom + alpha * poly_term

    # Linear extensions for |alpha| > 1
    high_ext = nom + alpha * (hi - nom)
    low_ext = nom + alpha * (nom - lo)

    return cast(
        TensorVar,
        pt.where(alpha > 1, high_ext, pt.where(alpha < -1, low_ext, central)),  # type: ignore[no-untyped-call]
    )


def interpolate_exp(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    Exponential interpolation between hi/lo values (pyhf code1 compatible).

    .. math::

        f(\alpha) = \begin{cases}
        \text{nom} \cdot \left(\frac{\text{hi}}{\text{nom}}\right)^{\alpha} & \text{if } \alpha \geq 0 \\
        \text{nom} \cdot \left(\frac{\text{lo}}{\text{nom}}\right)^{-\alpha} & \text{if } \alpha < 0
        \end{cases}
    """
    return cast(
        TensorVar,
        pt.where(  # type: ignore[no-untyped-call]
            alpha >= 0,
            nom * pt.power(hi / nom, alpha),  # type: ignore[no-untyped-call]
            nom * pt.power(lo / nom, -alpha),  # type: ignore[no-untyped-call]
        ),
    )


def interpolate_code4(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar, alpha0: float = 1.0
) -> TensorVar:
    r"""
    pyhf code4 polynomial interpolation with exponential extrapolation (pyhf compatible).

    .. math::

        f(\alpha) = \begin{cases}
        \text{nom} \cdot \left(\frac{\text{hi}}{\text{nom}}\right)^{\alpha} & \text{if } \alpha \geq \alpha_0 \\
        \text{nom} \cdot \left(1 + \sum_{i=1}^6 a_i \alpha^i\right) & \text{if } |\alpha| < \alpha_0 \\
        \text{nom} \cdot \left(\frac{\text{lo}}{\text{nom}}\right)^{-\alpha} & \text{if } \alpha \leq -\alpha_0
        \end{cases}

    The polynomial coefficients are determined by boundary conditions for continuity.
    They take :math:`\log t := 0` for a ratio :math:`t \leq 0`, so the
    interpolation is finite for :math:`|\alpha| < \alpha_0` and equals the
    nominal at :math:`\alpha = 0` even when ``lo`` or ``hi`` is zero or
    negative.

    HS3 Reference:
        `HistFactory, HS3 v0.3
        <https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md>`_,
        the worked example "multiplicative, polynomial (6th degree)
        interpolation and exponential extrapolation"
    """

    # Ratios
    hi_ratio = hi / nom
    lo_ratio = lo / nom

    # Boundary values at alpha0
    hi_at_alpha0 = pt.power(hi_ratio, alpha0)  # type: ignore[no-untyped-call]
    lo_at_alpha0 = pt.power(lo_ratio, alpha0)  # type: ignore[no-untyped-call]

    # Reuse logarithms across the first- and second-derivative terms. The
    # HS3 v0.3 HistFactory chapter sets log t := 0 for t <= 0 in the
    # coefficients of I_5, which keeps the polynomial finite for a zero or
    # negative ratio:
    # https://hep-statistics-serialization-standard.github.io/chapters/3.3_histfactory/#sec:histfactory
    log_hi_ratio = _log_or_zero(hi_ratio)
    log_lo_ratio = _log_or_zero(lo_ratio)

    # RHS vector b
    b = pt.stack(
        [
            hi_at_alpha0 - 1.0,
            lo_at_alpha0 - 1.0,
            log_hi_ratio * hi_at_alpha0,
            -log_lo_ratio * lo_at_alpha0,
            pt.power(log_hi_ratio, 2) * hi_at_alpha0,  # type: ignore[no-untyped-call]
            pt.power(log_lo_ratio, 2) * lo_at_alpha0,  # type: ignore[no-untyped-call]
        ]
    )

    # Compute all polynomial coefficients in one tensor operation. Matching the
    # matrix dtype to b preserves float32 inputs instead of forcing float64.
    coefficient_matrix = _code4_coefficient_tensor(
        alpha0,
        b.dtype,
    )
    coeffs = pt.tensordot(coefficient_matrix, b, axes=[[1], [0]])

    # linear_coeff: (*coeff_batch); coeffs[1:]: (5, *coeff_batch) for a2..a6.
    poly_sum = _code4_poly_sum(alpha, coeffs[0], coeffs[1:])
    one = pt.constant(1.0, dtype=poly_sum.dtype)
    poly_result = nom * (one + poly_sum)

    # Exponential extrapolation. Each branch sees alpha only where it is
    # selected and its boundary elsewhere: pt.where passes a zero gradient to
    # the unselected branch, but for a negative ratio d(ratio**alpha)/dalpha is
    # NaN at non-integer alpha, and 0 * NaN is NaN.
    alpha_hi = pt.where(alpha >= alpha0, alpha, alpha0)  # type: ignore[no-untyped-call]
    alpha_lo = pt.where(alpha <= -alpha0, alpha, -alpha0)  # type: ignore[no-untyped-call]
    exp_hi = nom * pt.power(hi_ratio, alpha_hi)  # type: ignore[no-untyped-call]
    exp_lo = nom * pt.power(lo_ratio, -alpha_lo)  # type: ignore[no-untyped-call]

    # Combine based on alpha value
    result = pt.where(  # type: ignore[no-untyped-call]
        alpha >= alpha0,
        exp_hi,
        pt.where(alpha <= -alpha0, exp_lo, poly_result),  # type: ignore[no-untyped-call]
    )

    return cast(TensorVar, result)


def _code4_poly_sum(
    alpha: TensorVar, linear_coeff: TensorVar, coeffs: TensorVar
) -> TensorVar:
    r"""The code4 polynomial :math:`\sum_{i=1}^6 a_i \alpha^i`.

    Args:
        alpha: The parameter, shape ``(*alpha_batch)``.
        linear_coeff: :math:`a_1`, shape ``(*coeff_batch)``.
        coeffs: :math:`a_2, \dots, a_6` along a leading axis, shape
            ``(5, *coeff_batch)``.

    Returns:
        The polynomial, of the broadcast shape of ``alpha`` and the
        coefficient batch.
    """
    # Evaluate a2*alpha**2 + ... + a6*alpha**6 as one tensor contraction and
    # add a1*alpha separately: the second derivative of pt.power(alpha, 1)
    # contains 0 * alpha**-1, which is NaN at alpha = 0, the nominal point
    # where fits start and Asimov fits end. Pad immediately after the
    # coefficient axis so alpha and coefficient batch dimensions retain
    # standard right-aligned broadcasting semantics.
    exponents = _code4_exponent_tensor(
        alpha.dtype,
        alpha.ndim,
    )
    alpha_powers_tensor = pt.power(  # type: ignore[no-untyped-call]
        alpha,
        exponents,
    )

    target_ndim = max(coeffs.ndim, alpha_powers_tensor.ndim)
    if coeffs.ndim < target_ndim:
        pattern = (
            (0,) + ("x",) * (target_ndim - coeffs.ndim) + tuple(range(1, coeffs.ndim))
        )
        coeffs = coeffs.dimshuffle(pattern)  # type: ignore[no-untyped-call]
    if alpha_powers_tensor.ndim < target_ndim:
        pattern = (
            (0,)
            + ("x",) * (target_ndim - alpha_powers_tensor.ndim)
            + tuple(range(1, alpha_powers_tensor.ndim))
        )
        alpha_powers_tensor = alpha_powers_tensor.dimshuffle(pattern)

    higher_sum = pt.sum(coeffs * alpha_powers_tensor, axis=0)  # type: ignore[no-untyped-call]
    return cast(TensorVar, linear_coeff * alpha + higher_sum)


# Precomputed responses.
#
# When the nominal and both variations are constants, every coefficient of a
# response depends on them alone. The helpers below compute those
# coefficients once in NumPy, in float64, and build only the part of the
# response that depends on alpha, instead of building the coefficients into
# the graph entry by entry. Each mirrors the symbolic helper of the same
# shape (``_precomputed_lin`` mirrors :func:`interpolate_lin`, and so on): it
# evaluates the same formulas, so the two agree to rounding, and the symbolic
# helper stays the reference. The NumPy arithmetic is the arithmetic the graph
# would do on the same float64 constants, so it introduces no cancellation the
# symbolic path does not have. Arrays broadcast against alpha right-aligned,
# as in NumPy.

FloatArray = npt.NDArray[np.float64]


def _align(alpha: TensorVar, *arrays: FloatArray) -> tuple[TensorVar, list[FloatArray]]:
    """Give ``alpha`` and ``arrays`` a common number of dimensions.

    Broadcastable axes are prepended to ``alpha`` once (one DimShuffle) and
    to the arrays in NumPy, so the elementwise operations of a response
    insert no DimShuffle of their own.
    """
    ndim = max(alpha.ndim, *(array.ndim for array in arrays))
    if alpha.ndim < ndim:
        pattern = ("x",) * (ndim - alpha.ndim) + tuple(range(alpha.ndim))
        alpha = cast(TensorVar, alpha.dimshuffle(pattern))  # type: ignore[no-untyped-call]
    return alpha, [
        array.reshape((1,) * (ndim - array.ndim) + array.shape) for array in arrays
    ]


def _offset(nom: FloatArray, value: TensorVar) -> TensorVar:
    """``nom + value``, with no node for an all-zero ``nom`` (an ``add`` response)."""
    if not np.any(nom):
        return value
    return cast(TensorVar, value + nom)


def _scale(nom: FloatArray, value: TensorVar) -> TensorVar:
    """``nom * value``, with no node for an all-one ``nom`` (a ``mult`` response)."""
    if np.all(nom == 1.0):
        return value
    return cast(TensorVar, value * nom)


def _ratios(
    nom: FloatArray, hi: FloatArray, lo: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``hi / nom`` and ``lo / nom``.

    A zero ``nom`` gives non-finite ratios, and so a non-finite response, as
    the symbolic path does; NumPy's warning for it is silenced so that the
    build reports it no differently from the symbolic path.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return hi / nom, lo / nom


def _log_or_zero_array(t: FloatArray) -> FloatArray:
    """:func:`_log_or_zero` in NumPy: :math:`\\log t` for t > 0, else 0."""
    positive = t > 0
    return np.where(positive, np.log(np.where(positive, t, 1.0)), 0.0)


def _precomputed_lin(
    alpha: TensorVar, nom: FloatArray, hi: FloatArray, lo: FloatArray
) -> TensorVar:
    """:func:`interpolate_lin` for constant ``nom``, ``hi`` and ``lo``."""
    alpha, (nom, hi, lo) = _align(alpha, nom, hi, lo)
    slope = pt.where(alpha >= 0, hi - nom, nom - lo)  # type: ignore[no-untyped-call]
    return _offset(nom, cast(TensorVar, alpha * slope))


def _precomputed_exp(
    alpha: TensorVar, nom: FloatArray, hi: FloatArray, lo: FloatArray
) -> TensorVar:
    """:func:`interpolate_exp` for constant ``nom``, ``hi`` and ``lo``."""
    alpha, (nom, hi, lo) = _align(alpha, nom, hi, lo)
    hi_ratio, lo_ratio = _ratios(nom, hi, lo)
    response = pt.where(  # type: ignore[no-untyped-call]
        alpha >= 0,
        pt.power(hi_ratio, alpha),  # type: ignore[no-untyped-call]
        pt.power(lo_ratio, -alpha),  # type: ignore[no-untyped-call]
    )
    return _scale(nom, response)


def _precomputed_parabolic(
    alpha: TensorVar, nom: FloatArray, hi: FloatArray, lo: FloatArray
) -> TensorVar:
    """:func:`interpolate_parabolic` for constant ``nom``, ``hi`` and ``lo``."""
    alpha, (nom, hi, lo) = _align(alpha, nom, hi, lo)
    s = 0.5 * (hi + lo) - nom
    d = 0.5 * (hi - lo)
    central = s * alpha**2 + d * alpha
    high_ext = (2 * s + d) * (alpha - 1) + (hi - nom)
    low_ext = (lo - nom) - (2 * s - d) * (alpha + 1)
    response = pt.where(  # type: ignore[no-untyped-call]
        alpha > 1,
        high_ext,
        pt.where(alpha < -1, low_ext, central),  # type: ignore[no-untyped-call]
    )
    return _offset(nom, response)


def _precomputed_poly6(
    alpha: TensorVar, nom: FloatArray, hi: FloatArray, lo: FloatArray
) -> TensorVar:
    """:func:`interpolate_poly6` for constant ``nom``, ``hi`` and ``lo``.

    Every branch is ``nom + alpha * slope``, so alpha multiplies the selected
    slope once.
    """
    alpha, (nom, hi, lo) = _align(alpha, nom, hi, lo)
    S = 0.5 * (hi - lo)
    A = (1.0 / 16.0) * (hi + lo - 2 * nom)
    alpha_sq = alpha**2
    poly_term = S + alpha * A * (15 + alpha_sq * (3 * alpha_sq - 10))
    slope = pt.where(  # type: ignore[no-untyped-call]
        alpha > 1,
        hi - nom,
        pt.where(alpha < -1, nom - lo, poly_term),  # type: ignore[no-untyped-call]
    )
    return _offset(nom, cast(TensorVar, alpha * slope))


def _precomputed_code4(
    alpha: TensorVar, nom: FloatArray, hi: FloatArray, lo: FloatArray
) -> TensorVar:
    """:func:`interpolate_code4` (with ``alpha0 = 1``) for constant ``nom``, ``hi`` and ``lo``.

    The six polynomial coefficients are solved in NumPy from the same
    boundary conditions, with the same :math:`\\log t := 0` convention for a
    ratio :math:`t \\leq 0`.
    """
    alpha, (nom, hi, lo) = _align(alpha, nom, hi, lo)
    hi_ratio, lo_ratio = np.broadcast_arrays(*_ratios(nom, hi, lo))
    log_hi_ratio = _log_or_zero_array(hi_ratio)
    log_lo_ratio = _log_or_zero_array(lo_ratio)
    # RHS vector b, shape (6, *batch). With alpha0 = 1 each ratio**alpha0 is
    # the ratio itself.
    b = np.stack(
        [
            hi_ratio - 1.0,
            lo_ratio - 1.0,
            log_hi_ratio * hi_ratio,
            -log_lo_ratio * lo_ratio,
            log_hi_ratio**2 * hi_ratio,
            log_lo_ratio**2 * lo_ratio,
        ]
    )
    # (6, 6) x (6, *batch) -> (6, *batch): a1..a6.
    coeffs = np.tensordot(_code4_coefficient_matrix(1.0), b, axes=([1], [0]))
    poly_sum = _code4_poly_sum(
        alpha,
        pt.as_tensor_variable(coeffs[0]),
        pt.as_tensor_variable(coeffs[1:]),
    )
    one = pt.constant(1.0, dtype=poly_sum.dtype)
    # As in interpolate_code4, each exponential branch sees alpha only where
    # it is selected, so the unselected one cannot leak a NaN gradient.
    upper = alpha >= 1.0
    lower = alpha <= -1.0
    alpha_hi = pt.where(upper, alpha, 1.0)  # type: ignore[no-untyped-call]
    alpha_lo = pt.where(lower, alpha, -1.0)  # type: ignore[no-untyped-call]
    response = pt.where(  # type: ignore[no-untyped-call]
        upper,
        pt.power(hi_ratio, alpha_hi),  # type: ignore[no-untyped-call]
        pt.where(  # type: ignore[no-untyped-call]
            lower,
            pt.power(lo_ratio, -alpha_lo),  # type: ignore[no-untyped-call]
            one + poly_sum,
        ),
    )
    return _scale(nom, response)


#: The precomputed counterpart of each symbolic helper.
_PRECOMPUTED: dict[
    Callable[[TensorVar, TensorVar, TensorVar, TensorVar], TensorVar],
    Callable[[TensorVar, FloatArray, FloatArray, FloatArray], TensorVar],
] = {
    interpolate_lin: _precomputed_lin,
    interpolate_exp: _precomputed_exp,
    interpolate_parabolic: _precomputed_parabolic,
    interpolate_poly6: _precomputed_poly6,
    interpolate_code4: _precomputed_code4,
}


def _constant_values(*tensors: TensorVar) -> list[FloatArray] | None:
    """The float64 values of ``tensors`` if every one is a constant, else None."""
    if not all(isinstance(t, TensorConstant) for t in tensors):
        return None
    return [
        np.asarray(cast("TensorConstant[Any]", t).data, dtype=np.float64)
        for t in tensors
    ]


InterpolationShape = Literal["poly1", "poly2", "poly6", "exp"]

#: The combinations of ``(type, in, out)`` pyhs3 evaluates, each with the
#: helper that gives ``nom + I`` (``add``) or ``nom * I`` (``mult``).  They are
#: the six worked examples of the HS3 v0.3 HistFactory chapter, and the two
#: ``out`` functions of the same kind as a two-piece ``in`` function: by steps
#: 3 and 5 of the chapter's rule, continuity of the value and of the first
#: derivative at :math:`\pm 1` fixes both parameters of such an ``out``
#: function to the ``in`` piece continued, the response of ``out: null``.  For
#: ``mult`` the helper is evaluated in ratio space (nominal 1), where
#: ``nom * I = I``.
_RESPONSES: dict[
    tuple[str, str, str | None],
    Callable[[TensorVar, TensorVar, TensorVar, TensorVar], TensorVar],
] = {
    ("add", "poly1", None): interpolate_lin,
    ("mult", "exp", None): interpolate_exp,
    ("add", "poly2", "poly1"): interpolate_parabolic,
    ("add", "poly6", "poly1"): interpolate_poly6,
    ("mult", "poly6", "exp"): interpolate_code4,
    ("mult", "poly6", "poly1"): interpolate_poly6,
    ("add", "poly1", "poly1"): interpolate_lin,
    ("mult", "exp", "exp"): interpolate_exp,
}


class Interpolation(BaseModel):
    r"""
    The response of a ``histosys`` or ``normsys`` modifier to its parameter.

    The HS3 v0.3 interpolation descriptor ``{type, in, out}``: ``type`` says
    how the response combines with the nominal (``add`` or ``mult``), ``in``
    is the interpolating function for :math:`|\theta| < 1`, and ``out`` the
    extrapolating function for :math:`|\theta| \geq 1`, or ``None`` to
    continue the ``in`` function.

    pyhs3 evaluates the six combinations the spec works out, which are the
    combinations ROOT and pyhf use, and two that give the same responses as
    two of them. Any other combination, whether the spec's rule leaves it
    undefined or pyhs3 does not implement it, fails validation rather than
    being replaced by another.

    The six, with the ROOT interpolation code each corresponds to:

    - ``{"type": "add", "in": "poly1", "out": null}``: code 0
    - ``{"type": "mult", "in": "exp", "out": null}``: code 1
    - ``{"type": "add", "in": "poly2", "out": "poly1"}``: code 2
    - ``{"type": "add", "in": "poly6", "out": "poly1"}``: code 4
    - ``{"type": "mult", "in": "poly6", "out": "exp"}``: code 5
    - ``{"type": "mult", "in": "poly6", "out": "poly1"}``: code 6

    The two with an ``out`` function of the same kind as the ``in`` function,
    which the spec's rule makes the ``in`` function continued:

    - ``{"type": "add", "in": "poly1", "out": "poly1"}``: the response of code 0
    - ``{"type": "mult", "in": "exp", "out": "exp"}``: the response of code 1

    HS3 Reference:
        `HistFactory, HS3 v0.3
        <https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md>`_
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, populate_by_name=True, serialize_by_alias=True
    )

    type: Literal["add", "mult"]
    in_: InterpolationShape = Field(alias="in")
    out: InterpolationShape | None

    @model_validator(mode="after")
    def _check_combination(self) -> Interpolation:
        """Reject a combination pyhs3 does not evaluate."""
        if (self.type, self.in_, self.out) not in _RESPONSES:
            implemented = ", ".join(
                f"{{type: {t}, in: {i}, out: {o}}}" for t, i, o in _RESPONSES
            )
            msg = (
                f"Interpolation {{type: {self.type}, in: {self.in_}, out: "
                f"{self.out}}} is not supported (undefined by HS3 v0.3 or not "
                f"implemented by pyhs3). Implemented: {implemented}"
            )
            raise ValueError(msg)
        return self

    @model_serializer(mode="wrap")
    def _write_out(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Write ``out`` even when it is null and the dump excludes ``None``.

        ``out`` is one of the three components of the descriptor, null
        meaning "continue the ``in`` function", so dropping it would write an
        incomplete descriptor.
        """
        data: dict[str, Any] = handler(self)
        data.setdefault("out", self.out)
        return data

    @property
    def is_additive(self) -> bool:
        """Whether the response adds to the nominal (``type`` ``add``)."""
        return self.type == "add"

    def response(
        self, alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
    ) -> TensorVar:
        r"""
        The response function :math:`I(\alpha; y_-, y_0, y_+)` of the spec.

        It is anchored by ``type``: for ``add``, :math:`I(0) = 0` and
        :math:`I(\pm 1) = y_\pm - y_0`; for ``mult``, :math:`I(0) = 1` and
        :math:`I(\pm 1) = y_\pm / y_0`. ``nom``, ``hi`` and ``lo`` broadcast
        elementwise against ``alpha``. For ``mult``, a zero ``nom`` gives a
        non-finite response.

        Args:
            alpha: The parameter :math:`\alpha`.
            nom: The nominal :math:`y_0`.
            hi: The value :math:`y_+` at :math:`\alpha = +1`.
            lo: The value :math:`y_-` at :math:`\alpha = -1`.

        Returns:
            :math:`I`, of the broadcast shape of the inputs.

        When ``nom``, ``hi`` and ``lo`` are all constants, the coefficients
        of :math:`I` are computed in NumPy when the graph is built, and only
        the dependence on :math:`\alpha` enters the graph; otherwise the
        coefficients are part of the graph.
        """
        shape = _RESPONSES[(self.type, self.in_, self.out)]
        constants = _constant_values(nom, hi, lo)
        if constants is not None:
            nom_value, hi_value, lo_value = constants
            precomputed = _PRECOMPUTED[shape]
            if self.is_additive:
                return precomputed(
                    alpha, np.zeros(()), hi_value - nom_value, lo_value - nom_value
                )
            return precomputed(
                alpha, np.ones(()), *_ratios(nom_value, hi_value, lo_value)
            )
        if self.is_additive:
            hi_delta, lo_delta = hi - nom, lo - nom
            zero = pt.constant(0.0, dtype=hi_delta.dtype)
            return shape(alpha, zero, hi_delta, lo_delta)
        hi_ratio, lo_ratio = hi / nom, lo / nom
        one = pt.constant(1.0, dtype=hi_ratio.dtype)
        return shape(alpha, one, hi_ratio, lo_ratio)

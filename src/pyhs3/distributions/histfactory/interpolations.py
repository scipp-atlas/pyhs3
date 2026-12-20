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

# Import existing distributions for constraint terms
from pyhs3.exceptions import HS3Exception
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
    """Inverse boundary-condition matrix for the code4/code4p polynomials.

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


class InterpolationError(HS3Exception):
    """Raised when an unknown interpolation method name is requested."""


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


def interpolate_log(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    Logarithmic interpolation between hi/lo values.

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
    """

    # Ratios
    hi_ratio = hi / nom
    lo_ratio = lo / nom

    # Boundary values at alpha0
    hi_at_alpha0 = pt.power(hi_ratio, alpha0)  # type: ignore[no-untyped-call]
    lo_at_alpha0 = pt.power(lo_ratio, alpha0)  # type: ignore[no-untyped-call]

    # Reuse logarithms across the first- and second-derivative terms.
    log_hi_ratio = pt.log(hi_ratio)
    log_lo_ratio = pt.log(lo_ratio)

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

    # Evaluate a2*alpha**2 + ... + a6*alpha**6 as one tensor contraction and
    # add a1*alpha separately: the second derivative of pt.power(alpha, 1)
    # contains 0 * alpha**-1, which is NaN at alpha = 0, the nominal point
    # where fits start and Asimov fits end. Pad immediately after the
    # coefficient axis so alpha and coefficient batch dimensions retain
    # standard right-aligned broadcasting semantics.
    # linear_coeff: (*coeff_batch); coeffs: (5, *coeff_batch) for a2..a6.
    linear_coeff = coeffs[0]
    coeffs = coeffs[1:]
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
        coeffs = coeffs.dimshuffle(pattern)
    if alpha_powers_tensor.ndim < target_ndim:
        pattern = (
            (0,)
            + ("x",) * (target_ndim - alpha_powers_tensor.ndim)
            + tuple(range(1, alpha_powers_tensor.ndim))
        )
        alpha_powers_tensor = alpha_powers_tensor.dimshuffle(pattern)

    higher_sum = pt.sum(coeffs * alpha_powers_tensor, axis=0)  # type: ignore[no-untyped-call]
    poly_sum = linear_coeff * alpha + higher_sum
    one = pt.constant(1.0, dtype=poly_sum.dtype)
    poly_result = nom * (one + poly_sum)

    # Exponential extrapolation
    exp_hi = nom * pt.power(hi_ratio, alpha)  # type: ignore[no-untyped-call]
    exp_lo = nom * pt.power(lo_ratio, -alpha)  # type: ignore[no-untyped-call]

    # Combine based on alpha value
    result = pt.where(  # type: ignore[no-untyped-call]
        alpha >= alpha0,
        exp_hi,
        pt.where(alpha <= -alpha0, exp_lo, poly_result),  # type: ignore[no-untyped-call]
    )

    return cast(TensorVar, result)


def interpolate_code0(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    pyhf code0 piecewise-linear interpolation (additive deltas).

    Alias for :func:`interpolate_lin`.

    .. math::

        f(\alpha) = I^0 + I_{\text{lin}}(\alpha; I^0, I^+, I^-)

    where

    .. math::

        I_{\text{lin}}(\alpha; I^0, I^+, I^-) = \begin{cases}
        \alpha(I^+ - I^0) & \text{if } \alpha \geq 0 \\
        \alpha(I^0 - I^-) & \text{if } \alpha < 0
        \end{cases}
    """
    return interpolate_lin(alpha, nom, hi, lo)


def interpolate_code1(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    pyhf code1 piecewise-exponential interpolation (multiplicative factors).

    Alias for :func:`interpolate_exp`.

    .. math::

        f(\alpha) = I^0 \cdot I_{\text{exp}}(\alpha; I^0, I^+, I^-)

    where

    .. math::

        I_{\text{exp}}(\alpha; I^0, I^+, I^-) = \begin{cases}
        \left(\frac{I^+}{I^0}\right)^{\alpha} & \text{if } \alpha \geq 0 \\
        \left(\frac{I^-}{I^0}\right)^{-\alpha} & \text{if } \alpha < 0
        \end{cases}
    """
    return interpolate_exp(alpha, nom, hi, lo)


def interpolate_code2(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    r"""
    Code2 quadratic interpolation with continuous linear extrapolation (additive deltas).

    Alias for :func:`interpolate_parabolic`.

    .. math::

        f(\alpha) = I^0 + I_{\text{quad|lin}}(\alpha; I^0, I^+, I^-)

    where

    .. math::

        I_{\text{quad|lin}}(\alpha; I^0, I^+, I^-) = \begin{cases}
        (b + 2a)(\alpha - 1) + (a + b) & \text{if } \alpha > 1 \\
        a\alpha^2 + b\alpha & \text{if } |\alpha| \leq 1 \\
        (b - 2a)(\alpha + 1) + (a - b) & \text{if } \alpha < -1
        \end{cases}

    with :math:`a = \frac{1}{2}((I^+ - I^0) + (I^- - I^0))` and :math:`b = \frac{1}{2}((I^+ - I^0) - (I^- - I^0))`.

    .. note::

        The extrapolation branches include the :math:`(a + b) = I^+ - I^0` and
        :math:`(a - b) = I^- - I^0` offsets, making the function continuous at
        :math:`\alpha = \pm 1`. This matches ROOT's
        ``FlexibleInterpVar``/``PiecewiseInterpolation`` code 2
        (``RooFit::Detail::MathFuncs::flexibleInterpSingle``, case 2). pyhf's
        ``code2`` interpolator omits these offsets and is discontinuous at the
        boundary; pyhs3 deliberately diverges from pyhf here in favor of
        continuity -- see https://github.com/scikit-hep/pyhf/issues/2729.
    """
    return interpolate_parabolic(alpha, nom, hi, lo)


def interpolate_code4p(
    alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar, alpha0: float = 1.0
) -> TensorVar:
    r"""
    pyhf code4p piecewise-linear with polynomial interpolation for |alpha| < 1 (additive deltas).

    .. math::

        f(\alpha) = I^0 + I_{\text{lin|poly}}(\alpha; I^0, I^+, I^-)

    Linear extrapolation for :math:`|\alpha| \geq \alpha_0`, polynomial interpolation for :math:`|\alpha| < \alpha_0`.
    """
    hi_delta = hi - nom
    lo_delta = lo - nom

    # For |alpha| >= alpha0, use linear extrapolation
    linear_hi = nom + alpha * hi_delta
    linear_lo = nom - alpha * lo_delta

    # For |alpha| < alpha0, use polynomial (similar to code4 but additive)
    # Calculate polynomial coefficients for boundary matching
    A_inv = _code4_coefficient_matrix(alpha0)

    # Boundary values at alpha0 (additive form)
    hi_at_alpha0 = alpha0 * hi_delta
    lo_at_alpha0 = alpha0 * lo_delta

    # RHS vector b (for additive deltas)
    b = [
        hi_at_alpha0,
        lo_at_alpha0,
        hi_delta,
        -lo_delta,
        0.0,  # Second derivatives
        0.0,
    ]

    # Calculate polynomial coefficients
    coeffs = []
    for i in range(6):
        coeff = sum(A_inv[i][j] * b[j] for j in range(6))
        coeffs.append(coeff)

    # Polynomial evaluation: sum(a_i * alpha^i for i=1..6)
    alpha_powers = [alpha, alpha**2, alpha**3, alpha**4, alpha**5, alpha**6]
    poly_result = nom + sum(coeffs[i] * alpha_powers[i] for i in range(6))

    # Combine based on alpha value
    result = pt.where(  # type: ignore[no-untyped-call]
        alpha >= alpha0,
        linear_hi,
        pt.where(alpha <= -alpha0, linear_lo, poly_result),  # type: ignore[no-untyped-call]
    )

    return cast(TensorVar, result)


_INTERPOLATION_METHODS: dict[
    str,
    Callable[[TensorVar, TensorVar, TensorVar, TensorVar], TensorVar],
] = {
    "lin": interpolate_lin,
    "log": interpolate_log,
    "exp": interpolate_exp,
    "code0": interpolate_code0,
    "code1": interpolate_code1,
    "code2": interpolate_code2,
    "code4": interpolate_code4,
    "code4p": interpolate_code4p,
    "parabolic": interpolate_parabolic,
    "poly6": interpolate_poly6,
}


InterpolationShape = Literal["poly1", "poly2", "poly6", "exp"]

#: The combinations of ``(type, in, out)`` pyhs3 evaluates, each with the
#: helper that gives ``nom + I`` (``add``) or ``nom * I`` (``mult``).  They are
#: the six worked examples of the HS3 v0.3 HistFactory chapter.  For ``mult``
#: the helper is evaluated in ratio space (nominal 1), where ``nom * I = I``.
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
}


def _undefined_reason(type_: str, in_: str, out: str | None) -> str | None:
    """Why the spec's rule leaves ``(type, in, out)`` undefined, or ``None`` if it defines it.

    Follows the five-step rule of the HS3 v0.3 HistFactory chapter: a
    combination is undefined when parameters are left free after the
    continuity conditions, or when the conditions have no solution.
    """
    if out == "poly6":
        return (
            "poly6 as out function has parameters left free after the "
            "continuity conditions"
        )
    if type_ == "add" and (in_ == "exp" or (in_ == "poly6" and out == "exp")):
        # An exponential in function, or the exponential out function that a
        # poly6 in function requires to reach I(0) at theta=0, would have to
        # take the value 0.
        return "an exponential cannot pass through I(0)=0 of type add"
    if in_ == "poly6" and out in (None, "poly2"):
        return (
            f"poly6 as in function with out {out!r} has parameters left free "
            "after the continuity conditions"
        )
    return None


class Interpolation(BaseModel):
    r"""
    The response of a ``histosys`` or ``normsys`` modifier to its parameter.

    The HS3 v0.3 interpolation descriptor ``{type, in, out}``: ``type`` says
    how the response combines with the nominal (``add`` or ``mult``), ``in``
    is the interpolating function for :math:`|\theta| < 1`, and ``out`` the
    extrapolating function for :math:`|\theta| \geq 1`, or ``None`` to
    continue the ``in`` function.

    A combination the spec's rule leaves undefined fails validation. pyhs3
    evaluates the six combinations the spec works out, which are the
    combinations ROOT and pyhf use; any other valid combination raises
    :class:`NotImplementedError` rather than being replaced by another.

    The six, with the ROOT interpolation code each corresponds to:

    - ``{"type": "add", "in": "poly1", "out": null}``: code 0
    - ``{"type": "mult", "in": "exp", "out": null}``: code 1
    - ``{"type": "add", "in": "poly2", "out": "poly1"}``: code 2
    - ``{"type": "add", "in": "poly6", "out": "poly1"}``: code 4
    - ``{"type": "mult", "in": "poly6", "out": "exp"}``: code 5
    - ``{"type": "mult", "in": "poly6", "out": "poly1"}``: code 6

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
        """Reject undefined combinations, and refuse the ones pyhs3 cannot evaluate."""
        descriptor = f"{{type: {self.type}, in: {self.in_}, out: {self.out}}}"
        reason = _undefined_reason(self.type, self.in_, self.out)
        if reason is not None:
            msg = f"Interpolation {descriptor} is not defined by HS3 v0.3: {reason}"
            raise ValueError(msg)
        if (self.type, self.in_, self.out) not in _RESPONSES:
            implemented = ", ".join(
                f"{{type: {t}, in: {i}, out: {o}}}" for t, i, o in _RESPONSES
            )
            msg = (
                f"Interpolation {descriptor} is valid HS3 v0.3, but pyhs3 does "
                f"not implement it. Implemented: {implemented}"
            )
            raise NotImplementedError(msg)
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
        """
        shape = _RESPONSES[(self.type, self.in_, self.out)]
        if self.is_additive:
            hi_delta, lo_delta = hi - nom, lo - nom
            zero = pt.constant(0.0, dtype=hi_delta.dtype)
            return shape(alpha, zero, hi_delta, lo_delta)
        hi_ratio, lo_ratio = hi / nom, lo / nom
        one = pt.constant(1.0, dtype=hi_ratio.dtype)
        return shape(alpha, one, hi_ratio, lo_ratio)


def apply_interpolation(
    method: str, alpha: TensorVar, nom: TensorVar, hi: TensorVar, lo: TensorVar
) -> TensorVar:
    """Apply the specified interpolation method.

    Args:
        method: Interpolation method name (e.g. ``"lin"``, ``"code0"``, ``"code4p"``).
        alpha: The nuisance parameter value.
        nom: Nominal value.
        hi: High variation value.
        lo: Low variation value.

    Raises:
        InterpolationError: If *method* is not a recognised interpolation name.
    """
    fn = _INTERPOLATION_METHODS.get(method)
    if fn is None:
        known = ", ".join(sorted(_INTERPOLATION_METHODS))
        msg = f"Unknown interpolation method '{method}'. Known methods: {known}"
        raise InterpolationError(msg)
    return fn(alpha, nom, hi, lo)

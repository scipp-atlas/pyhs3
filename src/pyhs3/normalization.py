"""
Normalization utilities for HS3 distributions.

Provides Gauss-Legendre quadrature for computing normalization integrals symbolically.
"""

from __future__ import annotations

import functools
from typing import Any, cast

import numpy as np
import pytensor.tensor as pt
from pytensor.graph.basic import Variable
from pytensor.graph.replace import graph_replace
from pytensor.graph.traversal import io_toposort
from pytensor.tensor.variable import TensorConstant

from pyhs3.typing.aliases import TensorVar

# Default Gauss-Legendre order and the higher per-piece order used when a
# distribution is split at breakpoints.  64 nodes per piece already reach
# ~1e-14 on the #442 and clipping cases, where the split itself fixes the
# accuracy; for the ~1e156..1e254 normalizations with nearly all the mass at
# the domain edge, 64 nodes leave ~2.5e-6 while 96 reach ~2.7e-12.
_GL_ORDER = 64
_BREAKPOINT_GL_ORDER = 96


@functools.cache
def _gl_rule(n: int) -> tuple[TensorVar, TensorVar]:
    """Return the constant nodes and weights of the ``n``-point rule."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return pt.constant(nodes), pt.constant(weights)


def require_finite_bounds(
    distribution_name: str, observable_name: str, lower: TensorVar, upper: TensorVar
) -> None:
    """Refuse to normalize over an observable domain that is open on a side.

    Where the axis of an observable omits a bound, HS3 normalizes over the
    natural support of the distribution on that side (section 2.1,
    "Normalization range",
    https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1_distributions.md).
    The natural support depends on the distribution (the real line for a
    Gaussian, the non-negative reals for an exponential), and pyhs3 does not
    model it, so an infinite bound is an error instead of an integral to
    ``-inf`` or ``inf``.  Only constant bounds can be checked; symbolic
    bounds pass through.

    Args:
        distribution_name: Name of the distribution being normalized, for the message.
        observable_name: Name of the observable, for the message.
        lower: Lower bound of the observable's domain.
        upper: Upper bound of the observable's domain.

    Raises:
        NotImplementedError: If either bound is a constant infinity.
    """
    for side, bound in (("below", lower), ("above", upper)):
        if isinstance(bound, TensorConstant) and not np.all(np.isfinite(bound.data)):
            msg = (
                f"Cannot normalize distribution '{distribution_name}' over observable "
                f"'{observable_name}': its domain is unbounded {side}, and HS3 then "
                f"normalizes over the natural support of the distribution, which "
                f"pyhs3 does not model. Give the axis of "
                f"'{observable_name}' both min and max."
            )
            raise NotImplementedError(msg)


def substitute_variable(
    output: TensorVar, variable: TensorVar, replacement: TensorVar
) -> TensorVar:
    """Return ``output`` with ``variable`` replaced by ``replacement``.

    Only the nodes that depend on ``variable`` are rebuilt, each through its
    ``Op``'s ``make_node`` so that its output type is inferred again from the
    new inputs; every other node is reused as it is.

    This differs from PyTensor's two built-in substitutions:

    - ``graph_replace`` rebuilds only the dependent nodes too, but keeps
      their original output types.  Replacing an observable of unknown
      length ``(?,)`` by a ``(1,)`` bound therefore leaves an axis typed as
      unknown that holds length 1, which PyTensor refuses to broadcast at
      runtime (https://github.com/scipp-atlas/pyhs3/issues/346).
    - ``clone_replace(..., rebuild_strict=False)`` infers the types again but
      copies the whole graph, including the nodes that never depended on
      ``variable``, so an antiderivative evaluated at two bounds carries
      two copies of its parameter-only parts.

    Args:
        output: Expression to substitute into.
        variable: Variable to replace (e.g. an observable's leaf vector).
        replacement: Variable to use instead; may have a different static
            shape, e.g. ``(1,)`` for ``(?,)``.

    Returns:
        The substituted expression, or ``output`` itself if it does not
        depend on ``variable``.
    """
    rebuilt: dict[Variable[Any, Any], Variable[Any, Any]] = {variable: replacement}
    for node in io_toposort([], [output]):
        if any(var in rebuilt for var in node.inputs):
            new_node = node.op.make_node(
                *(rebuilt.get(var, var) for var in node.inputs)
            )
            rebuilt.update(zip(node.outputs, new_node.outputs, strict=True))
    return cast(TensorVar, rebuilt.get(output, output))


def gauss_legendre_integral(
    expression: TensorVar,
    variable: TensorVar,  # note: variable must be the 1-D leaf tensor, not an ExpandDims view
    lower: TensorVar,
    upper: TensorVar,
    n: int = _GL_ORDER,
) -> TensorVar:
    r"""
    Compute a definite integral symbolically via Gauss-Legendre quadrature.

    Gauss-Legendre quadrature approximates the integral over :math:`[a, b]` by
    evaluating the integrand at specific nodes and summing with weights. This
    implementation uses N-point quadrature (64 points by default), which
    integrates polynomials up to degree 2N-1 exactly.

    The standard Gauss-Legendre formula is defined on :math:`[-1, 1]`:

    .. math::

        \int_{-1}^{1} f(t)\,dt \approx \sum_{i=1}^{N} w_i\,f(t_i)

    To integrate over an arbitrary interval :math:`[a, b]`, we apply a linear
    change of variables:

    .. math::

        x = \frac{b-a}{2}t + \frac{a+b}{2}, \quad t \in [-1, 1], \quad x \in [a, b]

    The Jacobian :math:`dx = \frac{b-a}{2}dt` (the "half width") transforms the
    integral to:

    .. math::

        \int_a^b f(x)\,dx = \frac{b-a}{2} \int_{-1}^{1} f\left(\frac{b-a}{2}t + \frac{a+b}{2}\right) dt

    Applying Gauss-Legendre quadrature yields:

    .. math::

        \int_a^b f(x)\,dx \approx \frac{b-a}{2} \sum_{i=1}^{N} w_i\,f\left(\frac{b-a}{2}t_i + \frac{a+b}{2}\right)

    where :math:`t_i` are the standard Legendre nodes and :math:`w_i` are the
    standard weights on :math:`[-1, 1]`.

    See Also:
        https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature

    Args:
        expression: The PyTensor expression to integrate
        variable: The 1-D leaf tensor to integrate over (not an ExpandDims view).
            Passing the leaf means graph_replace propagates the substitution through
            any ExpandDims(variable) views present in the expression.
        lower: Lower bound :math:`a` (PyTensor expression)
        upper: Upper bound :math:`b` (PyTensor expression)
        n: Number of quadrature nodes (default 64).

    Returns:
        Symbolic integral as a PyTensor expression
    """
    half_width, f_vals = _at_gauss_legendre_nodes(expression, variable, lower, upper, n)
    _, weights_t = _gl_rule(n)
    weights = weights_t.reshape((-1,) + (1,) * (f_vals.ndim - 1))  # type: ignore[no-untyped-call]
    integral = half_width * pt.sum(weights * f_vals, axis=0)  # type: ignore[no-untyped-call]

    return cast(TensorVar, integral)


def gauss_legendre_log_integral(
    log_expression: TensorVar,
    variable: TensorVar,  # note: variable must be the 1-D leaf tensor, not an ExpandDims view
    lower: TensorVar,
    upper: TensorVar,
) -> TensorVar:
    r"""
    Compute the log of a definite integral of ``exp(log_expression)``.

    Uses the 64-point Gauss-Legendre rule of :func:`gauss_legendre_integral`,
    with the sum over the nodes taken in log space:

    .. math::

        \log \int_a^b e^{g(x)}\,dx \approx m
        + \log \left( \frac{b-a}{2} \sum_{i=1}^{N} w_i\,e^{g(x_i) - m} \right),
        \qquad m = \max_i g(x_i)

    Shifting by the largest value :math:`m` keeps every :math:`e^{g(x_i) - m}`
    in :math:`(0, 1]` with at least one term equal to 1, so the sum neither
    overflows where :math:`g` is large nor underflows to 0 where :math:`g` is
    very negative everywhere, as :math:`e^{g}` would.  The Gauss-Legendre
    weights are positive, so no cancellation occurs.  The shift is built into
    the graph, not left to PyTensor's ``log(sum(exp))`` rewrite, for the
    reason given in ``pyhs3.distributions.composite._stable_logsumexp``.  Its
    derivative cancels, so gradients are those of the unshifted form.  If
    :math:`g` is :math:`-\infty` at every node (the integrand is zero to the
    precision of the rule) or :math:`+\infty` at any node, the shifted
    values hold :math:`\infty - \infty` and the result is NaN.

    Args:
        log_expression: The log of the integrand, of shape ``(N,)`` or
            ``(N, ...)`` with the leading axis the one of ``variable``.
        variable: The 1-D leaf tensor to integrate over (not an ExpandDims view).
        lower: Lower bound :math:`a` (PyTensor expression)
        upper: Upper bound :math:`b` (PyTensor expression)

    Returns:
        Symbolic log of the integral, of the shape of ``log_expression``
        without its leading axis.
    """
    half_width, g_vals = _at_gauss_legendre_nodes(
        log_expression, variable, lower, upper, _GL_ORDER
    )
    _, weights_t = _gl_rule(_GL_ORDER)
    # g_vals is (64,) or (64, ...); the max over the node axis is () or (...),
    # which broadcasts against g_vals along its trailing axes.
    shift = pt.max(g_vals, axis=0)  # type: ignore[no-untyped-call]
    weights = weights_t.reshape((-1,) + (1,) * (g_vals.ndim - 1))  # type: ignore[no-untyped-call]
    # The half width multiplies the float64 sum before the log: on its own it
    # can be float32 (pt.constant stores a float that float32 represents
    # exactly, e.g. 5.0, as float32), and its log would be rounded to float32.
    shifted_integral = half_width * pt.sum(weights * pt.exp(g_vals - shift), axis=0)  # type: ignore[no-untyped-call]
    return cast(TensorVar, shift + pt.log(shifted_integral))


def _at_gauss_legendre_nodes(
    expression: TensorVar,
    variable: TensorVar,
    lower: TensorVar,
    upper: TensorVar,
    n: int,
) -> tuple[TensorVar, TensorVar]:
    """Evaluate ``expression`` at the Gauss-Legendre nodes mapped to [lower, upper].

    Args:
        expression: The PyTensor expression to evaluate.
        variable: The 1-D leaf tensor the nodes replace.
        lower: Lower bound of the interval.
        upper: Upper bound of the interval.
        n: Number of quadrature nodes.

    Returns:
        The half width (upper - lower) / 2 of the interval, and the values of
        ``expression`` at the nodes.
    """
    half_width = (upper - lower) / 2.0
    midpoint = (upper + lower) / 2.0
    nodes_t, _ = _gl_rule(n)

    # Quadrature nodes mapped to [lower, upper]: shape (n,)
    x_points = half_width * nodes_t + midpoint

    # Substitute the leaf with the (n,) quadrature points.  Any ExpandDims(variable)
    # views inside expression inherit the substitution and become (n, 1), so f_vals
    # may be (n,) or (n, ...).  Use strict=False so that constant integrands
    # (not depending on variable at all) are returned unchanged rather than raising.
    f_vals = cast(
        TensorVar,
        graph_replace(expression, replace=[(variable, x_points)], strict=False),
    )
    return half_width, f_vals

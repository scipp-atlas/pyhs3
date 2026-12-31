"""
Normalization utilities for HS3 distributions.

Provides Gauss-Legendre quadrature for computing normalization integrals symbolically.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pytensor.graph.basic import Variable
from pytensor.graph.replace import graph_replace, vectorize_graph
from pytensor.graph.traversal import ancestors, io_toposort
from pytensor.tensor.variable import TensorConstant

from pyhs3.typing.aliases import TensorVar

# Default Gauss-Legendre order and the higher per-piece order used when a
# distribution is split at breakpoints.  64 nodes per piece already reach
# ~1e-14 on the #442 and clipping cases, where the split itself fixes the
# accuracy; for the ~1e156..1e254 normalizations with nearly all the mass at
# the domain edge, 64 nodes leave ~2.5e-6 while 96 reach ~2.7e-12.
_GL_ORDER = 64
_BREAKPOINT_GL_ORDER = 96
# The default rule as NumPy arrays, for integrals over fixed bin edges.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(_GL_ORDER)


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


def bound_tensors(
    leaf: TensorVar, lower: TensorVar, upper: TensorVar
) -> tuple[TensorVar, TensorVar]:
    """
    ``(lower, upper)`` as tensors to substitute for ``leaf``.

    An observable's leaf is a vector, so each bound becomes a list of one,
    shape ``(1,)``. A scalar leaf (a variate with a range from the
    analysis domains) takes the bounds as scalars, so the integral is a
    scalar like the variate and gains no length-1 event axis.

    Args:
        leaf: The variable the bounds are substituted for.
        lower: Lower integration bound.
        upper: Upper integration bound.

    Returns:
        The bounds, with ``leaf``'s dtype.
    """
    if leaf.ndim == 0:
        return (
            pt.as_tensor_variable(lower, dtype=leaf.dtype),
            pt.as_tensor_variable(upper, dtype=leaf.dtype),
        )
    return (
        pt.as_tensor_variable([lower], dtype=leaf.dtype),
        pt.as_tensor_variable([upper], dtype=leaf.dtype),
    )


def multidimensional_normalization_error(
    observable_names: Sequence[str],
) -> NotImplementedError:
    """The error for a density that needs normalization over several observables.

    pyhs3 normalizes over one observable at a time
    (https://github.com/scipp-atlas/pyhs3/issues/214).

    Args:
        observable_names: The observables the density would be normalized over.

    Returns:
        The error to raise.
    """
    msg = (
        f"Multi-dimensional normalization is not yet supported "
        f"(observables: {list(observable_names)}). "
        f"See https://github.com/scipp-atlas/pyhs3/issues/214. "
        f"A distribution that depends on an observable only through "
        f"a function is also affected: whether it is normalized over "
        f"that observable (joint) or conditioned on it is undecided, "
        f"see https://github.com/scipp-atlas/pyhs3/issues/396"
    )
    return NotImplementedError(msg)


def gauss_legendre_bin_integrals(
    expression: TensorVar,
    variable: TensorVar,  # note: variable must be the 1-D leaf tensor, not an ExpandDims view
    edges: npt.ArrayLike,
) -> TensorVar:
    r"""
    Integrate an expression over each bin of a binning, by Gauss-Legendre quadrature.

    Applies the 64-point rule of :func:`gauss_legendre_integral` to every bin
    :math:`[e_i, e_{i+1}]` at once:

    .. math::

        I_i \approx \frac{e_{i+1}-e_i}{2} \sum_{j=1}^{64} w_j\,
        f\left(\frac{e_{i+1}-e_i}{2}t_j + \frac{e_i+e_{i+1}}{2}\right)

    The nodes of all :math:`B` bins replace ``variable`` together, as one
    vector of length :math:`64B`, so ``expression`` is evaluated once on all
    of them rather than once per bin.

    The rule is exact for an integrand that is a polynomial of degree up to
    127 within each bin.  It is not accurate for an integrand with a kink, a
    step or a peak much narrower than a bin inside a bin.

    Args:
        expression: The PyTensor expression to integrate, of shape ``(N,)``
            or ``(N, ...)`` with the leading axis the one of ``variable``, or
            constant in ``variable`` (a scalar, or ``(1, ...)``).
        variable: The 1-D leaf tensor to integrate over (not an ExpandDims view).
        edges: The :math:`B + 1` bin edges, in ascending order.

    Returns:
        The integral over each bin, of shape ``(B,)`` or ``(B, ...)``: the
        leading axis of ``expression`` replaced by the bins.
    """
    edges = np.asarray(edges, dtype=np.float64)
    n_bins = len(edges) - 1
    half_width = (edges[1:] - edges[:-1]) / 2.0  # (B,)
    midpoint = (edges[1:] + edges[:-1]) / 2.0  # (B,)
    # (64, B): node j of bin i, flattened in row-major order to (64 * B,) so
    # that it can stand in for the 1-D variable.
    x_points = _GL_NODES[:, None] * half_width[None, :] + midpoint[None, :]
    f_vals = cast(
        TensorVar,
        graph_replace(
            expression,
            replace=[(variable, pt.constant(x_points.ravel()))],
            strict=False,
        ),
    )
    if f_vals.ndim == 0 or f_vals.type.broadcastable[0]:
        # Constant in the variable: give it one value per node, (64 * B, ...).
        f_vals = cast(
            TensorVar,
            f_vals + pt.zeros((x_points.size,) + (1,) * max(f_vals.ndim - 1, 0)),
        )
    trailing = [f_vals.shape[axis] for axis in range(1, f_vals.ndim)]
    # (64 * B, ...) -> (64, B, ...), undoing the flattening of x_points.
    f_vals = f_vals.reshape((_GL_ORDER, n_bins, *trailing))
    weights = _GL_WEIGHTS.reshape((-1, 1) + (1,) * len(trailing))  # (64, 1, 1...)
    widths = half_width.reshape((-1,) + (1,) * len(trailing))  # (B, 1...)
    return cast(TensorVar, widths * pt.sum(weights * f_vals, axis=0))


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
            any ExpandDims(variable) views present in the expression.  A scalar
            (0-D) variable is integrated out of an expression of any shape
            ``S``, and the integral then has shape ``S``.
        lower: Lower bound :math:`a` (PyTensor expression)
        upper: Upper bound :math:`b` (PyTensor expression)
        n: Number of quadrature nodes (default 64).

    Returns:
        Symbolic integral as a PyTensor expression
    """
    if variable not in ancestors([expression]):
        # Constant over the range: the integral is exact, and keeps the shape
        # of the expression, which has no quadrature axis to sum over.
        return cast(TensorVar, (upper - lower) * expression)

    half_width, f_vals = _at_gauss_legendre_nodes(expression, variable, lower, upper, n)
    _, weights_t = _gl_rule(n)
    weights = weights_t.reshape((-1,) + (1,) * (f_vals.ndim - 1))
    integral = half_width * pt.sum(weights * f_vals, axis=0)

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
    shift = pt.max(g_vals, axis=0)
    weights = weights_t.reshape((-1,) + (1,) * (g_vals.ndim - 1))
    # The half width multiplies the float64 sum before the log: on its own it
    # can be float32 (pt.constant stores a float that float32 represents
    # exactly, e.g. 5.0, as float32), and its log would be rounded to float32.
    shifted_integral = half_width * pt.sum(weights * pt.exp(g_vals - shift), axis=0)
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
        variable: The 1-D leaf tensor the nodes replace, or a scalar (0-D)
            variable, which the nodes vectorize over.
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

    if variable.ndim == 0:
        # Vectorize the graph over the (n,) points: the points become a new
        # leading batch axis of every node that depends on the scalar, so for
        # an expression of shape S, f_vals has shape (n, *S).  graph_replace
        # would keep the scalar output types, and substitute_variable cannot
        # rebuild ops fixed to a scalar input (the DimShuffle that broadcasts
        # it against a vector).
        f_vals = cast(
            TensorVar, vectorize_graph(expression, replace={variable: x_points})
        )
    else:
        # Substitute the leaf with the (n,) quadrature points.  Any
        # ExpandDims(variable) views inside expression inherit the substitution
        # and become (n, 1), so f_vals may be (n,) or (n, ...).  Use
        # strict=False so that constant integrands (not depending on variable at
        # all) are returned unchanged rather than raising.
        f_vals = cast(
            TensorVar,
            graph_replace(expression, replace=[(variable, x_points)], strict=False),
        )
    return half_width, f_vals

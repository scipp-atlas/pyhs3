"""Closed-form normalization of ``lognormal_dist`` and ``exponential_dist``.

Both normalize by the exact integral of their raw density over a finite
range instead of by Gauss-Legendre quadrature, so a constraint term of
either type with a range from the analysis domains sums with the others of
its type from one stack (https://github.com/scipp-atlas/pyhs3/issues/495,
https://github.com/scipp-atlas/pyhs3/pull/586).

``exponential_dist`` is HS3's :math:`e^{-cx}` over the whole range, for
either sign of ``x`` and ``c``
(https://github.com/scipp-atlas/pyhs3/issues/608).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytensor_distributions.lognormal as LogNormal
import pytest
from pytensor.compile.maker import function
from pytensor.graph.traversal import applys_between, explicit_graph_inputs
from pytensor.scalar.basic import Expm1
from pytensor.scalar.math import Erfc
from pytensor.tensor.elemwise import Elemwise
from scipy import stats

from pyhs3 import Workspace
from pyhs3.context import Context
from pyhs3.distributions import Distribution, ExponentialDist, LogNormalDist
from pyhs3.nll_graph import vectorize_stacks
from pyhs3.normalization import gauss_legendre_integral


def _integral_functions(dist: Distribution, params: list[str]):
    """Compile (lower, upper, *params) -> normalization integral and its gradient.

    The observable ``x`` enters as an (N, 1) view, so the integral has shape
    (1, 1) for scalar parameters; the compiled value is its single entry.
    """
    lower, upper = pt.dscalar("lower"), pt.dscalar("upper")
    tensors = {name: pt.dscalar(name) for name in params}
    x = pt.dvector("x")
    context = Context(
        parameters={"x": x, **tensors},
        observables={"x": (lower, upper)},
        views={"x": x[:, None]},
    )
    integral = dist._normalization_integral(context, "x", lower, upper)
    assert integral is not None
    assert integral.type.shape == (1, 1)
    scalar = integral[0, 0]
    inputs = [lower, upper, *tensors.values()]
    return (
        function(inputs, scalar),
        function(inputs, pt.grad(scalar, list(tensors.values()))),
    )


def _quadrature(pdf, params: list[str], lower: float, upper: float, values):
    """Gauss-Legendre integral of ``pdf(x, *params)`` over [lower, upper]."""
    x = pt.dvector("x")
    tensors = [pt.dscalar(name) for name in params]
    integral = gauss_legendre_integral(
        pdf(x, *tensors), x, pt.constant(lower), pt.constant(upper)
    )
    return function(tensors, integral)(*values).item()


def _central_differences(value, lower, upper, params, h=1e-6):
    """d(value)/d(param) for each parameter, by central differences."""
    grads = []
    for k in range(len(params)):
        up, down = list(params), list(params)
        up[k] += h
        down[k] -= h
        grads.append((value(lower, upper, *up) - value(lower, upper, *down)) / (2 * h))
    return grads


class TestLogNormalAnalyticNormalization:
    """LogNormalDist normalizes with the exact CDF difference of log x."""

    @staticmethod
    def _functions():
        dist = LogNormalDist(name="ln", x="x", mu="mu", sigma="sigma")
        return _integral_functions(dist, ["mu", "sigma"])

    @pytest.mark.parametrize(
        ("lower", "upper", "mu", "sigma"),
        [
            pytest.param(0.5, 3.0, 0.0, 1.0, id="around-median"),
            pytest.param(0.0, 5.0, 0.3, 0.7, id="lower-at-zero"),
            pytest.param(-2.0, 4.0, 0.3, 0.7, id="negative-lower"),
            pytest.param(0.1, 100.0, 1.0, 2.0, id="wide"),
            pytest.param(1e6, 2e6, 0.0, 1.0, id="right-far-tail"),
            pytest.param(1e-3, 1e-2, 3.0, 0.3, id="left-far-tail"),
            pytest.param(-3.0, -1.0, 0.0, 1.0, id="below-support"),
        ],
    )
    def test_integral_matches_scipy_cdf(self, lower, upper, mu, sigma):
        """F(upper) - F(lower) equals SciPy's lognormal CDF difference to 1e-10 relative."""
        value, _ = self._functions()
        dist = stats.lognorm(s=sigma, scale=np.exp(mu))
        lo, hi = max(lower, 0.0), max(upper, 0.0)
        # sf on the right tail, cdf on the left: each stays accurate where the
        # naive cdf(b) - cdf(a) cancels catastrophically
        right = lo > 0 and np.log(lo) + np.log(hi) > 2 * mu
        expected = dist.sf(lo) - dist.sf(hi) if right else dist.cdf(hi) - dist.cdf(lo)

        np.testing.assert_allclose(
            value(lower, upper, mu, sigma), expected, rtol=1e-10, atol=0
        )

    @pytest.mark.parametrize(
        ("lower", "upper", "mu", "sigma"),
        [(0.0, 5.0, 0.3, 0.7), (0.5, 3.0, 0.0, 1.0), (1.0, 8.0, 1.0, 0.5)],
    )
    def test_integral_matches_quadrature(self, lower, upper, mu, sigma):
        """The closed form agrees with the Gauss-Legendre fallback it replaces."""
        value, _ = self._functions()
        np.testing.assert_allclose(
            value(lower, upper, mu, sigma),
            _quadrature(LogNormal.pdf, ["mu", "sigma"], lower, upper, [mu, sigma]),
            rtol=1e-8,
        )

    @pytest.mark.parametrize(
        ("lower", "upper", "mu", "sigma"),
        [
            (0.0, 5.0, 0.3, 0.7),
            (-1.0, 2.0, 0.3, 1.2),
            (0.5, 3.0, 0.0, 1.0),
            (20.0, 40.0, 1.0, 0.5),
            (1e-3, 1e-2, 0.0, 1.0),
        ],
    )
    def test_gradient_matches_finite_differences(self, lower, upper, mu, sigma):
        """d(integral)/d(mu, sigma) is finite and agrees with central differences."""
        value, grads = self._functions()
        got = grads(lower, upper, mu, sigma)
        assert np.all(np.isfinite(got))
        want = _central_differences(value, lower, upper, [mu, sigma])
        np.testing.assert_allclose(got, want, rtol=1e-6)

    @pytest.mark.parametrize("dependent", ["mu", "sigma"])
    def test_parameter_depending_on_the_observable_defers_to_quadrature(
        self, dependent
    ):
        """A mu or sigma built from x varies under the integral: no closed form."""
        lower, upper = pt.dscalar("lower"), pt.dscalar("upper")
        x = pt.dvector("x")
        view = x[:, None]
        context = Context(
            parameters={
                "x": x,
                "mu": 0.1 * view if dependent == "mu" else pt.dscalar("mu"),
                "s": 1.0 + 0.1 * view if dependent == "sigma" else pt.dscalar("s"),
            },
            observables={"x": (lower, upper)},
            views={"x": view},
        )
        dist = LogNormalDist(name="ln", x="x", mu="mu", sigma="s")
        assert dist._normalization_integral(context, "x", lower, upper) is None

    def test_other_observable_defers_to_quadrature(self):
        lower, upper = pt.dscalar("lower"), pt.dscalar("upper")
        context = Context(
            parameters={n: pt.dscalar(n) for n in ("x", "mu", "s")},
            observables={"mu": (lower, upper)},
        )
        dist = LogNormalDist(name="ln", x="x", mu="mu", sigma="s")
        assert dist._normalization_integral(context, "mu", lower, upper) is None


def _exponential_integral(lower: float, upper: float, c: float) -> float:
    r"""Closed form of :math:`\int_a^b e^{-cx}\,dx`: :math:`(e^{-ca} - e^{-cb})/c`, or :math:`b - a` at :math:`c = 0`."""
    if c == 0.0:
        return upper - lower
    return float((np.exp(-c * lower) - np.exp(-c * upper)) / c)


def _exponential_mean(lower: float, upper: float, c: float) -> float:
    r"""Mean of :math:`x` under :math:`e^{-cx}` truncated to :math:`[a, b]`, :math:`c \ne 0`.

    :math:`1/c + (a e^{-ca} - b e^{-cb}) / (e^{-ca} - e^{-cb})`, the
    derivative of :math:`-\log \int_a^b e^{-cx}\,dx` with respect to :math:`c`.
    """
    ea, eb = np.exp(-c * lower), np.exp(-c * upper)
    return float(1.0 / c + (lower * ea - upper * eb) / (ea - eb))


class TestExponentialAnalyticNormalization:
    r"""ExponentialDist normalizes with the exact integral of :math:`e^{-cx}` over the whole range."""

    @staticmethod
    def _functions():
        dist = ExponentialDist(name="e", x="x", c="c")
        return _integral_functions(dist, ["c"])

    @pytest.mark.parametrize(
        ("lower", "upper", "c"),
        [
            pytest.param(0.0, 5.0, 1.0, id="from-zero"),
            pytest.param(0.5, 3.0, 0.3, id="interior"),
            pytest.param(-3.0, 2.0, 1.5, id="straddling-zero"),
            pytest.param(-4.0, -1.0, 0.8, id="below-zero"),
            pytest.param(600.0, 601.0, 1.0, id="far-tail"),
            pytest.param(50.0, 80.0, 2.0, id="far-tail-scaled"),
            pytest.param(0.0, 2.0, -0.5, id="growing-from-zero"),
            pytest.param(1.0, 3.0, -1.0, id="growing-interior"),
            pytest.param(-1.0, 4.0, -2.0, id="growing-straddling-zero"),
            pytest.param(-4.0, -1.0, -0.8, id="growing-below-zero"),
            pytest.param(-601.0, -600.0, -1.0, id="growing-far-tail"),
        ],
    )
    def test_integral_matches_closed_form(self, lower, upper, c):
        r"""The integral is :math:`(e^{-ca} - e^{-cb})/c`, positive for either sign of c."""
        value, _ = self._functions()
        got = value(lower, upper, c)
        assert got > 0
        np.testing.assert_allclose(
            got, _exponential_integral(lower, upper, c), rtol=1e-10
        )

    @pytest.mark.parametrize(
        ("lower", "c"),
        [(0.0, 1.0), (50.0, 1.0), (3.0, 0.2), (-3.0, 0.2), (-50.0, -1.0), (5.0, -1.0)],
        ids=str,
    )
    def test_narrow_window_keeps_its_precision(self, lower, c):
        r"""A window of width 1e-9 keeps its digits: :math:`e^{-ca} - e^{-cb}` would cancel.

        The integral over :math:`[a, a + w]` is :math:`e^{-ca} \int_0^w e^{-ct}\,dt`,
        and the Taylor series :math:`w - cw^2/2 + c^2w^3/6` is exact to
        float64 precision for :math:`|c| w \approx 10^{-9}`.
        """
        value, _ = self._functions()
        upper = lower + 1e-9
        # the width as the float bounds hold it, not the decimal 1e-9
        width = upper - lower
        expected = np.exp(-c * lower) * (width - c * width**2 / 2 + c**2 * width**3 / 6)
        np.testing.assert_allclose(value(lower, upper, c), expected, rtol=1e-10)

    @pytest.mark.parametrize(("lower", "upper"), [(0.5, 3.0), (-2.0, 1.0)])
    def test_c_zero_gives_the_window_width(self, lower, upper):
        r"""At c = 0 the raw density is 1, so the integral is :math:`b - a`.

        Its derivative there is :math:`-\int_a^b x\,dx = -(b^2 - a^2)/2`,
        the limit from c != 0.
        """
        value, grads = self._functions()
        np.testing.assert_allclose(value(lower, upper, 0.0), upper - lower, rtol=1e-15)
        np.testing.assert_allclose(
            grads(lower, upper, 0.0), [-(upper**2 - lower**2) / 2], rtol=1e-12
        )

    @pytest.mark.parametrize(
        ("lower", "upper", "c"),
        [
            (0.0, 5.0, 1.0),
            (0.5, 3.0, 0.3),
            (1.0, 3.0, -0.7),
            (-3.0, 2.0, 0.9),
            (-3.0, -0.5, -0.4),
        ],
    )
    def test_integral_matches_quadrature(self, lower, upper, c):
        value, _ = self._functions()
        np.testing.assert_allclose(
            value(lower, upper, c),
            _quadrature(lambda x, c: pt.exp(-c * x), ["c"], lower, upper, [c]),
            rtol=1e-10,
        )

    @pytest.mark.parametrize(
        ("lower", "upper", "c"),
        [
            (0.0, 5.0, 1.0),
            (-1.0, 2.0, 0.4),
            (30.0, 40.0, 2.0),
            (1.0, 3.0, -0.7),
            (-4.0, -1.0, 0.8),
            (-4.0, -1.0, -0.8),
        ],
    )
    def test_gradient_matches_finite_differences(self, lower, upper, c):
        value, grads = self._functions()
        got = grads(lower, upper, c)
        assert np.all(np.isfinite(got))
        want = _central_differences(value, lower, upper, [c])
        np.testing.assert_allclose(got, want, rtol=1e-6)

    def test_rate_depending_on_the_observable_defers_to_quadrature(self):
        lower, upper = pt.dscalar("lower"), pt.dscalar("upper")
        x = pt.dvector("x")
        view = x[:, None]
        context = Context(
            parameters={"x": x, "c": 1.0 + 0.1 * view},
            observables={"x": (lower, upper)},
            views={"x": view},
        )
        dist = ExponentialDist(name="e", x="x", c="c")
        assert dist._normalization_integral(context, "x", lower, upper) is None

    def test_other_observable_defers_to_quadrature(self):
        lower, upper = pt.dscalar("lower"), pt.dscalar("upper")
        context = Context(
            parameters={n: pt.dscalar(n) for n in ("x", "c")},
            observables={"c": (lower, upper)},
        )
        dist = ExponentialDist(name="e", x="x", c="c")
        assert dist._normalization_integral(context, "c", lower, upper) is None


def _exponential_on(lower: float, upper: float):
    """ExponentialDist on an (N,) observable ``x`` with the range [lower, upper].

    Returns the distribution, its context, and the ``x`` and ``c`` inputs;
    ``x`` enters as an (N, 1) view, so densities have shape (N, 1).
    """
    x = pt.dvector("x")
    c = pt.dscalar("c")
    context = Context(
        parameters={"x": x, "c": c},
        observables={"x": (pt.constant(lower), pt.constant(upper))},
        views={"x": x[:, None]},
    )
    return ExponentialDist(name="e", x="x", c="c"), context, x, c


class TestExponentialHS3Density:
    r"""ExponentialDist is HS3's :math:`e^{-cx}/\mathcal{M}` on the whole range, for either sign of c.

    https://hep-statistics-serialization-standard.github.io/chapters/2.1.1_fundamental_distributions/#exponential-distribution
    """

    @pytest.mark.parametrize("c", [1.3, 0.0, -0.7])
    def test_raw_density_has_no_cut_off_below_zero(self, c):
        """On a range, the raw density is exp(-c x) and its log is -c x, also for x < 0 and c < 0."""
        dist, context, x, c_var = _exponential_on(-4.0, 3.0)
        events = np.array([-3.0, -0.5, 0.0, 2.0])
        raw, log_raw = function(
            [x, c_var], [dist.likelihood(context), dist.log_likelihood(context)]
        )(events, c)
        np.testing.assert_allclose(raw[:, 0], np.exp(-c * events), rtol=1e-15)
        np.testing.assert_allclose(log_raw[:, 0], -c * events, rtol=1e-15, atol=0.0)

    @pytest.mark.parametrize(
        ("lower", "upper", "c"),
        [
            pytest.param(-2.0, 3.0, 0.9, id="straddling-zero-decaying"),
            pytest.param(-2.0, 3.0, -0.9, id="straddling-zero-growing"),
            pytest.param(-5.0, -1.0, 0.6, id="below-zero-decaying"),
            pytest.param(-5.0, -1.0, -0.6, id="below-zero-growing"),
            pytest.param(0.5, 4.0, 1.2, id="above-zero-decaying"),
            pytest.param(0.5, 4.0, -1.2, id="above-zero-growing"),
        ],
    )
    def test_log_prob_and_gradient_match_closed_form(self, lower, upper, c):
        r"""log p(x) = -c x - log M, with d/dc = -x + E[x] and d/dx = -c.

        The pdf agrees with exp(log p), so probability and log space match.
        """
        dist, context, x, c_var = _exponential_on(lower, upper)
        log_pdf = dist.log_expression(context)
        total = log_pdf.sum()
        fn = function(
            [x, c_var],
            [log_pdf, dist.expression(context), *pt.grad(total, [c_var, x])],
        )
        events = np.linspace(lower, upper, 5)
        got_log, got_pdf, got_dc, got_dx = fn(events, c)

        expected = -c * events - np.log(_exponential_integral(lower, upper, c))
        assert got_log.shape == (5, 1)
        np.testing.assert_allclose(got_log[:, 0], expected, rtol=1e-12)
        np.testing.assert_allclose(got_pdf[:, 0], np.exp(expected), rtol=1e-12)
        np.testing.assert_allclose(
            got_dc,
            np.sum(-events + _exponential_mean(lower, upper, c)),
            rtol=1e-9,
        )
        np.testing.assert_allclose(got_dx, np.full(5, -c), rtol=1e-12)

    @pytest.mark.parametrize(("lower", "upper"), [(0.5, 3.0), (-4.0, 1.5)])
    def test_c_zero_gives_the_uniform_density(self, lower, upper):
        """With c = 0 on a bounded range the density is 1/(b - a)."""
        dist, context, x, c_var = _exponential_on(lower, upper)
        events = np.linspace(lower, upper, 4)
        got_log, got_pdf = function(
            [x, c_var], [dist.log_expression(context), dist.expression(context)]
        )(events, 0.0)
        np.testing.assert_allclose(got_pdf[:, 0], 1.0 / (upper - lower), rtol=1e-15)
        np.testing.assert_allclose(got_log[:, 0], -np.log(upper - lower), rtol=1e-15)

    @pytest.mark.parametrize(
        ("lower", "upper"), [(-np.inf, 2.0), (0.0, np.inf)], ids=["below", "above"]
    )
    def test_unbounded_range_is_refused(self, lower, upper):
        r"""An open range, over which :math:`e^{-cx}` may grow without bound, is an error."""
        dist, context, _, _ = _exponential_on(lower, upper)
        with pytest.raises(NotImplementedError, match="unbounded"):
            dist.log_expression(context)


#: Constraints as ``(kind, x, parameters, range)``, with a range from the
#: analysis domains on some variates, including a log-normal range starting
#: at 0, an exponential range reaching below 0, a growing exponential, far
#: tails, and no range.
RANGED = [
    (LogNormalDist, 1.2, {"mu": 0.1, "sigma": 0.5}, (0.0, 5.0)),
    (LogNormalDist, 0.8, {"mu": -0.2, "sigma": 0.3}, None),
    (LogNormalDist, 30.0, {"mu": 0.0, "sigma": 1.0}, (20.0, 40.0)),
    (LogNormalDist, 2.0, {"mu": 0.5, "sigma": 1.5}, (0.5, 4.0)),
    (ExponentialDist, 1.0, {"c": 1.3}, (0.0, 4.0)),
    (ExponentialDist, 0.5, {"c": 0.7}, None),
    (ExponentialDist, 45.0, {"c": 2.0}, (40.0, 50.0)),
    (ExponentialDist, 1.0, {"c": 0.4}, (-1.0, 3.0)),
    (ExponentialDist, -0.5, {"c": -0.6}, (-2.0, 1.0)),
]


def _ranged(kind: type[Distribution]) -> tuple[list[Distribution], Context, list]:
    """Members of ``kind`` from RANGED, each naming its own scalar inputs.

    Returns the members, their context and ``(name, value)`` of every input.
    """
    rows = [(i, row) for i, row in enumerate(RANGED) if row[0] is kind]
    members = [
        kind.model_validate(
            {"name": f"c{i}", "x": f"x_{i}", **{k: f"{k}_{i}" for k in params}}
        )
        for i, (_, _, params, _) in rows
    ]
    values = [
        (name, val)
        for i, (_, x, params, _) in rows
        for name, val in [(f"x_{i}", x), *((f"{k}_{i}", v) for k, v in params.items())]
    ]
    ranges = {
        f"x_{i}": (
            pt.constant(bounds[0], dtype="float64"),
            pt.constant(bounds[1], dtype="float64"),
        )
        for i, (*_, bounds) in rows
        if bounds is not None
    }
    context = Context(
        parameters={name: pt.dscalar(name) for name, _ in values},
        normalization_ranges=ranges,
    )
    return members, context, values


def _expected(kind: type[Distribution]) -> float:
    r"""Closed-form sum of the truncated log-densities of the members of ``kind``.

    Log-normal members are SciPy's; an exponential member is
    :math:`-cx - \log \int e^{-cx}\,dx` over its range, or SciPy's on its
    natural support :math:`[0, \infty)` if it has none.
    """
    total = 0.0
    for row_kind, x, params, bounds in RANGED:
        if row_kind is not kind:
            continue
        if kind is LogNormalDist:
            dist = stats.lognorm(s=params["sigma"], scale=np.exp(params["mu"]))
            total += dist.logpdf(x)
            if bounds is not None:
                lo, hi = max(bounds[0], 0.0), bounds[1]
                total -= np.log(dist.sf(lo) - dist.sf(hi))
        elif bounds is None:
            # natural support [0, inf): the rate-normalized c exp(-c x)
            total += stats.expon(scale=1.0 / params["c"]).logpdf(x)
        else:
            total -= params["c"] * x + np.log(
                _exponential_integral(*bounds, params["c"])
            )
    return total


@pytest.mark.parametrize("kind", [LogNormalDist, ExponentialDist])
class TestStackedWithRanges:
    """Ranged log-normal and exponential constraints sum from one stack."""

    def test_ranged_members_are_stackable(self, kind):
        members, context, _ = _ranged(kind)
        assert all(m.stackable(context) for m in members)

    def test_stack_is_the_sum_of_the_members_log_densities(self, kind):
        members, context, values = _ranged(kind)
        stacked = vectorize_stacks(
            pt.stack([m.log_expression(context) for m in members]).sum()
        )
        reference = pt.add(*(m.log_expression(context) for m in members))
        inputs = [context[name] for name, _ in values]
        fn = pytensor.function(
            inputs,
            [
                stacked,
                reference,
                *pt.grad(stacked, inputs),
                *pt.grad(reference, inputs),
            ],
        )
        got, want, *grads = fn(*(v for _, v in values))
        assert stacked.ndim == 0
        np.testing.assert_allclose(got, want, rtol=1e-12)
        np.testing.assert_allclose(got, _expected(kind), rtol=1e-10)
        assert np.all(np.isfinite(grads))
        np.testing.assert_allclose(
            grads[: len(inputs)], grads[len(inputs) :], rtol=1e-12, atol=1e-14
        )


def _workspace_with_constraints(n: int) -> Workspace:
    """A Gaussian channel in ``x_obs`` with ``n`` log-normal and ``n`` exponential constraints.

    Log-normal constraint ``i`` has the const variate ``nom_i`` on the domain
    axis [0, 5] and location ``alpha_i``; exponential constraint ``i`` has the
    const variate ``t_i`` on [0, 4] and rate ``rate_i``.
    """
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            {
                "name": "gauss1",
                "type": "gaussian_dist",
                "x": "x_obs",
                "mean": "mean",
                "sigma": 1.0,
            },
            *(
                {
                    "name": f"lognormal_{i}",
                    "type": "lognormal_dist",
                    "x": f"nom_{i}",
                    "mu": f"alpha_{i}",
                    "sigma": 0.5,
                }
                for i in range(n)
            ),
            *(
                {
                    "name": f"exponential_{i}",
                    "type": "exponential_dist",
                    "x": f"t_{i}",
                    "c": f"rate_{i}",
                }
                for i in range(n)
            ),
        ],
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                "axes": [
                    {"name": "mean", "min": -10.0, "max": 10.0},
                    *(
                        axis
                        for i in range(n)
                        for axis in (
                            {"name": f"alpha_{i}", "min": -5.0, "max": 5.0},
                            {"name": f"nom_{i}", "min": 0.0, "max": 5.0},
                            {"name": f"rate_{i}", "min": 0.1, "max": 5.0},
                            {"name": f"t_{i}", "min": 0.0, "max": 4.0},
                        )
                    ),
                ],
            }
        ],
        data=[
            {
                "name": "data1",
                "type": "unbinned",
                "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
                "entries": [[1.0], [2.0]],
            }
        ],
        likelihoods=[
            {
                "name": "L",
                "distributions": ["gauss1"],
                "data": ["data1"],
                "aux_distributions": [
                    *(f"lognormal_{i}" for i in range(n)),
                    *(f"exponential_{i}" for i in range(n)),
                ],
            }
        ],
        analyses=[{"name": "A", "likelihood": "L", "domains": ["main"], "init": "p"}],
        parameter_points=[
            {
                "name": "p",
                "parameters": [
                    {"name": "mean", "value": 2.0},
                    *(
                        param
                        for i in range(n)
                        for param in (
                            {"name": f"alpha_{i}", "value": 0.0},
                            {"name": f"nom_{i}", "value": 1.0, "const": True},
                            {"name": f"rate_{i}", "value": 1.0},
                            {"name": f"t_{i}", "value": 1.0, "const": True},
                        )
                    ),
                ],
            }
        ],
    )


def _elemwise_nodes(output: Any, scalar_op: type) -> int:
    """Number of elementwise ``scalar_op`` operations in ``output``'s graph."""
    return sum(
        isinstance(node.op, Elemwise) and isinstance(node.op.scalar_op, scalar_op)
        for node in applys_between(list(explicit_graph_inputs([output])), [output])
    )


class TestRangedConstraintsStackInAWorkspace:
    """Ranged log-normal and exponential constraints of a workspace build one stacked term each."""

    def test_constraint_graph_does_not_grow_with_the_number_of_constraints(self):
        """2 or 40 constraints of each type hold the same number of erfc and
        expm1 operations: those of one stacked normalization per type."""
        small = _workspace_with_constraints(2).model("A", progress=False)
        large = _workspace_with_constraints(40).model("A", progress=False)
        assert _elemwise_nodes(small.log_prob, Erfc) == _elemwise_nodes(
            large.log_prob, Erfc
        )
        assert _elemwise_nodes(large.log_prob, Expm1) >= 1
        assert _elemwise_nodes(small.log_prob, Expm1) == _elemwise_nodes(
            large.log_prob, Expm1
        )

    def test_log_prob_includes_every_truncated_constraint(self):
        n = 40
        model = _workspace_with_constraints(n).model("A", progress=False)
        rng = np.random.default_rng(586)
        alphas = rng.uniform(-1.0, 1.0, size=n)
        rates = rng.uniform(0.2, 3.0, size=n)
        inputs = list(explicit_graph_inputs([model.log_prob]))
        values = {
            "mean": 2.0,
            "x_obs": np.array([1.0, 2.0]),
            **{f"alpha_{i}": a for i, a in enumerate(alphas)},
            **{f"rate_{i}": r for i, r in enumerate(rates)},
        }
        got = pytensor.function(inputs, model.log_prob)(
            *(values[var.name] for var in inputs)
        )
        lognormals = [stats.lognorm(s=0.5, scale=np.exp(a)) for a in alphas]
        exponentials = [stats.expon(scale=1.0 / r) for r in rates]
        expected = (
            stats.norm.logpdf([1.0, 2.0], loc=2.0).sum()
            - np.log(stats.norm.cdf(10.0, loc=2.0) - stats.norm.cdf(-10.0, loc=2.0)) * 2
            + sum(d.logpdf(1.0) - np.log(d.cdf(5.0)) for d in lognormals)
            + sum(d.logpdf(1.0) - np.log(d.cdf(4.0)) for d in exponentials)
        )
        np.testing.assert_allclose(got, expected, rtol=1e-10)


class TestExponentialNaturalSupport:
    r"""With no range, ExponentialDist is normalized over its natural support :math:`[0, \infty)`.

    HS3 v0.3 section 2.1 normalizes a distribution whose variate has no range
    over its natural support; for :math:`c > 0` that is :math:`[0, \infty)`,
    giving :math:`c e^{-cx}`
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/181).
    """

    @staticmethod
    def _functions(c_tensor=None):
        """Compile (x, c) -> (log-density, density, d log-density / dc) with no range.

        ``x`` and ``c`` are scalars, so every output is a scalar.
        """
        x = pt.dscalar("x")
        c = pt.dscalar("c") if c_tensor is None else c_tensor
        dist = ExponentialDist(name="e", x="x", c="c")
        context = Context(parameters={"x": x, "c": c})
        log_pdf = dist.log_expression(context)
        inputs = [x] if c_tensor is not None else [x, c]
        outputs = [log_pdf, dist.expression(context)]
        if c_tensor is None:
            outputs.append(pt.grad(log_pdf, c))
        return function(inputs, outputs)

    @pytest.mark.parametrize("c", [0.3, 1.0, 2.5])
    @pytest.mark.parametrize("x", [0.0, 0.5, 3.0])
    def test_matches_scipy_expon(self, x, c):
        """log c - c x and c exp(-c x): SciPy's expon with scale 1/c."""
        log_pdf, pdf, _ = self._functions()(x, c)
        ref = stats.expon(scale=1.0 / c)
        np.testing.assert_allclose(log_pdf, ref.logpdf(x), rtol=1e-12)
        np.testing.assert_allclose(pdf, ref.pdf(x), rtol=1e-12)

    @pytest.mark.parametrize(("x", "c"), [(0.0, 0.3), (0.5, 1.0), (3.0, 2.5)])
    def test_gradient_in_c(self, x, c):
        """d/dc (log c - c x) = 1/c - x, also by central differences."""
        fn = self._functions()
        _, _, grad = fn(x, c)
        h = 1e-6
        numeric = (fn(x, c + h)[0] - fn(x, c - h)[0]) / (2 * h)
        np.testing.assert_allclose(grad, 1.0 / c - x, rtol=1e-12)
        np.testing.assert_allclose(grad, numeric, rtol=1e-6)

    def test_below_zero_is_outside_the_support(self):
        """x < 0 has log-density -inf and density 0, not an error."""
        log_pdf, pdf, _ = self._functions()(-0.5, 1.0)
        assert log_pdf == -np.inf
        assert pdf == 0.0

    @pytest.mark.parametrize("c", [0.0, -1.0])
    def test_constant_non_positive_rate_is_refused(self, c):
        """A constant c <= 0 has no normalizable natural support."""
        with pytest.raises(ValueError, match="natural support"):
            self._functions(pt.constant(c, dtype="float64"))

    @pytest.mark.parametrize("c", [0.0, -1.0])
    def test_free_non_positive_rate_gives_nan(self, c):
        """A free c <= 0 surfaces as NaN rather than a finite log-density."""
        log_pdf, pdf, _ = self._functions()(0.5, c)
        assert np.isnan(log_pdf)
        assert np.isnan(pdf)

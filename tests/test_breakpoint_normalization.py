"""Normalization tests for distributions with breakpoints (#442)."""

from __future__ import annotations

import logging

import numpy as np
import pytensor.tensor as pt
import pytest
from pytensor import function

from pyhs3.context import Context
from pyhs3.distributions.mathematical import GenericDist
from pyhs3.distributions.physics import BukinDist
from pyhs3.normalization import gauss_legendre_integral

PARAM_NAMES = ("Xp", "sigp", "xi", "rho1", "rho2")


def _integral(dist_cls, params, domain):
    x = pt.vector("x")
    constants = {
        name: pt.constant(value)
        for name, value in zip(PARAM_NAMES, params, strict=True)
    }
    context = Context(
        parameters={"x": x, **constants},
        observables={"x": (pt.constant(domain[0]), pt.constant(domain[1]))},
    )
    dist = dist_cls(
        name="bukin",
        x="x",
        Xp="Xp",
        sigp="sigp",
        xi="xi",
        rho1="rho1",
        rho2="rho2",
    )
    raw = dist.likelihood(context)
    matching = dist._matching_observables(context)
    expr = dist._normalization_integral_for(raw, context, matching)
    fn = function([], expr, mode="FAST_COMPILE", on_unused_input="ignore")
    return float(fn())


CASES = [
    ((91.0, 2.5, 0.0, -0.1, 0.05), (70.0, 110.0), 6.868015133917758),
    ((91.0, 2.5, 0.3, -0.2, 0.1), (60.0, 120.0), 7.721193040619236),
    ((5.28, 0.003, -0.4, -0.5, 0.2), (5.2, 5.3), 0.007872516963664783),
    ((0.0, 1.0, 0.6, -1.0, 1.0), (-10.0, 10.0), 4022613.7123346245),
]


@pytest.mark.parametrize(("params", "domain", "expected"), CASES)
def test_bukin_normalization_from_issue(params, domain, expected):
    """The four cases in #442 match the scipy reference to 1e-8."""
    assert _integral(BukinDist, params, domain) == pytest.approx(expected, rel=1e-8)


# The 14 generated cases where 64 nodes per piece still fail at 1e-8. 96 nodes
# per piece must pass all of them. References are scipy.integrate.quad values.
FAILING_AT_64 = [
    (
        (
            -0.16433689784664018,
            0.005084211256775241,
            -0.6483654033702166,
            -0.8766152271993863,
            0.6617189321725669,
        ),
        (-0.23766100681645685, -0.08144024605661461),
        7.521316102704059e208,
    ),
    (
        (
            0.397531166083374,
            0.04204226666408186,
            -0.5464176017137682,
            -0.6827795638289061,
            0.7696307898587658,
        ),
        (-0.6298358823501717, 1.0287883890039342),
        1.6742892516120098e156,
    ),
    (
        (
            -0.8473775432701531,
            0.016020626182814166,
            -0.535671732373707,
            -0.30214985246968673,
            0.8521118776426351,
        ),
        (-0.9698080776661671, -0.5704194492057533),
        1.1435980480284236e234,
    ),
    (
        (
            -1.3791480302356365,
            0.015990545364669,
            -0.5525253164359727,
            -0.7219488361953778,
            0.7028056503084908,
        ),
        (-1.7725809386507414, -1.1036169879352995),
        1.179733597710737e195,
    ),
    (
        (
            0.48759109350098306,
            0.037529770951705024,
            -0.8918997751086136,
            -0.48051695130481364,
            0.6705145253707532,
        ),
        (0.27771914315250273, 0.9764955911629585),
        1.6296400061255637e248,
    ),
    (
        (
            -1.3292019212888762,
            0.00010532248524573792,
            -0.2949660566471273,
            -0.20046427267605493,
            0.8307821275719812,
        ),
        (-1.3300199169440319, -1.3270442092320955),
        2.322734272006161e170,
    ),
    (
        (
            0.08900357592948849,
            0.0004395205733049498,
            -0.6486774224775828,
            -0.8034104400178216,
            0.34069966728271456,
        ),
        (0.08595497201647856, 0.09952850959045731),
        6.27876313429337e224,
    ),
    (
        (
            -1.7607026507308032,
            0.03192441832377296,
            -0.6196361922457572,
            -0.4604508285538882,
            0.9065874092999224,
        ),
        (-2.2826337614293566, -1.3474517173449012),
        3.163099744573331e165,
    ),
    (
        (
            -1.385592669848966,
            0.00015487646808354453,
            -0.5487763660337945,
            -0.42711598244330196,
            0.9033243083326854,
        ),
        (-1.388031103455271, -1.3828792664765734),
        1.0599315037520758e265,
    ),
    (
        (
            -1.32080010490917,
            0.00038508498876838683,
            -0.7956983798313662,
            -0.05019941222083513,
            0.3988508124225533,
        ),
        (-1.329149678539574, -1.3136272849185624),
        6.403324470534126e228,
    ),
    (
        (
            1.3935230162443237,
            0.00048192942135725955,
            -0.8090352204298962,
            -0.13125069591224214,
            0.3027422264511817,
        ),
        (1.3851478888685878, 1.4032576713613616),
        1.954343354586628e201,
    ),
    (
        (
            -0.4142550585407516,
            0.06846125608018323,
            -0.8084146778189737,
            -0.2477913064658096,
            0.2550364900202161,
        ),
        (-1.9431439225300897, 0.9495862410754017),
        2.603888681760003e155,
    ),
    (
        (
            -0.3509656141436994,
            0.01900768197101796,
            -0.4847775744098559,
            -0.09326606561488249,
            0.49520755282021856,
        ),
        (-0.7334355858426255, 0.0671008204979252),
        2.487581880527417e186,
    ),
    (
        (
            -0.4871979079612756,
            0.035905960456464506,
            -0.4649407236339643,
            -0.37752599418304555,
            0.9174037832004691,
        ),
        (-0.851926352131994, 0.18993578953721657),
        1.6796489073844548e254,
    ),
]


@pytest.mark.parametrize(("params", "domain", "expected"), FAILING_AT_64)
def test_bukin_normalization_worst_cases(params, domain, expected):
    """96 nodes per piece pass the cases where 64 nodes per piece failed."""
    assert _integral(BukinDist, params, domain) == pytest.approx(expected, rel=1e-8)


def test_ninety_six_nodes_integrate_runge():
    """The n argument really switches the quadrature order."""
    x = pt.vector("x")
    expr = 1.0 / (1.0 + 25.0 * x**2)
    expected = 2.0 * np.arctan(5.0) / 5.0
    lower, upper = pt.constant(-1.0), pt.constant(1.0)

    fn96 = function(
        [],
        gauss_legendre_integral(expr, x, lower, upper, n=96),
        mode="FAST_COMPILE",
        on_unused_input="ignore",
    )
    fn64 = function(
        [],
        gauss_legendre_integral(expr, x, lower, upper, n=64),
        mode="FAST_COMPILE",
        on_unused_input="ignore",
    )

    assert float(fn96()) == pytest.approx(expected, rel=1e-13)
    assert abs(float(fn64()) - expected) > 1e-13 * abs(expected)


def test_distribution_without_breakpoints_is_unchanged():
    """A distribution with no breakpoints keeps the old 64-point path."""
    x = pt.vector("x")
    context = Context(
        parameters={"x": x},
        observables={"x": (pt.constant(-1.0), pt.constant(1.0))},
    )
    dist = GenericDist(name="g", expression="1/(1+25*x^2)")
    raw = dist.likelihood(context)
    matching = dist._matching_observables(context)
    actual = dist._normalization_integral_for(raw, context, matching)
    expected = gauss_legendre_integral(
        raw,
        context.parameters["x"],
        pt.constant(-1.0),
        pt.constant(1.0),
        n=64,
    )
    fa = function([], actual, mode="FAST_COMPILE", on_unused_input="ignore")
    fe = function([], expected, mode="FAST_COMPILE", on_unused_input="ignore")
    assert float(fa()) == pytest.approx(float(fe()), rel=1e-12)


def test_vector_xp_override_uses_unsplit_normalization(caplog):
    """A multi-element Xp override keeps the old unsplit integral."""
    x = pt.vector("x")
    xp = pt.vector("Xp")
    context = Context(
        parameters={
            "x": x,
            "Xp": xp,
            "sigp": pt.constant(1.0),
            "xi": pt.constant(0.2),
            "rho1": pt.constant(-0.1),
            "rho2": pt.constant(0.1),
        },
        observables={"x": (pt.constant(0.0), pt.constant(10.0))},
        views={"x": x[:, None]},
    )
    dist = BukinDist(
        name="bukin",
        x="x",
        Xp="Xp",
        sigp="sigp",
        xi="xi",
        rho1="rho1",
        rho2="rho2",
    )
    raw = dist.likelihood(context)
    matching = dist._matching_observables(context)
    with caplog.at_level(logging.WARNING, logger="pyhs3.distributions.core"):
        expr = dist._normalization_integral_for(raw, context, matching)
    fn = function([x, xp], expr, mode="FAST_COMPILE", on_unused_input="ignore")
    value = fn(np.linspace(0.0, 10.0, 5), np.array([2.0, 4.0, 6.0]))
    assert value.shape == (3,)
    assert np.all(np.isfinite(value))
    assert "non-scalar breakpoints (parameter scan)" in caplog.text
    assert "unsplit 64-node rule (see #497)" in caplog.text


def test_breakpoints_not_used_for_other_observable():
    """Breakpoints in x coordinates are not used to integrate another variable."""
    obs = pt.vector("obs")
    context = Context(
        parameters={
            "x": 2.0 * obs,
            "obs": obs,
            "Xp": pt.constant(91.0),
            "sigp": pt.constant(2.5),
            "xi": pt.constant(0.2),
            "rho1": pt.constant(-0.1),
            "rho2": pt.constant(0.1),
        },
        observables={"obs": (pt.constant(70.0), pt.constant(110.0))},
        views={"obs": obs[:, None]},
    )
    dist = BukinDist(
        name="bukin",
        x="x",
        Xp="Xp",
        sigp="sigp",
        xi="xi",
        rho1="rho1",
        rho2="rho2",
    )
    assert dist.breakpoints(context, "obs") == []


def test_breakpoints_depending_on_observable_use_unsplit():
    """A breakpoint built from the integrated observable keeps the old path."""
    x = pt.vector("x")
    context = Context(
        parameters={
            "x": x,
            "sigp": pt.constant(1.0),
            "xi": pt.constant(0.2),
            "rho1": pt.constant(-0.1),
            "rho2": pt.constant(0.1),
        },
        observables={"x": (pt.constant(0.0), pt.constant(10.0))},
        views={"x": x[:, None]},
    )
    dist = BukinDist(
        name="bukin",
        x="x",
        Xp="x",
        sigp="sigp",
        xi="xi",
        rho1="rho1",
        rho2="rho2",
    )
    raw = dist.likelihood(context)
    matching = dist._matching_observables(context)
    expr = dist._normalization_integral_for(raw, context, matching)
    fn = function([x], expr, mode="FAST_COMPILE", on_unused_input="ignore")
    value = fn(np.linspace(1.0, 9.0, 7))
    assert np.all(np.isfinite(value))


def test_gradient_of_split_normalization_matches_finite_differences():
    """The split normalization has finite gradients that match finite differences.

    Symbolic scalar Xp, sigp and xi; the lower breakpoint falls outside the
    domain, so the piece edges are clipped.
    """
    x = pt.vector("x")
    Xp = pt.scalar("Xp")
    sigp = pt.scalar("sigp")
    xi = pt.scalar("xi")
    context = Context(
        parameters={
            "x": x,
            "Xp": Xp,
            "sigp": sigp,
            "xi": xi,
            "rho1": pt.constant(-0.1),
            "rho2": pt.constant(0.1),
        },
        observables={"x": (pt.constant(0.0), pt.constant(10.0))},
        views={"x": x[:, None]},
    )
    dist = BukinDist(
        name="bukin",
        x="x",
        Xp="Xp",
        sigp="sigp",
        xi="xi",
        rho1="rho1",
        rho2="rho2",
    )
    raw = dist.likelihood(context)
    matching = dist._matching_observables(context)
    expr = pt.sum(dist._normalization_integral_for(raw, context, matching))
    gradients = pt.grad(expr, [Xp, sigp, xi])
    fn = function(
        [x, Xp, sigp, xi],
        [expr, *gradients],
        mode="FAST_COMPILE",
        on_unused_input="ignore",
    )

    xs = np.linspace(0.1, 9.9, 9)
    point = np.array([0.0, 3.0, 0.5])
    value, *analytic = fn(xs, *point)
    assert np.isfinite(value)
    assert np.all(np.isfinite(analytic))

    step = 1e-6
    for index, gradient in enumerate(analytic):
        plus = point.copy()
        plus[index] += step
        minus = point.copy()
        minus[index] -= step
        numeric = (fn(xs, *plus)[0] - fn(xs, *minus)[0]) / (2.0 * step)
        assert gradient == pytest.approx(numeric, rel=1e-5)

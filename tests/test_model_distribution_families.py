"""Integration tests: Model builds batchable distributions as families."""

from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.graph.traversal import explicit_graph_inputs, io_toposort
from pytensor.tensor.basic import Split

import pyhs3
from pyhs3.distributions import GaussianDist
from pyhs3.model import graph as graph_module


def _workspace(duplicates: tuple[tuple[str, str], ...] = ()) -> pyhs3.Workspace:
    """Two channels, each an extended mixture of two Gaussians, plus constraints.

    The Gaussians in a channel share their observable; the three Gaussian
    constraints on alpha_a/b/c are product factors of both channels.  Each
    ``(channel, s)`` in ``duplicates`` adds ``constr_{s}_{channel}``, identical
    to ``constr_{s}`` but for its name, as another factor of that channel.
    """
    parameters = [{"name": n, "value": 0.0} for n in ("alpha_a", "alpha_b", "alpha_c")]
    parameters += [
        {"name": "mu_g0_s", "value": 5.0},
        {"name": "mu_g0_b", "value": 2.0},
        {"name": "mu_g1_s", "value": 6.0},
        {"name": "mu_g1_b", "value": 1.0},
        {"name": "c_s", "value": 3.0},
        {"name": "c_b", "value": 10.0},
    ]
    distributions = []
    for ch in ("g0", "g1"):
        distributions += [
            GaussianDist(name=f"{ch}_sig", x=f"x_{ch}", mean=f"mu_{ch}_s", sigma=1.0),
            GaussianDist(name=f"{ch}_bkg", x=f"x_{ch}", mean=f"mu_{ch}_b", sigma=3.0),
            {
                "name": f"{ch}_mix",
                "type": "mixture_dist",
                "summands": [f"{ch}_sig", f"{ch}_bkg"],
                "coefficients": ["c_s", "c_b"],
                "extended": True,
            },
            {
                "name": f"{ch}_model",
                "type": "product_dist",
                "factors": [
                    f"{ch}_mix",
                    "constr_a",
                    "constr_b",
                    "constr_c",
                    *(f"constr_{s}_{c}" for c, s in duplicates if c == ch),
                ],
            },
        ]
    distributions += [
        GaussianDist(name=f"constr_{s}", x=f"alpha_{s}", mean=0.0, sigma=1.0)
        for s in ("a", "b", "c")
    ]
    distributions += [
        GaussianDist(name=f"constr_{s}_{ch}", x=f"alpha_{s}", mean=0.0, sigma=1.0)
        for ch, s in duplicates
    ]
    data = [
        {
            "name": f"d_{ch}",
            "type": "unbinned",
            "axes": [{"name": f"x_{ch}", "min": -10.0, "max": 20.0}],
            "entries": [[v] for v in values],
        }
        for ch, values in (("g0", [4.1, 5.0, 1.3, 2.2]), ("g1", [6.0, 0.7, 5.5]))
    ]
    return pyhs3.Workspace(
        metadata={"hs3_version": "0.3"},
        parameter_points=[{"name": "init", "parameters": parameters}],
        distributions=distributions,
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                # HS3 section 2.7: every free parameter must be in a domain.
                "axes": [
                    {"name": p["name"], "min": -20.0, "max": 20.0}
                    if p["name"] not in ("alpha_a", "alpha_b", "alpha_c")
                    else {"name": p["name"], "min": -5.0, "max": 5.0}
                    for p in parameters
                ],
            }
        ],
        data=data,
        likelihoods=[
            {
                "name": "L",
                "distributions": ["g0_model", "g1_model"],
                "data": ["d_g0", "d_g1"],
            }
        ],
        analyses=[
            {"name": "A", "likelihood": "L", "domains": ["main"], "init": "init"}
        ],
    )


@pytest.fixture
def unbatched(monkeypatch):
    """Build models without families, as the per-member reference."""
    monkeypatch.setattr(graph_module, "plan_families", lambda *_a, **_k: [])


def _model(duplicates: tuple[tuple[str, str], ...] = ()):
    ws = _workspace(duplicates)
    return ws.model("A", progress=False)


_POINT = {
    "alpha_a": 0.6,
    "alpha_b": -1.3,
    "alpha_c": 0.9,
    "mu_g0_s": 4.7,
    "mu_g0_b": 2.5,
    "mu_g1_s": 6.2,
    "mu_g1_b": 0.8,
    "c_s": 3.5,
    "c_b": 9.0,
}


def _value_and_grad(model):
    inputs = [v for v in explicit_graph_inputs([model.log_prob]) if v.name]
    free = [v for v in inputs if v.name in _POINT]
    total = pt.sum(model.log_prob)
    fn = pytensor.function(inputs, [total, *pt.grad(total, free)], mode="FAST_COMPILE")
    out = fn(**{**model.data, **_POINT})
    return out[0], dict(zip([v.name for v in free], out[1:], strict=True))


class TestModelBuildsDistributionFamilies:
    def test_log_prob_and_gradient_match_the_per_member_build(self, request):
        value, grad = _value_and_grad(_model())
        request.getfixturevalue("unbatched")
        ref_value, ref_grad = _value_and_grad(_model())

        assert value == pytest.approx(ref_value, rel=1e-12)
        assert grad.keys() == ref_grad.keys()
        for name, g in ref_grad.items():
            assert grad[name] == pytest.approx(g, rel=1e-10, abs=1e-12)

    def test_logpdf_of_a_member_matches_the_per_member_build(self, request):
        """A member's logpdf takes the inputs of every member batched with it."""
        point = {
            "x_g0": np.array([4.1, 5.0]),
            "mu_g0_s": np.array(4.7),
            "mu_g0_b": np.array(2.5),
        }
        value = _model().logpdf("g0_sig", **point)
        request.getfixturevalue("unbatched")
        np.testing.assert_allclose(
            value, _model().logpdf("g0_sig", **point), rtol=1e-12
        )

    def test_members_are_named(self):
        model = _model()
        assert model.distributions["g0_sig"].name == "g0_sig"
        assert model.log_distributions["constr_b"].name == "constr_b"


class TestStructuralSharingInFamilies:
    """Members identical but for their name reuse one expression, as without families."""

    @pytest.mark.parametrize(
        "duplicates",
        [
            pytest.param((("g0", "a"),), id="within-one-family"),
            pytest.param((("g1", "a"),), id="across-families"),
        ],
    )
    def test_log_prob_and_gradient_match_the_per_member_build(
        self, duplicates, request
    ):
        model = _model(duplicates)
        ((channel, s),) = duplicates
        assert (
            model.log_distributions[f"constr_{s}_{channel}"]
            is model.log_distributions[f"constr_{s}"]
        )
        value, grad = _value_and_grad(model)
        request.getfixturevalue("unbatched")
        ref_value, ref_grad = _value_and_grad(_model(duplicates))

        assert value == pytest.approx(ref_value, rel=1e-12)
        for name, g in ref_grad.items():
            assert grad[name] == pytest.approx(g, rel=1e-10, abs=1e-12)


class UnsharedGaussian(GaussianDist):
    """A batchable type that opts out of structural sharing."""

    share_identical_expressions: ClassVar[bool] = False


def _twin_products(cls: type[GaussianDist]) -> pyhs3.Workspace:
    """prod_A and prod_B multiply constraints identical but for their names.

    Without a likelihood every distribution is a root, so each product's two
    constraints form a family of their own.
    """
    distributions: list = []
    for p in ("A", "B"):
        distributions += [
            cls(name=f"c{p}_{s}", x=f"alpha_{s}", mean=0.0, sigma=1.0)
            for s in ("a", "b")
        ]
        distributions.append(
            {
                "name": f"prod_{p}",
                "type": "product_dist",
                "factors": [f"c{p}_a", f"c{p}_b"],
            }
        )
    return pyhs3.Workspace(
        metadata={"hs3_version": "0.3"},
        domains=[{"name": "default_domain", "type": "product_domain", "axes": []}],
        parameter_points=[
            {
                "name": "init",
                "parameters": [
                    {"name": "alpha_a", "value": 0.6},
                    {"name": "alpha_b", "value": -1.3},
                ],
            }
        ],
        distributions=distributions,
    )


class TestFamiliesWithoutRowsOfTheirOwn:
    @pytest.mark.parametrize(
        ("cls", "shared"),
        [
            pytest.param(GaussianDist, True, id="shared"),
            pytest.param(UnsharedGaussian, False, id="opted-out"),
        ],
    )
    def test_twin_families_match_the_per_member_build(self, cls, shared, request):
        model = _twin_products(cls).model(domain="default_domain", progress=False)
        assert (
            model.log_distributions["cB_a"] is model.log_distributions["cA_a"]
        ) == shared
        point = {"alpha_a": np.array(0.6), "alpha_b": np.array(-1.3)}
        value = model.logpdf("prod_B", **point)
        request.getfixturevalue("unbatched")
        reference = (
            _twin_products(cls)
            .model(domain="default_domain", progress=False)
            .logpdf("prod_B", **point)
        )
        np.testing.assert_allclose(value, reference, rtol=1e-12)


# Two members of each batched built-in type share the observable "x" of
# unbinned data on [lo, hi]; ``fields(k)`` gives member k's fields, naming
# its own free parameters, whose values are ``values(k)``.
_BUILT_IN_SHAPES = {
    "gaussian_dist": (
        (-10.0, 20.0),
        [4.1, 5.0, 1.3, 2.2, 7.5],
        lambda k: {"x": "x", "mean": f"mean{k}", "sigma": f"sigma{k}"},
        lambda k: {f"mean{k}": 3.0 + k, f"sigma{k}": 1.5 + 0.5 * k},
    ),
    "normal_dist": (
        (-10.0, 20.0),
        [4.1, 5.0, 1.3, 2.2, 7.5],
        lambda k: {"x": "x", "mean": f"mean{k}", "sigma": f"sigma{k}"},
        lambda k: {f"mean{k}": 3.0 + k, f"sigma{k}": 1.5 + 0.5 * k},
    ),
    "exponential_dist": (
        (0.1, 10.0),
        [0.5, 1.2, 3.3, 0.2, 6.0],
        lambda k: {"x": "x", "c": f"c{k}"},
        lambda k: {f"c{k}": 0.4 + 0.3 * k},
    ),
    "lognormal_dist": (
        (0.1, 10.0),
        [0.5, 1.2, 3.3, 0.9, 6.0],
        lambda k: {"x": "x", "mu": f"mu{k}", "sigma": f"sigma{k}"},
        lambda k: {f"mu{k}": 0.2 + 0.3 * k, f"sigma{k}": 0.6 + 0.2 * k},
    ),
    "landau_dist": (
        (-5.0, 30.0),
        [0.5, 1.2, 3.3, 0.9, 12.0],
        lambda k: {"x": "x", "mu": f"mu{k}", "sigma": f"sigma{k}"},
        lambda k: {f"mu{k}": 1.0 + k, f"sigma{k}": 0.8 + 0.4 * k},
    ),
    "generalized_normal_dist": (
        (-10.0, 20.0),
        [4.1, 5.0, 1.3, 2.2, 7.5],
        lambda k: {
            "x": "x",
            "mean": f"mean{k}",
            "alpha": f"alpha{k}",
            "beta": f"beta{k}",
        },
        lambda k: {f"mean{k}": 3.0 + k, f"alpha{k}": 2.0 + k, f"beta{k}": 1.5 + k},
    ),
    "crystalball_dist": (
        (110.0, 140.0),
        [118.0, 122.5, 124.9, 125.2, 131.0],
        lambda k: {
            "m": "x",
            "m0": f"m0{k}",
            "sigma": f"sigma{k}",
            "alpha": f"alpha{k}",
            "n": f"n{k}",
        },
        lambda k: {
            f"m0{k}": 125.0 + k,
            f"sigma{k}": 1.6 + 0.3 * k,
            f"alpha{k}": 1.4 + 0.2 * k,
            f"n{k}": 5.0 + k,
        },
    ),
    "crystalball_doublesided_dist": (
        (110.0, 140.0),
        [118.0, 122.5, 124.9, 125.2, 131.0],
        lambda k: {
            "m": "x",
            "m0": f"m0{k}",
            "sigma_L": f"sigma_L{k}",
            "sigma_R": f"sigma_R{k}",
            "alpha_L": f"alpha_L{k}",
            "alpha_R": f"alpha_R{k}",
            "n_L": f"n_L{k}",
            "n_R": f"n_R{k}",
        },
        lambda k: {
            f"m0{k}": 125.0 + k,
            f"sigma_L{k}": 1.6 + 0.3 * k,
            f"sigma_R{k}": 1.9 + 0.2 * k,
            f"alpha_L{k}": 1.4 + 0.2 * k,
            f"alpha_R{k}": 1.7 - 0.1 * k,
            f"n_L{k}": 5.0 + k,
            f"n_R{k}": 9.0 - k,
        },
    ),
    "argus_dist": (
        (1.0, 5.0),
        [1.5, 2.2, 4.1, 4.9, 3.3],
        lambda k: {
            "mass": "x",
            "resonance": f"resonance{k}",
            "slope": f"slope{k}",
            "power": f"power{k}",
        },
        lambda k: {
            f"resonance{k}": 5.3 + 0.1 * k,
            f"slope{k}": -2.0 + 0.5 * k,
            f"power{k}": 0.5 + 0.2 * k,
        },
    ),
    "polynomial_dist": (
        (0.0, 10.0),
        [0.5, 1.2, 3.3, 0.9, 6.0],
        lambda k: {"x": "x", "coefficients": [f"a{k}", f"b{k}", f"c{k}"]},
        lambda k: {f"a{k}": 1.0 + k, f"b{k}": 0.3 + 0.1 * k, f"c{k}": 0.02 * (k + 1)},
    ),
    "chebychev_dist": (
        (0.0, 10.0),
        [0.5, 1.2, 3.3, 0.9, 6.0],
        lambda k: {"x": "x", "coefficients": [f"a{k}", f"b{k}"]},
        lambda k: {f"a{k}": 0.2 + 0.1 * k, f"b{k}": -0.1 + 0.05 * k},
    ),
    "bernstein_poly_dist": (
        (0.0, 1.0),
        [0.05, 0.2, 0.33, 0.5, 0.9],
        lambda k: {"x": "x", "coefficients": [f"a{k}", f"b{k}", f"c{k}"]},
        lambda k: {f"a{k}": 1.0 + k, f"b{k}": 0.5 + 0.2 * k, f"c{k}": 2.0 - 0.5 * k},
    ),
    "CMS::ggZZ_background_dist": (
        (110.0, 200.0),
        [118.0, 122.5, 150.9, 125.2, 181.0],
        lambda k: {"m4l": "x", "a1": f"a1{k}", "a2": f"a2{k}", "a3": f"a3{k}"},
        lambda k: {
            f"a1{k}": 2.0 + k,
            f"a2{k}": 0.5 + 0.1 * k,
            f"a3{k}": 0.02 + 0.01 * k,
        },
    ),
    "CMS::qqZZ_background_dist": (
        (110.0, 200.0),
        [118.0, 122.5, 150.9, 125.2, 181.0],
        lambda k: {
            "m4l": "x",
            "a1": f"a1{k}",
            "a2": f"a2{k}",
            "a3": f"a3{k}",
            "a4": f"a4{k}",
        },
        lambda k: {
            f"a1{k}": 2.0 + k,
            f"a2{k}": -50.0 + 5.0 * k,
            f"a3{k}": 0.5 + 0.1 * k,
            f"a4{k}": 0.02 + 0.01 * k,
        },
    ),
}


def _built_in_shape_workspace(dist_type: str) -> tuple[pyhs3.Workspace, dict]:
    """Two members of ``dist_type`` on one observable, mixed, as one channel."""
    (lo, hi), events, fields, values = _BUILT_IN_SHAPES[dist_type]
    point = {**values(0), **values(1), "frac": 0.3}
    distributions = [
        {"name": f"shape{k}", "type": dist_type, **fields(k)} for k in range(2)
    ]
    distributions.append(
        {
            "name": "mix",
            "type": "mixture_dist",
            "summands": ["shape0", "shape1"],
            "coefficients": ["frac"],
            "extended": False,
        }
    )
    ws = pyhs3.Workspace(
        metadata={"hs3_version": "0.3"},
        parameter_points=[
            {
                "name": "init",
                "parameters": [{"name": n, "value": v} for n, v in point.items()],
            }
        ],
        distributions=distributions,
        domains=[
            {
                "name": "main",
                "type": "product_domain",
                "axes": [
                    {
                        "name": n,
                        "min": v - 10.0 * abs(v) - 1.0,
                        "max": v + 10.0 * abs(v) + 1.0,
                    }
                    for n, v in point.items()
                ],
            }
        ],
        data=[
            {
                "name": "d",
                "type": "unbinned",
                "axes": [{"name": "x", "min": lo, "max": hi}],
                "entries": [[v] for v in events],
            }
        ],
        likelihoods=[{"name": "L", "distributions": ["mix"], "data": ["d"]}],
        analyses=[
            {"name": "A", "likelihood": "L", "domains": ["main"], "init": "init"}
        ],
    )
    return ws, point


def _has_split(output) -> bool:
    return any(isinstance(node.op, Split) for node in io_toposort([], [output]))


def _value_and_grad_at(model, point):
    inputs = [v for v in explicit_graph_inputs([model.log_prob]) if v.name]
    free = [v for v in inputs if v.name in point]
    total = pt.sum(model.log_prob)
    fn = pytensor.function(inputs, [total, *pt.grad(total, free)], mode="FAST_COMPILE")
    out = fn(**{**model.data, **point})
    return out[0], dict(zip([v.name for v in free], out[1:], strict=True))


class TestBuiltInDistributionsBatchByDefault:
    @pytest.mark.parametrize("dist_type", sorted(_BUILT_IN_SHAPES))
    def test_shapes_form_a_family_matching_the_unbatched_build(self, dist_type, caplog):
        ws, point = _built_in_shape_workspace(dist_type)
        with caplog.at_level(logging.DEBUG, logger="pyhs3"):
            batched = ws.model("A", progress=False)
        assert "built on its own" not in caplog.text
        unbatched = ws.model("A", progress=False, batch_distributions=False)

        assert _has_split(batched.log_distributions["shape0"])
        assert not _has_split(unbatched.log_prob)

        value, grad = _value_and_grad_at(batched, point)
        ref_value, ref_grad = _value_and_grad_at(unbatched, point)
        assert np.isfinite(ref_value)
        assert value == pytest.approx(ref_value, rel=1e-12)
        assert grad.keys() == ref_grad.keys() == point.keys()
        for name, g in ref_grad.items():
            assert grad[name] == pytest.approx(g, rel=1e-12, abs=1e-12), name

    def test_opting_out_builds_every_member_on_its_own(self):
        ws, _ = _built_in_shape_workspace("gaussian_dist")
        model = ws.model("A", progress=False, batch_distributions=False)
        assert not any(_has_split(expr) for expr in model.log_distributions.values())

    def test_model_takes_the_opt_out(self):
        ws, _ = _built_in_shape_workspace("gaussian_dist")
        model = pyhs3.Model(
            context=ws.parameter_context("A"),
            distributions=ws.distributions,
            functions=ws.functions or pyhs3.functions.Functions(),
            progress=False,
            observables={"x": (-10.0, 20.0)},
            batch_distributions=False,
        )
        assert not _has_split(model.log_distributions["shape0"])


def _shapes_with_aux_constraints() -> tuple[pyhs3.Workspace, dict]:
    """Two Gaussian shapes whose means shift with alpha_a/b, constrained as aux terms."""
    ws, point = _built_in_shape_workspace("gaussian_dist")
    data = ws.model_dump(by_alias=True, exclude_none=True)
    for k, alpha in enumerate(("alpha_a", "alpha_b")):
        data["functions"] = [
            *data.get("functions", []),
            {"name": f"shifted{k}", "type": "sum", "summands": [f"mean{k}", alpha]},
        ]
        data["distributions"][k]["mean"] = f"shifted{k}"
        data["distributions"].append(
            {
                "name": f"constr_{alpha}",
                "type": "gaussian_dist",
                "x": alpha,
                "mean": f"glob_{alpha}",
                "sigma": 1.0,
            }
        )
        point[alpha] = 0.2 * (k + 1)
        data["parameter_points"][0]["parameters"] += [
            {"name": alpha, "value": point[alpha]},
            {"name": f"glob_{alpha}", "value": 0.0, "const": True},
        ]
        data["domains"][0]["axes"].append({"name": alpha, "min": -5.0, "max": 5.0})
    data["likelihoods"][0]["aux_distributions"] = ["constr_alpha_a", "constr_alpha_b"]
    return pyhs3.Workspace(**data), point


class TestStackedConstraintsAreUnaffected:
    def test_aux_constraints_keep_their_own_expressions(self):
        ws, point = _shapes_with_aux_constraints()
        batched = ws.model("A", progress=False)
        unbatched = ws.model("A", progress=False, batch_distributions=False)

        assert _has_split(batched.log_distributions["shape0"])
        for name in ("constr_alpha_a", "constr_alpha_b"):
            assert not _has_split(batched.log_distributions[name])
            assert pytensor.dprint(
                batched.log_distributions[name], file="str"
            ) == pytensor.dprint(unbatched.log_distributions[name], file="str")

        value, grad = _value_and_grad_at(batched, point)
        ref_value, ref_grad = _value_and_grad_at(unbatched, point)
        assert value == pytest.approx(ref_value, rel=1e-12)
        for name, g in ref_grad.items():
            assert grad[name] == pytest.approx(g, rel=1e-12, abs=1e-12), name

    def test_constraint_factors_of_a_product_are_built_on_their_own(self):
        model = _model()
        for name in ("constr_a", "constr_b", "constr_c"):
            assert not _has_split(model.log_distributions[name])
        assert _has_split(model.log_distributions["g0_sig"])

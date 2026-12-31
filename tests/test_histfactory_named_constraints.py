"""HistFactory modifiers per HS3 v0.3: ``parameters`` and named ``constraints``.

The HistFactory chapter of HS3 v0.3
(https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/3.3_histfactory.md)
has each modifier list its ``parameters`` and name its constraint
distributions in ``constraints``, one entry per parameter. A modifier's
``constraints`` adds no term to the likelihood: the likelihood lists the
constraint distributions it contains.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter

import numpy as np
import pytensor
import pytest
from pydantic import ValidationError
from scipy.stats import norm

from pyhs3 import Workspace
from pyhs3.distributions import ArrayDist, HistFactoryDistChannel
from pyhs3.distributions.histfactory import HistFactoryPrediction
from pyhs3.distributions.histfactory.modifiers import (
    HistoSysModifier,
    NormFactorModifier,
    NormSysModifier,
    ShapeFactorModifier,
    StatErrorModifier,
)
from pyhs3.exceptions import WorkspaceValidationError
from pyhs3.functions import Functions

CODE4 = {"type": "mult", "in": "poly6", "out": "exp"}
NORMSYS_DATA = {"hi": 1.1, "lo": 0.9}
HISTOSYS_DATA = {"hi": {"contents": [55.0, 66.0]}, "lo": {"contents": [45.0, 54.0]}}


def _channel(modifiers: list[dict], name: str = "SR") -> dict:
    """A two-bin ``histfactory_dist`` with one sample of yields 50 and 60."""
    return {
        "type": "histfactory_dist",
        "name": name,
        "axes": [{"name": f"x_{name}", "min": 0.0, "max": 2.0, "nbins": 2}],
        "default_interpolation": CODE4,
        "samples": [
            {
                "name": "bkg",
                "data": {"contents": [50.0, 60.0]},
                "modifiers": modifiers,
            }
        ],
    }


def _workspace(
    channels: list[dict],
    constraints: list[dict],
    aux: list[str],
    values: dict[str, float],
    functions: list[dict] | None = None,
) -> Workspace:
    """A workspace pairing each channel with data equal to its nominal yields."""
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[*channels, *constraints],
        functions=functions or [],
        data=[
            {
                "type": "binned",
                "name": f"obs_{c['name']}",
                "axes": c["axes"],
                "contents": [50.0, 60.0],
            }
            for c in channels
        ],
        likelihoods=[
            {
                "name": "L",
                "distributions": [c["name"] for c in channels],
                "data": [f"obs_{c['name']}" for c in channels],
                "aux_distributions": aux,
            }
        ],
        parameter_points=[
            {
                "name": "pp",
                "parameters": [
                    {"name": name, "value": value} for name, value in values.items()
                ],
            }
        ],
        domains=[{"name": "dom", "type": "product_domain", "axes": []}],
    )


def _log_prob(ws: Workspace) -> float:
    """log_prob of the workspace's likelihood at its parameter point."""
    model = ws.model(likelihood="L", parameter_set="pp", progress=False)
    lp = model.log_prob
    inputs = {
        v.name: v
        for v in pytensor.graph.traversal.explicit_graph_inputs([lp])
        if v.name
    }
    fn = pytensor.function(list(inputs.values()), lp)
    return float(fn(**model.data, **model.nominal_params))


def _poisson_log(observed: list[float], expected: list[float]) -> float:
    """Sum of continuous Poisson log-probabilities."""
    return sum(
        n * math.log(lam) - lam - math.lgamma(n + 1)
        for n, lam in zip(observed, expected, strict=True)
    )


class TestModifierFields:
    """The ``parameters`` and ``constraints`` of a modifier."""

    def test_single_parameter_modifier_names_its_parameter(self):
        """normsys holds its one parameter and its one constraint in lists."""
        modifier = NormSysModifier(
            name="n",
            parameters=["alpha"],
            constraints=["alpha_constraint"],
            data=NORMSYS_DATA,
        )
        assert modifier.parameter == "alpha"
        assert modifier.constraints == ["alpha_constraint"]
        assert modifier.dependencies == {"alpha"}

    @pytest.mark.parametrize(
        ("cls", "extra"),
        [
            (NormFactorModifier, {}),
            (NormSysModifier, {"data": NORMSYS_DATA}),
            (HistoSysModifier, {"data": HISTOSYS_DATA}),
        ],
    )
    def test_single_parameter_modifier_rejects_two_parameters(self, cls, extra):
        """HS3: normfactor, normsys and histosys hold a single parameter."""
        with pytest.raises(ValidationError, match="parameters"):
            cls(name="m", parameters=["a", "b"], **extra)

    @pytest.mark.parametrize(
        ("cls", "parameters", "constraints"),
        [
            (NormFactorModifier, ["mu"], ["c1", "c2"]),
            (ShapeFactorModifier, ["g0", "g1"], ["c0"]),
            (StatErrorModifier, ["g0", "g1"], ["c0", "c1", "c2"]),
        ],
    )
    def test_constraints_need_one_entry_per_parameter(
        self, cls, parameters, constraints
    ):
        """HS3: ``constraints`` has one entry for each parameter."""
        with pytest.raises(ValidationError, match="one entry per parameter"):
            cls(name="m", parameters=parameters, constraints=constraints)

    def test_null_constraint_leaves_parameter_unconstrained(self):
        """Individual ``constraints`` entries may be null."""
        modifier = ShapeFactorModifier(
            name="sf", parameters=["g0", "g1"], constraints=["c0", None]
        )
        assert modifier.constraints == ["c0", None]

    @pytest.mark.parametrize(
        "modifier",
        [
            # HS3 v0.2's singular parameter and constraint type
            {"name": "n", "type": "normsys", "parameter": "a", "data": NORMSYS_DATA},
            {
                "name": "n",
                "type": "normsys",
                "parameters": ["a"],
                "constraint": "Gauss",
                "data": NORMSYS_DATA,
            },
            # shapesys is a deprecated alias that v0.3 documents do not use
            {
                "name": "s",
                "type": "shapesys",
                "parameters": ["g0", "g1"],
                "data": {"vals": [1.0, 1.0]},
            },
            # staterror has no data of its own; its constraints are named
            {
                "name": "st",
                "type": "staterror",
                "parameters": ["g0", "g1"],
                "data": {"uncertainties": [1.0, 1.0]},
            },
            # parameters is required
            {"name": "st", "type": "staterror"},
        ],
        ids=["parameter", "constraint", "shapesys", "staterror-data", "no-parameters"],
    )
    def test_v02_modifier_layouts_are_rejected(self, modifier):
        """Modifiers in the HS3 v0.2 layout do not parse."""
        with pytest.raises(ValidationError):
            HistFactoryDistChannel(**_channel([modifier]))

    @pytest.mark.parametrize("modifier_type", ["shapefactor", "staterror"])
    def test_per_bin_modifier_needs_one_parameter_per_bin(self, modifier_type):
        """HS3: a bin-wise modifier holds one parameter for each bin."""
        modifier = {"name": "m", "type": modifier_type, "parameters": ["g0"]}
        with pytest.raises(ValidationError, match="1 parameters for 2 bins"):
            HistFactoryDistChannel(**_channel([modifier]))

    @pytest.mark.parametrize("nbins", [1, 3])
    def test_histosys_needs_one_entry_per_bin(self, nbins):
        """A histosys hi/lo array of another length than the bin count fails.

        A length-1 array would otherwise broadcast to every bin.
        """
        contents = [50.0] * nbins
        modifier = {
            "name": "h",
            "type": "histosys",
            "parameters": ["alpha"],
            "data": {"hi": {"contents": contents}, "lo": {"contents": contents}},
        }
        with pytest.raises(
            ValidationError,
            match=(
                rf"histosys modifier 'h' in sample 'bkg' of channel 'SR' has "
                rf"{nbins} hi/lo entries for 2 bins"
            ),
        ):
            HistFactoryDistChannel(**_channel([modifier]))

    def test_round_trip(self):
        """A channel dumps back to its input."""
        spec = _channel(
            [
                {"name": "mu", "type": "normfactor", "parameters": ["mu"]},
                {
                    "name": "n",
                    "type": "normsys",
                    "parameters": ["alpha"],
                    "constraints": ["alpha_constraint"],
                    "data": NORMSYS_DATA,
                },
                {
                    "name": "st",
                    "type": "staterror",
                    "parameters": ["g0", "g1"],
                    "constraints": ["stat", None],
                },
            ]
        )
        assert HistFactoryDistChannel(**spec).model_dump() == spec


GAUSS_ALPHA = {
    "type": "gaussian_dist",
    "name": "alpha_constraint",
    "x": 0.0,
    "mean": "alpha",
    "sigma": 1.0,
}


class TestLikelihoodTerms:
    """Constraint terms come from the likelihood, never from the modifiers."""

    def test_channel_is_the_poisson_observation_model_only(self):
        """The channel's own log-probability has no constraint term."""
        ws = _workspace(
            [
                _channel(
                    [
                        {
                            "name": "n",
                            "type": "normsys",
                            "parameters": ["alpha"],
                            "constraints": ["alpha_constraint"],
                            "data": NORMSYS_DATA,
                        }
                    ]
                )
            ],
            [GAUSS_ALPHA],
            aux=["alpha_constraint"],
            values={"alpha": 0.5},
        )
        model = ws.model(likelihood="L", parameter_set="pp", progress=False)
        # Shape (2,): the mean of each bin, scaled by the normsys at alpha = 0.5.
        rates = model.expected_data(alpha=0.5)["SR"]
        poisson = _poisson_log([50.0, 60.0], list(rates))
        np.testing.assert_allclose(
            model.logpdf("SR", alpha=np.array(0.5)), poisson, rtol=1e-12
        )
        # The constraint enters once, through the likelihood.
        np.testing.assert_allclose(
            _log_prob(ws), poisson + norm.logpdf(0.5), rtol=1e-12
        )

    def test_constraint_named_by_two_modifiers_counts_once(self):
        """A constraint listed in aux_distributions contributes exactly once."""
        modifiers = [
            {
                "name": f"n{i}",
                "type": "normsys",
                "parameters": ["alpha"],
                "constraints": ["alpha_constraint"],
                "data": NORMSYS_DATA,
            }
            for i in range(2)
        ]
        ws = _workspace(
            [_channel(modifiers, "SR"), _channel(modifiers[:1], "CR")],
            [GAUSS_ALPHA],
            aux=["alpha_constraint"],
            values={"alpha": 0.0},
        )
        expected = 2 * _poisson_log([50.0, 60.0], [50.0, 60.0]) + norm.logpdf(0.0)
        np.testing.assert_allclose(_log_prob(ws), expected, rtol=1e-12)

    def test_root_gaussian_constraint(self):
        """Gauss(0 | alpha = 0.5, 1) = 0.352066, as ROOT 6.40 evaluates it (#385)."""
        ws = _workspace(
            [
                _channel(
                    [
                        {
                            "name": "n",
                            "type": "normsys",
                            "parameters": ["alpha"],
                            "constraints": ["alpha_constraint"],
                            "data": {"hi": 1.0, "lo": 1.0},
                        }
                    ]
                )
            ],
            [GAUSS_ALPHA],
            aux=["alpha_constraint"],
            values={"alpha": 0.5},
        )
        poisson = _poisson_log([50.0, 60.0], [50.0, 60.0])
        constraint = math.exp(_log_prob(ws) - poisson)
        np.testing.assert_allclose(constraint, norm.pdf(0.5), rtol=1e-12)
        # #385 quotes ROOT's value to 6 digits, normalized over alpha in [-5, 5].
        np.testing.assert_allclose(constraint, 0.352066, rtol=2e-6)

    def test_root_poisson_staterror_constraint(self):
        """staterror with ROOT's Barlow-Beeston-lite constraint, Pois(tau | gamma * tau).

        ROOT 6.40 evaluates RooPoisson(100 | 1.05 * 100) = 0.0353188 and
        RooPoisson(44.44 | 0.9 * 44.44) = 0.0470672 (#385). The staterror
        scales the yields exactly like a shapefactor.
        """
        taus = [100.0, 1.0 / (9.0 / 60.0) ** 2]
        constraints = [
            {
                "type": "poisson_continuous_dist",
                "name": f"gamma_{i}_constraint",
                "x": tau,
                "mean": f"gamma_{i}_scaled",
            }
            for i, tau in enumerate(taus)
        ]
        functions = [
            {
                "type": "product",
                "name": f"gamma_{i}_scaled",
                "factors": [f"gamma_{i}", tau],
            }
            for i, tau in enumerate(taus)
        ]
        ws = _workspace(
            [
                _channel(
                    [
                        {
                            "name": "st",
                            "type": "staterror",
                            "parameters": ["gamma_0", "gamma_1"],
                            "constraints": ["gamma_0_constraint", "gamma_1_constraint"],
                        }
                    ]
                )
            ],
            constraints,
            aux=["gamma_0_constraint", "gamma_1_constraint"],
            values={"gamma_0": 1.05, "gamma_1": 0.9},
            functions=functions,
        )
        poisson = _poisson_log([50.0, 60.0], [50.0 * 1.05, 60.0 * 0.9])
        np.testing.assert_allclose(
            math.exp(_log_prob(ws) - poisson), 0.0353188 * 0.0470672, rtol=1e-5
        )


class TestWorkspaceValidation:
    """Workspace checks of the named constraints."""

    @staticmethod
    def _normsys(constraint: str, parameter: str = "alpha") -> dict:
        return {
            "name": f"n_{constraint}",
            "type": "normsys",
            "parameters": [parameter],
            "constraints": [constraint],
            "data": NORMSYS_DATA,
        }

    def test_unknown_constraint(self):
        """A constraint names a distribution of the workspace."""
        with pytest.raises(
            WorkspaceValidationError,
            match=r"distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > "
            r"modifiers\['n_missing'\] \(normsys\): names unknown constraint "
            r"distribution 'missing'",
        ):
            _workspace([_channel([self._normsys("missing")])], [], [], {"alpha": 0.0})

    def test_unknown_constraint_of_unnamed_modifier(self):
        """Messages name an unnamed sample by its position, an unnamed modifier also by its parameter."""
        channel = _channel([self._normsys("missing")])
        del channel["samples"][0]["name"]
        del channel["samples"][0]["modifiers"][0]["name"]
        with pytest.raises(
            WorkspaceValidationError,
            match=r"distributions\['SR'\] \(histfactory_dist\) > samples\[0\] > "
            r"modifiers\[0\] \(normsys on 'alpha'\): names unknown constraint distribution "
            r"'missing'",
        ):
            _workspace([channel], [], [], {"alpha": 0.0})

    def test_constraint_is_not_a_histfactory_dist(self):
        """A HistFactory channel is not a constraint term."""
        with pytest.raises(
            WorkspaceValidationError, match=r"constraint 'CR' is a histfactory_dist"
        ):
            _workspace(
                [_channel([self._normsys("CR")]), _channel([], "CR")],
                [],
                [],
                {"alpha": 0.0},
            )

    def test_shared_parameter_names_one_constraint(self):
        """HS3: modifiers sharing a parameter name the same constraint term."""
        other = {**GAUSS_ALPHA, "name": "other"}
        with pytest.raises(
            WorkspaceValidationError,
            match=r"Parameter 'alpha' is constrained by 'alpha_constraint' in "
            r"distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > modifiers\['n_alpha_constraint'\] \(normsys\) "
            r"but by 'other' in distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > "
            r"modifiers\['n_other'\] \(normsys\)",
        ):
            _workspace(
                [_channel([self._normsys("alpha_constraint"), self._normsys("other")])],
                [GAUSS_ALPHA, other],
                [],
                {"alpha": 0.0},
            )

    def test_shared_parameter_without_constraint(self):
        """A modifier leaving a shared parameter unconstrained names a different term."""
        free = {
            "name": "free",
            "type": "normsys",
            "parameters": ["alpha"],
            "data": NORMSYS_DATA,
        }
        with pytest.raises(WorkspaceValidationError, match=r"but by None in"):
            _workspace(
                [_channel([self._normsys("alpha_constraint"), free])],
                [GAUSS_ALPHA],
                [],
                {"alpha": 0.0},
            )


NAMED_NORMSYS = {
    "name": "n",
    "type": "normsys",
    "parameters": ["alpha"],
    "constraints": ["alpha_constraint"],
    "data": NORMSYS_DATA,
}


class TestEveryConstraintListedOnce:
    """HS3: each named constraint contributes a factor exactly once."""

    def test_missing_from_the_likelihood_raises(self):
        """A HistFactory likelihood without aux_distributions fails loudly."""
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: does not list the constraint 'alpha_constraint' "
            r"that distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > modifiers\['n'\] \(normsys\) "
            r"names in its distributions or "
            r"aux_distributions; HS3 requires each named constraint to "
            r"contribute exactly once",
        ):
            _workspace([_channel([NAMED_NORMSYS])], [GAUSS_ALPHA], [], {"alpha": 0.0})

    @staticmethod
    def _paired(likelihood: dict) -> Workspace:
        """The channel and its constraint, with point data for the constraint."""
        return Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                _channel([NAMED_NORMSYS]),
                GAUSS_ALPHA,
            ],
            data=[
                {
                    "type": "binned",
                    "name": "obs_SR",
                    "axes": _channel([])["axes"],
                    "contents": [50.0, 60.0],
                },
                {"type": "point", "name": "nominal", "value": 0.0},
            ],
            likelihoods=[{"name": "L", **likelihood}],
        )

    def test_listed_in_distributions_counts(self):
        """A constraint may contribute through ``distributions`` instead."""
        ws = self._paired(
            {"distributions": ["SR", "alpha_constraint"], "data": ["obs_SR", "nominal"]}
        )
        assert ws.likelihoods["L"].distribution_names() == ["SR", "alpha_constraint"]

    def test_listed_in_distributions_and_aux_raises(self):
        """Listed in both, the constraint would contribute twice."""
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: lists the constraint 'alpha_constraint' that "
            r"distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > modifiers\['n'\] \(normsys\) "
            r"names 2 times in its distributions and "
            r"aux_distributions",
        ):
            self._paired(
                {
                    "distributions": ["SR", "alpha_constraint"],
                    "data": ["obs_SR", "nominal"],
                    "aux_distributions": ["alpha_constraint"],
                }
            )

    def test_likelihood_without_the_channel_is_not_checked(self):
        """Only a likelihood containing the HistFactory model needs its constraints."""
        ws = self._paired({"distributions": ["alpha_constraint"], "data": ["nominal"]})
        assert ws.likelihoods["L"].distribution_names() == ["alpha_constraint"]

    def test_distribution_depending_on_a_histfactory_function(self):
        """A likelihood reaching a ``histfactory`` function through a distribution."""
        function = {
            **_channel([NAMED_NORMSYS]),
            "type": "histfactory",
            "name": "yields",
        }
        consumer = {
            "type": "gaussian_dist",
            "name": "uses_yields",
            "x": 0.0,
            "mean": "yields",
            "sigma": 1.0,
        }
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: does not list the constraint 'alpha_constraint' "
            r"that functions\['yields'\] \(histfactory\) > samples\['bkg'\] > "
            r"modifiers\['n'\] \(normsys\) names",
        ):
            Workspace(
                metadata={"hs3_version": "0.3"},
                distributions=[consumer, GAUSS_ALPHA],
                functions=[function],
                data=[{"type": "point", "name": "nominal", "value": 0.0}],
                likelihoods=[
                    {"name": "L", "distributions": ["uses_yields"], "data": ["nominal"]}
                ],
            )


GAUSS_ALPHAS = {
    "type": "array_dist",
    "name": "alpha_constraints",
    "component_type": "gaussian_dist",
    "default_parameters": {"sigma": 1.0},
    "components": [{"x": "nom_alpha", "mean": "alpha"}],
}


def _combined(
    modifier: dict,
    others: list[dict],
    components: dict[str, str],
    sub_data: dict[str, str],
    aux: list[str] | None = None,
) -> Workspace:
    """The channel SR and ``others`` under the combined_dist ``model``, paired with ``obs``.

    ``components`` maps each key to its distribution and ``sub_data`` each
    key with a sub-data set to that data set.
    """
    return Workspace(
        metadata={"hs3_version": "0.3"},
        distributions=[
            _channel([modifier]),
            *others,
            {
                "name": "model",
                "type": "combined_dist",
                "columns": ["channel"],
                "components": [
                    {"key": [key], "dist": dist} for key, dist in components.items()
                ],
            },
        ],
        data=[
            {
                "type": "binned",
                "name": "obs_SR",
                "axes": _channel([])["axes"],
                "contents": [50.0, 60.0],
            },
            {"type": "point", "name": "nominal", "value": 0.0},
            {
                "type": "point",
                "name": "nom_point",
                "value": 0.0,
                "axes": [{"name": "nom_alpha", "min": -5.0, "max": 5.0}],
            },
            {
                "name": "obs",
                "type": "combined",
                "columns": ["channel"],
                "components": [
                    {"key": [key], "dataset": dataset}
                    for key, dataset in sub_data.items()
                ],
            },
        ],
        domains=[
            {
                "name": "labels",
                "type": "product_domain",
                "axes": [{"name": "channel", "categories": list(components)}],
            }
        ],
        likelihoods=[
            {
                "name": "L",
                "distributions": ["model"],
                "data": ["obs"],
                "aux_distributions": aux or [],
            }
        ],
    )


NAMED_ARRAY_NORMSYS = {**NAMED_NORMSYS, "constraints": ["alpha_constraints"]}


class TestConstraintsOfCombinedChannels:
    """A combined distribution contributes the factors of the keys with a sub-data set."""

    def test_constraint_under_a_key_counts(self):
        """The constraint is a factor of the combined distribution, which contributes it once."""
        ws = _combined(
            NAMED_NORMSYS,
            [GAUSS_ALPHA],
            {"SR": "SR", "AUX": "alpha_constraint"},
            {"SR": "obs_SR", "AUX": "nominal"},
        )
        assert ws.likelihoods["L"].distribution_names() == ["model"]

    def test_constraint_under_a_key_and_in_aux_raises(self):
        """Under a key and in aux_distributions, the constraint contributes twice."""
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: lists the constraint 'alpha_constraint' that "
            r"distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > modifiers\['n'\] \(\w+\) names 2 times",
        ):
            _combined(
                NAMED_NORMSYS,
                [GAUSS_ALPHA],
                {"SR": "SR", "AUX": "alpha_constraint"},
                {"SR": "obs_SR", "AUX": "nominal"},
                aux=["alpha_constraint"],
            )

    def test_channel_without_sub_data_set_needs_no_constraint(self):
        """A key without a sub-data set contributes no factor, so its channel is no term."""
        other = {**GAUSS_ALPHA, "name": "other", "mean": "mu"}
        ws = _combined(
            NAMED_NORMSYS,
            [GAUSS_ALPHA, other],
            {"SR": "SR", "OTHER": "other"},
            {"OTHER": "nominal"},
        )
        assert ws.likelihoods["L"].distribution_names() == ["model"]

    def test_channel_with_sub_data_set_needs_its_constraint(self):
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: does not list the constraint 'alpha_constraint'",
        ):
            _combined(
                NAMED_NORMSYS,
                [GAUSS_ALPHA],
                {"SR": "SR"},
                {"SR": "obs_SR"},
            )

    def test_array_constraint_in_aux_counts(self):
        ws = _combined(
            NAMED_ARRAY_NORMSYS,
            [GAUSS_ALPHAS],
            {"SR": "SR"},
            {"SR": "obs_SR"},
            aux=["alpha_constraints"],
        )
        assert ws.likelihoods["L"].distribution_names() == [
            "model",
            "alpha_constraints",
        ]

    def test_array_constraint_under_a_key_counts(self):
        ws = _combined(
            NAMED_ARRAY_NORMSYS,
            [GAUSS_ALPHAS],
            {"SR": "SR", "AUX": "alpha_constraints"},
            {"SR": "obs_SR", "AUX": "nom_point"},
        )
        assert ws.likelihoods["L"].distribution_names() == ["model"]

    def test_array_constraint_in_aux_twice_raises(self):
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: lists the constraint 'alpha_constraints' that "
            r"distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > modifiers\['n'\] \(\w+\) names 2 times",
        ):
            _combined(
                NAMED_ARRAY_NORMSYS,
                [GAUSS_ALPHAS],
                {"SR": "SR"},
                {"SR": "obs_SR"},
                aux=["alpha_constraints", "alpha_constraints"],
            )

    @staticmethod
    def _combined_constraint(distributions: list[str], data: list[str]) -> Workspace:
        """The channel SR, constrained by ``group``, a combined_dist over ``alpha_constraint``."""
        return Workspace(
            metadata={"hs3_version": "0.3"},
            distributions=[
                _channel([{**NAMED_NORMSYS, "constraints": ["group"]}]),
                GAUSS_ALPHA,
                {
                    "name": "group",
                    "type": "combined_dist",
                    "columns": ["channel"],
                    "components": [{"key": ["AUX"], "dist": "alpha_constraint"}],
                },
                {
                    "name": "other_group",
                    "type": "combined_dist",
                    "columns": ["channel"],
                    "components": [{"key": ["AUX"], "dist": "alpha_constraint"}],
                },
            ],
            data=[
                {
                    "type": "binned",
                    "name": "obs_SR",
                    "axes": _channel([])["axes"],
                    "contents": [50.0, 60.0],
                },
                {"type": "point", "name": "nominal", "value": 0.0},
                {
                    "name": "obs_group",
                    "type": "combined",
                    "columns": ["channel"],
                    "components": [{"key": ["AUX"], "dataset": "nominal"}],
                },
            ],
            domains=[
                {
                    "name": "labels",
                    "type": "product_domain",
                    "axes": [{"name": "channel", "categories": ["AUX"]}],
                }
            ],
            likelihoods=[{"name": "L", "distributions": distributions, "data": data}],
        )

    def test_combined_constraint_counts_through_its_factors(self):
        """Any distribution type may be a constraint (section 3.3), a combined_dist too."""
        ws = self._combined_constraint(["SR", "group"], ["obs_SR", "obs_group"])
        assert ws.likelihoods["L"].distribution_names() == ["SR", "group"]

    def test_combined_constraint_not_contributed_by_name_raises(self):
        """Its factor alone, contributed through another combined_dist, is not the constraint."""
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: does not list the constraint 'group'",
        ):
            self._combined_constraint(["SR", "other_group"], ["obs_SR", "obs_group"])

    def test_combined_constraint_factor_listed_directly_raises(self):
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: does not list the constraint 'group'",
        ):
            self._combined_constraint(["SR", "alpha_constraint"], ["obs_SR", "nominal"])

    def test_combined_constraint_listed_twice_raises(self):
        with pytest.raises(
            WorkspaceValidationError,
            match=r"likelihoods\['L'\]: lists the constraint 'group' that "
            r"distributions\['SR'\] \(histfactory_dist\) > samples\['bkg'\] > modifiers\['n'\] \(\w+\) names 2 times",
        ):
            self._combined_constraint(
                ["SR", "group", "group"], ["obs_SR", "obs_group", "obs_group"]
            )


SHAPESYS = {
    "name": "s",
    "type": "shapesys",
    "parameters": ["g0", "g1"],
    "constraints": [None, None],
}


class TestShapeSysAlias:
    """HS3: "``shapesys`` is a deprecated alias of ``shapefactor``"."""

    def test_parses_as_shapefactor_and_warns(self):
        with pytest.warns(FutureWarning, match="'shapesys'.*deprecates.*'shapefactor'"):
            channel = HistFactoryDistChannel(**_channel([SHAPESYS]))
        modifier = channel.samples[0].modifiers[0]
        assert isinstance(modifier, ShapeFactorModifier)
        assert modifier.type == "shapesys"

    def test_type_round_trips(self):
        with pytest.warns(FutureWarning):
            modifier = ShapeFactorModifier(**SHAPESYS)
        assert modifier.model_dump()["type"] == "shapesys"

    def test_shapefactor_does_not_warn(self):
        # pytest turns any warning into an error here.
        ShapeFactorModifier(**{**SHAPESYS, "type": "shapefactor"})

    def test_evaluates_like_shapefactor(self):
        values = {"g0": 1.2, "g1": 0.8}
        logs = []
        for modifier_type in ("shapefactor", "shapesys"):
            modifier = {**SHAPESYS, "type": modifier_type}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                ws = _workspace([_channel([modifier])], [], [], values)
            logs.append(_log_prob(ws))
        assert logs[0] == pytest.approx(logs[1], rel=1e-12)


SHIFTED_ALPHAS = {
    **GAUSS_ALPHAS,
    "components": [{"x": "nom_alpha", "mean": "shift"}],
}


class TestNameIndexOncePerValidation:
    """Validation walks the names of the workspace through one index per pass."""

    def test_load_reads_internal_nodes_once_per_distribution(self, monkeypatch):
        """Loading builds the name index once, not once per check that walks it."""
        calls: Counter[str] = Counter()

        def counted(method):
            def wrapper(self):
                calls[self.name] += 1
                return method(self)

            return wrapper

        for cls in (HistFactoryPrediction, ArrayDist):
            monkeypatch.setattr(
                cls, "get_internal_nodes", counted(cls.get_internal_nodes)
            )

        _workspace(
            [_channel([NAMED_ARRAY_NORMSYS], name) for name in ("SR", "CR", "VR")],
            [GAUSS_ALPHAS],
            ["alpha_constraints"],
            {"alpha": 0.0, "nom_alpha": 0.0},
        )
        assert calls == {"SR": 1, "CR": 1, "VR": 1, "alpha_constraints": 1}

    def test_revalidation_sees_an_edited_workspace(self):
        """An index built in one validation pass is not reused after an edit."""
        ws = _workspace(
            [_channel([NAMED_ARRAY_NORMSYS])],
            [SHIFTED_ALPHAS],
            ["alpha_constraints"],
            {"alpha": 0.0, "nom_alpha": 0.0},
            functions=[{"name": "shift", "type": "sum", "summands": ["alpha"]}],
        )
        ws._resolve_foreign_keys()
        ws.functions = Functions(
            [{"name": "shift", "type": "sum", "summands": ["alpha", "x_SR"]}]
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=r"aux distribution 'alpha_constraints\[nom_alpha\]' refers to 'x_SR'",
        ):
            ws._resolve_foreign_keys()

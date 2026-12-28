"""
Unit tests for the HS3 v0.3 combined data set, ``combined_dist`` and ``array_dist``.

See https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.1.2_composite_distributions.md
and https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.3_data.md.
"""

from __future__ import annotations

import numpy as np
import pytensor.tensor as pt
import pytest
from pydantic import ValidationError

from pyhs3.context import Context
from pyhs3.data import BinnedData, CombinedData, Data, PointData, UnbinnedData
from pyhs3.distributions import (
    ArrayDist,
    CombinedDist,
    Distributions,
    GaussianDist,
    NormalDist,
    PoissonContinuousDist,
    PoissonDist,
    PolynomialDist,
    composite,
)


def _combined_data(**overrides):
    spec = {
        "name": "obs",
        "type": "combined",
        "columns": ["channel"],
        "components": [
            {"key": ["SR"], "dataset": "data_sr"},
            {"key": ["CR"], "dataset": "data_cr"},
        ],
    }
    return {**spec, **overrides}


def _combined_dist(**overrides):
    spec = {
        "name": "model",
        "type": "combined_dist",
        "columns": ["channel"],
        "components": [
            {"key": ["SR"], "dist": "sr"},
            {"key": ["CR"], "dist": "cr"},
        ],
    }
    return {**spec, **overrides}


def _array_dist(**overrides):
    spec = {
        "name": "constraints",
        "type": "array_dist",
        "component_type": "gaussian_dist",
        "default_parameters": {"sigma": 1.0},
        "components": [
            {"x": "nom_a", "mean": "alpha_a"},
            {"x": "nom_b", "mean": "alpha_b", "sigma": "sigma_b"},
        ],
    }
    return {**spec, **overrides}


class TestCombinedData:
    """The combined data set (HS3 v0.3, section 2.3)."""

    def test_parses_from_data_collection(self):
        data = Data([_combined_data()])
        datum = data["obs"]
        assert isinstance(datum, CombinedData)
        assert datum.columns == ["channel"]
        assert [c.dataset for c in datum.components] == ["data_sr", "data_cr"]

    def test_round_trips(self):
        datum = CombinedData(**_combined_data())
        assert datum.model_dump() == _combined_data()

    def test_rejects_axes(self):
        """'axes must not be present'."""
        with pytest.raises(ValidationError, match="axes"):
            CombinedData(**_combined_data(axes=[{"name": "x", "min": 0, "max": 1}]))

    def test_rejects_a_repeated_key(self):
        """'No two entries of components may have the same key'."""
        components = [
            {"key": ["SR"], "dataset": "data_sr"},
            {"key": ["SR"], "dataset": "data_cr"},
        ]
        with pytest.raises(ValidationError, match=r"key \['SR'\] is listed more"):
            CombinedData(**_combined_data(components=components))

    def test_rejects_a_key_of_the_wrong_length(self):
        """'key: array of strings, one per entry of columns'."""
        components = [{"key": ["SR", "physics"], "dataset": "data_sr"}]
        with pytest.raises(ValidationError, match="need one per column"):
            CombinedData(**_combined_data(components=components))

    def test_unresolved_component_has_no_target(self):
        """A Workspace resolves the sub-data sets; a bare data set has none."""
        datum = CombinedData(**_combined_data())
        with pytest.raises(RuntimeError, match="'data_sr' is not resolved"):
            _ = datum.components[0].target

    def test_has_no_axis_values(self):
        assert CombinedData(**_combined_data()).axis_values() == {}


class TestAxisValues:
    """The observed values each data set supplies for its axes."""

    def test_unbinned_columns(self):
        datum = UnbinnedData(
            name="d",
            entries=[[1.0, 2.0], [3.0, 4.0]],
            axes=[{"name": "x", "min": 0, "max": 5}, {"name": "y", "min": 0, "max": 5}],
        )
        values = datum.axis_values()
        assert values["x"][1] == (1.0, 3.0)
        assert values["y"][1] == (2.0, 4.0)
        assert values["x"][0] == datum.axes[0]

    def test_binned_contents(self):
        datum = BinnedData(
            name="d", contents=[1.0, 2.0], axes=[{"name": "x", "edges": [0, 1, 2]}]
        )
        assert datum.axis_values()["x"][1] == (1.0, 2.0)

    def test_point_with_and_without_axis(self):
        with_axis = PointData(name="p", value=0.5, axes=[{"name": "x"}])
        assert with_axis.axis_values()["x"][1] == (0.5,)
        assert PointData(name="p", value=0.5).axis_values() == {}


class TestCombinedDist:
    """The combined distribution (HS3 v0.3, section 2.1.2)."""

    def test_parses_from_distribution_collection(self):
        dist = Distributions([_combined_dist()])["model"]
        assert isinstance(dist, CombinedDist)

    def test_depends_on_its_component_distributions(self):
        """The components are built before the combined distribution."""
        dist = CombinedDist(**_combined_dist())
        assert dist.parameters == {"sr", "cr"}

    def test_columns_are_not_parameters(self):
        """'the axis only declares the labels of a selection column and introduces no variable'."""
        dist = CombinedDist(**_combined_dist())
        assert "channel" not in dist.parameters

    def test_round_trips(self):
        dist = CombinedDist(**_combined_dist())
        assert dist.model_dump() == _combined_dist()

    def test_density_is_the_product_of_its_distinct_components(self):
        """A component listed under two keys enters the density once."""
        components = [
            {"key": ["SR"], "dist": "sr"},
            {"key": ["CR"], "dist": "cr"},
            {"key": ["VR"], "dist": "sr"},
        ]
        dist = CombinedDist(**_combined_dist(components=components))
        context = Context({"sr": pt.constant(0.2), "cr": pt.constant(0.5)})
        np.testing.assert_allclose(dist.likelihood(context).eval(), 0.2 * 0.5)
        np.testing.assert_allclose(
            dist.log_likelihood(context).eval(), np.log(0.2) + np.log(0.5)
        )

    def test_unresolved_component_has_no_target(self):
        """A Workspace resolves the components; a bare distribution has none."""
        dist = CombinedDist(**_combined_dist())
        with pytest.raises(RuntimeError, match="'sr' is not resolved"):
            _ = dist.components[0].target

    def test_rejects_extended(self):
        """'a combined_dist must not have the component extended'."""
        with pytest.raises(ValidationError, match="extended"):
            CombinedDist(**_combined_dist(extended=True))

    def test_rejects_a_repeated_key(self):
        components = [{"key": ["SR"], "dist": "sr"}, {"key": ["SR"], "dist": "cr"}]
        with pytest.raises(ValidationError, match=r"key \['SR'\] is listed more"):
            CombinedDist(**_combined_dist(components=components))

    def test_rejects_a_key_of_the_wrong_length(self):
        components = [{"key": [], "dist": "sr"}]
        with pytest.raises(ValidationError, match="need one per column"):
            CombinedDist(**_combined_dist(components=components))


class TestArrayDist:
    """The array distribution (HS3 v0.3, section 2.1.2)."""

    def test_parses_from_distribution_collection(self):
        dist = Distributions([_array_dist()])["constraints"]
        assert isinstance(dist, ArrayDist)

    def test_each_component_is_a_distribution_of_the_component_type(self):
        """'each entry of components is one factor, identical to a distribution of the type component_type'."""
        dist = ArrayDist(**_array_dist())
        assert [(type(f), f.model_dump()) for f in dist.factors] == [
            (
                GaussianDist,
                GaussianDist(
                    name="constraints[nom_a]", x="nom_a", mean="alpha_a", sigma=1.0
                ).model_dump(),
            ),
            (
                GaussianDist,
                GaussianDist(
                    name="constraints[nom_b]",
                    x="nom_b",
                    mean="alpha_b",
                    sigma="sigma_b",
                ).model_dump(),
            ),
        ]

    def test_factor_constants_are_named_after_the_factor(self):
        """Numbers of different factors are distinct constants."""
        dist = ArrayDist(**_array_dist())
        assert sorted(dist.factors[0].constants) == [
            "constant_constraints[nom_a]_sigma"
        ]

    def test_factor_is_identical_to_the_fundamental_distribution(self):
        """Identity ignores names: a factor shares the structural key of an equal distribution."""
        dist = ArrayDist(**_array_dist())
        standalone = GaussianDist(name="g", x="nom_a", mean="alpha_a", sigma=1.0)
        assert dist.factors[0].structural_key() == standalone.structural_key()

    def test_density_is_the_product_of_its_factors(self):
        dist = ArrayDist(**_array_dist())
        context = Context(
            {
                "constraints[nom_a]": pt.constant(0.3),
                "constraints[nom_b]": pt.constant(0.4),
            }
        )
        np.testing.assert_allclose(dist.likelihood(context).eval(), 0.3 * 0.4)
        np.testing.assert_allclose(
            dist.log_likelihood(context).eval(), np.log(0.3) + np.log(0.4)
        )

    def test_depends_on_its_factors(self):
        dist = ArrayDist(**_array_dist())
        assert dist.parameters == {"constraints[nom_a]", "constraints[nom_b]"}
        assert dist.get_internal_nodes() == dist.factors

    def test_component_type_alias(self):
        """'gaussian_dist (or normal_dist)'; 'poisson_continuous_dist' is a Poisson type."""
        normal = ArrayDist(**_array_dist(component_type="normal_dist"))
        assert isinstance(normal.factors[0], NormalDist)
        assert isinstance(normal.factors[0], GaussianDist)
        assert normal.factors[0].type == "normal_dist"
        poisson = ArrayDist(
            **_array_dist(
                component_type="poisson_continuous_dist",
                default_parameters=None,
                components=[{"x": "nom_g", "mean": "tau_g"}],
            )
        )
        assert isinstance(poisson.factors[0], PoissonContinuousDist)
        assert isinstance(poisson.factors[0], PoissonDist)

    def test_list_valued_parameter(self):
        dist = ArrayDist(
            **_array_dist(
                component_type="polynomial_dist",
                default_parameters={"coefficients": [1.0, "c1"]},
                components=[{"x": "x1"}, {"x": "x2"}],
            )
        )
        assert isinstance(dist.factors[0], PolynomialDist)
        assert dist.factors[1].coefficients == [1.0, "c1"]

    def test_round_trips(self):
        dist = ArrayDist(**_array_dist())
        assert dist.model_dump() == _array_dist()

    def test_rejects_a_type_outside_the_listed_univariate_types(self):
        """'It must be a univariate fundamental distribution whose variate component is called x'."""
        with pytest.raises(ValidationError, match="component_type"):
            ArrayDist(**_array_dist(component_type="crystalball_dist"))

    def test_rejects_a_listed_type_pyhs3_does_not_implement(self, monkeypatch):
        # pyhs3 implements every listed type, so one is taken out to stand in
        # for a type it lacks.
        monkeypatch.delitem(composite._FUNDAMENTAL_DISTRIBUTIONS, "chebychev_dist")
        with pytest.raises(
            ValidationError, match="does not implement 'chebychev_dist'"
        ):
            ArrayDist(**_array_dist(component_type="chebychev_dist"))

    def test_rejects_a_repeated_observable(self):
        """'No two entries of components may name the same observable'."""
        components = [{"x": "nom_a", "mean": "a"}, {"x": "nom_a", "mean": "b"}]
        with pytest.raises(ValidationError, match="'nom_a' more than once"):
            ArrayDist(**_array_dist(components=components))

    def test_rejects_a_component_without_x(self):
        with pytest.raises(ValidationError, match="x"):
            ArrayDist(**_array_dist(components=[{"mean": "a"}]))

    def test_rejects_a_missing_parameter_without_default(self):
        """'a default must be declared for that parameter'."""
        with pytest.raises(
            ValidationError, match="sets no 'sigma', and default_parameters"
        ):
            ArrayDist(**_array_dist(default_parameters=None))

    def test_rejects_a_parameter_of_another_type(self):
        components = [{"x": "nom_a", "mean": "a", "alpha": 1.0}]
        with pytest.raises(ValidationError, match="'alpha' is no parameter"):
            ArrayDist(**_array_dist(components=components))

    def test_rejects_a_default_of_another_type(self):
        with pytest.raises(ValidationError, match="'beta' is no parameter"):
            ArrayDist(**_array_dist(default_parameters={"sigma": 1.0, "beta": 2.0}))

    def test_rejects_x_in_default_parameters(self):
        """``x`` names each component's own observable."""
        with pytest.raises(ValidationError, match="'x' is no parameter"):
            ArrayDist(**_array_dist(default_parameters={"sigma": 1.0, "x": "nom"}))

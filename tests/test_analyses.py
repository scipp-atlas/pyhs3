"""
Unit tests for analysis implementations.

Tests for Analysis, Analyses classes including validation
of analysis specifications and collection management.
"""

from __future__ import annotations

import re

import pytest

from pyhs3 import Workspace
from pyhs3.analyses import Analyses, Analysis
from pyhs3.axes import DomainCoordinateAxis
from pyhs3.data import Data, PointData
from pyhs3.distributions import Distributions, GaussianDist
from pyhs3.domains import Domain, Domains, ProductDomain
from pyhs3.likelihoods import Likelihood, Likelihoods
from pyhs3.metadata import Metadata
from pyhs3.parameter_points import ParameterSet


class TestAnalysis:
    """Tests for the Analysis class."""

    def test_analysis_creation_minimal(self):
        """Test Analysis creation with minimal required fields."""
        analysis = Analysis(
            name="test_analysis", likelihood="test_likelihood", domains=["test_domain"]
        )
        assert analysis.name == "test_analysis"
        assert analysis.likelihood == "test_likelihood"
        assert analysis.domains == ["test_domain"]
        assert analysis.parameters_of_interest is None
        assert analysis.init is None
        assert analysis.prior is None

    def test_analysis_creation_complete(self):
        """Test Analysis creation with all fields."""
        analysis = Analysis(
            name="complete_analysis",
            likelihood="test_likelihood",
            domains=["test_domain1", "test_domain2"],
            parameters_of_interest=["param1", "param2"],
            init="initial_values",
            prior="prior_distribution",
        )
        assert analysis.name == "complete_analysis"
        assert analysis.likelihood == "test_likelihood"
        assert analysis.domains == ["test_domain1", "test_domain2"]
        assert analysis.parameters_of_interest == ["param1", "param2"]
        assert analysis.init == "initial_values"
        assert analysis.prior == "prior_distribution"

    def test_analysis_creation_with_parameters_of_interest_only(self):
        """Test Analysis creation with parameters of interest but no other optionals."""
        analysis = Analysis(
            name="poi_analysis",
            likelihood="test_likelihood",
            domains=["test_domain"],
            parameters_of_interest=["mu", "sigma"],
        )
        assert analysis.name == "poi_analysis"
        assert analysis.likelihood == "test_likelihood"
        assert analysis.domains == ["test_domain"]
        assert analysis.parameters_of_interest == ["mu", "sigma"]
        assert analysis.init is None
        assert analysis.prior is None

    def test_analysis_creation_with_init_only(self):
        """Test Analysis creation with init but no other optionals."""
        analysis = Analysis(
            name="init_analysis",
            likelihood="test_likelihood",
            domains=["test_domain"],
            init="starting_values",
        )
        assert analysis.name == "init_analysis"
        assert analysis.likelihood == "test_likelihood"
        assert analysis.domains == ["test_domain"]
        assert analysis.parameters_of_interest is None
        assert analysis.init == "starting_values"
        assert analysis.prior is None

    def test_analysis_creation_with_prior_only(self):
        """Test Analysis creation with prior but no other optionals."""
        analysis = Analysis(
            name="prior_analysis",
            likelihood="test_likelihood",
            domains=["test_domain"],
            prior="prior_dist",
        )
        assert analysis.name == "prior_analysis"
        assert analysis.likelihood == "test_likelihood"
        assert analysis.domains == ["test_domain"]
        assert analysis.parameters_of_interest is None
        assert analysis.init is None
        assert analysis.prior == "prior_dist"

    def test_analysis_validation_requires_name(self):
        """Test that Analysis validation requires name field."""
        with pytest.raises(ValueError, match="Field required"):
            Analysis(likelihood="test_likelihood", domains=["test_domain"])

    def test_analysis_validation_requires_likelihood(self):
        """Test that Analysis validation requires likelihood field."""
        with pytest.raises(ValueError, match="Field required"):
            Analysis(name="test_analysis", domains=["test_domain"])

    def test_analysis_validation_requires_domains(self):
        """Test that Analysis validation requires domains field."""
        with pytest.raises(ValueError, match="Field required"):
            Analysis(name="test_analysis", likelihood="test_likelihood")

    def test_analysis_requires_nonempty_domains(self):
        """Test that Analysis validation requires non-empty domains."""
        with pytest.raises(ValueError, match="must have at least one domain"):
            Analysis(
                name="test_analysis",
                likelihood="test_likelihood",
                domains=[],
            )


class TestAnalysisCategoricalValueErrors:
    """Analysis.categorical_value_errors checks string init values.

    HS3 v0.3, Parameter points
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.6_parameter_points.md):
    a string value "must be one of the ``categories`` of a categorical axis
    of the same name in the domain(s) the parameter point is used with".
    """

    @staticmethod
    def analysis(*axes_per_domain: list[dict]) -> Analysis:
        """An analysis over one product domain per entry of ``axes_per_domain``."""
        return Analysis(
            name="A",
            likelihood="L",
            domains=[
                ProductDomain(name=f"d{i}", axes=axes)
                for i, axes in enumerate(axes_per_domain)
            ],
        )

    @staticmethod
    def init(value: float | str) -> ParameterSet:
        """A parameter point setting ``r`` to ``value``."""
        return ParameterSet(name="p", parameters=[{"name": "r", "value": value}])

    def test_category_of_any_axis_passes(self):
        analysis = self.analysis(
            [{"name": "r", "min": 0.0, "max": 1.0}],
            [{"name": "r", "categories": ["SR", "CR"]}],
        )
        assert analysis.categorical_value_errors(self.init("CR")) == []

    def test_number_passes(self):
        analysis = self.analysis([{"name": "x", "min": 0.0, "max": 1.0}])
        assert analysis.categorical_value_errors(self.init(2.0)) == []

    @pytest.mark.parametrize(
        ("axes", "reason"),
        [
            pytest.param(
                [], ", but its domains have no categorical axis 'r'", id="none"
            ),
            pytest.param(
                [{"name": "r", "min": 0.0, "max": 1.0}],
                ", but 'r' is not a categorical axis in its domains",
                id="continuous",
            ),
            pytest.param(
                [{"name": "r", "categories": ["SR", "CR"]}],
                ", which is not one of the categories ['SR', 'CR'] of 'r'",
                id="categorical",
            ),
        ],
    )
    def test_value_error_says_why(self, axes, reason):
        analysis = self.analysis([{"name": "x", "min": 0.0, "max": 1.0}, *axes])
        assert analysis.categorical_value_errors(self.init("VR")) == [
            "analyses['A']: parameter point 'p' gives 'r' the string value 'VR'"
            + reason
        ]


class TestAnalyses:
    """Tests for the Analyses collection class."""

    def test_analyses_creation_empty(self):
        """Test empty Analyses creation."""
        analyses = Analyses([])
        assert len(analyses) == 0
        assert list(analyses) == []

    def test_analyses_creation_with_data(self):
        """Test Analyses creation with analysis data."""
        analysis1 = Analysis(
            name="analysis1", likelihood="likelihood1", domains=["domain1"]
        )
        analysis2 = Analysis(
            name="analysis2", likelihood="likelihood2", domains=["domain2"]
        )
        analyses = Analyses([analysis1, analysis2])

        assert len(analyses) == 2
        assert "analysis1" in analyses
        assert "analysis2" in analyses
        assert analyses["analysis1"] == analysis1
        assert analyses["analysis2"] == analysis2

    def test_analyses_get_by_name(self):
        """Test getting analysis by name."""
        analysis = Analysis(
            name="test_analysis", likelihood="test_likelihood", domains=["test_domain"]
        )
        analyses = Analyses([analysis])

        assert analyses.get("test_analysis") == analysis
        assert analyses.get("nonexistent") is None

        default_analysis = Analysis(
            name="default", likelihood="default_likelihood", domains=["default_domain"]
        )
        assert analyses.get("nonexistent", default_analysis) == default_analysis

    def test_analyses_get_by_index(self):
        """Test getting analysis by index."""
        analysis1 = Analysis(
            name="analysis1", likelihood="likelihood1", domains=["domain1"]
        )
        analysis2 = Analysis(
            name="analysis2", likelihood="likelihood2", domains=["domain2"]
        )
        analyses = Analyses([analysis1, analysis2])

        assert analyses[0] == analysis1
        assert analyses[1] == analysis2

    def test_analyses_iteration(self):
        """Test iteration over analyses."""
        analysis1 = Analysis(
            name="analysis1", likelihood="likelihood1", domains=["domain1"]
        )
        analysis2 = Analysis(
            name="analysis2", likelihood="likelihood2", domains=["domain2"]
        )
        analyses = Analyses([analysis1, analysis2])

        result = list(analyses)
        assert result == [analysis1, analysis2]

    def test_analyses_contains_operator(self):
        """Test 'in' operator for analyses."""
        analysis = Analysis(
            name="test_analysis", likelihood="test_likelihood", domains=["test_domain"]
        )
        analyses = Analyses([analysis])

        assert "test_analysis" in analyses
        assert "nonexistent_analysis" not in analyses

    def test_analyses_keyerror_on_missing_name(self):
        """Test KeyError when accessing non-existent analysis by name."""
        analyses = Analyses([])

        with pytest.raises(KeyError):
            _ = analyses["nonexistent"]

    def test_analyses_indexerror_on_missing_index(self):
        """Test IndexError when accessing non-existent analysis by index."""
        analyses = Analyses([])

        with pytest.raises(IndexError):
            _ = analyses[0]


class TestForeignKeyResolution:
    """Tests for FK validation and serialization in Analysis."""

    def test_analysis_accepts_string_from_json(self):
        """Test Analysis accepts string references from JSON."""
        analysis = Analysis.model_validate(
            {
                "name": "test_analysis",
                "likelihood": "test_likelihood",
                "domains": ["domain1", "domain2"],
            }
        )
        assert analysis.name == "test_analysis"
        assert analysis.likelihood == "test_likelihood"
        assert analysis.domains == ["domain1", "domain2"]

    def test_analysis_accepts_object_from_python(self):
        """Test Analysis accepts model instances from Python."""
        likelihood = Likelihood(
            name="test_likelihood", distributions=["dist1"], data=["data1"]
        )
        domain1 = Domain(name="domain1", type="constant", value="value1")
        domain2 = Domain(name="domain2", type="constant", value="value2")

        analysis = Analysis(
            name="test_analysis", likelihood=likelihood, domains=[domain1, domain2]
        )
        assert analysis.name == "test_analysis"
        assert analysis.likelihood is likelihood
        assert analysis.domains == [domain1, domain2]

    def test_analysis_rejects_dict_for_likelihood(self):
        """Test Analysis rejects dict for likelihood field."""
        with pytest.raises(TypeError, match="Embedded objects not allowed"):
            Analysis(
                name="test_analysis",
                likelihood={"name": "bad"},
                domains=["domain1"],
            )

    def test_analysis_rejects_dict_in_domains(self):
        """Test Analysis rejects dict in domains list."""
        with pytest.raises(TypeError, match="Embedded objects not allowed"):
            Analysis(
                name="test_analysis",
                likelihood="test_likelihood",
                domains=[{"name": "bad"}],
            )

    def test_analysis_serialization_to_strings(self):
        """Test Analysis serialization converts FK fields to strings."""
        likelihood = Likelihood(
            name="test_likelihood", distributions=["dist1"], data=["data1"]
        )
        domain1 = Domain(name="domain1", type="constant", value="value1")
        domain2 = Domain(name="domain2", type="constant", value="value2")

        analysis = Analysis(
            name="test_analysis", likelihood=likelihood, domains=[domain1, domain2]
        )

        dumped = analysis.model_dump()
        assert dumped["likelihood"] == "test_likelihood"
        assert dumped["domains"] == ["domain1", "domain2"]

    def test_analysis_json_schema_shows_strings(self):
        """Test Analysis JSON schema shows FK fields as strings."""
        schema = Analysis.model_json_schema()
        properties = schema["properties"]

        # likelihood should be type string
        assert properties["likelihood"]["type"] == "string"

        # domains should be array of strings
        assert properties["domains"]["type"] == "array"
        assert properties["domains"]["items"]["type"] == "string"

    def test_analysis_standalone_keeps_strings(self):
        """Test standalone Analysis keeps string references without workspace."""
        analysis = Analysis(
            name="test_analysis",
            likelihood="test_likelihood",
            domains=["domain1"],
        )
        # Strings stay as strings without workspace resolution
        assert analysis.likelihood == "test_likelihood"
        assert analysis.domains == ["domain1"]

    def test_analysis_serialization_with_string_likelihood(self):
        """Test Analysis serialization with string likelihood (branch #3)."""
        analysis = Analysis(
            name="test_analysis",
            likelihood="test_likelihood",
            domains=["domain1"],
        )

        dumped = analysis.model_dump()
        assert dumped["likelihood"] == "test_likelihood"


class TestWorkspaceFKResolution:
    """Integration tests for FK resolution in Workspace context."""

    def test_analysis_likelihood_resolved_to_object(self, datadir):
        """Test analysis likelihood is resolved to Likelihood object."""
        workspace_path = datadir / "simplemodel_uncorrelated-background_hs3.json"
        workspace = Workspace.load(workspace_path)

        assert workspace.analyses is not None
        for analysis in workspace.analyses:
            assert isinstance(analysis.likelihood, Likelihood)
            # Verify it's the actual likelihood from workspace
            assert (
                analysis.likelihood is workspace.likelihoods[analysis.likelihood.name]
            )

    def test_analysis_domains_resolved_to_objects(self, datadir):
        """Test analysis domains are resolved to Domain objects."""
        workspace_path = datadir / "simplemodel_uncorrelated-background_hs3.json"
        workspace = Workspace.load(workspace_path)

        assert workspace.analyses is not None
        for analysis in workspace.analyses:
            for domain in analysis.domains:
                assert isinstance(domain, Domain)
                # Verify it's the actual domain from workspace
                assert domain is workspace.domains[domain.name]

    def test_workspace_roundtrip_preserves_strings(self, datadir):
        """Test workspace roundtrip preserves string references in JSON."""
        workspace_path = datadir / "simplemodel_uncorrelated-background_hs3.json"
        workspace = Workspace.load(workspace_path)

        # Dump back to dict
        dumped = workspace.model_dump()

        # Reload from dict
        workspace2 = Workspace.model_validate(dumped)

        # Verify analyses are resolved again
        assert workspace2.analyses is not None
        for analysis in workspace2.analyses:
            assert isinstance(analysis.likelihood, Likelihood)
            for domain in analysis.domains:
                assert isinstance(domain, Domain)

    def test_analysis_with_preresolved_domains(self):
        """Test Analysis with preresolved Domain and Likelihood instances (branch #1)."""
        # Create Domain and Likelihood instances
        domain1 = ProductDomain(
            name="domain1", axes=[DomainCoordinateAxis(name="x", min=0.0, max=10.0)]
        )
        dist1 = GaussianDist(name="dist1", x="x", mean=0.0, sigma=1.0)
        datum1 = PointData(name="obs1", value=1.5)
        likelihood1 = Likelihood(
            name="test_likelihood", distributions=[dist1], data=[datum1]
        )

        # Build workspace programmatically with preresolved objects
        workspace = Workspace(
            metadata=Metadata(hs3_version="0.3"),
            distributions=Distributions([dist1]),
            data=Data([datum1]),
            likelihoods=Likelihoods([likelihood1]),
            domains=Domains([domain1]),
            analyses=Analyses(
                [
                    Analysis(
                        name="test_analysis",
                        likelihood=likelihood1,  # Already-resolved ref
                        domains=[domain1],  # Already-resolved ref
                    )
                ]
            ),
        )

        # Verify references remain resolved
        assert workspace.analyses is not None
        analysis = workspace.analyses[0]
        assert isinstance(analysis.likelihood, Likelihood)
        assert isinstance(analysis.domains[0], Domain)
        # The workspace holds its own copy of the likelihood it resolves
        assert analysis.likelihood is workspace.likelihoods["test_likelihood"]
        assert analysis.likelihood is not likelihood1
        assert analysis.domains[0] is domain1


class TestAnalysisDomain:
    """Analysis.domain joins the analysis's domains into one.

    The domains of one analysis are not meant to share parameters
    (https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/issues/180):
    a parameter repeated with an identical axis is listed once, and one
    repeated with a different axis is an error.
    """

    @staticmethod
    def analysis(*axes_per_domain: list[dict]) -> Analysis:
        """An analysis over one product domain per entry of ``axes_per_domain``."""
        return Analysis(
            name="A",
            likelihood="L",
            domains=[
                ProductDomain(name=f"d{i}", axes=axes)
                for i, axes in enumerate(axes_per_domain)
            ],
        )

    def test_single_domain_is_returned(self):
        analysis = self.analysis([{"name": "x", "min": 0.0, "max": 1.0}])
        assert analysis.domain() is analysis.domains[0]

    def test_disjoint_domains_are_joined(self):
        analysis = self.analysis(
            [{"name": "x", "min": 0.0, "max": 1.0}],
            [{"name": "y", "value": 2.0}, {"name": "c", "categories": ["SR"]}],
        )
        domain = analysis.domain()
        assert domain.name == "A_merged"
        assert domain.axis_names == ["x", "y", "c"]
        assert analysis.domain_conflict_errors() == []

    @pytest.mark.parametrize(
        "axis",
        [
            pytest.param({"name": "r", "min": 0.0, "max": 1.0}, id="continuous"),
            pytest.param({"name": "r", "value": 2.0}, id="fixed"),
            pytest.param({"name": "r", "categories": ["SR", "CR"]}, id="categorical"),
        ],
    )
    def test_identical_axis_is_listed_once(self, axis):
        analysis = self.analysis([axis], [{"name": "x", "min": 0.0}, axis])
        assert analysis.domain().axis_names == ["r", "x"]
        assert analysis.domain_conflict_errors() == []

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            pytest.param(
                {"name": "r", "min": 0.0, "max": 1.0},
                {"name": "r", "min": 0.0, "max": 2.0},
                id="range",
            ),
            pytest.param(
                {"name": "r", "min": 0.0, "max": 1.0},
                {"name": "r", "value": 0.5},
                id="type",
            ),
            pytest.param(
                {"name": "r", "value": 1.0}, {"name": "r", "value": 2.0}, id="fixed"
            ),
            pytest.param(
                {"name": "r", "categories": ["SR", "CR"]},
                {"name": "r", "categories": ["SR"]},
                id="categories",
            ),
        ],
    )
    def test_different_axis_is_an_error(self, first, second):
        analysis = self.analysis([first], [second])
        message = (
            "analyses['A']: domains 'd0' and 'd1' give parameter 'r' "
            "different axes; the domains of an analysis may share a "
            "parameter only with an identical axis"
        )
        assert analysis.domain_conflict_errors() == [message]
        with pytest.raises(ValueError, match=re.escape(message)):
            analysis.domain()

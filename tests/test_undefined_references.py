"""A model rejects references to names the document never defines (issue #609).

A name that a function or distribution of the model refers to, and that no
function, distribution or modifier defines, is a parameter.  When the model
is built, it must be set by the parameter point the model is built with, be
an axis of the model's domain, or be an observable (a data axis, or a variate
of a distribution); otherwise it is a misspelt or missing reference, which
would silently become a free parameter of unknown range.  The check looks at
what the model uses only, so the workspace still loads.
"""

from __future__ import annotations

import re

import pytest
from test_named_errors import GAUSSIAN, histfactory, reference_spec

from pyhs3 import Model, Workspace
from pyhs3.distributions import Distributions, GaussianDist
from pyhs3.exceptions import AnalysisParameterError, WorkspaceValidationError
from pyhs3.functions import Functions
from pyhs3.parameter_context import ParameterContext
from pyhs3.parameter_points import ParameterPoint, ParameterSet


def undefined(name: str) -> str:
    """The end of the message for a reference to ``name`` that nothing defines."""
    return f"references '{name}', which no parameter point or domain defines"


GAUSSIAN_SIGMA = re.escape(f"distributions['g'] (gaussian_dist).sigma {undefined('t')}")


class TestUndefinedReferenceIsRejectedWhenTheModelIsBuilt:
    """Every way of building a model rejects a name that nothing defines."""

    @pytest.fixture
    def workspace(self) -> Workspace:
        """A workspace whose Gaussian takes its width from the undefined name ``t``."""
        return Workspace(**reference_spec(distributions=[{**GAUSSIAN, "sigma": "t"}]))

    def test_the_workspace_loads(self, workspace):
        assert workspace.distributions["g"].sigma == "t"

    def test_analysis_target(self, workspace):
        with pytest.raises(WorkspaceValidationError, match=GAUSSIAN_SIGMA) as excinfo:
            workspace.model("A", progress=False)
        # Reported as an undefined reference, not as a violation of HS3
        # section 2.7, which would not say which object refers to the name.
        assert not isinstance(excinfo.value, AnalysisParameterError)

    def test_likelihood_target(self, workspace):
        with pytest.raises(WorkspaceValidationError, match=GAUSSIAN_SIGMA):
            workspace.model(likelihood="L", progress=False)

    def test_domain_target(self, workspace):
        with pytest.raises(WorkspaceValidationError, match=GAUSSIAN_SIGMA):
            workspace.model(domain="d", progress=False)

    def test_model_built_directly(self):
        context = ParameterContext(
            parameter_set=ParameterSet(
                name="init", parameters=[ParameterPoint(name="m", value=0.0)]
            )
        )
        with pytest.raises(WorkspaceValidationError, match=GAUSSIAN_SIGMA):
            Model(
                context=context,
                distributions=Distributions(
                    [GaussianDist(name="g", x="x", mean="m", sigma="t")]
                ),
                functions=Functions(),
                progress=False,
            )


class TestUndefinedReferenceNamesTheField:
    """The error names the object and the field referring to the undefined name."""

    def test_element_of_a_function_field(self):
        spec = reference_spec(
            distributions=[{**GAUSSIAN, "mean": "f"}],
            functions=[{"name": "f", "type": "sum", "summands": ["m", "nosuch"]}],
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(f"functions['f'] (sum).summands[1] {undefined('nosuch')}"),
        ):
            Workspace(**spec).model(likelihood="L", progress=False)

    def test_modifier_parameter(self):
        modifier = {"name": "mu", "type": "normfactor", "parameters": ["nosuch"]}
        spec = reference_spec(distributions=[GAUSSIAN, histfactory(modifier)])
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "distributions['h'] (histfactory_dist) > samples['s1'] > "
                f"modifiers['mu'] (normfactor).parameters[0] {undefined('nosuch')}"
            ),
        ):
            Workspace(**spec).model(domain="d", progress=False)

    def test_custom_modifier_function(self):
        modifier = {"name": "nosuch", "type": "custom"}
        spec = reference_spec(distributions=[GAUSSIAN, histfactory(modifier)])
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "distributions['h'] (histfactory_dist) > samples['s1'] > "
                f"modifiers['nosuch'] (custom).name {undefined('nosuch')}"
            ),
        ):
            Workspace(**spec).model(domain="d", progress=False)

    def test_every_undefined_reference_is_listed(self):
        spec = reference_spec(
            distributions=[{**GAUSSIAN, "mean": "nosuch1", "sigma": "nosuch2"}]
        )
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace(**spec).model(likelihood="L", progress=False)
        assert f".mean {undefined('nosuch1')}" in str(excinfo.value)
        assert f".sigma {undefined('nosuch2')}" in str(excinfo.value)


class TestOnlyWhatTheModelUsesIsChecked:
    """The check uses the model's parameter point, domain and likelihood only."""

    def test_distribution_outside_the_likelihood(self):
        spec = reference_spec(
            distributions=[GAUSSIAN, {**GAUSSIAN, "name": "other", "sigma": "t"}]
        )
        model = Workspace(**spec).model(likelihood="L", progress=False)
        assert "t" not in model.parameters

    def test_name_set_only_by_a_parameter_point_not_used(self):
        spec = reference_spec(distributions=[{**GAUSSIAN, "sigma": "t"}])
        spec["parameter_points"].append(
            {
                "name": "other",
                "parameters": [
                    *spec["parameter_points"][0]["parameters"],
                    {"name": "t", "value": 1.0},
                ],
            }
        )
        ws = Workspace(**spec)
        with pytest.raises(WorkspaceValidationError, match=GAUSSIAN_SIGMA):
            ws.model(likelihood="L", parameter_set="init", progress=False)
        model = ws.model(likelihood="L", parameter_set="other", progress=False)
        assert "t" in model.parameters

    def test_name_on_an_axis_of_a_domain_not_used(self):
        spec = reference_spec(distributions=[{**GAUSSIAN, "sigma": "t"}])
        spec["domains"].append(
            {
                "name": "other",
                "type": "product_domain",
                "axes": [{"name": "t", "min": 0.1, "max": 2.0}],
            }
        )
        ws = Workspace(**spec)
        with pytest.raises(WorkspaceValidationError, match=GAUSSIAN_SIGMA):
            ws.model(likelihood="L", domain="d", progress=False)
        model = ws.model(likelihood="L", domain="other", progress=False)
        assert "t" in model.parameters


class TestDefinedNamesBuild:
    """A name defined by exactly one of the things that define names still builds."""

    def test_name_on_a_domain_axis_only(self):
        spec = reference_spec(distributions=[{**GAUSSIAN, "sigma": "t"}])
        spec["domains"][0]["axes"].append({"name": "t", "min": 0.1, "max": 2.0})
        model = Workspace(**spec).model(likelihood="L", progress=False)
        assert "t" in model.parameters

    def test_name_in_a_parameter_point_only(self):
        spec = reference_spec(distributions=[{**GAUSSIAN, "sigma": "t"}])
        spec["parameter_points"][0]["parameters"].append({"name": "t", "value": 1.0})
        model = Workspace(**spec).model(likelihood="L", progress=False)
        assert "t" in model.parameters

    def test_name_const_in_the_analysis_init_only(self):
        spec = reference_spec(distributions=[{**GAUSSIAN, "sigma": "t"}])
        spec["parameter_points"][0]["parameters"].append(
            {"name": "t", "value": 1.0, "const": True}
        )
        model = Workspace(**spec).model("A", progress=False)
        assert "t" not in model.free_params

    def test_name_on_a_data_axis_only(self):
        spec = reference_spec(
            distributions=[{**GAUSSIAN, "x": "y"}],
            data=[
                {
                    "name": "obs",
                    "type": "unbinned",
                    "axes": [{"name": "y", "min": -5.0, "max": 5.0}],
                    "entries": [[0.5]],
                }
            ],
        )
        model = Workspace(**spec).model(likelihood="L", progress=False)
        assert "y" in model.parameters

    def test_name_a_variate_only(self):
        """A variate with no data axis, such as that of a distribution no data set is paired with."""
        spec = reference_spec(distributions=[{**GAUSSIAN, "x": "y"}])
        model = Workspace(**spec).model(domain="d", progress=False)
        assert "y" in model.parameters

    def test_numbers_and_components_are_not_parameters(self):
        spec = reference_spec(
            distributions=[{**GAUSSIAN, "mean": "f", "sigma": 1.0}],
            functions=[{"name": "f", "type": "sum", "summands": ["m", 2.0]}],
        )
        model = Workspace(**spec).model(likelihood="L", progress=False)
        assert "f" in model.functions

"""Errors raised while loading a workspace name the object they come from (issue #526)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from pydantic import ValidationError

from pyhs3 import Workspace
from pyhs3.distributions import Distributions, GaussianDist
from pyhs3.exceptions import WorkspaceValidationError, object_label, object_path
from pyhs3.model.generate import poisson_toys

METADATA = {"hs3_version": "0.3"}
GAUSSIAN = {"name": "g", "type": "gaussian_dist", "x": "x", "mean": "m", "sigma": "s"}


def histfactory(modifier: dict, sample_name: str | None = "s1") -> dict:
    """A one-bin histfactory_dist named ``h`` whose single sample holds ``modifier``."""
    sample = {"data": {"contents": [1.0]}, "modifiers": [modifier]}
    if sample_name is not None:
        sample["name"] = sample_name
    return {
        "name": "h",
        "type": "histfactory_dist",
        "axes": [{"name": "obs", "min": 0.0, "max": 1.0, "nbins": 1}],
        "samples": [sample],
    }


def messages(exc: ValidationError) -> list[str]:
    """The message of each error of ``exc``."""
    return [error["msg"] for error in exc.errors()]


class TestObjectLabel:
    """The label of one object of a collection."""

    def test_named_with_type(self):
        assert (
            object_label("distributions", "g", "gaussian_dist")
            == "distributions['g'] (gaussian_dist)"
        )

    def test_named_without_type(self):
        assert object_label("likelihoods", "L") == "likelihoods['L']"

    def test_unnamed_falls_back_to_index(self):
        assert (
            object_label("modifiers", None, "normfactor", index=2)
            == "modifiers[2] (normfactor)"
        )

    def test_unnamed_shows_its_parameters(self):
        """An unnamed modifier is easier to find by the parameters it names."""
        assert (
            object_label(
                "modifiers", None, "staterror", index=0, parameters=["g0", "g1"]
            )
            == "modifiers[0] (staterror on 'g0', 'g1')"
        )

    def test_named_does_not_show_its_parameters(self):
        assert (
            object_label("modifiers", "mu", "normfactor", index=0, parameters=["mu"])
            == "modifiers['mu'] (normfactor)"
        )


class TestObjectPath:
    """A location the document cannot follow is shown as pydantic gives it."""

    def test_position_in_a_value_that_is_no_list(self):
        assert object_path(("misc", 0), {"misc": 5}) == "misc[0]"

    def test_position_past_the_end_of_a_list(self):
        assert object_path(("distributions", 3), {"distributions": []}) == (
            "distributions[3]"
        )


class TestPydanticErrorsNameTheObject:
    """Errors pydantic raises name each object on the path by collection, name and type."""

    def test_unknown_key_on_a_distribution(self):
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[{**GAUSSIAN, "width": 1}])
        assert messages(excinfo.value) == [
            "distributions['g'] (gaussian_dist): unknown key 'width'"
        ]
        # The location stays pydantic's, for callers that read it.
        assert excinfo.value.errors()[0]["loc"] == ("distributions", 0, "width")
        assert excinfo.value.errors()[0]["type"] == "extra_forbidden"

    def test_unknown_key_on_a_modifier_keeps_the_nested_path(self):
        modifier = {"name": "mu", "type": "normfactor", "parameters": ["mu"], "foo": 1}
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[histfactory(modifier)])
        assert messages(excinfo.value) == [
            (
                "distributions['h'] (histfactory_dist) > samples['s1'] > "
                "modifiers['mu'] (normfactor): unknown key 'foo'"
            )
        ]

    def test_unnamed_entries_are_named_by_index(self):
        modifier = {"type": "normfactor", "parameters": ["mu"], "foo": 1}
        with pytest.raises(ValidationError) as excinfo:
            Workspace(
                metadata=METADATA,
                distributions=[histfactory(modifier, sample_name=None)],
            )
        assert messages(excinfo.value) == [
            (
                "distributions['h'] (histfactory_dist) > samples[0] > "
                "modifiers[0] (normfactor on 'mu'): unknown key 'foo'"
            )
        ]

    def test_unknown_modifier_type_lists_the_types(self):
        modifier = {"name": "mu", "type": "nope", "parameters": ["mu"]}
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[histfactory(modifier)])
        (message,) = messages(excinfo.value)
        assert message.startswith(
            "distributions['h'] (histfactory_dist) > samples['s1'] > "
            "modifiers['mu'] (nope): Unknown modifier type 'nope'"
        )
        assert "'normfactor'" in message
        assert "'staterror'" in message

    def test_nested_type_error_keeps_its_own_message(self):
        """The distributions' message for an unknown type is not given to a modifier's."""
        modifier = {"name": "mu", "type": "nope", "parameters": ["mu"]}
        with pytest.raises(ValidationError) as excinfo:
            Distributions.model_validate([histfactory(modifier)])
        (message,) = messages(excinfo.value)
        assert message.startswith(
            "Unknown modifier type 'nope' does not match any of the expected "
            "modifier types: 'normfactor'"
        )

    def test_analysis_check_is_not_prefixed_twice(self):
        spec = reference_spec(
            analyses=[{"name": "A", "likelihood": "L", "domains": [], "init": "init"}]
        )
        with pytest.raises(ValidationError) as excinfo:
            Workspace(**spec)
        assert messages(excinfo.value) == [
            "analyses['A']: must have at least one domain"
        ]

    def test_likelihood_check_is_not_prefixed_twice(self):
        spec = reference_spec(
            likelihoods=[{"name": "L", "distributions": ["g"], "data": []}]
        )
        with pytest.raises(ValidationError) as excinfo:
            Workspace(**spec)
        (message,) = messages(excinfo.value)
        assert message.startswith(
            "likelihoods['L']: distributions and data must have the same length"
        )

    def test_missing_required_key(self):
        gaussian = {k: v for k, v in GAUSSIAN.items() if k != "sigma"}
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[gaussian])
        assert messages(excinfo.value) == [
            "distributions['g'] (gaussian_dist): missing required key 'sigma'"
        ]

    def test_missing_required_key_of_the_workspace(self):
        with pytest.raises(ValidationError) as excinfo:
            Workspace()
        assert messages(excinfo.value) == ["missing required key 'metadata'"]

    def test_unknown_type(self):
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[{**GAUSSIAN, "type": "nope"}])
        (message,) = messages(excinfo.value)
        assert message.startswith(
            "distributions['g'] (nope): Unknown distribution type 'nope' "
            "does not match any of the expected distributions: 'gaussian_dist'"
        )

    def test_value_error_of_a_field(self):
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata={"hs3_version": "0.2"})
        (message,) = messages(excinfo.value)
        assert message.startswith(
            "metadata.hs3_version: pyhs3 reads HS3 v0.3; this document declares"
        )

    def test_wrong_value_type_drops_union_branches(self):
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[{**GAUSSIAN, "sigma": [1]}])
        assert set(messages(excinfo.value)) == {
            "distributions['g'] (gaussian_dist).sigma: Input should be a valid string",
            "distributions['g'] (gaussian_dist).sigma: Input should be a valid number",
            "distributions['g'] (gaussian_dist).sigma: Input should be a valid integer",
        }

    def test_index_into_a_list_of_values(self):
        dist = histfactory({"name": "mu", "type": "normfactor", "parameters": ["mu"]})
        dist["samples"][0]["data"]["contents"] = ["a"]
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[dist])
        assert messages(excinfo.value) == [
            (
                "distributions['h'] (histfactory_dist) > samples['s1'].data.contents[0]: "
                "Input should be a valid number, unable to parse string as a number"
            )
        ]

    def test_type_newer_than_the_document(self, monkeypatch):
        # Every type pyhs3 reads came with HS3 0.3, so a raised hs3_since
        # stands in for a later type.
        monkeypatch.setattr(GaussianDist, "hs3_since", "0.4")
        with pytest.raises(ValidationError) as excinfo:
            Workspace(metadata=METADATA, distributions=[GAUSSIAN])
        assert messages(excinfo.value) == [
            (
                "distributions['g'] (gaussian_dist): gaussian_dist was added in HS3 "
                "0.4; this document declares 0.3"
            )
        ]

    def test_duplicate_names(self):
        with pytest.raises(ValidationError) as excinfo:
            Workspace(
                metadata=METADATA,
                distributions=[
                    GAUSSIAN,
                    GAUSSIAN,
                    {**GAUSSIAN, "name": "k"},
                    {**GAUSSIAN, "name": "k"},
                ],
            )
        assert messages(excinfo.value) == [
            (
                "distributions['g'], distributions['k']: duplicate name; names must "
                "be unique within a collection"
            )
        ]
        assert excinfo.value.errors()[0]["type"] == "duplicate_name"

    def test_duplicate_names_outside_a_workspace_keep_the_collection_message(self):
        with pytest.raises(
            ValidationError,
            match=re.escape("Distributions contains duplicate item name(s): 'g'."),
        ):
            Distributions([GAUSSIAN, GAUSSIAN])

    def test_list_mixing_validated_objects_and_mappings(self):
        gaussian = GaussianDist(name="f", x="x", mean="m", sigma="s")
        with pytest.raises(ValidationError) as excinfo:
            Workspace(
                metadata=METADATA, distributions=[gaussian, {**GAUSSIAN, "width": 1}]
            )
        assert messages(excinfo.value) == [
            "distributions['g'] (gaussian_dist): unknown key 'width'"
        ]

    def test_model_validate_json(self):
        spec = {"metadata": METADATA, "distributions": [{**GAUSSIAN, "width": 1}]}
        with pytest.raises(ValidationError) as excinfo:
            Workspace.model_validate_json(json.dumps(spec))
        assert messages(excinfo.value) == [
            "distributions['g'] (gaussian_dist): unknown key 'width'"
        ]

    def test_load_lists_the_named_messages(self, tmp_path):
        path = tmp_path / "ws.json"
        path.write_text(
            json.dumps(
                {"metadata": METADATA, "distributions": [{**GAUSSIAN, "width": 1}]}
            )
        )
        with pytest.raises(WorkspaceValidationError) as excinfo:
            Workspace.load(path)
        assert "  1. distributions['g'] (gaussian_dist): unknown key 'width'\n" in str(
            excinfo.value
        )


def reference_spec(**overrides: object) -> dict:
    """A document with a Gaussian ``g``, a likelihood ``L`` and an analysis ``A``."""
    spec: dict = {
        "metadata": METADATA,
        "distributions": [GAUSSIAN],
        "data": [{"name": "obs", "type": "point", "value": 1.0}],
        "likelihoods": [{"name": "L", "distributions": ["g"], "data": ["obs"]}],
        "domains": [
            {
                "name": "d",
                "type": "product_domain",
                "axes": [
                    {"name": "x", "min": -5.0, "max": 5.0},
                    {"name": "m", "min": -5.0, "max": 5.0},
                    {"name": "s", "min": 0.1, "max": 5.0},
                ],
            }
        ],
        "parameter_points": [
            {
                "name": "init",
                "parameters": [
                    {"name": "x", "value": 0.0},
                    {"name": "m", "value": 0.0},
                    {"name": "s", "value": 1.0},
                ],
            }
        ],
        "analyses": [
            {"name": "A", "likelihood": "L", "domains": ["d"], "init": "init"}
        ],
    }
    spec.update(overrides)
    return spec


class TestReferenceChecksNameTheObject:
    """The checks a workspace runs after pydantic name objects the same way."""

    def test_likelihood_references_unknown_distribution(self):
        spec = reference_spec(
            likelihoods=[{"name": "L", "distributions": ["nope"], "data": ["obs"]}]
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape("likelihoods['L']: references unknown distribution 'nope'"),
        ):
            Workspace(**spec)

    def test_analysis_references_unknown_likelihood(self):
        spec = reference_spec(
            analyses=[{"name": "A", "likelihood": "nope", "domains": ["d"]}]
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape("analyses['A']: references unknown likelihood 'nope'"),
        ):
            Workspace(**spec)

    def test_combined_dist_references_unknown_distribution(self):
        combined = {
            "name": "c",
            "type": "combined_dist",
            "columns": [],
            "components": [{"key": [], "dist": "nope"}],
        }
        spec = reference_spec(distributions=[GAUSSIAN, combined])
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "distributions['c'] (combined_dist): references unknown distribution 'nope'"
            ),
        ):
            Workspace(**spec)

    def test_global_namespace_clash(self):
        spec = reference_spec(
            functions=[{"name": "g", "type": "sum", "summands": ["m"]}]
        )
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "'g' is defined 2 times: as distributions['g'] (gaussian_dist) "
                "and as functions['g'] (sum)"
            ),
        ):
            Workspace(**spec)

    def test_modifier_names_unknown_constraint(self):
        modifier = {
            "name": "alpha",
            "type": "normsys",
            "parameters": ["alpha"],
            "constraints": ["nope"],
            "interpolation": {"type": "mult", "in": "exp", "out": None},
            "data": {"hi": 1.1, "lo": 0.9},
        }
        spec = reference_spec(distributions=[GAUSSIAN, histfactory(modifier)])
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "distributions['h'] (histfactory_dist) > samples['s1'] > "
                "modifiers['alpha'] (normsys): names unknown constraint "
                "distribution 'nope'"
            ),
        ):
            Workspace(**spec)

    def test_model_of_analysis_with_unknown_init(self):
        ws = Workspace(**reference_spec())
        ws.analyses["A"].init = "nope"
        with pytest.raises(
            ValueError,
            match=re.escape("analyses['A']: references unknown parameter set 'nope'"),
        ):
            ws.model("A")

    def test_model_of_analysis_with_missing_initial_value(self):
        spec = reference_spec()
        spec["parameter_points"][0]["parameters"].pop()
        ws = Workspace(**spec)
        with pytest.raises(
            WorkspaceValidationError,
            match=re.escape(
                "analyses['A']: 1 free parameter(s) with no starting value"
            ),
        ):
            ws.model("A")


class TestModelBuildingErrorsNameTheObject:
    """Errors found while a model is built name the objects they are about."""

    @staticmethod
    def log_prob_error(spec: dict, error: type[Exception]) -> str:
        """The message of the ``error`` that building the log-probability of analysis ``A`` raises."""
        model = Workspace(**spec).model("A", progress=False)
        with pytest.raises(error) as excinfo:
            _ = model.log_prob
        return str(excinfo.value)

    def test_pure_model(self):
        spec = reference_spec(
            likelihoods=[{"name": "L", "distributions": ["g"], "data": None}]
        )
        assert self.log_prob_error(spec, RuntimeError).startswith(
            "likelihoods['L']: is a pure model"
        )

    def test_point_data_without_axes(self):
        assert self.log_prob_error(reference_spec(), ValueError).startswith(
            "distributions['g'] (gaussian_dist) in likelihoods['L']: is paired "
            "with point data 'obs'"
        )

    def test_in_line_value(self):
        spec = reference_spec(
            likelihoods=[{"name": "L", "distributions": ["g"], "data": [1.0]}]
        )
        assert self.log_prob_error(spec, ValueError).startswith(
            "distributions['g'] (gaussian_dist) in likelihoods['L']: is paired "
            "with the in-line value 1.0"
        )

    def test_binned_data(self):
        binned = {
            "name": "obs",
            "type": "binned",
            "axes": [{"name": "x", "min": -5.0, "max": 5.0, "nbins": 1}],
            "contents": [1.0],
        }
        assert self.log_prob_error(
            reference_spec(data=[binned]), ValueError
        ).startswith(
            "distributions['g'] (gaussian_dist) in likelihoods['L']: is paired "
            "with binned data 'obs'"
        )

    def test_density_on_no_axis_of_its_data(self):
        unbinned = {
            "name": "obs",
            "type": "unbinned",
            "axes": [{"name": "y", "min": -5.0, "max": 5.0}],
            "entries": [[0.5]],
        }
        assert self.log_prob_error(
            reference_spec(data=[unbinned]), ValueError
        ).startswith(
            "distributions['g'] (gaussian_dist) in likelihoods['L']: depends on "
            "no axis of its data 'obs'"
        )

    def test_negative_expected_bin_count(self):
        with pytest.raises(
            ValueError,
            match=re.escape("distributions['h']: has expected bin counts [-1.]"),
        ):
            poisson_toys({"h": np.array([-1.0])}, 1, np.random.default_rng(0))

    def test_domain_with_duplicate_axes(self):
        spec = reference_spec()
        spec["domains"][0]["axes"].append({"name": "x", "min": 0.0, "max": 1.0})
        with pytest.raises(ValidationError) as excinfo:
            Workspace(**spec)
        assert messages(excinfo.value) == [
            "domains['d'] (product_domain): contains duplicate axis names: {'x'}"
        ]

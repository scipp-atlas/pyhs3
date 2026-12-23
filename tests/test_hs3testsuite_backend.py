from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from scipy import stats

from pyhs3.model import Model

sys.path.insert(0, str(Path(__file__).parent))

import hs3testsuite_pyhs3_backend as backend


@dataclass
class _Named:
    name: str


class _Collection(list[_Named]):
    def get(self, name: str) -> _Named | None:
        return next((item for item in self if item.name == name), None)


def _workspace_stub() -> Any:
    return SimpleNamespace(
        distributions=_Collection([_Named("model"), _Named("extra_pdf")]),
        functions=_Collection([_Named("mean")]),
        data=_Collection([_Named("observed")]),
    )


def test_structure_lists_pdfs_functions_and_data() -> None:
    assert backend.PyHS3Backend.structure(_workspace_stub()) == {
        "pdfs": ["extra_pdf", "model"],
        "functions": ["mean"],
        "data": ["observed"],
    }


def test_workspace_import_failure_has_stable_stage_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_load(*_args: object, **_kwargs: object) -> None:
        msg = "invalid workspace"
        raise ValueError(msg)

    monkeypatch.setattr(backend.Workspace, "load", fail_load)

    with pytest.raises(backend.BackendFailure, match="invalid workspace") as exc_info:
        backend.PyHS3Backend().load_workspace(Path("invalid.json"))

    assert exc_info.value.stage == "workspace_import"
    assert str(exc_info.value).startswith(
        "pyhs3_failure_stage=workspace_import: invalid workspace"
    )
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_evaluation_failure_has_stable_stage_marker() -> None:
    with pytest.raises(
        backend.BackendFailure, match="distribution 'absent' not found"
    ) as exc_info:
        backend.PyHS3Backend().run_twice_delta_nll_scan(
            _workspace_stub(),
            {"target": {"pdf": "absent", "data": "observed"}},
            Path("unused.json"),
        )

    assert exc_info.value.stage == "evaluation"
    assert str(exc_info.value).startswith(
        "pyhs3_failure_stage=evaluation: distribution 'absent' not found"
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([1.0, 2.0], "expected exactly one scalar"),
        (np.nan, "non-finite value"),
        ("not numeric", "did not return a numeric value"),
    ],
)
def test_as_scalar_rejects_invalid_evaluator_output(
    value: object, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        backend._as_scalar(value)


def test_base_values_apply_reference_data_and_literal_precedence() -> None:
    model = cast(
        Model,
        SimpleNamespace(
            free_params={"mu": 1.0, "x": 999.0},
            data={"x": np.asarray([0.5, 1.5])},
        ),
    )
    inputs = [
        SimpleNamespace(name="mu"),
        SimpleNamespace(name="x"),
        SimpleNamespace(name="3.5"),
    ]

    values = backend.PyHS3Backend._base_values(
        model,
        {"reference_point": {"mu": 2.0, "x": 0.0}},
        inputs,
    )

    assert values["mu"] == 2.0
    np.testing.assert_array_equal(values["x"], [0.5, 1.5])
    assert values["3.5"] == 3.5


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([[1.0], [2.0, 3.0]], "entry 1 has 2 values; expected 1"),
        ([1.0, 2.0], "must be a sequence of numbers"),
        ("1.0", "must be a sequence of points"),
    ],
)
def test_point_sequence_rejects_malformed_scan_points(
    value: object, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        backend._point_sequence(value, 1, "scan points")


# A Gaussian on x in [-10, 10] with three unbinned entries, in the shape of the
# suite's rf101_basics fixture.
_ENTRIES = [-1.9957836239477250, -1.5476936135248645, 2.3229466140450312]


def _gaussian_document(*, with_likelihood: bool) -> dict[str, Any]:
    document: dict[str, Any] = {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "gauss",
                "type": "gaussian_dist",
                "x": "x",
                "mean": "mean",
                "sigma": "sigma",
            }
        ],
        "data": [
            {
                "name": "gaussData",
                "type": "unbinned",
                "axes": [{"name": "x", "min": -10.0, "max": 10.0}],
                "entries": [[value] for value in _ENTRIES],
            }
        ],
        "domains": [
            {
                "name": "default_domain",
                "type": "product_domain",
                "axes": [
                    {"name": "mean", "min": -10.0, "max": 10.0},
                    {"name": "sigma", "min": 0.1, "max": 10.0},
                    {"name": "x", "min": -10.0, "max": 10.0},
                ],
            }
        ],
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": [
                    {"name": "mean", "value": 1.0},
                    {"name": "sigma", "value": 3.0},
                    {"name": "x", "value": 0.0},
                ],
            }
        ],
    }
    if with_likelihood:
        document["likelihoods"] = [
            {
                "name": "gaussLikelihood",
                "distributions": ["gauss"],
                "data": ["gaussData"],
            }
        ]
    return document


def _twice_nll(mean: float, sigma: float) -> float:
    # The Gaussian is normalized over the data axis x in [-10, 10].
    lower, upper = (-10.0 - mean) / sigma, (10.0 - mean) / sigma
    logpdf = stats.truncnorm.logpdf(_ENTRIES, lower, upper, loc=mean, scale=sigma)
    return float(-2.0 * np.sum(logpdf))


@pytest.fixture
def gaussian_path(tmp_path: Path) -> Path:
    path = tmp_path / "hs3.json"
    path.write_text(json.dumps(_gaussian_document(with_likelihood=False)))
    return path


def test_twice_delta_nll_scan_on_pdf_data_pair(gaussian_path: Path) -> None:
    adapter = backend.PyHS3Backend()
    workspace = adapter.load_workspace(gaussian_path)
    original = gaussian_path.read_bytes()
    points = [[-1.0], [1.0], [3.0]]

    actual = adapter.run_twice_delta_nll_scan(
        workspace,
        {
            "target": {"pdf": "gauss", "data": "gaussData"},
            "reference_point": {"mean": 1.0, "sigma": 3.0, "x": 0.0},
            "scan_parameters": ["mean"],
            "scan_points": points,
        },
        gaussian_path,
    )

    expected = [_twice_nll(mean, 3.0) - _twice_nll(1.0, 3.0) for [mean] in points]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)
    # The adapter reads the fixture and never rewrites it.
    assert gaussian_path.read_bytes() == original


def test_twice_delta_nll_scan_varies_several_parameters(gaussian_path: Path) -> None:
    adapter = backend.PyHS3Backend()
    workspace = adapter.load_workspace(gaussian_path)
    points = [[0.0, 2.0], [1.0, 3.0], [2.0, 4.0]]

    actual = adapter.run_twice_delta_nll_scan(
        workspace,
        {
            "target": {"pdf": "gauss", "data": "gaussData"},
            "reference_point": {"mean": 1.0, "sigma": 3.0, "x": 0.0},
            "scan_parameters": ["mean", "sigma"],
            "scan_points": points,
        },
        gaussian_path,
    )

    expected = [
        _twice_nll(mean, sigma) - _twice_nll(1.0, 3.0) for mean, sigma in points
    ]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)


def test_twice_delta_nll_scan_on_named_likelihood(tmp_path: Path) -> None:
    path = tmp_path / "hs3.json"
    path.write_text(json.dumps(_gaussian_document(with_likelihood=True)))
    adapter = backend.PyHS3Backend()
    workspace = adapter.load_workspace(path)
    points = [[-1.0], [3.0]]

    actual = adapter.run_twice_delta_nll_scan(
        workspace,
        {
            "target": {"likelihood": "gaussLikelihood"},
            "reference_point": {"mean": 1.0, "sigma": 3.0, "x": 0.0},
            "scan_parameters": ["mean"],
            "scan_points": points,
        },
        path,
    )

    expected = [_twice_nll(mean, 3.0) - _twice_nll(1.0, 3.0) for [mean] in points]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)


def test_scan_parameter_missing_from_reference_point_fails(
    gaussian_path: Path,
) -> None:
    adapter = backend.PyHS3Backend()
    workspace = adapter.load_workspace(gaussian_path)

    with pytest.raises(
        backend.BackendFailure,
        match=r"reference point does not define scan parameters \['sigma'\]",
    ):
        adapter.run_twice_delta_nll_scan(
            workspace,
            {
                "target": {"pdf": "gauss", "data": "gaussData"},
                "reference_point": {"mean": 1.0, "x": 0.0},
                "scan_parameters": ["sigma"],
                "scan_points": [[2.0]],
            },
            gaussian_path,
        )


@pytest.fixture
def const_sigma_path(tmp_path: Path) -> Path:
    document = _gaussian_document(with_likelihood=False)
    document["parameter_points"][0]["parameters"][1]["const"] = True
    path = tmp_path / "hs3.json"
    path.write_text(json.dumps(document))
    return path


def test_scan_parameter_that_is_not_a_graph_input_fails(
    const_sigma_path: Path,
) -> None:
    adapter = backend.PyHS3Backend()
    workspace = adapter.load_workspace(const_sigma_path)

    # sigma is const, so it is baked into the graph and a scan over it would
    # evaluate the baked value at every point.
    with pytest.raises(
        backend.BackendFailure,
        match=r"scan parameters are not free inputs of the model: \['sigma'\]",
    ):
        adapter.run_twice_delta_nll_scan(
            workspace,
            {
                "target": {"pdf": "gauss", "data": "gaussData"},
                "reference_point": {"mean": 1.0, "sigma": 3.0, "x": 0.0},
                "scan_parameters": ["sigma"],
                "scan_points": [[2.0]],
            },
            const_sigma_path,
        )


def test_reference_point_differing_from_const_value_fails(
    const_sigma_path: Path,
) -> None:
    adapter = backend.PyHS3Backend()
    workspace = adapter.load_workspace(const_sigma_path)

    with pytest.raises(
        backend.BackendFailure,
        match=r"reference point overrides const parameters \['sigma'\]",
    ):
        adapter.run_twice_delta_nll_scan(
            workspace,
            {
                "target": {"pdf": "gauss", "data": "gaussData"},
                "reference_point": {"mean": 1.0, "sigma": 2.0, "x": 0.0},
                "scan_parameters": ["mean"],
                "scan_points": [[2.0]],
            },
            const_sigma_path,
        )


def test_reference_point_matching_const_value_scans(const_sigma_path: Path) -> None:
    adapter = backend.PyHS3Backend()
    workspace = adapter.load_workspace(const_sigma_path)
    points = [[-1.0], [3.0]]

    actual = adapter.run_twice_delta_nll_scan(
        workspace,
        {
            "target": {"pdf": "gauss", "data": "gaussData"},
            "reference_point": {"mean": 1.0, "sigma": 3.0, "x": 0.0},
            "scan_parameters": ["mean"],
            "scan_points": points,
        },
        const_sigma_path,
    )

    expected = [_twice_nll(mean, 3.0) - _twice_nll(1.0, 3.0) for [mean] in points]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)

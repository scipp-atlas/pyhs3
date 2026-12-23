from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))

import hs3testsuite_pyhs3_backend as backend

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


_PAIR = {"pdf": "gauss", "data": "gaussData"}
_REFERENCE = {"mean": 1.0, "sigma": 3.0, "x": 0.0}


def _write(tmp_path: Path, *, with_likelihood: bool, const_sigma: bool) -> Path:
    document = _gaussian_document(with_likelihood=with_likelihood)
    document["parameter_points"][0]["parameters"][1]["const"] = const_sigma
    path = tmp_path / "hs3.json"
    path.write_text(json.dumps(document))
    return path


def _scan(path: Path, check: dict[str, Any]) -> list[float]:
    adapter = backend.PyHS3Backend()
    return adapter.run_twice_delta_nll_scan(adapter.load_workspace(path), check, path)


@pytest.mark.parametrize(
    ("target", "const_sigma", "scan_parameters", "points"),
    [
        pytest.param(
            _PAIR, False, ["mean"], [[-1.0], [1.0], [3.0]], id="pdf-data-pair"
        ),
        pytest.param(
            {"likelihood": "gaussLikelihood"},
            False,
            ["mean"],
            [[-1.0], [3.0]],
            id="named-likelihood",
        ),
        pytest.param(
            _PAIR,
            False,
            ["mean", "sigma"],
            [[0.0, 2.0], [1.0, 3.0], [2.0, 4.0]],
            id="several-parameters",
        ),
        # A reference point may list a const parameter at its own value.
        pytest.param(_PAIR, True, ["mean"], [[-1.0], [3.0]], id="const-at-its-value"),
    ],
)
def test_twice_delta_nll_scan(
    tmp_path: Path,
    target: dict[str, str],
    const_sigma: bool,
    scan_parameters: list[str],
    points: list[list[float]],
) -> None:
    path = _write(
        tmp_path, with_likelihood="likelihood" in target, const_sigma=const_sigma
    )
    original = path.read_bytes()

    actual = _scan(
        path,
        {
            "target": target,
            "reference_point": _REFERENCE,
            "scan_parameters": scan_parameters,
            "scan_points": points,
        },
    )

    reference = _twice_nll(_REFERENCE["mean"], _REFERENCE["sigma"])
    expected = []
    for point in points:
        values = _REFERENCE | dict(zip(scan_parameters, point, strict=True))
        expected.append(_twice_nll(values["mean"], values["sigma"]) - reference)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)
    # The adapter reads the fixture and never rewrites it.
    assert path.read_bytes() == original


def test_twice_delta_nll_scan_on_pair_with_null_likelihoods(tmp_path: Path) -> None:
    document = _gaussian_document(with_likelihood=False)
    document["likelihoods"] = None
    path = tmp_path / "hs3.json"
    path.write_text(json.dumps(document))

    actual = _scan(
        path,
        {
            "target": _PAIR,
            "reference_point": _REFERENCE,
            "scan_parameters": ["mean"],
            "scan_points": [[3.0]],
        },
    )

    expected = _twice_nll(3.0, 3.0) - _twice_nll(1.0, 3.0)
    np.testing.assert_allclose(actual, [expected], rtol=1e-8, atol=1e-9)


# sigma is const, so it is built into the graph: scanning it, or a reference
# point that moves it, would silently evaluate the built-in value.
@pytest.mark.parametrize(
    ("scan_parameters", "sigma", "error", "match"),
    [
        pytest.param(
            ["sigma"],
            3.0,
            KeyError,
            r"Not free parameters of this likelihood: \['sigma'\]",
            id="scan-over-const",
        ),
        pytest.param(
            ["mean"],
            2.0,
            AssertionError,
            r"reference point moves const parameters \['sigma'\]",
            id="reference-moves-const",
        ),
    ],
)
def test_twice_delta_nll_scan_rejects_moving_a_const_parameter(
    tmp_path: Path,
    scan_parameters: list[str],
    sigma: float,
    error: type[Exception],
    match: str,
) -> None:
    path = _write(tmp_path, with_likelihood=False, const_sigma=True)

    with pytest.raises(error, match=match):
        _scan(
            path,
            {
                "target": _PAIR,
                "reference_point": _REFERENCE | {"sigma": sigma},
                "scan_parameters": scan_parameters,
                "scan_points": [[2.0]],
            },
        )


def test_structure_lists_pdfs_functions_and_data(tmp_path: Path) -> None:
    path = _write(tmp_path, with_likelihood=False, const_sigma=False)
    adapter = backend.PyHS3Backend()

    assert adapter.structure(adapter.load_workspace(path)) == {
        "pdfs": ["gauss"],
        "functions": [],
        "data": ["gaussData"],
    }

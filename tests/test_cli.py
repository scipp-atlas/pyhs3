"""Unit tests for the pyhs3 command-line interface.

These exercise the real ``Workspace`` / ``Model`` / log-prob path (no mocks):
the CLI is a thin wrapper and its behaviour is only meaningful against the
genuine loading, validation, and NLL computation.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import typer
from scipy.special import gammaln
from scipy.stats import poisson, truncnorm
from typer.testing import CliRunner

from pyhs3.cli import app
from pyhs3.cli._shared import (
    _stdin_is_tty,
    read_spec,
    select_target,
    stdout_is_interactive,
)
from pyhs3.cli.spec import _render_table
from pyhs3.hifa import from_hifa
from pyhs3.model import Model
from pyhs3.workspace import Workspace

runner = CliRunner()


# ---------------------------------------------------------------------------
# Minimal two-Gaussian-channel workspace (mirrors tests/test_model_likelihood.py)
# ---------------------------------------------------------------------------

_WS_DICT: dict = {
    "metadata": {"hs3_version": "0.3"},
    "distributions": [
        {
            "name": "gauss1",
            "type": "gaussian_dist",
            "x": "x_obs",
            "mean": "mean",
            "sigma": 1.0,
        },
        {
            "name": "gauss2",
            "type": "gaussian_dist",
            "x": "y_obs",
            "mean": "mean",
            "sigma": 2.0,
        },
    ],
    "domains": [
        {
            "name": "main",
            "type": "product_domain",
            "axes": [{"name": "mean", "min": -10.0, "max": 10.0}],
        }
    ],
    "data": [
        {
            "name": "data1",
            "type": "unbinned",
            "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
            "entries": [[1.0], [2.0], [3.0], [4.0], [5.0]],
        },
        {
            "name": "data2",
            "type": "unbinned",
            "axes": [{"name": "y_obs", "min": -10.0, "max": 10.0}],
            "entries": [[0.5], [1.5], [2.5], [3.5], [4.5]],
        },
    ],
    "likelihoods": [
        {"name": "L", "distributions": ["gauss1", "gauss2"], "data": ["data1", "data2"]}
    ],
    "analyses": [
        {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
    ],
    "parameter_points": [
        {"name": "params", "parameters": [{"name": "mean", "value": 2.0}]}
    ],
}


def _truncnorm_logpdf(
    x: float, loc: float, scale: float, low: float, high: float
) -> float:
    a = (low - loc) / scale
    b = (high - loc) / scale
    return float(truncnorm.logpdf(x, a, b, loc=loc, scale=scale))


def _expected_nll(mean: float) -> float:
    """NLL = -2 * joint log-prob for the two-Gaussian workspace at ``mean``."""
    events1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    events2 = [0.5, 1.5, 2.5, 3.5, 4.5]
    lp = sum(_truncnorm_logpdf(x, mean, 1.0, -10.0, 10.0) for x in events1) + sum(
        _truncnorm_logpdf(y, mean, 2.0, -10.0, 10.0) for y in events2
    )
    return -2.0 * lp


@pytest.fixture
def good_workspace(tmp_path):
    path = tmp_path / "workspace.json"
    path.write_text(json.dumps(_WS_DICT), encoding="utf-8")
    return path


def _make_large_ws_dict(n: int) -> dict:
    """Build an HS3 workspace dict with ``n`` independent Gaussian channels.

    Mirrors ``_WS_DICT``'s two-channel shape (shared ``mean`` parameter, one
    unbinned observable per channel), scaled up to exercise table-truncation
    behavior on a workspace with more entries than the default row cap.

    Names are zero-padded (``gauss00``, ``gauss01``, ...) so no name is a
    substring of another (``gauss1`` would otherwise match ``gauss10``
    through ``gauss19``), keeping membership checks in tests unambiguous.
    """
    distributions = [
        {
            "name": f"gauss{i:02d}",
            "type": "gaussian_dist",
            "x": f"x{i:02d}_obs",
            "mean": "mean",
            "sigma": 1.0,
        }
        for i in range(n)
    ]
    data = [
        {
            "name": f"data{i:02d}",
            "type": "unbinned",
            "axes": [{"name": f"x{i:02d}_obs", "min": -10.0, "max": 10.0}],
            "entries": [[1.0], [2.0], [3.0]],
        }
        for i in range(n)
    ]
    return {
        "metadata": {"hs3_version": "0.3"},
        "distributions": distributions,
        "domains": [
            {
                "name": "main",
                "type": "product_domain",
                "axes": [{"name": "mean", "min": -10.0, "max": 10.0}],
            }
        ],
        "data": data,
        "likelihoods": [
            {
                "name": "L",
                "distributions": [d["name"] for d in distributions],
                "data": [d["name"] for d in data],
            }
        ],
        "analyses": [
            {"name": "A", "likelihood": "L", "domains": ["main"], "init": "params"}
        ],
        "parameter_points": [
            {"name": "params", "parameters": [{"name": "mean", "value": 2.0}]}
        ],
    }


_LARGE_WS_N = 15


@pytest.fixture
def large_workspace(tmp_path):
    """A workspace with more distributions than the inspect table row cap."""
    path = tmp_path / "large_workspace.json"
    path.write_text(json.dumps(_make_large_ws_dict(_LARGE_WS_N)), encoding="utf-8")
    return path


@pytest.fixture
def bad_workspace(tmp_path):
    """A workspace whose likelihood references a non-existent distribution."""
    spec = json.loads(json.dumps(_WS_DICT))
    spec["likelihoods"][0]["distributions"] = ["does_not_exist", "gauss2"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def test_validate_good_workspace(good_workspace):
    result = runner.invoke(app, ["validate", str(good_workspace)])
    assert result.exit_code == 0, result.output
    assert "valid" in result.output.lower()


def test_validate_bad_workspace(bad_workspace):
    result = runner.invoke(app, ["validate", str(bad_workspace)])
    assert result.exit_code != 0
    # The unresolved-reference error must be surfaced to the user.
    assert "does_not_exist" in result.output


def test_validate_from_stdin_dash(good_workspace):
    result = runner.invoke(app, ["validate", "-"], input=good_workspace.read_text())
    assert result.exit_code == 0, result.output
    assert "valid" in result.output.lower()


def test_validate_from_stdin_default(good_workspace):
    """Omitting the path reads from stdin when stdin is not a TTY."""
    result = runner.invoke(app, ["validate"], input=good_workspace.read_text())
    assert result.exit_code == 0, result.output
    assert "valid" in result.output.lower()


def test_validate_bad_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code != 0


def test_validate_schema_error(tmp_path):
    """A distribution missing required fields fails pydantic schema validation
    (distinct from the FK-resolution WorkspaceValidationError path)."""
    spec = {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [{"name": "g", "type": "gaussian_dist", "x": "x"}],
    }
    path = tmp_path / "schema_bad.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 1
    assert "validation failed" in result.output.lower()


@pytest.mark.parametrize("root", ["[]", "42", '"just a string"'])
def test_validate_non_object_json_root(tmp_path, root):
    """A JSON root that isn't an object fails cleanly, not with a raw TypeError."""
    path = tmp_path / "root.json"
    path.write_text(root, encoding="utf-8")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 1
    assert "object" in result.output.lower()


# Text from the document, the path or the command line that Rich would read
# as markup: an unbalanced closing tag raises, a balanced one restyles.
_MARKUP = "[/bold]x[red]y"


def test_validate_shows_a_rejected_version_literally(tmp_path):
    path = tmp_path / "version.json"
    path.write_text(json.dumps({"metadata": {"hs3_version": _MARKUP}}))
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 1
    assert f"hs3_version '{_MARKUP}'" in _plain(result.output)


def test_validate_shows_an_unresolved_reference_literally(tmp_path):
    spec = json.loads(json.dumps(_WS_DICT))
    spec["likelihoods"][0]["distributions"] = [_MARKUP, "gauss2"]
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(spec))
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 1
    assert _MARKUP in _plain(result.output)


@pytest.mark.parametrize(
    ("content", "message"),
    [("{not valid json", "Invalid JSON in"), ("[]", "Invalid workspace spec in")],
)
def test_validate_shows_the_source_path_literally(tmp_path, content, message):
    # A file name cannot hold the "/" of a closing tag; an opening one restyles.
    path = tmp_path / "[red]ws.json"
    path.write_text(content)
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 1
    assert message in _plain(result.output)
    # Rich may wrap the long temporary path anywhere, even inside the name.
    assert "[red]ws.json" in "".join(_plain(result.output).split())


def test_inspect_table_shows_the_version_literally(capsys):
    summary = {
        "metadata": {"hs3_version": _MARKUP},
        **{
            key: []
            for key in (
                "distributions",
                "domains",
                "data",
                "parameter_points",
                "likelihoods",
                "analyses",
            )
        },
    }
    _render_table(summary)
    assert f"(hs3_version {_MARKUP})" in _plain(capsys.readouterr().out)


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def test_inspect_json_when_piped(good_workspace):
    """CliRunner stdout is not a TTY, so inspect emits JSON by default."""
    result = runner.invoke(app, ["inspect", str(good_workspace)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    dist_names = {d["name"] for d in payload["distributions"]}
    assert dist_names == {"gauss1", "gauss2"}
    assert {d["type"] for d in payload["distributions"]} == {"gaussian_dist"}
    data_by_name = {d["name"]: d for d in payload["data"]}
    assert data_by_name["data1"]["entries"] == 5
    assert [lk["name"] for lk in payload["likelihoods"]] == ["L"]
    assert payload["analyses"][0]["likelihood"] == "L"


def test_inspect_json_forced_flag(good_workspace):
    result = runner.invoke(app, ["inspect", "--json", str(good_workspace)])
    assert result.exit_code == 0, result.output
    json.loads(result.output)  # parses cleanly


def test_inspect_table_when_forced(good_workspace):
    result = runner.invoke(app, ["inspect", "--no-json", str(good_workspace)])
    assert result.exit_code == 0, result.output
    # Human table names the distributions but is not machine JSON.
    assert "gauss1" in result.output
    assert "gauss2" in result.output
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.output)


@pytest.fixture
def unpaired_workspace(tmp_path):
    """Likelihoods with an in-line number and with data null (a pure model)."""
    spec = {
        **_WS_DICT,
        "likelihoods": [
            {"name": "inline", "distributions": ["gauss1"], "data": [1.5]},
            {"name": "pure", "distributions": ["gauss1", "gauss2"], "data": None},
        ],
        "analyses": [],
    }
    path = tmp_path / "unpaired.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_inspect_json_inline_number_and_pure_model(unpaired_workspace):
    result = runner.invoke(app, ["inspect", "--json", str(unpaired_workspace)])
    assert result.exit_code == 0, result.output
    data = {lk["name"]: lk["data"] for lk in json.loads(result.output)["likelihoods"]}
    assert data == {"inline": [1.5], "pure": None}


def test_inspect_table_inline_number_and_pure_model(unpaired_workspace):
    result = runner.invoke(
        app, ["inspect", "--no-json", "--verbose", str(unpaired_workspace)]
    )
    assert result.exit_code == 0, result.output
    assert "1.5" in result.output
    assert "null" in result.output


def test_inspect_table_shows_categorical_parameter_values(tmp_path):
    """A category name is shown as given rather than formatted as a number."""
    ws_dict = {
        **_WS_DICT,
        "parameter_points": [
            *_WS_DICT["parameter_points"],
            {
                "name": "selection",
                "parameters": [{"name": "channel", "value": "[bold]SR[/bold]"}],
            },
        ],
    }
    path = tmp_path / "workspace.json"
    path.write_text(json.dumps(ws_dict), encoding="utf-8")
    result = runner.invoke(app, ["inspect", "--no-json", "--verbose", str(path)])
    assert result.exit_code == 0, result.output
    # The category is workspace-supplied text, so Rich markup stays literal.
    assert "[bold]SR[/bold]" in result.output


def test_inspect_from_stdin(good_workspace):
    result = runner.invoke(app, ["inspect", "-"], input=good_workspace.read_text())
    assert result.exit_code == 0, result.output
    json.loads(result.output)


def test_inspect_table_does_not_interpret_workspace_supplied_rich_markup(tmp_path):
    """A workspace-supplied name is untrusted input, not table styling.

    Domain/data/likelihood/analysis names are free-form strings with no
    pattern constraint; passing one straight to Rich's Table.add_row (which
    parses `[..]`-bracketed cell content as markup by default) lets a crafted
    workspace inject formatting or spoof the rendered table instead of just
    naming a data set. The literal brackets must survive.
    """
    spec = json.loads(json.dumps(_WS_DICT))
    spec["data"].append(
        {
            "name": "[bold red]evil[/bold red]",
            "type": "unbinned",
            "axes": [{"name": "x_obs", "min": -10.0, "max": 10.0}],
            "entries": [[1.0]],
        }
    )
    path = tmp_path / "markup.json"
    path.write_text(json.dumps(spec), encoding="utf-8")

    result = runner.invoke(app, ["inspect", "--no-json", str(path)])
    assert result.exit_code == 0, result.output
    assert "[bold red]evil[/bold red]" in result.output


def test_inspect_table_truncates_by_default(large_workspace):
    """A workspace with more than the row cap shows only some names, plus an indicator."""
    result = runner.invoke(app, ["inspect", "--no-json", str(large_workspace)])
    assert result.exit_code == 0, result.output
    # Scope the name check to the Distributions table: the Likelihoods table's
    # single row legitimately joins every distribution name into one cell,
    # regardless of the Distributions table's own row cap.
    dist_section = result.output.split("Domains")[0]
    shown = [f"gauss{i:02d}" in dist_section for i in range(_LARGE_WS_N)]
    assert any(shown)
    assert not all(shown)
    assert "more (use -v to show all)" in dist_section


def test_inspect_table_verbose_shows_all(large_workspace):
    """``-v`` shows every distribution and drops the truncation indicator."""
    result = runner.invoke(app, ["inspect", "--no-json", "-v", str(large_workspace)])
    assert result.exit_code == 0, result.output
    for i in range(_LARGE_WS_N):
        assert f"gauss{i:02d}" in result.output
    assert "more (use -v to show all)" not in result.output


def test_inspect_json_never_truncates(large_workspace):
    """JSON output stays complete regardless of the table row cap, with or without -v."""
    result = runner.invoke(app, ["inspect", "--json", str(large_workspace)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert len(payload["distributions"]) == _LARGE_WS_N
    dist_names = {d["name"] for d in payload["distributions"]}
    assert dist_names == {f"gauss{i:02d}" for i in range(_LARGE_WS_N)}


def test_inspect_table_small_workspace_unaffected(good_workspace):
    """A workspace at or below the row cap renders identically to before: no indicator."""
    result = runner.invoke(app, ["inspect", "--no-json", str(good_workspace)])
    assert result.exit_code == 0, result.output
    assert "gauss1" in result.output
    assert "gauss2" in result.output
    assert "more (use -v to show all)" not in result.output


# ---------------------------------------------------------------------------
# nll
# ---------------------------------------------------------------------------


def test_nll_default_params(good_workspace):
    """No overrides -> uses the workspace init parameter set (mean=2.0)."""
    result = runner.invoke(app, ["nll", str(good_workspace)])
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_takes_values_from_the_model_parameter_set_only(tmp_path):
    """Other parameter points of the workspace give no values, wherever they are listed."""
    ws_dict = {
        **_WS_DICT,
        "parameter_points": [
            *_WS_DICT["parameter_points"],
            {"name": "other", "parameters": [{"name": "mean", "value": 5.0}]},
        ],
    }
    path = tmp_path / "workspace.json"
    path.write_text(json.dumps(ws_dict), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_evaluates_with_compile_nll(good_workspace, monkeypatch):
    """The CLI evaluates the likelihood Model.compile_nll compiles."""
    compiled = []
    original = Model.compile_nll

    def spy(self, **kwargs):
        compiled.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(Model, "compile_nll", spy)
    result = runner.invoke(app, ["nll", str(good_workspace), "--param", "mean=1.5"])
    assert result.exit_code == 0, result.output
    assert len(compiled) == 1
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(1.5), rel=1e-6)


def test_nll_param_override(good_workspace):
    result = runner.invoke(app, ["nll", str(good_workspace), "--param", "mean=1.5"])
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(1.5), rel=1e-6)


def test_nll_param_warning_shows_the_name_literally(good_workspace):
    result = runner.invoke(
        app, ["nll", str(good_workspace), "--param", f"{_MARKUP}=1.0"]
    )
    assert result.exit_code == 0, result.output
    assert f"--param '{_MARKUP}' is not a free parameter" in _plain(result.output)


def test_nll_params_file(good_workspace, tmp_path):
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps({"mean": 3.0}), encoding="utf-8")
    result = runner.invoke(
        app,
        ["nll", str(good_workspace), "--params-file", str(params_file)],
    )
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(3.0), rel=1e-6)


def test_nll_analysis_selection(good_workspace):
    result = runner.invoke(
        app, ["nll", str(good_workspace), "--analysis", "A", "--param", "mean=2.0"]
    )
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_bad_param_format(good_workspace):
    result = runner.invoke(app, ["nll", str(good_workspace), "--param", "mean"])
    assert result.exit_code != 0


def test_nll_no_init_uses_parameter_set_option(tmp_path):
    """An analysis without an `init` set takes its starting values from --parameter-set."""
    spec = json.loads(json.dumps(_WS_DICT))
    del spec["analyses"][0]["init"]  # analysis no longer names a parameter set
    path = tmp_path / "no_init.json"
    path.write_text(json.dumps(spec), encoding="utf-8")

    result = runner.invoke(app, ["nll", str(path), "--parameter-set", "params"])
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    # parameter_points declares mean=2.0, so the NLL matches the mean=2.0 case.
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


@pytest.fixture
def unlisted_width_workspace(tmp_path):
    """gauss1's sigma is a parameter 'width' in no domain; only 'fixed' makes it const.

    The analysis has no init, so it violates HS3 section 2.7 unless a parameter
    set that marks width const is selected.
    """
    spec = json.loads(json.dumps(_WS_DICT))
    spec["distributions"][0]["sigma"] = "width"
    del spec["analyses"][0]["init"]
    spec["parameter_points"] = [
        {
            "name": "params",
            "parameters": [
                {"name": "mean", "value": 2.0},
                {"name": "width", "value": 1.0},
            ],
        },
        {
            "name": "fixed",
            "parameters": [
                {"name": "mean", "value": 2.0},
                {"name": "width", "value": 1.0, "const": True},
            ],
        },
    ]
    path = tmp_path / "unlisted_width.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def _plain(output: str) -> str:
    """Rich error panel text without colour codes, box borders, or line wrapping.

    Rich wraps long messages inside a box and adds ANSI colour when the
    environment forces it (as CI does), so a phrase can be split across lines.
    """
    without_ansi = re.sub(r"\x1b\[[0-9;]*m", "", output)
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", without_ansi).split())


def test_nll_unlisted_parameter_error_suggests_parameter_set_option(
    unlisted_width_workspace,
):
    """The HS3 section 2.7 error from the CLI points at --parameter-set."""
    result = runner.invoke(app, ["nll", str(unlisted_width_workspace)])
    assert result.exit_code != 0
    assert "width" in _plain(result.output)
    assert "--parameter-set fixed" in _plain(result.output)


def test_nll_unlisted_parameter_without_fixing_set_has_no_option_hint(tmp_path):
    """With no parameter set that holds width const, the error suggests no --parameter-set."""
    spec = json.loads(json.dumps(_WS_DICT))
    spec["distributions"][0]["sigma"] = "width"
    spec["parameter_points"][0]["parameters"].append({"name": "width", "value": 1.0})
    path = tmp_path / "unfixable.json"
    path.write_text(json.dumps(spec), encoding="utf-8")

    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code != 0
    assert "width" in _plain(result.output)
    assert "--parameter-set" not in _plain(result.output)


def test_graph_unlisted_parameter_is_a_clean_error(unlisted_width_workspace):
    """graph reports an HS3 section 2.7 violation as a CLI error, not a traceback."""
    result = runner.invoke(
        app, ["graph", str(unlisted_width_workspace), "--name", "gauss1"]
    )
    assert result.exit_code == 2, result.output  # Click's usage-error exit code
    assert "--parameter-set fixed" in _plain(result.output)


def test_graph_parameter_set_builds_model(unlisted_width_workspace, monkeypatch):
    """graph accepts --parameter-set, so the suggested fix works for it too."""
    rendered: list[str] = []
    monkeypatch.setattr(
        "pyhs3.model.Model.visualize_graph",
        lambda _self, name, **_kwargs: rendered.append(name) or f"{name}_graph.svg",
    )
    result = runner.invoke(
        app,
        [
            "graph",
            str(unlisted_width_workspace),
            "--name",
            "gauss1",
            "--parameter-set",
            "fixed",
        ],
    )
    assert result.exit_code == 0, result.output
    assert rendered == ["gauss1"]


def test_nll_parameter_set_holds_unlisted_parameter_const(unlisted_width_workspace):
    """--parameter-set selects the parameter point whose const flags apply."""
    result = runner.invoke(
        app, ["nll", str(unlisted_width_workspace), "--parameter-set", "fixed"]
    )
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    # width is held at 1.0, the sigma of gauss1 in the two-Gaussian reference.
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_parameter_set_unknown_name(good_workspace):
    result = runner.invoke(
        app, ["nll", str(good_workspace), "--parameter-set", "does_not_exist"]
    )
    assert result.exit_code != 0
    assert "does_not_exist" in result.output


def test_nll_parameter_set_on_root_exported_histfactory_workspace():
    """A ROOT export (no analysis init, Lumi const only in parameter points) evaluates with --parameter-set.

    Expected value at mu = gamma = Lumi = 1, computed independently: Poisson main
    measurement (observed [51, 48], expected [62, 63]) plus the two shapesys
    Poisson constraints with tau = (nominal / uncertainty)^2 at gamma = 1.
    """
    path = (
        Path(__file__).parent
        / "test_histfactory"
        / "simplemodel_uncorrelated-background_hs3.json"
    )
    result = runner.invoke(
        app,
        [
            "nll",
            str(path),
            "--analysis",
            "simPdf_obsData",
            "--parameter-set",
            "default_values",
        ],
    )
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])

    observed = np.array([51.0, 48.0])
    expected = np.array([50.0 + 12.0, 52.0 + 11.0])
    tau = (np.array([50.0, 52.0]) / np.array([3.0, 7.0])) ** 2
    log_main = poisson.logpmf(observed, expected).sum()
    log_constraints = (tau * np.log(tau) - tau - gammaln(tau + 1)).sum()
    assert value == pytest.approx(-2.0 * (log_main + log_constraints), rel=1e-10)


def test_nll_from_stdin(good_workspace):
    result = runner.invoke(
        app, ["nll", "-", "--param", "mean=2.0"], input=good_workspace.read_text()
    )
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


# ---------------------------------------------------------------------------
# _shared helpers (unit-level: real fds/streams, no CliRunner substitution)
# ---------------------------------------------------------------------------


def test_stdout_is_interactive_regular_file(tmp_path):
    path = tmp_path / "out.txt"
    with path.open("w") as f, pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "stdout", f)
        assert stdout_is_interactive() is False


def test_stdout_is_interactive_character_device():
    """Neither a FIFO nor a regular file falls through to isatty().

    Whether the null device itself reports as a tty is a platform CRT
    detail (Windows' isatty() returns True for NUL, unlike POSIX), so this
    checks the delegation itself rather than hardcoding a truth value.
    """
    with (
        Path(os.devnull).open("w", encoding="utf-8") as f,
        pytest.MonkeyPatch.context() as mp,
    ):
        mp.setattr(sys, "stdout", f)
        assert stdout_is_interactive() == f.isatty()


def test_stdin_is_tty_handles_broken_isatty():
    class BrokenStdin:
        def isatty(self) -> bool:
            msg = "no tty"
            raise OSError(msg)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "stdin", BrokenStdin())
        assert _stdin_is_tty() is False


def test_read_spec_stdin_tty_raises():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("pyhs3.cli._shared._stdin_is_tty", lambda: True)
        with pytest.raises(typer.BadParameter, match="stdin is a terminal"):
            read_spec(None)


# ---------------------------------------------------------------------------
# python -m pyhs3
# ---------------------------------------------------------------------------


def test_main_module_entrypoint(good_workspace):
    """``python -m pyhs3`` wires up the same Typer app as the console script."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["pyhs3", "validate", str(good_workspace)])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_module("pyhs3.__main__", run_name="__main__")
    assert exc_info.value.code == 0


def test_main_module_import_does_not_invoke_app():
    """A plain import (__name__ != "__main__") must not call app()."""
    runpy.run_module("pyhs3.__main__", run_name="pyhs3.__main__")


def test_nll_param_override_rejects_observable_name(good_workspace):
    """--param naming an observable must be ignored, never clobber workspace data."""
    result = runner.invoke(app, ["nll", str(good_workspace), "--param", "x_obs=999"])
    assert result.exception is None, result.output
    assert result.exit_code == 0, result.output
    assert "x_obs" in result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_param_override_unknown_name_ignored(good_workspace):
    result = runner.invoke(
        app, ["nll", str(good_workspace), "--param", "totally_unknown=1.0"]
    )
    assert result.exit_code == 0, result.output
    assert "totally_unknown" in result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_param_value_not_a_number(good_workspace):
    result = runner.invoke(
        app, ["nll", str(good_workspace), "--param", "mean=notanumber"]
    )
    assert result.exit_code != 0


def test_nll_params_file_not_object(good_workspace, tmp_path):
    params_file = tmp_path / "bad_params.json"
    params_file.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    result = runner.invoke(
        app, ["nll", str(good_workspace), "--params-file", str(params_file)]
    )
    assert result.exit_code != 0


def test_nll_analysis_selects_likelihood_by_name(good_workspace):
    """--analysis can also name a likelihood directly, bypassing analyses."""
    result = runner.invoke(app, ["nll", str(good_workspace), "--analysis", "L"])
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_analysis_not_found(good_workspace):
    result = runner.invoke(
        app, ["nll", str(good_workspace), "--analysis", "nonexistent"]
    )
    assert result.exit_code != 0
    assert "nonexistent" in result.output


def test_nll_multiple_analyses_requires_selection(tmp_path):
    spec = json.loads(json.dumps(_WS_DICT))
    spec["analyses"].append({**spec["analyses"][0], "name": "B"})
    path = tmp_path / "two_analyses.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code != 0
    assert "multiple analyses" in result.output


def test_nll_no_analyses_uses_sole_likelihood(tmp_path):
    """With no analyses declared at all, the sole likelihood is used directly."""
    spec = json.loads(json.dumps(_WS_DICT))
    del spec["analyses"]
    path = tmp_path / "no_analyses.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(2.0), rel=1e-6)


def test_nll_multiple_likelihoods_without_analyses_requires_selection(tmp_path):
    spec = json.loads(json.dumps(_WS_DICT))
    del spec["analyses"]
    spec["likelihoods"] = [
        {"name": "L1", "distributions": ["gauss1"], "data": ["data1"]},
        {"name": "L2", "distributions": ["gauss2"], "data": ["data2"]},
    ]
    path = tmp_path / "two_likelihoods.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code != 0
    assert "multiple likelihoods" in result.output


def test_nll_no_targets_available(tmp_path):
    spec = json.loads(json.dumps(_WS_DICT))
    del spec["analyses"]
    del spec["likelihoods"]
    path = tmp_path / "no_targets.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code != 0
    assert "no analyses or likelihoods" in result.output


def testselect_target_no_analyses_or_likelihoods():
    """Direct unit test: a workspace with no distributions/likelihoods/analyses
    at all is still a legal (if useless) Workspace; select_target must still
    report a clean error rather than crash."""
    ws = Workspace(metadata={"hs3_version": "0.3"})
    with pytest.raises(typer.BadParameter, match="no analyses or likelihoods"):
        select_target(ws, None)


def test_nll_missing_free_parameter_value(tmp_path):
    """A free parameter absent from parameter_points, free_params, and
    --param overrides alike has no value available anywhere."""
    spec = json.loads(json.dumps(_WS_DICT))
    spec["parameter_points"][0]["parameters"] = []
    path = tmp_path / "no_mean_value.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code != 0
    assert "mean" in _plain(result.output)
    assert "--parameter-set" in _plain(result.output)


def test_nll_likelihood_target_missing_parameter_value(tmp_path):
    """A likelihood target takes the workspace's first parameter point; a value
    only a later point gives is not used, and the error lists the sets."""
    spec = json.loads(json.dumps(_WS_DICT))
    del spec["analyses"]
    spec["parameter_points"].insert(0, {"name": "empty", "parameters": []})
    path = tmp_path / "likelihood_no_mean_value.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code != 0
    message = _plain(result.output)
    assert "no value for free parameter(s): mean" in message
    assert "--parameter-set NAME (available: empty, params)" in message


def test_nll_without_parameter_points_lists_none(tmp_path):
    """With no parameter points at all, the error says no set is available."""
    spec = json.loads(json.dumps(_WS_DICT))
    del spec["analyses"]
    del spec["parameter_points"]
    path = tmp_path / "no_points.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path)])
    assert result.exit_code != 0
    assert "(available: none)" in _plain(result.output)


def test_nll_param_gives_a_value_without_parameter_set(tmp_path):
    """--param alone can give every free parameter a value."""
    spec = json.loads(json.dumps(_WS_DICT))
    del spec["analyses"]
    del spec["parameter_points"]
    path = tmp_path / "no_points.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["nll", str(path), "--param", "mean=1.5"])
    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1])
    assert value == pytest.approx(_expected_nll(1.5), rel=1e-6)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------

# matplotlib lives in the `plot` extra, not a core dependency; skip the plot
# tests individually (not via a module-level pytest.importorskip, which would
# abort collection of this whole file -- including the unrelated validate/
# inspect/nll/graph/__main__ tests above -- if matplotlib were ever absent).
# find_spec checks availability without actually importing it.
_HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

requires_matplotlib = pytest.mark.skipif(
    not _HAS_MATPLOTLIB, reason="matplotlib not installed"
)

_BINNED_WS_DICT: dict = {
    "metadata": {"hs3_version": "0.3"},
    "data": [
        {
            "name": "hist_data",
            "type": "binned",
            "contents": [10.0, 20.0, 15.0],
            "axes": [{"name": "x", "min": 0.0, "max": 3.0, "nbins": 3}],
        }
    ],
}


@pytest.fixture
def binned_workspace(tmp_path):
    path = tmp_path / "binned.json"
    path.write_text(json.dumps(_BINNED_WS_DICT), encoding="utf-8")
    return path


@requires_matplotlib
def test_plot_binned_default_outfile(binned_workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app, ["plot", str(binned_workspace), "--data-name", "hist_data"]
    )
    assert result.exit_code == 0, result.output
    outfile = tmp_path / "hist_data.png"
    assert outfile.exists()
    assert outfile.stat().st_size > 0
    assert "hist_data.png" in result.output


@requires_matplotlib
def test_plot_data_name_option_with_piped_stdin(tmp_path, monkeypatch):
    """--data-name is unambiguous even when WORKSPACE is omitted for stdin.

    Before --data-name was an option, a bare positional DATA_NAME was
    consumed as the (optional) WORKSPACE positional instead, since Click
    fills positionals in declaration order regardless of intent -- there was
    no way to pipe a workspace and supply the data name in one command.
    """
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        ["plot", "--data-name", "hist_data"],
        input=json.dumps(_BINNED_WS_DICT),
    )
    assert result.exit_code == 0, result.output
    outfile = tmp_path / "hist_data.png"
    assert outfile.exists()
    assert outfile.stat().st_size > 0


@requires_matplotlib
def test_plot_unbinned_default_outfile(good_workspace, tmp_path, monkeypatch):
    """data1 in the shared _WS_DICT fixture is 1D UnbinnedData."""
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["plot", str(good_workspace), "--data-name", "data1"])
    assert result.exit_code == 0, result.output
    outfile = tmp_path / "data1.png"
    assert outfile.exists()
    assert outfile.stat().st_size > 0


@requires_matplotlib
def test_plot_outfile_and_fmt(binned_workspace, tmp_path):
    custom = tmp_path / "custom_name.svg"
    result = runner.invoke(
        app,
        [
            "plot",
            str(binned_workspace),
            "--data-name",
            "hist_data",
            "--outfile",
            str(custom),
            "--fmt",
            "svg",
        ],
    )
    assert result.exit_code == 0, result.output
    assert custom.exists()
    # A real SVG document, not just a same-named empty/garbage file.
    assert b"<svg" in custom.read_bytes()[:512]


@requires_matplotlib
def test_plot_missing_data_name(binned_workspace):
    result = runner.invoke(
        app, ["plot", str(binned_workspace), "--data-name", "does_not_exist"]
    )
    assert result.exit_code != 0
    # A clean CLI error (typer.BadParameter -> SystemExit(2)), not a raw traceback.
    assert isinstance(result.exception, SystemExit)
    assert "does_not_exist" in result.output


def test_plot_missing_matplotlib(binned_workspace, monkeypatch):
    """The module holds None for matplotlib.figure when the import failed,
    exercising the missing-optional-dependency path."""
    monkeypatch.setattr("pyhs3.cli._figures.mpl_figure", None)
    result = runner.invoke(
        app, ["plot", str(binned_workspace), "--data-name", "hist_data"]
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "pyhs3[plot]" in result.output


@requires_matplotlib
def test_plot_unsupported_fmt(binned_workspace):
    result = runner.invoke(
        app, ["plot", str(binned_workspace), "--data-name", "hist_data", "--fmt", "bmp"]
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "bmp" in result.output


@requires_matplotlib
def test_plot_binned_2d_heatmap(tmp_path, monkeypatch):
    """2D BinnedData renders as a pcolormesh heatmap (docs/howto/plot_histograms.rst)."""
    spec = {
        "metadata": {"hs3_version": "0.3"},
        "data": [
            {
                "name": "hist2d",
                "type": "binned",
                "contents": [
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                    7.0,
                    8.0,
                    9.0,
                    10.0,
                    11.0,
                    12.0,
                ],
                "axes": [
                    {"name": "x", "min": 0.0, "max": 3.0, "nbins": 3},
                    {"name": "y", "min": 0.0, "max": 4.0, "nbins": 4},
                ],
            }
        ],
    }
    path = tmp_path / "hist2d.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["plot", str(path), "--data-name", "hist2d"])
    assert result.exit_code == 0, result.output
    outfile = tmp_path / "hist2d.png"
    assert outfile.exists()
    assert outfile.stat().st_size > 0


@requires_matplotlib
def test_plot_binned_3d_not_supported(tmp_path):
    spec = {
        "metadata": {"hs3_version": "0.3"},
        "data": [
            {
                "name": "hist3d",
                "type": "binned",
                "contents": [1.0] * (2 * 2 * 2),
                "axes": [
                    {"name": "x", "min": 0.0, "max": 2.0, "nbins": 2},
                    {"name": "y", "min": 0.0, "max": 2.0, "nbins": 2},
                    {"name": "z", "min": 0.0, "max": 2.0, "nbins": 2},
                ],
            }
        ],
    }
    path = tmp_path / "hist3d.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["plot", str(path), "--data-name", "hist3d"])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "not yet supported" in result.output


@requires_matplotlib
def test_plot_unbinned_2d_not_supported(tmp_path):
    spec = {
        "metadata": {"hs3_version": "0.3"},
        "data": [
            {
                "name": "points2d",
                "type": "unbinned",
                "axes": [
                    {"name": "x", "min": -10.0, "max": 10.0},
                    {"name": "y", "min": -10.0, "max": 10.0},
                ],
                "entries": [[1.0, 2.0], [3.0, 4.0]],
            }
        ],
    }
    path = tmp_path / "points2d.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["plot", str(path), "--data-name", "points2d"])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "not yet supported" in result.output


@requires_matplotlib
def test_plot_point_data_not_supported(tmp_path):
    """PointData is a real HS3 data type plot() doesn't (yet) render."""
    spec = {
        "metadata": {"hs3_version": "0.3"},
        "data": [{"name": "single", "type": "point", "value": 42.0}],
    }
    path = tmp_path / "point.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["plot", str(path), "--data-name", "single"])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "not yet supported" in result.output


# ---------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------


@pytest.mark.pydot
def test_graph_name_option_with_piped_stdin(good_workspace, tmp_path, monkeypatch):
    """--name is unambiguous even when WORKSPACE is omitted for stdin.

    Before --name was an option, a bare positional NAME was consumed as the
    (optional) WORKSPACE positional instead, since Click fills positionals in
    declaration order regardless of intent -- there was no way to pipe a
    workspace and supply the distribution name in one command.
    """
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        ["graph", "--name", "gauss1"],
        input=good_workspace.read_text(),
    )
    assert result.exit_code == 0, result.output
    output_path = Path(result.output.strip())
    assert output_path == Path("gauss1_graph.svg")
    assert (tmp_path / output_path).exists()
    assert (tmp_path / output_path).stat().st_size > 0


@pytest.mark.pydot
def test_graph_default_location(good_workspace, tmp_path, monkeypatch):
    """No --outfile/--path -> writes '{name}_graph.{fmt}' to the cwd."""
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["graph", str(good_workspace), "--name", "gauss1"])
    assert result.exit_code == 0, result.output
    output_path = Path(result.output.strip())
    assert output_path == Path("gauss1_graph.svg")
    assert (tmp_path / output_path).exists()
    assert (tmp_path / output_path).stat().st_size > 0


@pytest.mark.pydot
def test_graph_custom_fmt_and_outfile(good_workspace, tmp_path):
    outfile = tmp_path / "custom.png"
    result = runner.invoke(
        app,
        [
            "graph",
            str(good_workspace),
            "--name",
            "gauss1",
            "--fmt",
            "png",
            "--outfile",
            str(outfile),
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output.strip() == str(outfile)
    assert outfile.exists()
    assert outfile.stat().st_size > 0


@pytest.mark.pydot
def test_graph_nonexistent_distribution(good_workspace):
    result = runner.invoke(app, ["graph", str(good_workspace), "--name", "nonexistent"])
    assert result.exit_code != 0
    assert "nonexistent" in result.output
    assert "Traceback" not in result.output


@pytest.mark.pydot
def test_graph_analysis_selection(good_workspace, tmp_path):
    outfile = tmp_path / "via_analysis.svg"
    result = runner.invoke(
        app,
        [
            "graph",
            str(good_workspace),
            "--name",
            "gauss1",
            "--analysis",
            "A",
            "--outfile",
            str(outfile),
        ],
    )
    assert result.exit_code == 0, result.output
    assert outfile.exists()
    assert outfile.stat().st_size > 0


def test_graph_missing_pydot_dependency(good_workspace, monkeypatch):
    """A missing pydot install surfaces as a clean error, not a raw traceback.

    ``Model.visualize_graph`` itself raises ``ImportError`` when pydot can't be
    imported (covered directly in ``test_model.py``); this test targets the
    CLI's own responsibility to catch that and print a clean error instead of
    a traceback, without needing pydot to actually be absent, so it runs in
    the default (no-pydot) test environment too.
    """

    def fake_visualize_graph(_self, _name, *_args, **_kwargs):
        msg = "Graph visualization requires pydot. Install with: pip install pydot"
        raise ImportError(msg)

    monkeypatch.setattr(
        "pyhs3.model.Model.visualize_graph", fake_visualize_graph, raising=True
    )
    result = runner.invoke(app, ["graph", str(good_workspace), "--name", "gauss1"])
    assert result.exit_code != 0
    assert "pydot" in result.output
    assert "pyhs3[graph]" in result.output
    assert "Traceback" not in result.output


def test_graph_missing_dot_executable(good_workspace, monkeypatch):
    """A missing system Graphviz `dot` executable also surfaces cleanly.

    pydot itself raises a bare ``FileNotFoundError`` (not its own
    ``PydotException``) when the ``dot`` binary isn't on PATH -- confirmed by
    calling ``pydot.Dot.write(prog=<nonexistent>)`` directly. pydot is a pure
    Python wrapper: installing it via `pip install 'pyhs3[graph]'` does not
    install the system Graphviz package, so this is a distinct, real failure
    mode from the missing-pydot-package case above.
    """

    def fake_visualize_graph(_self, _name, *_args, **_kwargs):
        msg = '[Errno 2] "dot" not found in path.'
        raise FileNotFoundError(msg)

    monkeypatch.setattr(
        "pyhs3.model.Model.visualize_graph", fake_visualize_graph, raising=True
    )
    result = runner.invoke(app, ["graph", str(good_workspace), "--name", "gauss1"])
    assert result.exit_code != 0
    assert "graphviz" in result.output.lower()
    assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------

_PYHF_SPEC: dict = {
    "channels": [
        {
            "name": "SR",
            "samples": [
                {
                    "name": "signal",
                    "data": [5.0, 10.0],
                    "modifiers": [{"name": "mu", "type": "normfactor", "data": None}],
                },
                {
                    "name": "background",
                    "data": [50.0, 60.0],
                    "modifiers": [
                        {
                            "name": "bkg_norm",
                            "type": "normsys",
                            "data": {"hi": 1.1, "lo": 0.9},
                        }
                    ],
                },
            ],
        }
    ],
    "observations": [{"name": "SR", "data": [53.0, 65.0]}],
    "measurements": [
        {
            "name": "meas",
            "config": {
                "poi": "mu",
                "parameters": [{"name": "mu", "bounds": [[0.0, 5.0]]}],
            },
        }
    ],
    "version": "1.0.0",
}

_DEFAULT_SETTINGS = {
    "normsys": {"interpcode": "code4"},
    "histosys": {"interpcode": "code4p"},
}

_ROOT_FIXTURE = (
    Path(__file__).parent
    / "test_histfactory"
    / "simplemodel_correlated-background_hs3.json"
)


@pytest.fixture
def pyhf_workspace(tmp_path):
    path = tmp_path / "pyhf.json"
    path.write_text(json.dumps(_PYHF_SPEC), encoding="utf-8")
    return path


@pytest.fixture
def hs3_from_pyhf(tmp_path):
    """The HS3 workspace ``from_hifa`` makes of ``_PYHF_SPEC``, as a file."""
    path = tmp_path / "hs3.json"
    ws = from_hifa(_PYHF_SPEC)
    path.write_text(json.dumps(ws.model_dump(mode="json", exclude_none=True)))
    return path


def test_convert_to_hs3_writes_output(pyhf_workspace, tmp_path):
    output = tmp_path / "out.json"
    result = runner.invoke(
        app, ["convert", "to-hs3", str(pyhf_workspace), "-o", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    written = Workspace(**json.loads(output.read_text()))
    assert written.model_dump() == from_hifa(_PYHF_SPEC).model_dump()


def test_convert_to_hs3_prints_to_stdout(pyhf_workspace):
    result = runner.invoke(app, ["convert", "to-hs3", str(pyhf_workspace)])
    assert result.exit_code == 0, result.output
    written = Workspace(**json.loads(result.stdout))
    assert written.model_dump() == from_hifa(_PYHF_SPEC).model_dump()


def test_convert_to_hs3_from_stdin():
    result = runner.invoke(
        app, ["convert", "to-hs3", "-"], input=json.dumps(_PYHF_SPEC)
    )
    assert result.exit_code == 0, result.output
    assert Workspace(**json.loads(result.stdout)).likelihoods[0].name == "meas"


def test_convert_to_hs3_interpcode(pyhf_workspace):
    result = runner.invoke(
        app,
        ["convert", "to-hs3", str(pyhf_workspace), "--interpcode", "normsys=code1"],
    )
    assert result.exit_code == 0, result.output
    ws = Workspace(**json.loads(result.stdout))
    normsys = ws.distributions["model_SR"].samples["background"].modifiers[0]
    assert normsys.interpolation.model_dump() == {
        "type": "mult",
        "in": "exp",
        "out": None,
    }


@pytest.mark.parametrize(
    ("interpcode", "message"),
    [("code1", "TYPE=CODE"), ("normsys=code9", "code9"), ("lumi=code1", "lumi")],
)
def test_convert_to_hs3_bad_interpcode(pyhf_workspace, interpcode, message):
    result = runner.invoke(
        app,
        ["convert", "to-hs3", str(pyhf_workspace), "--interpcode", interpcode],
    )
    assert result.exit_code == 2
    assert message in result.stderr
    assert "Traceback" not in result.output


def test_convert_to_hs3_invalid_pyhf_workspace(tmp_path):
    spec = json.loads(json.dumps(_PYHF_SPEC))
    spec["observations"] = []
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    result = runner.invoke(app, ["convert", "to-hs3", str(path)])
    assert result.exit_code == 2
    assert "observations" in result.stderr
    assert "Traceback" not in result.output


def test_convert_to_pyhf_writes_output_and_prints_settings(hs3_from_pyhf, tmp_path):
    output = tmp_path / "out.json"
    result = runner.invoke(
        app, ["convert", "to-pyhf", str(hs3_from_pyhf), "-o", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text()) == _PYHF_SPEC
    assert json.dumps(_DEFAULT_SETTINGS) in result.stderr


def test_convert_to_pyhf_prints_to_stdout(hs3_from_pyhf):
    result = runner.invoke(app, ["convert", "to-pyhf", str(hs3_from_pyhf)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == _PYHF_SPEC


def test_convert_to_pyhf_modifier_settings_file(hs3_from_pyhf, tmp_path):
    settings = tmp_path / "settings.json"
    result = runner.invoke(
        app,
        [
            "convert",
            "to-pyhf",
            str(hs3_from_pyhf),
            "--modifier-settings",
            str(settings),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text()) == _DEFAULT_SETTINGS
    assert result.stderr == ""


def test_convert_to_pyhf_likelihood_and_poi():
    result = runner.invoke(
        app,
        [
            "convert",
            "to-pyhf",
            str(_ROOT_FIXTURE),
            "--likelihood",
            "simPdf_obsData",
            "--poi",
            "mu",
        ],
    )
    assert result.exit_code == 0, result.output
    spec = json.loads(result.stdout)
    assert spec["observations"] == [{"name": "singlechannel", "data": [51.0, 48.0]}]
    assert spec["measurements"][0]["config"]["poi"] == "mu"


@pytest.mark.parametrize("parameter_set", ["default_values", "NominalParamValues"])
def test_convert_to_pyhf_parameter_set(parameter_set):
    result = runner.invoke(
        app,
        [
            "convert",
            "to-pyhf",
            str(_ROOT_FIXTURE),
            "--likelihood",
            "simPdf_obsData",
            "--parameter-set",
            parameter_set,
        ],
    )
    assert result.exit_code == 0, result.output
    parameters = json.loads(result.stdout)["measurements"][0]["config"]["parameters"]
    assert {"name": "Lumi", "fixed": True} in parameters


def test_convert_to_pyhf_unknown_parameter_set():
    result = runner.invoke(
        app,
        [
            "convert",
            "to-pyhf",
            str(_ROOT_FIXTURE),
            "--likelihood",
            "simPdf_obsData",
            "--parameter-set",
            "nope",
        ],
    )
    assert result.exit_code == 2
    assert "parameter_set='nope'" in result.stderr


def test_convert_to_pyhf_ambiguous_likelihood():
    result = runner.invoke(app, ["convert", "to-pyhf", str(_ROOT_FIXTURE)])
    assert result.exit_code == 2
    assert "choose one with likelihood=" in result.stderr
    assert "Traceback" not in result.output


def test_convert_to_pyhf_invalid_hs3_workspace(bad_workspace):
    result = runner.invoke(app, ["convert", "to-pyhf", str(bad_workspace)])
    assert result.exit_code == 2
    assert "does_not_exist" in result.stderr
    assert "Traceback" not in result.output


def test_top_level_help_describes_every_command():
    """The description above the command list names every command."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    description = result.output.split("Options")[0]
    for command in ("validate", "inspect", "NLL", "graph", "plot", "convert"):
        assert command in description


def test_convert_without_direction_shows_help():
    result = runner.invoke(app, ["convert"])
    assert "to-hs3" in result.output
    assert "to-pyhf" in result.output

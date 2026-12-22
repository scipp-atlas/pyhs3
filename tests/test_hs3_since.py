"""
Each component type is checked against the HS3 version that introduced it.

A document declares its version in ``metadata.hs3_version`` (HS3 v0.3,
Metadata,
https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/blob/v0.3/docs/chapters/2.8_metadata.md).
pyhs3 reads every version in ``SUPPORTED_HS3_VERSIONS``, and a document may
only use the types its declared version defines. Every type in pyhs3 so far
was introduced in 0.3, so these tests raise ``hs3_since`` on an existing class
to stand in for a later type.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError, ValidationInfo, field_validator

from pyhs3 import Workspace, metadata
from pyhs3.collections import DOCUMENT_HS3_VERSION, HS3Item
from pyhs3.distributions import GaussianDist
from pyhs3.distributions.histfactory.modifiers import NormSysModifier
from pyhs3.exceptions import WorkspaceValidationError
from pyhs3.likelihoods import Likelihood
from pyhs3.metadata import HS3_VERSION, SUPPORTED_HS3_VERSIONS, Metadata


def _workspace(version: str) -> dict[str, Any]:
    """A document whose ``histfactory_dist`` has one ``normsys`` modifier."""
    return {
        "metadata": {"hs3_version": version},
        "distributions": [
            {
                "type": "histfactory_dist",
                "name": "SR",
                "axes": [{"name": "x_SR", "min": 0.0, "max": 2.0, "nbins": 2}],
                "samples": [
                    {
                        "name": "bkg",
                        "data": {"contents": [50.0, 60.0]},
                        "modifiers": [
                            {
                                "name": "alpha",
                                "type": "normsys",
                                "parameters": ["alpha"],
                                "interpolation": {
                                    "type": "mult",
                                    "in": "exp",
                                    "out": None,
                                },
                                "data": {"hi": 1.1, "lo": 0.9},
                            }
                        ],
                    }
                ],
            }
        ],
    }


#: Where the ``normsys`` modifier of :func:`_workspace` sits in the document;
#: pydantic appends the union tag ``normsys`` to it.
NORMSYS_LOC = ("distributions", 0, "samples", 0, "modifiers", 0)


@pytest.fixture
def normsys_since_0_4(monkeypatch):
    """Make ``normsys`` a type that HS3 0.4 introduced."""
    monkeypatch.setattr(NormSysModifier, "hs3_since", "0.4")


@pytest.fixture
def supports_0_4(monkeypatch):
    """Let pyhs3 read HS3 0.4 documents."""
    monkeypatch.setattr(metadata, "SUPPORTED_HS3_VERSIONS", ("0.3", "0.4"))


@contextmanager
def _declared(version: str) -> Iterator[None]:
    """Validate as a workspace declaring ``version`` does."""
    token = DOCUMENT_HS3_VERSION.set(version)
    try:
        yield
    finally:
        DOCUMENT_HS3_VERSION.reset(token)


class _Recording(Workspace):
    """A workspace that records, while it validates ``misc``, the version and context in force.

    ``misc`` may hold an ``"inner"`` document, which it validates as a nested
    workspace first.
    """

    @field_validator("misc")
    @classmethod
    def _record(cls, value: Any, info: ValidationInfo) -> Any:
        if value and "inner" in value:
            Workspace(**value["inner"])
        RECORDED.append((DOCUMENT_HS3_VERSION.get(), info.context))
        return value


RECORDED: list[tuple[str | None, Any]] = []


@pytest.fixture
def recorded():
    RECORDED.clear()
    yield RECORDED
    RECORDED.clear()


def _locations(excinfo: pytest.ExceptionInfo[ValidationError]) -> list[tuple]:
    return [tuple(error["loc"]) for error in excinfo.value.errors()]


def test_supported_versions():
    assert SUPPORTED_HS3_VERSIONS == ("0.3",)
    assert SUPPORTED_HS3_VERSIONS[-1] == HS3_VERSION


def _items(cls: type[HS3Item] = HS3Item) -> Iterator[type[HS3Item]]:
    """Every subclass of ``cls`` that pyhs3 defines."""
    for sub in cls.__subclasses__():
        if sub.__module__.startswith("pyhs3."):
            yield sub
        yield from _items(sub)


def test_hs3_since_is_unset_on_the_base():
    assert HS3Item.hs3_since is None
    assert HS3Item.hs3_ref is None
    assert issubclass(GaussianDist, HS3Item)
    assert issubclass(NormSysModifier, HS3Item)
    assert issubclass(Likelihood, HS3Item)
    assert GaussianDist.hs3_since == "0.2"


@pytest.mark.parametrize("item", sorted(set(_items()), key=lambda c: c.__qualname__))
def test_each_item_names_a_known_version_and_spec_label(item):
    """A type is either outside the spec (``None``) or names an HS3 version.

    The docs build (``sphinx-build -n -W``) resolves each ``hs3_ref`` against
    the spec's published inventory, so a label it lacks fails that build.
    """
    assert item.hs3_since in {None, "0.2", "0.3"}
    assert item.hs3_ref is None or item.hs3_ref.startswith("hs3.")


def test_unset_hs3_since_is_not_checked(monkeypatch):
    """A type outside the spec has no version to check against the document."""
    monkeypatch.setattr(GaussianDist, "hs3_since", None)
    with _declared("0.3"):
        gaussian = GaussianDist.model_validate(
            {"name": "g", "x": "x", "mean": 0.0, "sigma": 1.0}
        )
    assert gaussian.hs3_since is None


@pytest.mark.usefixtures("supports_0_4")
def test_metadata_accepts_each_supported_version():
    assert Metadata(hs3_version="0.4").hs3_version == "0.4"


@pytest.mark.usefixtures("supports_0_4")
def test_metadata_matches_the_exact_version():
    with pytest.raises(ValidationError, match=r"declares hs3_version '0\.40'"):
        Metadata(hs3_version="0.40")


@pytest.mark.usefixtures("normsys_since_0_4")
def test_older_document_rejects_a_newer_type():
    with pytest.raises(ValidationError) as excinfo:
        Workspace(**_workspace("0.3"))
    message = str(excinfo.value)
    assert "normsys was added in HS3 0.4; this document declares 0.3" in message
    assert _locations(excinfo) == [(*NORMSYS_LOC, "normsys")]


@pytest.mark.usefixtures("normsys_since_0_4", "supports_0_4")
def test_document_of_the_introducing_version_loads():
    ws = Workspace(**_workspace("0.4"))
    assert ws.metadata.hs3_version == "0.4"


@pytest.mark.usefixtures("normsys_since_0_4")
def test_model_validate_rejects_a_newer_type():
    with pytest.raises(ValidationError, match=r"normsys was added in HS3 0\.4"):
        Workspace.model_validate(_workspace("0.3"))


@pytest.mark.usefixtures("normsys_since_0_4", "supports_0_4")
def test_model_validate_loads_the_introducing_version():
    assert Workspace.model_validate(_workspace("0.4")).metadata.hs3_version == "0.4"


@pytest.mark.usefixtures("normsys_since_0_4")
def test_model_validate_checks_with_a_callers_context():
    """A caller's own context does not stop the check."""
    with pytest.raises(ValidationError, match=r"normsys was added in HS3 0\.4"):
        Workspace.model_validate(_workspace("0.3"), context={"other": 1})


@pytest.mark.usefixtures("normsys_since_0_4")
def test_model_validate_json_rejects_a_newer_type():
    with pytest.raises(ValidationError, match=r"normsys was added in HS3 0\.4"):
        Workspace.model_validate_json(json.dumps(_workspace("0.3")))


@pytest.mark.usefixtures("normsys_since_0_4")
def test_object_with_attributes_declares_the_version():
    spec = _workspace("0.3")
    source = SimpleNamespace(
        metadata=SimpleNamespace(hs3_version="0.3"),
        distributions=spec["distributions"],
    )
    with pytest.raises(ValidationError, match=r"normsys was added in HS3 0\.4"):
        Workspace.model_validate(source, from_attributes=True)


def test_existing_workspace_validates_as_itself():
    ws = Workspace(**_workspace("0.3"))
    assert Workspace.model_validate(ws) is ws
    assert DOCUMENT_HS3_VERSION.get() is None


def test_callers_context_reaches_nested_validators(recorded):
    spec = _workspace("0.3")
    spec["misc"] = {"note": 1}
    _Recording.model_validate(spec, context={"mine": 1})
    assert recorded == [("0.3", {"mine": 1})]


@pytest.mark.usefixtures("supports_0_4")
def test_nested_workspace_restores_the_outer_version(recorded):
    spec = _workspace("0.3")
    spec["misc"] = {"inner": {"metadata": {"hs3_version": "0.4"}}}
    _Recording(**spec)
    assert recorded == [("0.3", None)]
    assert DOCUMENT_HS3_VERSION.get() is None


@pytest.mark.usefixtures("normsys_since_0_4")
def test_version_does_not_outlive_a_failed_validation():
    with pytest.raises(ValidationError):
        Workspace(**_workspace("0.3"))
    assert DOCUMENT_HS3_VERSION.get() is None


@pytest.mark.usefixtures("normsys_since_0_4")
def test_non_string_version_reports_only_the_version():
    """A number such as ``0.3`` is no version string; only the metadata fails."""
    with pytest.raises(ValidationError) as excinfo:
        Workspace(**_workspace(0.3))  # type: ignore[arg-type]
    assert _locations(excinfo) == [("metadata", "hs3_version")]


@pytest.mark.usefixtures("normsys_since_0_4")
@pytest.mark.parametrize("version", [b"0.3", bytearray(b"0.3")])
def test_bytes_version_is_not_a_version_string(version):
    """Bytes would otherwise validate as "0.3" with no version in force."""
    with pytest.raises(ValidationError) as excinfo:
        Workspace(**_workspace(version))  # type: ignore[arg-type]
    assert _locations(excinfo) == [("metadata", "hs3_version")]


@pytest.mark.usefixtures("normsys_since_0_4")
def test_load_rejects_a_newer_type(tmp_path):
    path = tmp_path / "ws.json"
    path.write_text(json.dumps(_workspace("0.3")), encoding="utf-8")
    with pytest.raises(
        WorkspaceValidationError,
        match=r"normsys was added in HS3 0\.4; this document declares 0\.3",
    ):
        Workspace.load(path)


@pytest.mark.usefixtures("normsys_since_0_4")
def test_metadata_instance_declares_the_version():
    spec = _workspace("0.3")
    spec["metadata"] = Metadata(hs3_version="0.3")
    with pytest.raises(ValidationError, match=r"normsys was added in HS3 0\.4"):
        Workspace(**spec)


@pytest.mark.usefixtures("normsys_since_0_4")
def test_component_without_context_is_not_checked():
    modifier = NormSysModifier(
        name="alpha",
        parameters=["alpha"],
        interpolation={"type": "mult", "in": "exp", "out": None},
        data={"hi": 1.1, "lo": 0.9},
    )
    assert modifier.hs3_since == "0.4"


@pytest.mark.usefixtures("normsys_since_0_4")
def test_unsupported_version_reports_only_the_version():
    """The version gate alone reports a version pyhs3 does not read."""
    with pytest.raises(ValidationError) as excinfo:
        Workspace(**_workspace("0.2"))
    assert _locations(excinfo) == [("metadata", "hs3_version")]


@pytest.mark.parametrize(
    "spec",
    [
        {"distributions": []},
        {"metadata": "0.3"},
        {"metadata": {"hs3_version": 3}},
        {"metadata": {}},
    ],
    ids=["missing", "not-a-mapping", "not-a-string", "no-version"],
)
def test_malformed_metadata_reports_the_metadata_error(spec):
    with pytest.raises(ValidationError) as excinfo:
        Workspace(**spec)
    assert all(loc[0] == "metadata" for loc in _locations(excinfo))


def test_versions_compare_as_integers(monkeypatch):
    """A class added in 0.10 is newer than a 0.9 document, not older."""
    gaussian = {"name": "g", "x": "x", "mean": 0.0, "sigma": 1.0}
    monkeypatch.setattr(GaussianDist, "hs3_since", "0.10")
    with (
        pytest.raises(ValidationError, match=r"gaussian_dist was added in HS3 0\.10"),
        _declared("0.9"),
    ):
        GaussianDist.model_validate(gaussian)
    with _declared("0.10"):
        assert GaussianDist.model_validate(gaussian)


def test_type_without_type_key_is_named_by_its_class(monkeypatch):
    monkeypatch.setattr(Likelihood, "hs3_since", "0.4")
    with (
        pytest.raises(
            ValidationError,
            match=r"Likelihood was added in HS3 0\.4; this document declares 0\.3",
        ),
        _declared("0.3"),
    ):
        Likelihood.model_validate({"name": "L", "distributions": [], "data": []})


def test_array_dist_factors_are_checked(monkeypatch):
    """The factors an ``array_dist`` builds are checked against the document too."""
    monkeypatch.setattr(GaussianDist, "hs3_since", "0.4")
    spec = {
        "metadata": {"hs3_version": "0.3"},
        "distributions": [
            {
                "name": "constraints",
                "type": "array_dist",
                "component_type": "gaussian_dist",
                "components": [{"x": "nom_a", "mean": "a", "sigma": 1.0}],
            }
        ],
    }
    with pytest.raises(ValidationError, match=r"gaussian_dist was added in HS3 0\.4"):
        Workspace(**spec)


def test_model_post_init_runs_once(monkeypatch):
    calls: list[Workspace] = []
    original = Workspace.model_post_init

    def counting(self, context, /):
        calls.append(self)
        original(self, context)

    monkeypatch.setattr(Workspace, "model_post_init", counting)
    ws = Workspace(**_workspace("0.3"))
    assert calls == [ws]
    calls.clear()
    ws = Workspace.model_validate(_workspace("0.3"))
    assert calls == [ws]

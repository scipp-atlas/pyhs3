"""Unit tests for the scikit-hep-testdata fetch helper in tests/skhep_data.py."""

from __future__ import annotations

import pytest
import requests
import skhep_data


@pytest.fixture
def calls(monkeypatch):
    """Record the waits between attempts instead of sleeping."""
    waits: list[float] = []
    monkeypatch.setattr(skhep_data.time, "sleep", waits.append)
    return waits


def flaky(failures: int, error: Exception):
    """A stand-in for skhep_testdata.data_path that fails ``failures`` times."""
    attempts: list[str] = []

    def data_path(name: str) -> str:
        attempts.append(name)
        if len(attempts) <= failures:
            raise error
        return f"/cache/{name}"

    return data_path, attempts


def test_retries_a_transient_http_error(monkeypatch, calls):
    data_path, attempts = flaky(2, requests.HTTPError("503 Service Unavailable"))
    monkeypatch.setattr(skhep_data.skhep_testdata, "data_path", data_path)

    assert skhep_data.data_path("file.json") == "/cache/file.json"
    assert attempts == ["file.json"] * 3
    # Exponential backoff between the attempts.
    assert calls == [2.0, 4.0]


def test_retries_a_dropped_connection(monkeypatch, calls):
    data_path, attempts = flaky(1, requests.ConnectionError("reset by peer"))
    monkeypatch.setattr(skhep_data.skhep_testdata, "data_path", data_path)

    assert skhep_data.data_path("file.json") == "/cache/file.json"
    assert len(attempts) == 2
    assert calls == [2.0]


def test_gives_up_after_the_last_attempt(monkeypatch, calls):
    data_path, attempts = flaky(10, requests.HTTPError("503 Service Unavailable"))
    monkeypatch.setattr(skhep_data.skhep_testdata, "data_path", data_path)

    with pytest.raises(requests.HTTPError, match="503"):
        skhep_data.data_path("file.json")
    assert len(attempts) == skhep_data.ATTEMPTS
    assert len(calls) == skhep_data.ATTEMPTS - 1


def test_does_not_retry_a_missing_file(monkeypatch, calls):
    data_path, attempts = flaky(10, FileNotFoundError("nope.json"))
    monkeypatch.setattr(skhep_data.skhep_testdata, "data_path", data_path)

    with pytest.raises(FileNotFoundError):
        skhep_data.data_path("nope.json")
    assert len(attempts) == 1
    assert calls == []

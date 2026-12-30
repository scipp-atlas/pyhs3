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


def test_download_all_fetches_every_file(monkeypatch):
    monkeypatch.setattr(skhep_data, "data_path", lambda name: f"/cache/{name}")

    assert skhep_data.download_all() == [f"/cache/{f}" for f in skhep_data.FILES]


class Reporter:
    """A stand-in for pytest's terminal reporter that records its lines."""

    def __init__(self):
        self.lines: list[str] = []

    def write_line(self, line, **_markup):
        self.lines.append(line)


class Options:
    """A stand-in for pytest.Config that answers getoption from a dict."""

    def __init__(self, **options):
        self.options = options
        self.reporter = Reporter()
        self.pluginmanager = self

    def getoption(self, name, default=None):
        return self.options.get(name, default)

    def get_plugin(self, name):
        assert name == "terminalreporter"
        return self.reporter


@pytest.fixture
def downloads(monkeypatch):
    """Count download_all calls instead of downloading."""
    count: list[None] = []
    monkeypatch.setattr(skhep_data, "download_all", lambda: count.append(None))
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    return count


def test_controller_downloads_before_starting_workers(downloads):
    skhep_data.download_before_workers(Options(dist="worksteal"))
    assert len(downloads) == 1


def test_worker_does_not_download(monkeypatch, downloads):
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    skhep_data.download_before_workers(Options(dist="worksteal"))
    assert downloads == []


@pytest.mark.parametrize("options", [{}, {"dist": "no"}])
def test_single_process_run_downloads_lazily(downloads, options):
    skhep_data.download_before_workers(Options(**options))
    assert downloads == []


@pytest.mark.parametrize(
    "error",
    [requests.ConnectionError("no network"), PermissionError("in use")],
    ids=["offline", "file_in_use"],
)
def test_failed_download_warns_and_lets_the_run_continue(monkeypatch, error):
    def download_all():
        raise error

    monkeypatch.setattr(skhep_data, "download_all", download_all)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    config = Options(dist="worksteal")

    skhep_data.download_before_workers(config)
    (line,) = config.reporter.lines
    assert line.startswith("WARNING: ")
    assert str(error) in line
    # It says how to fill the cache without the network.
    assert "--from" in line
    assert str(skhep_data.skhep_testdata.data.cache_path()) in line


@pytest.fixture
def source(tmp_path):
    """A directory holding a copy of every file the tests use."""
    directory = tmp_path / "source"
    directory.mkdir()
    for name in skhep_data.FILES:
        (directory / name).write_text(name)
    return directory


def test_fill_from_copies_every_file_into_the_cache(tmp_path, source):
    cache = tmp_path / "cache"
    cache.mkdir()

    paths = skhep_data.fill_from(source, cache)
    assert paths == [cache / name for name in skhep_data.FILES]
    for name in skhep_data.FILES:
        assert (cache / name).read_text() == name


def test_fill_from_names_a_file_the_directory_lacks(tmp_path, source):
    missing = skhep_data.FILES[0]
    (source / missing).unlink()

    with pytest.raises(FileNotFoundError, match=missing):
        skhep_data.fill_from(source, tmp_path)


def test_main_fills_the_cache_from_a_directory(monkeypatch, tmp_path, source, capsys):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(skhep_data.skhep_testdata.data, "cache_path", lambda: cache)

    skhep_data.main(["--from", str(source)])
    assert capsys.readouterr().out.split() == [
        str(cache / name) for name in skhep_data.FILES
    ]


def test_main_downloads_without_arguments(monkeypatch, capsys):
    monkeypatch.setattr(skhep_data, "download_all", lambda: ["/cache/a", "/cache/b"])

    skhep_data.main([])
    assert capsys.readouterr().out.split() == ["/cache/a", "/cache/b"]

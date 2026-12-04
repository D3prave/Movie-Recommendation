"""data_sync: encryption round trip and the app's download logic, with a fake HTTP session."""

import os
import time

import pytest
import requests

import data_sync as ds

KEY = "correct horse battery staple"


class FakeResponse:
    def __init__(self, content=b"", status=200):
        self.content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.urls = []

    def get(self, url, timeout):
        self.urls.append(url)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_round_trip():
    token = ds.encrypt_bytes(b"movies", KEY)
    assert b"movies" not in token
    assert ds.decrypt_bytes(token, KEY) == b"movies"


def test_wrong_key_is_rejected():
    with pytest.raises(ValueError):
        ds.decrypt_bytes(ds.encrypt_bytes(b"movies", KEY), "wrong")


def test_disabled_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA_KEY", raising=False)
    session = FakeSession(FakeResponse(b""))
    assert ds.sync_file(tmp_path / "movies.parquet", session=session) == "disabled"
    assert session.urls == []


def test_downloads_and_decrypts(tmp_path):
    session = FakeSession(FakeResponse(ds.encrypt_bytes(b"new data", KEY)))
    path = tmp_path / "movies.parquet"
    assert ds.sync_file(path, passphrase=KEY, repo="me/repo", session=session) == "updated"
    assert path.read_bytes() == b"new data"
    assert session.urls == ["https://github.com/me/repo/releases/download/data/movies.parquet.enc"]


def test_recent_file_is_not_downloaded_again(tmp_path):
    path = tmp_path / "movies.parquet"
    path.write_bytes(b"local")
    session = FakeSession(FakeResponse(ds.encrypt_bytes(b"new", KEY)))
    assert ds.sync_file(path, passphrase=KEY, session=session) == "fresh"
    assert path.read_bytes() == b"local" and session.urls == []


def test_old_file_is_replaced(tmp_path):
    path = tmp_path / "movies.parquet"
    path.write_bytes(b"old")
    old = time.time() - ds.MAX_AGE - 60
    os.utime(path, (old, old))
    session = FakeSession(FakeResponse(ds.encrypt_bytes(b"new", KEY)))
    assert ds.sync_file(path, passphrase=KEY, session=session) == "updated"
    assert path.read_bytes() == b"new"


@pytest.mark.parametrize("response", [
    FakeResponse(status=404),
    requests.ConnectionError("offline"),
    FakeResponse(ds.encrypt_bytes(b"new", "another key")),
])
def test_failure_keeps_the_existing_file(tmp_path, response):
    path = tmp_path / "movies.parquet"
    path.write_bytes(b"old")
    old = time.time() - ds.MAX_AGE - 60
    os.utime(path, (old, old))
    status = ds.sync_file(path, passphrase=KEY, session=FakeSession(response))
    assert status.startswith("failed")
    assert path.read_bytes() == b"old"
    # The timestamp moves on, so a broken download isn't retried on every page load.
    assert time.time() - path.stat().st_mtime < 60


def test_missing_optional_file_stays_missing(tmp_path):
    path = tmp_path / "cf.npz"
    status = ds.sync_file(path, passphrase=KEY, session=FakeSession(FakeResponse(status=404)))
    assert status.startswith("failed") and not path.exists()


def test_cli_encrypt_decrypt(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_KEY", KEY)
    src, enc, out = tmp_path / "a.parquet", tmp_path / "a.enc", tmp_path / "b.parquet"
    src.write_bytes(b"payload")
    ds.main(["encrypt", str(src), str(enc)])
    ds.main(["decrypt", str(enc), str(out)])
    assert out.read_bytes() == b"payload"

"""The checkpoint cache: downloaded once, compared with the remote file at most once a day, downloaded again when it
changed, and used as is offline. On a file:// URL (no network)."""

import os
import time

import pytest

from bbdop import checkpoint


@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "CACHE", tmp_path / "cache")
    src = tmp_path / "model.pt"
    src.write_text("v1")
    state = {"version": "1", "probes": 0}

    def version(url):
        state["probes"] += 1
        return state["version"]

    monkeypatch.setattr(checkpoint, "_remote_version", version)
    return src, state


def _age_stamp(path):
    stamp = path.with_name(path.name + ".version")
    old = time.time() - checkpoint.CHECK_EVERY_S - 1
    os.utime(stamp, (old, old))


def test_cached_copy_is_not_probed_within_a_day(remote):
    src, state = remote
    p = checkpoint.fetch(src.as_uri())
    assert p.read_text() == "v1" and state["probes"] == 1
    src.write_text("v2")
    state["version"] = "2"
    assert checkpoint.fetch(src.as_uri()).read_text() == "v1" and state["probes"] == 1  # no probe yet
    _age_stamp(p)
    assert checkpoint.fetch(src.as_uri()).read_text() == "v2" and state["probes"] == 2  # changed: downloaded again


def test_offline_uses_the_cached_copy(remote):
    src, state = remote
    p = checkpoint.fetch(src.as_uri())
    _age_stamp(p)
    state["version"] = None
    assert checkpoint.fetch(src.as_uri()).read_text() == "v1" and state["probes"] == 2
    assert checkpoint.fetch(src.as_uri()).read_text() == "v1" and state["probes"] == 2  # not probed again today


def test_refresh_downloads_again(remote):
    src, _ = remote
    checkpoint.fetch(src.as_uri())
    src.write_text("v2")
    assert checkpoint.fetch(src.as_uri(), refresh=True).read_text() == "v2"

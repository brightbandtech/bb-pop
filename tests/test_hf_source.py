"""Checkpoint sources: model names resolve to the Hugging Face release by default, hf:// URLs fetch config.json
before the weights, and other paths and URLs are left alone. No network."""

import pytest

from bbpop import checkpoint


def test_names_default_to_the_hf_release(monkeypatch):
    for k in ("BBPOP_WEIGHTS", "BBPOP_HF_REPO", "BBPOP_HF_REVISION"):
        monkeypatch.delenv(k, raising=False)
    url = checkpoint.model_path("bb-dop")
    assert url == f"hf://{checkpoint.HF_REPO}@{checkpoint.HF_REVISION}/bb-dop.pt"
    monkeypatch.setenv("BBPOP_HF_REVISION", "abc123")  # read at each call, not at import
    assert checkpoint.model_path("bb-dop") == f"hf://{checkpoint.HF_REPO}@abc123/bb-dop.pt"


def test_weights_and_paths(monkeypatch):
    monkeypatch.setenv("BBPOP_WEIGHTS", "gs://b/models")
    assert checkpoint.model_path("bb-pop") == "gs://b/models/bb-pop.pt"
    assert checkpoint.model_path("bb-dop", "/data/w/") == "/data/w/bb-dop.pt"
    assert checkpoint.model_path("gs://b/new/checkpoint.pt") == "gs://b/new/checkpoint.pt"
    assert checkpoint.model_path("./x.pt", "/ignored") == "./x.pt"


@pytest.mark.parametrize(
    "url, parts",
    [
        ("hf://org/repo@abc123/bb-dop.pt", ("org/repo", "abc123", "bb-dop.pt")),
        ("hf://org/repo/sub/bb-pop.pt", ("org/repo", checkpoint.HF_REVISION, "sub/bb-pop.pt")),
    ],
)
def test_split_hf(url, parts):
    assert checkpoint._split_hf(url) == parts


def test_split_hf_needs_a_file():
    with pytest.raises(ValueError, match="expected hf://"):
        checkpoint._split_hf("hf://org/repo@main")


@pytest.fixture
def hub(monkeypatch, tmp_path):
    import huggingface_hub

    state = {"calls": [], "config": True}

    def download(repo, name, revision=None, force_download=False):
        if name == "config.json" and not state["config"]:
            from huggingface_hub.errors import EntryNotFoundError

            raise EntryNotFoundError("no config.json")
        state["calls"].append((repo, name, revision, force_download))
        return str(tmp_path / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return state


def test_hf_fetches_config_json_first(hub, tmp_path):
    assert checkpoint.fetch("hf://org/repo@abc123/bb-dop.pt").name == "bb-dop.pt"
    assert hub["calls"] == [("org/repo", "config.json", "abc123", False), ("org/repo", "bb-dop.pt", "abc123", False)]


def test_hf_refresh_and_no_config_json(hub):
    hub["config"] = False
    checkpoint.fetch("hf://org/repo@abc123/bb-dop.pt", refresh=True)
    assert hub["calls"] == [("org/repo", "bb-dop.pt", "abc123", True)]


@pytest.fixture
def snapshot(monkeypatch, tmp_path):
    import huggingface_hub

    seen = {}

    def download(repo, revision=None, allow_patterns=None):
        seen.update(repo=repo, revision=revision, patterns=allow_patterns)
        (tmp_path / "demo").mkdir(exist_ok=True)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return seen


def test_demo_downloads_config_json_and_demo(snapshot, monkeypatch, tmp_path):
    monkeypatch.delenv("BBPOP_HF_REPO", raising=False)
    monkeypatch.setenv("BBPOP_HF_REVISION", "abc123")
    assert checkpoint.fetch_demo() == tmp_path / "demo"
    assert snapshot == {"repo": checkpoint.HF_REPO, "revision": "abc123", "patterns": ["config.json", "demo/*"]}
    checkpoint.fetch_demo("/local/weights/bb-dop.pt")  # not on Hugging Face: the default repo
    assert snapshot["repo"] == checkpoint.HF_REPO


def test_demo_follows_hf_weights(snapshot):
    checkpoint.fetch_demo("hf://org/other@v2/bb-dop.pt")
    assert (snapshot["repo"], snapshot["revision"]) == ("org/other", "v2")


def test_offline_errors_are_explained(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    def offline(*args, **kwargs):
        raise LocalEntryNotFoundError("offline and not in the cache")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    with pytest.raises(RuntimeError, match="--weights / BBPOP_WEIGHTS"):
        checkpoint.fetch("hf://org/repo@abc123/bb-dop.pt")
    with pytest.raises(RuntimeError, match="BBPOP_HF_REPO") as e:
        checkpoint.fetch_demo()
    assert "BBPOP_WEIGHTS" not in str(e.value)


def test_demo_cli_rejects_bad_arguments(monkeypatch, tmp_path, capsys):
    from bbpop import forecast

    def no_io(*args, **kwargs):
        raise AssertionError("argument errors must come before any download or read")

    monkeypatch.setattr(checkpoint, "fetch_demo", no_io)
    monkeypatch.setattr(checkpoint, "load", no_io)
    monkeypatch.setattr(forecast, "ObservationSource", no_io)
    bad = (["--demo", "--obs-root", "/x"], ["--demo", "--init", "2025-07-01T00"], [], ["--demo", "--steps", "0"])
    for argv in bad:
        with pytest.raises(SystemExit):
            forecast.main([*argv, "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert all(m in err for m in ("leave out --obs-root", "inputs for", "give --init", "--steps must be >= 1"))


def test_demo_cli_accepts_the_demo_init_in_any_spelling(monkeypatch, tmp_path):
    from bbpop import forecast

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(checkpoint, "fetch_demo", stop)
    for init in ("2026-08-07T00", "2026-08-07T00:00", "2026-08-07T00:00:00"):
        with pytest.raises(Stop):  # got past argument checking to the download
            forecast.main(["--demo", "--init", init, "--out", str(tmp_path)])

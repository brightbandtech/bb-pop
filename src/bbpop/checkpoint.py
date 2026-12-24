"""Load a released model: one file holding the weights and everything inference needs.

A checkpoint is a dict (torch.save; loaded with weights_only=True):

  format      "bbdop/1", or "bbdop/2" with V-wind decoders
  model       name ("BB-DOP" / "BB-POP"), description, probabilistic, training data version, source step
  config      the network's ModelConfig
  weights     state dict (the trained weights)
  schema      per product: value and meta channel names, which meta are decoder query, mask layout
  stats       per channel mean and std (normalisation)
  geography   (H, W) land-sea fraction and orography (km): the encoder's static inputs
  inputs      read-time rules: QC masks, known-bad frames, the sonde product (per-level drift as offsets),
              products never input (decoded only)
  outputs     products whose decoders were never trained (inputs only): left out of forecasts
  obs_noise   per value channel, the learned per-report observation noise sigma (normalised units), or absent

`load(path_or_url, device)` returns a `Model`: the network plus all of the above.
"""

from __future__ import annotations

import dataclasses
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from bbpop.data import Schema, Stats, statics_fields
from bbpop.model.graph import GPU_TYPES
from bbpop.model.net import ModelConfig, Net

# "bbdop/2" adds the V-wind decoders (config `v_decoders`); "bbdop/1" checkpoints have none.
FORMATS = ("bbdop/1", "bbdop/2")
CACHE = Path(os.environ.get("BBPOP_CACHE", Path.home() / ".cache" / "bbpop"))
CHECK_EVERY_S = 24 * 3600  # a cached checkpoint is compared with the remote file at most this often

# The released checkpoints: a Hugging Face model repo, at the tag of the release.
# BBPOP_HF_REPO / BBPOP_HF_REVISION override them (read at each call).
HF_REPO = "brightband/bb-pop"
HF_REVISION = "v0.1"
HF = "hf://"
MODELS = {"bb-dop": "bb-dop.pt", "bb-pop": "bb-pop.pt"}  # model name -> checkpoint file
# demo/ in the same repo: the 4 input frames of every product for one init, as local stores (<product>.zarr)
DEMO_INIT = "2026-08-07T00"
DEMO_STEPS = 2  # 12 h


def model_path(name: str, weights: str | None = None) -> str:
    """The checkpoint for a model name: `<weights>/<file>` (a directory, gs:// / https:// prefix or hf:// repo; or
    BBPOP_WEIGHTS), by default the Hugging Face repo HF_REPO at HF_REVISION. Anything else is taken as a path or URL."""
    if name not in MODELS:
        return name
    hf = f"{HF}{os.environ.get('BBPOP_HF_REPO', HF_REPO)}@{os.environ.get('BBPOP_HF_REVISION', HF_REVISION)}"
    base = weights or os.environ.get("BBPOP_WEIGHTS") or hf
    return f"{base.rstrip('/')}/{MODELS[name]}"


def _split_hf(url: str) -> tuple[str, str, str]:
    """hf://<org>/<repo>[@<revision>]/<file> -> (org/repo, revision (default HF_REVISION), file)."""
    parts = url[len(HF) :].strip("/").split("/")
    if len(parts) < 3:
        raise ValueError(f"{url}: expected hf://<org>/<repo>[@<revision>]/<file>")
    repo, _, rev = parts[1].partition("@")
    return f"{parts[0]}/{repo}", rev or os.environ.get("BBPOP_HF_REVISION", HF_REVISION), "/".join(parts[2:])


def fetch_hf(url: str, refresh: bool = False) -> Path:
    """A local copy of a file in a Hugging Face model repo, from the Hugging Face cache (HF_HOME). config.json is
    fetched first: it is empty, and only there for the Hub's download count; settings come from the checkpoint.
    A repo without config.json is read all the same; refresh downloads the checkpoint again. Private repos use the
    `hf auth login` token; public ones need none."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    repo, rev, name = _split_hf(url)
    try:
        try:
            hf_hub_download(repo, "config.json", revision=rev)
        except EntryNotFoundError as e:
            if isinstance(e, LocalEntryNotFoundError):  # offline, or the Hub unreachable: not a missing file
                raise
            # else only there for the download count
        return Path(hf_hub_download(repo, name, revision=rev, force_download=refresh))
    except _hf_errors() as e:
        raise _hf_error(
            name,
            repo,
            rev,
            e,
            "or give --weights / BBPOP_WEIGHTS (a directory, gs:// or https:// prefix holding the checkpoint)",
        ) from e


def fetch_demo(model_url: str | None = None) -> Path:
    """The demo inputs (demo/ of a Hugging Face repo, with config.json for the download count), downloaded into
    the Hugging Face cache; returns the observation root holding <product>.zarr. They come from the repo and
    revision of `model_url` when it is hf://, so the weights and the inputs match; else from the default repo
    (BBPOP_HF_REPO / BBPOP_HF_REVISION)."""
    from huggingface_hub import snapshot_download

    if model_url and model_url.startswith(HF):
        repo, rev, _ = _split_hf(model_url)
    else:
        repo = os.environ.get("BBPOP_HF_REPO", HF_REPO)
        rev = os.environ.get("BBPOP_HF_REVISION", HF_REVISION)
    try:
        root = Path(snapshot_download(repo, revision=rev, allow_patterns=["config.json", "demo/*"]))
    except _hf_errors() as e:
        raise _hf_error(
            "demo/",
            repo,
            rev,
            e,
            "or choose the repo with --weights hf://<org>/<repo>[@<revision>] or BBPOP_HF_REPO / BBPOP_HF_REVISION",
        ) from e
    if not (root / "demo").is_dir():
        raise RuntimeError(f"the Hugging Face repo {repo} at revision {rev} has no demo/")
    return root / "demo"


def _hf_errors() -> tuple[type[Exception], ...]:
    """What a Hub download raises when it cannot get the file: an HTTP error (missing repo, revision or file; no
    access), no copy in the cache while offline, or no connection."""
    import httpx
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    return HfHubHTTPError, LocalEntryNotFoundError, httpx.TransportError


def _hf_error(name: str, repo: str, rev: str, e: Exception, hint: str) -> RuntimeError:
    return RuntimeError(
        f"cannot download {name} from the Hugging Face repo {repo} at revision {rev}: {e}\n"
        f"If the repo is private, log in with `hf auth login`; {hint}"
    )


@dataclasses.dataclass
class Model:
    net: Net
    name: str
    info: dict
    schema: Schema
    stats: Stats
    statics: np.ndarray  # (S, H, W) float32
    statics_names: list[str]
    inputs: dict
    outputs: dict
    device: torch.device
    obs_noise: np.ndarray | None = None  # (C,) per-report observation noise sigma, normalised units (BB-POP)

    @property
    def probabilistic(self) -> bool:
        return bool(self.net.cfg.e_noise_dim or self.net.cfg.p_noise_dim)

    @property
    def grid_shape(self) -> tuple[int, int]:
        return tuple(self.net.cfg.grid_shape)

    @property
    def output_products(self) -> list[str]:
        """Products the model forecasts (trained decoders)."""
        skip = set(self.outputs.get("untrained", ()))
        return [p for p in self.schema.names if p not in skip]


def _remote_version(url: str) -> str | None:
    """The remote file's version (GCS generation / md5, or the HTTP ETag / Last-Modified); None if unreachable."""
    try:
        if url.startswith("gs://"):
            import gcsfs

            info = gcsfs.GCSFileSystem(token="google_default").info(url)
            return str(info.get("generation") or info.get("md5Hash") or info.get("size"))
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            return r.headers.get("ETag") or r.headers.get("Last-Modified") or r.headers.get("Content-Length")
    except Exception:  # noqa: BLE001 - offline or unreadable: fall back to the cached copy
        return None


def fetch(path_or_url: str, refresh: bool = False) -> Path:
    """A local file for a path, gs:// URL or http(s) URL, downloaded into BBPOP_CACHE. A cached copy is compared
    with the remote file at most once a day (CHECK_EVERY_S) and downloaded again when it has changed, or always with
    refresh; offline, the cached copy is used as is. hf:// URLs go through the Hugging Face cache (fetch_hf)."""
    if "://" not in path_or_url:
        return Path(path_or_url)
    if path_or_url.startswith(HF):
        return fetch_hf(path_or_url, refresh)
    dest = CACHE / path_or_url.split("://", 1)[1].replace("/", "_")
    stamp = dest.with_name(dest.name + ".version")  # the remote version cached; its mtime: when last compared
    if dest.exists() and not refresh:
        if stamp.exists() and time.time() - stamp.stat().st_mtime < CHECK_EVERY_S:
            return dest
        version = _remote_version(path_or_url)
        if version is None:  # offline: keep the cached copy, and compare again after CHECK_EVERY_S
            if stamp.exists():
                stamp.touch()
            return dest
        if not stamp.exists() or version == stamp.read_text():  # unstamped: cached before versions, taken as current
            stamp.write_text(version)
            return dest
    else:
        version = _remote_version(path_or_url)
    CACHE.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=CACHE, prefix=dest.name + ".", suffix=".part")  # unique: concurrent fetches
    os.close(fd)
    try:
        if path_or_url.startswith("gs://"):
            import gcsfs

            gcsfs.GCSFileSystem(token="google_default").get(path_or_url, tmp)
        else:
            urllib.request.urlretrieve(path_or_url, tmp)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if version is not None:
        stamp.write_text(version)
    return dest


def load(path_or_url: str, device: str | torch.device | None = None) -> Model:
    """A model from a name (bb-dop, bb-pop: the released checkpoint, see model_path), a path or a URL; on the GPU
    (CUDA or Intel XPU) when there is one, unless `device` says otherwise."""
    path_or_url = model_path(path_or_url)
    device = torch.device(device or next((d for d in GPU_TYPES if getattr(torch, d).is_available()), "cpu"))
    ck = torch.load(fetch(path_or_url), map_location="cpu", weights_only=True)
    if ck.get("format") not in FORMATS:
        raise ValueError(f"{path_or_url}: format {ck.get('format')!r} is not one of {FORMATS}")
    c = dict(ck["config"])
    c["groups"] = {int(k): v for k, v in c["groups"].items()}
    c["v_decoders"] = {int(k): v for k, v in c.get("v_decoders", {}).items()}
    if bool(c["v_decoders"]) != (ck["format"] == "bbdop/2"):
        raise ValueError(
            f"{path_or_url}: a {ck['format']} checkpoint {'with' if c['v_decoders'] else 'without'} V decoders"
        )
    net = Net(ModelConfig(**c))
    net.load_state_dict(ck["weights"])
    net = net.to(device).eval()
    schema = Schema.from_list(ck["schema"])
    if schema.meta_known_future != list(net.cfg.known_future):
        raise ValueError("schema and config disagree on the decoder query")
    geo = {k: v.numpy() for k, v in ck["geography"].items()}
    statics, names = statics_fields(geo, tuple(net.cfg.grid_shape))
    return Model(
        net=net,
        name=ck["model"]["name"],
        info=ck["model"],
        schema=schema,
        stats=Stats(ck["stats"]),
        statics=statics,
        statics_names=names,
        inputs=ck["inputs"],
        outputs=ck["outputs"],
        device=device,
        obs_noise=ck["obs_noise"]["sigma"].float().numpy() if ck.get("obs_noise") else None,
    )

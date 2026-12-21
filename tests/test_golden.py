"""The release against the training code: reference forecasts ("goldens") the training code made with the same
inputs, the same noise draws and the same forecast-frame query, compared within the tolerances in the golden
index (docs/testing.md). fp32 cases run on any device; bf16 cases need CUDA (bf16 autocast, as in training)."""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest
import torch

from bbdop import checkpoint, forecast
from conftest import SHIPPED, golden_arrays, golden_errors, golden_file, golden_model, golden_model_file

pytestmark = pytest.mark.golden
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _inputs(g: dict, n: int) -> dict:
    return {
        "values": g["values"],
        "valid": g["valid"],
        "meta": g["meta"][:n],
        "future_meta": g["meta"][n:],
        "time_feats": g["time_feats"],
        "time_feats_extra": g["time_feats_extra"],
    }


def _init(g: dict, n: int) -> np.datetime64:
    return np.datetime64(int(g["times"][n - 1]), "ns")


def _skip_unless_runnable(case: dict) -> None:
    if case["precision"] == "bf16" and DEVICE != "cuda":
        pytest.skip("bf16 cases need CUDA")
    if case.get("gpu_only") and DEVICE != "cuda":
        pytest.skip("long case: GPU only")


def error_scale(model_name: str, model) -> np.ndarray:
    """Per value channel, the model's 12 h forecast error against observations (normalised units, from the golden
    bundle's forecast_error_12h.json); channels with too few observations take the model's 5th percentile."""
    rmse = golden_errors()[model_name]["rmse"]
    floor = float(np.percentile(list(rmse.values()), 5))
    return np.array([rmse.get(ch, floor) for ch in model.schema.value_channels])


def trained(model) -> np.ndarray:
    skip = set(model.outputs.get("untrained", ()))
    return np.array([ch.split("/", 1)[0] not in skip for ch in model.schema.value_channels])


def tier(case: dict, tolerances: dict) -> dict:
    """ "same": the reference ran the attention kernel this run uses (compiled flex_attention on CUDA, exact eager
    attention on the CPU), so only float rounding differs; "cross": it ran the other one. flex_attention's fp32
    results differ from exact attention by ~1 % of the 12 h forecast error (less than bf16 vs fp32)."""
    ref = case.get("reference_device", "cuda")
    return tolerances["same" if ref == DEVICE else "cross"]


def check(ratios: np.ndarray, biggest: float, tol: dict) -> bool:
    return (
        float(ratios.max()) <= tol["ratio_max"]
        and float(np.median(ratios)) <= tol.get("ratio_median", tol["ratio_max"])
        and biggest <= tol["max"]
    )


def forecast_errors(fc: np.ndarray, gold: np.ndarray, scale: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, float]:
    """Per channel, the rms difference over members, steps and cells as a fraction of the channel's 12 h forecast
    error; and the largest single difference in normalised units."""
    d = (fc - gold).astype(np.float64)[:, :, keep]
    return np.sqrt((d**2).mean(axis=(0, 1, 3, 4))) / scale[keep], float(np.abs(d).max())


@pytest.fixture(scope="module")
def runs():
    return {}


def _run(case: dict, runs: dict):
    if case["name"] not in runs:
        model = golden_model(case["model"], DEVICE)
        g = golden_arrays(case)
        n = model.net.cfg.n_history
        fc = forecast.run_from_inputs(
            model,
            _inputs(g["inputs"], n),
            _init(g["inputs"], n),
            case["steps"],
            members=case["members"],
            seed=case["seed"],
            precision=case["precision"],
            noise=g["noise"],
        )
        runs.clear()  # one case's latents at a time
        runs[case["name"]] = (fc, g)
    return runs[case["name"]]


def test_forecast_matches_golden(case, tolerances, runs):
    _skip_unless_runnable(case)
    fc, g = _run(case, runs)
    model = fc.model
    keep = trained(model)
    ratios, biggest = forecast_errors(fc.frames(), g["forecast"], error_scale(case["model"], model), keep)
    names = np.array(model.schema.value_channels)[keep]
    tol = tier(case, tolerances)
    summary = {
        "median": float(np.median(ratios)),
        "worst": float(ratios.max()),
        "channel": names[ratios.argmax()],
        "max": biggest,
        "tolerance": tol,
    }
    print(case["name"], summary)
    assert check(ratios, biggest, tol), summary


def test_points_match_golden(case, tolerances, runs):
    _skip_unless_runnable(case)
    fc, g = _run(case, runs)
    pts, model = g["points"], fc.model
    scale = dict(zip(model.schema.value_channels, error_scale(case["model"], model)))
    stats = model.stats
    ratio, biggest = {}, 0.0
    for key in sorted({k.rsplit("/", 1)[0] for k in pts}):
        product, group = key.split("@")
        t = pts[f"{key}/time"].astype("datetime64[ns]")
        # decode starts at frame 1's window (init + 3 h); earlier points are moved there and not scored. Every point
        # stays in the call: a different point count can pick a different GPU kernel (bf16 rounding).
        first = fc.init_time + np.timedelta64(3, "h")
        keep = t >= first
        out = fc.decode(
            product,
            pts[f"{key}/lat"],
            pts[f"{key}/lon"],
            np.where(keep, t, first),
            group=group or None,
            members=[0],
        )
        for ch, v in out.items():
            name = f"{product}/{ch}"
            ref = pts[f"{key}/{ch}"][..., keep]
            d = (v[0][..., keep] - ref) / stats.value_std[stats.value_channels.index(name)]  # normalised
            ratio[f"{key}/{ch}"] = float(np.sqrt((d.astype(np.float64) ** 2).mean()) / scale[name])
            biggest = max(biggest, float(np.abs(d).max()))
    tol = tier(case, tolerances)
    worst = max(ratio, key=ratio.get)
    summary = {
        "median": float(np.median(list(ratio.values()))),
        "worst": ratio[worst],
        "channel": worst,
        "max": biggest,
        "tolerance": tol,
    }
    print(case["name"], "points", summary)
    assert check(np.array(list(ratio.values())), biggest, tol), summary


@pytest.mark.stores
def test_inputs_match_golden(case):
    """The release's read path (QC masks, bad frames, sonde level offsets, normalisation, the neutral forecast-frame
    query) gives the training code's batch exactly."""
    from bbdop.data import ObservationSource

    if not case.get("check_inputs"):
        pytest.skip("inputs are checked on one case per model and init")
    import yaml

    root, stores = os.environ.get("BBDOP_OBS"), os.environ.get("BBDOP_STORES")  # default: the published stores
    urls = None
    if stores:
        with open(stores) as fh:
            urls = yaml.safe_load(fh)
    obs = ObservationSource(root, urls)
    if not (root or urls):  # the published stores: skip only if they cannot be reached (no login, no network)
        from bbdop.data import _arraylake_store, _split_arraylake

        repo, ref, _ = _split_arraylake(obs.root)
        try:
            _arraylake_store(repo, ref)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"cannot open the published stores ({obs.root}): {type(e).__name__}: {e}")
    model = golden_model(case["model"], "cpu")
    n = model.net.cfg.n_history
    g = golden_arrays(case)["inputs"]
    mine = forecast.build_inputs(model, obs, _init(g, n), case["steps"])
    for k, ref in _inputs(g, n).items():
        np.testing.assert_array_equal(mine[k], ref, err_msg=k)


@pytest.mark.parametrize("name", sorted(SHIPPED))
def test_goldens_cover_the_shipped_checkpoint(name):
    """The bundle's checkpoint for each shipped model is the file `checkpoint.load(name)` downloads (same SHA-256),
    so the golden cases test what users run."""
    url = checkpoint.model_path(name)
    if not url.startswith(checkpoint.HF):
        pytest.skip(f"{name}: weights from {url}, not Hugging Face")
    from huggingface_hub import HfApi
    from huggingface_hub.errors import OfflineModeIsEnabled

    repo, rev, file = checkpoint._split_hf(url)
    try:
        found = HfApi().get_paths_info(repo, [file], revision=rev)
    except (*checkpoint._hf_errors(), OfflineModeIsEnabled) as e:  # offline, or no access to the repo
        pytest.skip(f"cannot read {url} ({type(e).__name__}): offline, or no access (`hf auth login`)")
    info = found[0] if found else None
    assert info is not None and getattr(info, "lfs", None), f"{url}: no such file in {repo} at revision {rev}"
    h = hashlib.sha256()
    with open(golden_file(golden_model_file(SHIPPED[name])), "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    assert h.hexdigest() == info.lfs.sha256, f"{name}: the golden bundle's {SHIPPED[name]} is not {url}"


def test_write_matches_run(case, runs, tmp_path):
    """forecast.write (the CLI's path: each frame decoded during the rollout and written to zarr, no latents kept)
    gives exactly the datasets of run + to_xarray, observation noise included where the model has it."""
    import xarray as xr

    _skip_unless_runnable(case)
    fc, g = _run(case, runs)
    noisy = fc.model.obs_noise is not None
    forecast.write_from_inputs(
        fc.model,
        _inputs(g["inputs"], fc.model.net.cfg.n_history),
        fc.init_time,
        case["steps"],
        str(tmp_path),
        members=case["members"],
        seed=case["seed"],
        precision=case["precision"],
        obs_noise=noisy,
        noise=g["noise"],
    )
    for name, want in fc.to_xarray(obs_noise=noisy).items():
        xr.testing.assert_identical(xr.open_zarr(tmp_path / f"{name}.zarr").load(), want)


def test_member_chunks(case, tolerances, runs, tmp_path):
    """One member at a time (chunk=1: several chunks advancing together, decoded chunk by chunk) still matches the
    golden forecast, and write still equals run + to_xarray."""
    import xarray as xr

    _skip_unless_runnable(case)
    if case["members"] < 2:
        pytest.skip("one member: a single chunk")
    if case["precision"] == "bf16":
        pytest.skip("bf16 kernels round differently at another batch size (about 1% of the 12 h error by 3 days)")
    _, g = _run(case, runs)
    model = golden_model(case["model"], DEVICE)
    n = model.net.cfg.n_history
    inputs, init = _inputs(g["inputs"], n), _init(g["inputs"], n)
    kw = {
        "members": case["members"],
        "seed": case["seed"],
        "precision": case["precision"],
        "chunk": 1,
        "noise": g["noise"],
    }
    fc = forecast.run_from_inputs(model, inputs, init, case["steps"], **kw)
    keep = trained(model)
    ratios, biggest = forecast_errors(fc.frames(), g["forecast"], error_scale(case["model"], model), keep)
    assert check(ratios, biggest, tier(case, tolerances)), (float(ratios.max()), biggest)
    noisy = model.obs_noise is not None
    forecast.write_from_inputs(model, inputs, init, case["steps"], str(tmp_path), obs_noise=noisy, **kw)
    for name, want in fc.to_xarray(obs_noise=noisy).items():
        xr.testing.assert_identical(xr.open_zarr(tmp_path / f"{name}.zarr").load(), want)

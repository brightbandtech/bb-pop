"""Shared fixtures. Golden tests read a golden bundle from BBPOP_GOLDENS (a local directory or a gs:// / https://
prefix) laid out as

    index.json                {"models": {name: "models/<file>.pt"}, "cases": [{"name", "model", "dir", "precision",
                               "device", "init", "steps", "members", "seed"}], "tolerances": {...}}
    models/<file>.pt          the released checkpoints the cases were made for
    <case dir>/inputs.npz     the batch the training code fed its net
    <case dir>/forecast.npy   its forecast frames, (members, steps, C, H, W) normalised
    <case dir>/points.npz     its point decodes of member 0 (neutral query)
    <case dir>/noise.npz      BB-POP: the encoder / processor noise each member drew, {"e": (M, e), "p": (M, S, p)}
    <case dir>/meta.json
    forecast_error_12h.json   per model and channel, the 12 h forecast error against observations: the scale of
                              the tolerances (a difference is judged against what the forecast gets wrong anyway)

and are skipped when it is unset. By default only the cases in DEFAULT_CASES run (per shipped model, the long bf16
GPU case and the short CPU case); `pytest --release` runs the whole bundle. See the README (Tests).
"""

from __future__ import annotations

import functools
import json
import os

import numpy as np
import pytest

from bbpop import checkpoint

GOLDENS = os.environ.get("BBPOP_GOLDENS", "")

# Each shipped model (what `checkpoint.load(name)` downloads) -> its checkpoint's name in the golden bundle.
SHIPPED = {"bb-dop": "bb-dop", "bb-pop": "bb-pop-r2"}
# The same models with the V-wind decoders added ("bbdop/2"), not shipped yet.
V_FIXED = {"bb-dop": "bb-dop-vfix", "bb-pop": "bb-pop-vfix"}

# The regression suite: per shipped and V-fixed model, the 12-step bf16 GPU case (what users run, the longest rollout)
# and the 2-step CPU case (the CPU's own attention). The other cases (fp32 on the GPU, the 4-step init, the other BB-POP
# checkpoints) qualified the port; they run with --release.
DEFAULT_CASES = tuple(f"{m}/{c}" for d in (SHIPPED, V_FIXED) for m in d.values() for c in ("s12-bf16", "s2-fp32-cpu"))


def pytest_addoption(parser):
    parser.addoption("--release", action="store_true", help="run every golden case, not only DEFAULT_CASES")


def golden_file(rel: str):
    base = GOLDENS.rstrip("/")
    return checkpoint.fetch(f"{base}/{rel}", refresh=rel.endswith(".json"))  # small files that change


@functools.cache
def golden_index() -> dict:
    if not GOLDENS:
        return {"models": {}, "cases": [], "tolerances": {}}
    with open(golden_file("index.json")) as fh:
        return json.load(fh)


def golden_model_file(name: str) -> str:
    """The bundle path of model `name`; a bundle without it is out of date."""
    models = golden_index()["models"]
    if name not in models:
        raise KeyError(f"golden bundle {GOLDENS} has no model {name!r} (it has {sorted(models)}): is it out of date?")
    return models[name]


@functools.cache
def golden_model(name: str, device: str):
    return checkpoint.load(str(golden_file(golden_model_file(name))), device)


@functools.cache
def golden_errors() -> dict:
    """{model: {"rmse": {channel: 12 h forecast error, normalised}}} (index.json "forecast_error_12h")."""
    with open(golden_file(golden_index()["forecast_error_12h"])) as fh:
        return json.load(fh)


def golden_arrays(case: dict) -> dict:
    d = case["dir"]
    return {
        "inputs": dict(np.load(golden_file(f"{d}/inputs.npz"))),
        "forecast": np.load(golden_file(f"{d}/forecast.npy")).astype(np.float32),
        "points": dict(np.load(golden_file(f"{d}/points.npz"))),
        # the noise each member drew (probabilistic models), injected so both codes see the same draws
        "noise": dict(np.load(golden_file(f"{d}/noise.npz"))) if case["model"].startswith("bb-pop") else None,
    }


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        cases = golden_index()["cases"]
        metafunc.parametrize("case", cases, ids=[c["name"] for c in cases])


@pytest.fixture(scope="session")
def tolerances() -> dict:
    return golden_index()["tolerances"]


def _case(item) -> dict | None:
    cs = getattr(item, "callspec", None)
    return cs.params.get("case") if cs else None


def pytest_collection_modifyitems(config, items):
    if not GOLDENS:
        skip = pytest.mark.skip(reason="BBPOP_GOLDENS is not set")
        for it in items:
            if "golden" in it.keywords:
                it.add_marker(skip)
        return
    if not config.getoption("--release"):
        missing = set(DEFAULT_CASES) - {c["name"] for c in golden_index()["cases"]}
        if missing:
            raise pytest.UsageError(f"golden bundle has no case {sorted(missing)} (DEFAULT_CASES)")
        keep = [it for it in items if _case(it) is None or _case(it)["name"] in DEFAULT_CASES]
        dropped = [it for it in items if _case(it) is not None and _case(it)["name"] not in DEFAULT_CASES]
        if dropped:
            config.hook.pytest_deselected(items=dropped)  # shown as "N deselected": the cases --release adds
        items[:] = keep
    # each case's tests back to back, so its forecast runs once (test_golden keeps one case's forecast at a time)
    order = {c["name"]: k for k, c in enumerate(golden_index()["cases"])}
    pos = {id(it): k for k, it in enumerate(items)}
    items.sort(key=lambda it: (-1, pos[id(it)]) if _case(it) is None else (order[_case(it)["name"]], pos[id(it)]))

"""Copy the observation stores a range of forecasts reads to a local directory.

    uv run python -m bbdop.copy --model bb-dop --year 2025 --out ./obs

(from the published stores; `--obs-root` / `--stores` for others), then forecast from the copy with
`--obs-root ./obs`. A forecast from init T reads frames T - 18 h .. T of every product it takes as input, so
`--year 2025` copies 2024-12-31T06 .. 2025-12-31T18 (`--start` / `--end` for any other range of init times). Only
the arrays the model reads are copied; each local store keeps the source's shape, chunks, encoding and attributes,
with frames outside the range left unwritten; the store records the frames it holds, and a forecast that needs any
other frame stops with an error. One year of every input product takes about 12 GB on disk (BB-DOP or BB-POP: the
same inputs).

Copies run array by array, a block of frames at a time; an interrupted copy can be re-run (arrays already complete
are skipped).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from bbdop.data import COPIED_FRAMES, FRAME_HOURS, ObservationSource, arrays_read

HISTORY_FRAMES = 3  # frames before the init a forecast reads (the 4 input frames end at the init)


def frame_range(store, start, end) -> tuple[int, int]:
    """Indices [i0, i1) of the frames inits start .. end read, clipped to the store."""
    six = np.timedelta64(FRAME_HOURS, "h")
    t0 = np.datetime64(start, "ns") - HISTORY_FRAMES * six
    i0 = max(0, int((t0 - store.times[0]) // six))
    i1 = min(len(store.times), int((np.datetime64(end, "ns") - store.times[0]) // six) + 1)
    if i1 <= i0:
        raise ValueError(f"{store.url}: no frames between {t0} and {end}")
    return i0, i1


def _copy_array(src, dst_group, name: str, *, i0: int, i1: int, block: int) -> int:
    a = src[name]
    done_key = "copied_frames"
    if name in dst_group:
        d = dst_group[name]
        if d.attrs.get(done_key) == [i0, i1]:
            return 0
    else:
        d = dst_group.create_array(
            name,
            shape=a.shape,
            dtype=a.dtype,
            chunks=a.chunks,
            shards=a.shards,
            fill_value=a.fill_value,
            compressors=a.compressors,
            filters=a.filters,
            attributes=dict(a.attrs),
            dimension_names=a.metadata.dimension_names,
        )
    if a.ndim == 0 or name == "time" or a.shape[0] != src["coverage_mask"].shape[0]:
        d[...] = a[...]  # not per-frame: copied whole
    else:
        sh = (a.shards or a.chunks)[0]
        lo, hi = i0 - i0 % sh, min(a.shape[0], -(-i1 // sh) * sh)  # whole shards: no partial shard writes
        step = max(sh, block - block % sh)
        for s in range(lo, hi, step):
            d[s : min(s + step, hi)] = a[s : min(s + step, hi)]
    d.attrs[done_key] = [i0, i1]
    return int(np.prod(a.shape[1:], dtype=np.int64) * (i1 - i0) * a.dtype.itemsize)


def copy(model, obs: ObservationSource, out: str, start, end, products=None, workers: int = 8, block: int = 64):
    """Copy what forecasts from inits `start` .. `end` read; returns {product: bytes copied (uncompressed)}."""
    import zarr

    skip = set(model.inputs.get("never_input", ()))
    os.makedirs(out, exist_ok=True)
    report = {}
    for p in model.schema.products:
        if p.name in skip or (products and p.name not in products):
            continue
        st = obs.store(p.name)
        i0, i1 = frame_range(st, start, end)
        src = st.group
        dst = zarr.open_group(os.path.join(out, f"{p.name}.zarr"), mode="a", zarr_format=3)
        held = list(dst.attrs.get(COPIED_FRAMES, []))  # ranges earlier copies completed
        dst.attrs.update({k: v for k, v in src.attrs.items() if k != COPIED_FRAMES})
        dst.attrs[COPIED_FRAMES] = held  # set before copying: an interrupted copy never reads as complete
        names = ["time", *arrays_read(p)]
        t = time.time()
        with ThreadPoolExecutor(workers) as pool:
            n = sum(pool.map(functools.partial(_copy_array, src, dst, i0=i0, i1=i1, block=block), names))
        a, b = st.times[i0], st.times[i1 - 1]
        # a partial copy as the source: only the frames it holds were copied
        got = [(a, b)] if st.held is None else [(max(a, x), min(b, y)) for x, y in st.held if max(a, x) <= min(b, y)]
        spans = [[str(np.datetime64(x, "s")), str(np.datetime64(y, "s"))] for x, y in got]
        dst.attrs[COPIED_FRAMES] = [*(r for r in held if r not in spans), *spans]
        report[p.name] = n
        print(
            f"{p.name}: {len(names)} arrays, frames {i0}..{i1 - 1}, {n / 2**30:.2f} GiB in {time.time() - t:.0f} s",
            flush=True,
        )
    return report


def main(argv=None) -> None:
    import yaml

    from bbdop import checkpoint

    ap = argparse.ArgumentParser(prog="python -m bbdop.copy", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="bb-dop", help="bb-dop, bb-pop, or a checkpoint path / URL")
    ap.add_argument(
        "--weights", help="where the checkpoints are, as in bbdop.forecast (default: the Hugging Face release)"
    )
    ap.add_argument("--year", type=int, help="copy what forecasts from every init of this year read")
    ap.add_argument("--start", help="first init time (instead of --year)")
    ap.add_argument("--end", help="last init time (instead of --year)")
    ap.add_argument("--out", required=True, help="local directory: <out>/<product>.zarr")
    ap.add_argument(
        "--obs-root",
        default=os.environ.get("BBDOP_OBS"),
        help="source stores (or BBDOP_OBS; default: the published stores)",
    )
    ap.add_argument("--stores", help="YAML {product: store URL}, overriding --obs-root per product")
    ap.add_argument("--products", help="comma-separated products (default: every input product)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.year is not None:
        start, end = f"{a.year}-01-01T00", f"{a.year}-12-31T18"
    elif a.start and a.end:
        start, end = a.start, a.end
    else:
        raise SystemExit("give --year or --start and --end")
    stores = None
    if a.stores:
        with open(a.stores) as fh:
            stores = yaml.safe_load(fh)
    model = checkpoint.load(checkpoint.model_path(a.model, a.weights), "cpu")
    report = copy(
        model,
        ObservationSource(a.obs_root, stores),
        a.out,
        start,
        end,
        a.products.split(",") if a.products else None,
        a.workers,
    )
    print(json.dumps({"start": start, "end": end, "gib": round(sum(report.values()) / 2**30, 2)}))


if __name__ == "__main__":
    main()

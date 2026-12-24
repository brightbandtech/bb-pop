"""Run a forecast from the gridded observation stores.

    uv run python -m bbpop.forecast --model bb-dop --init 2025-07-01T00 --steps 40 --out ./fc

Observations come from the published stores (`bbpop.data.INPUTS`, an Arraylake repo) unless `--obs-root` (a local
copy, gs:// prefix or other Arraylake repo) or `--stores stores.yaml` (per-product URLs) says otherwise. Reads the 4
frames ending at the init time (init - 18 h .. init) of every product, encodes them into the latent
state, steps it `steps` times 6 h, and writes the gridded forecast of every trained product to
`<out>/<product>.zarr`: dims (member, time, latitude, longitude), one variable per channel, physical units
(channels.yaml). Every forecast frame is decoded with the neutral query (`bbpop.neutral`): each cell's
observation at the frame time and the cell centre, by a reference instrument. Each frame is written as soon as
it is decoded, so memory does not grow with members or steps. `--save-latents` also writes `<out>/latents.pt`, from
which `Forecast.load` decodes anywhere later (`Forecast.decode`); it keeps every latent in memory until the end.

From Python:

    from bbpop import checkpoint, forecast
    from bbpop.data import ObservationSource
    model = checkpoint.load("bb-pop")  # the released checkpoint; or a path or URL
    forecast.write(model, ObservationSource(), "2025-07-01T00", 8, "./fc", members=4)  # as the CLI: <product>.zarr
    fc = forecast.run(model, ObservationSource(), "2025-07-01T00", n_steps=8, members=4)  # published stores
    fc.to_xarray()["upper"]                                    # gridded, neutral query
    fc.decode("surface", lat, lon, time, SELV=elev_km)         # any points, see bbpop.decode
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import os
from typing import Self

import numpy as np
import torch

from bbpop import channels, neutral
from bbpop.checkpoint import Model
from bbpop.data import (
    FRAME_HOURS,
    MissingFrames,
    ObservationSource,
    apply_bad_frames,
    apply_qc_masks,
    read_frames,
    sonde_level_offsets,
    standardise,
    time_features,
)
from bbpop.model.graph import GPU_TYPES

SIX_HOURS = np.timedelta64(FRAME_HOURS, "h")
MEMBER_NOISE_TAG = 0x3E3  # first word of every member-noise seed


# ------------------------------------------------------------------------------------------------ inputs


def build_inputs(model: Model, obs: ObservationSource, init_time, n_steps: int) -> dict[str, np.ndarray]:
    """The network's inputs for a forecast from `init_time`, as numpy arrays:

    values, valid (F, C, H, W), meta (F, M, H, W)   the F = n_history input frames, normalised, float16 / uint8
    future_meta (S, M, H, W)                         every forecast frame's neutral query, normalised, float16
    time_feats (F + S, 5, H, W) float16, time_feats_extra (5, H, W) float32 (one frame past the last)
    """
    cfg, schema, stats = model.net.cfg, model.schema, model.stats
    n = cfg.n_history
    t0 = np.datetime64(init_time, "ns")
    times = t0 + (np.arange(n) - (n - 1)) * SIX_HOURS
    try:
        f = read_frames(obs, schema, times, skip=model.inputs.get("never_input", ()))
    except MissingFrames as e:
        lo, hi = e.first + (n - 1) * SIX_HOURS, e.last
        raise KeyError(
            f"init {np.datetime64(t0, 'h')}: {e.url} holds frames {e.first} .. {e.last}, so inits {lo} .. {hi}"
            f" (a forecast reads the {n} frames ending at its init)"
        ) from e
    if model.inputs.get("sonde_product"):
        sonde_level_offsets(f, schema, model.inputs["sonde_product"])
    apply_bad_frames(f, schema, model.inputs.get("bad_frames", ()))
    apply_qc_masks(f, schema, model.inputs.get("qc_masks", ()))
    values = standardise(f.values, f.valid, stats.value_mean, stats.value_std)
    meta = standardise(f.meta, f.meta_valid, stats.meta_mean, stats.meta_std)
    fut_times = t0 + np.arange(1, n_steps + 1) * SIX_HOURS
    statics = (model.statics, model.statics_names)
    fut = np.stack([neutral.frame_meta(schema, stats, statics, model.grid_shape, t) for t in fut_times])
    all_times = np.concatenate([times, fut_times])
    tf = np.stack([time_features(t, model.grid_shape) for t in all_times])
    return {
        "values": values.astype(np.float16),
        "valid": f.valid.astype(np.uint8),
        "meta": meta.astype(np.float16),
        "future_meta": fut.astype(np.float16),
        "time_feats": tf.astype(np.float16),
        "time_feats_extra": time_features(fut_times[-1] + SIX_HOURS, model.grid_shape),
        "times": all_times,
    }


def _init_hours(init_time) -> int:
    h = int((np.datetime64(init_time, "h") - np.datetime64("1970-01-01T00", "h")).astype(np.int64))
    if h < 0:
        raise ValueError(f"init time {init_time} is before 1970")
    return h


def _check_seed(seed: int) -> int:
    if int(seed) < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    return int(seed)


def member_noise(
    seed: int, init_time, member: int, e_dim: int, p_dim: int, n_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Member `member`'s noise for the forecast from `init_time`: (e_dim,) for the encoder (one vector for the whole
    encoder), then (n_steps, p_dim) for the processor (one vector per step). Every (seed, init, member) draws its own
    stream, so members, inits and steps are all independent; step j's vector does not depend on n_steps. Drawn on
    the CPU: the same on every device and for any member chunking."""
    key = np.random.SeedSequence([MEMBER_NOISE_TAG, _check_seed(seed), _init_hours(init_time), member])
    g = torch.Generator().manual_seed(int(key.generate_state(1, np.uint64)[0]))
    e = torch.randn(e_dim, generator=g) if e_dim else torch.zeros(0)
    p = torch.stack([torch.randn(p_dim, generator=g) for _ in range(n_steps)]) if p_dim else torch.zeros(n_steps, 0)
    return e, p


def _autocast(device: torch.device, precision: str):
    if precision == "bf16":
        return torch.autocast(device.type, torch.bfloat16)
    if precision != "fp32":
        raise ValueError(f"precision {precision!r}: bf16 or fp32")
    return _no_tf32() if device.type == "cuda" else contextlib.nullcontext()


@contextlib.contextmanager
def _no_tf32():
    """fp32 on CUDA is full fp32: no TF32 in matmuls or cuDNN (the decoders' 1x1 convolutions)."""
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def default_precision(device: torch.device) -> str:
    """bf16 on GPUs (as the models were trained and evaluated), fp32 elsewhere."""
    return "bf16" if device.type in GPU_TYPES else "fp32"


# ------------------------------------------------------------------------------------------------ forecast

OBS_NOISE_TAG = 0x0B5  # first word of every observation-noise seed: its streams never meet the model's own noise


def obs_noise_sigma(model: Model, n_reports=1.0, channels=None) -> np.ndarray:
    """BB-POP's observation noise sigma, normalised units: each value channel's learned per-report sigma over
    sqrt(n_reports), the reports combined into one value (at least 1). Shape (C,) + n_reports' shape, or `channels`
    (indices) only."""
    if model.obs_noise is None:
        raise ValueError(f"{model.name} has no observation noise (BB-POP checkpoints carry one)")
    sig = model.obs_noise if channels is None else model.obs_noise[np.asarray(channels)]
    n = np.maximum(np.asarray(n_reports, np.float64), 1.0)
    return (sig.reshape(sig.shape + (1,) * n.ndim) / np.sqrt(n)).astype(np.float32)


def obs_noise_rng(seed: int, init_time, member: int, frame: int) -> np.random.Generator:
    """The generator for one member's observation noise on forecast frame `frame` (1 .. n_steps) of the forecast
    from `init_time`: independent across inits, leads and members (and, in its draws, channels and cells)."""
    return np.random.default_rng([OBS_NOISE_TAG, _check_seed(seed), _init_hours(init_time), member, frame])


def _describe(n_reports) -> str:
    n = np.asarray(n_reports, np.float64)
    return f"{float(n):g}" if n.ndim == 0 else f"per cell ({n.min():g}..{n.max():g})"


def point_noise_rng(seed: int, init_time, member: int, product: str, lat, lon, hours) -> np.random.Generator:
    """The generator for one member's observation noise on a point decode of the forecast from `init_time`, keyed by
    the query itself (product, positions, hours from the init): repeating a query repeats its noise, any other query
    (or init) draws afresh."""
    import hashlib

    key = hashlib.blake2b(product.encode(), digest_size=16)
    for a in (lat, lon, hours):
        key.update(np.ascontiguousarray(a, np.float64).tobytes())
    words = np.frombuffer(key.digest(), np.uint32).tolist()
    return np.random.default_rng([OBS_NOISE_TAG, _check_seed(seed), _init_hours(init_time), member, 0, *words])


@dataclasses.dataclass
class Forecast:
    model: Model
    init_time: np.datetime64
    n_steps: int
    latents: torch.Tensor  # (members, K, Z, H, W) on the CPU: z_k at init + 6 h * k, k = 0 .. K - 1
    future_meta: torch.Tensor  # (n_steps, M, H, W) float16: each forecast frame's neutral query
    precision: str
    seed: int
    chunk: int = 4  # members decoded together (GPU memory)

    @property
    def members(self) -> int:
        return self.latents.shape[0]

    @property
    def valid_times(self) -> np.ndarray:
        return self.init_time + np.arange(1, self.n_steps + 1) * SIX_HOURS

    def frame(self, j: int, members=None, obs_noise: bool = False, n_reports=1.0, noise_seed=None) -> np.ndarray:
        """Forecast frame j (1 .. n_steps), (members, C, H, W) normalised float32, decoded on the grid.

        obs_noise: add BB-POP's learned observation noise, white in every cell, channel and member, with sigma =
        per-report sigma / sqrt(n_reports) (a scalar or (H, W); default one report per cell). The draws depend only
        on (noise_seed, default the forecast's seed; init time; member; frame), so they repeat exactly."""
        sel = list(range(self.members) if members is None else members)
        if not 1 <= j <= self.n_steps:
            raise IndexError(f"frame {j}: this forecast has frames 1 .. {self.n_steps}")
        window = [self.latents[sel, k] for k in range(max(0, j - 1), min(j + 2, self.latents.shape[1]))]
        out = _decode_frame(self.model, window, j, self.future_meta[j - 1], self.precision, self.chunk)
        if obs_noise:
            seed = self.seed if noise_seed is None else noise_seed
            _add_obs_noise(self.model, out, sel, seed, self.init_time, j, n_reports)
        return out

    def frames(self, members=None, obs_noise: bool = False, n_reports=1.0, noise_seed=None) -> np.ndarray:
        """All forecast frames, (members, n_steps, C, H, W) normalised float32 (observation noise as in `frame`)."""
        return np.stack(
            [self.frame(j, members, obs_noise, n_reports, noise_seed) for j in range(1, self.n_steps + 1)], 1
        )

    def to_xarray(self, products=None, obs_noise: bool = False, n_reports=1.0, noise_seed=None) -> dict:
        """{product: xr.Dataset} of the gridded forecast in physical units, dims (member, time, latitude, longitude);
        observation noise as in `frame`. Holds the whole forecast in memory: `to_zarr` writes it frame by frame."""
        frames = self.frames(None, obs_noise, n_reports, noise_seed)
        noise = (self.seed if noise_seed is None else noise_seed) if obs_noise else None
        return _datasets(self.model, self.init_time, frames, self.valid_times, products, n_reports, noise)

    def to_zarr(self, out: str, products=None, obs_noise: bool = False, n_reports=1.0, noise_seed=None) -> list[str]:
        """Write `to_xarray`'s datasets as <out>/<product>.zarr, one forecast frame at a time, so memory holds two
        decoded frames (one being written), not the whole forecast. Returns the store paths."""
        noise = (self.seed if noise_seed is None else noise_seed) if obs_noise else None
        with _ZarrWriter(self.model, self.init_time, self.valid_times, out, products, n_reports, noise) as writer:
            for j in range(1, self.n_steps + 1):
                writer.write(j, self.frame(j, None, obs_noise, n_reports, noise_seed))
            return writer.close()

    def decode(
        self,
        product: str,
        lat,
        lon,
        time,
        group: str | None = None,
        members=None,
        neutral: bool = True,
        obs_noise: bool = False,
        n_reports=1.0,
        noise_seed=None,
        **meta,
    ) -> dict[str, np.ndarray]:
        """`product`'s channels at points: {channel: (members, N)} in physical units. See bbpop.decode.
        obs_noise: add BB-POP's observation noise, sigma = per-report sigma / sqrt(n_reports) (scalar or (N,);
        default 1: each point one report), drawn from (noise_seed, default the forecast's seed; member; the query's
        product, positions and times): repeating a query repeats its noise, and a channel's noise at a point does
        not depend on `group`."""
        from bbpop.decode import decode_points

        return decode_points(
            self,
            product,
            lat,
            lon,
            time,
            group=group,
            members=members,
            use_neutral=neutral,
            meta=meta,
            obs_noise=obs_noise,
            n_reports=n_reports,
            noise_seed=noise_seed,
        )

    def save(self, path: str) -> None:
        torch.save(
            {
                "init_time": str(self.init_time),
                "n_steps": self.n_steps,
                "latents": self.latents,
                "future_meta": self.future_meta,
                "precision": self.precision,
                "seed": self.seed,
                "chunk": self.chunk,
                "model": self.model.name,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, model: Model) -> Forecast:
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d["model"] != model.name:
            raise ValueError(f"{path} is a {d['model']} forecast, not {model.name}")
        return cls(
            model,
            np.datetime64(d["init_time"], "ns"),
            d["n_steps"],
            d["latents"],
            d["future_meta"],
            d["precision"],
            d["seed"],
            d.get("chunk", 4),
        )


def _decode_frame(
    model: Model, window, j: int, future_meta: torch.Tensor, precision: str, chunk: int = 4
) -> np.ndarray:
    """Frame j (members, C, H, W), normalised float32, from window = [z_{j-1}, z_j (, z_{j+1})], each (members, Z,
    H, W) on the CPU, and the frame's neutral query (M, H, W); `chunk` members at a time on the device."""
    net, dev = model.net, model.device
    members = window[0].shape[0]
    out = []
    with torch.no_grad(), _autocast(dev, precision):
        for s in range(0, members, chunk):
            # decode_frame reads z_{j-1}, z_j and z_{j+1}
            zs = [None] * max(0, j - 1) + [z[s : s + chunk].to(dev) for z in window]
            meta = future_meta[None].to(dev).float().expand(zs[-1].shape[0], -1, -1, -1)
            out.append(net.decode_frame(zs, j, meta).float().cpu().numpy())
    return np.concatenate(out)


def _add_obs_noise(model: Model, out: np.ndarray, members, seed: int, init_time, j: int, n_reports) -> None:
    """Add observation noise to frame j (members, C, H, W) in place, as `Forecast.frame` documents."""
    sig = obs_noise_sigma(model, np.broadcast_to(n_reports, model.grid_shape))
    for mi, m in enumerate(members):
        out[mi] += sig * obs_noise_rng(seed, init_time, m, j).standard_normal(out.shape[1:], dtype=np.float32)


def _datasets(model: Model, init_time, frames, times, products, n_reports, noise_seed) -> dict:
    """{product: xr.Dataset} in physical units from normalised frames (members, len(times), C, H, W); noise_seed
    None: no observation noise was added."""
    import xarray as xr

    from bbpop.data import grid

    schema, stats = model.schema, model.stats
    products = list(products or model.output_products)
    phys = frames * stats.value_std[:, None, None] + stats.value_mean[:, None, None]
    lat, lon = grid(model.grid_shape)
    out, c = {}, 0
    for p in schema.products:
        k = len(p.values)
        if p.name in products:
            data = {}
            for i, v in enumerate(p.values):
                a = channels.attrs(p.name, v) if channels.has_product(p.name) else {}
                data[v] = (("member", "time", "latitude", "longitude"), phys[:, :, c + i].astype(np.float32), a)
            out[p.name] = xr.Dataset(
                data,
                coords={"member": np.arange(frames.shape[0]), "time": times, "latitude": lat, "longitude": lon},
                attrs={
                    "init_time": str(np.datetime64(init_time, "s")),
                    "model": model.name,
                    "query": "neutral: frame time, cell centre, reference instrument",
                    "observation_noise": (
                        f"per-report sigma / sqrt(n_reports); n_reports {_describe(n_reports)}, noise seed {noise_seed}"
                        if noise_seed is not None
                        else "none"
                    ),
                    **(channels.store_attrs(p.name) if channels.has_product(p.name) else {}),
                },
            )
        c += k
    return out


class _ZarrWriter:
    """<out>/<product>.zarr written one frame at a time. Frame 1 creates each store with xarray (coordinates,
    attributes, one chunk per member set and frame) and sizes it for every frame; later frames go straight into the
    arrays, on background threads, so the forecast goes on while a frame is written. Memory holds two frames.
    Consolidated metadata is written only by `close`, so a store whose run failed reads with every frame, the
    unwritten ones NaN, not as a complete shorter forecast. Use as a context manager, or call `close`."""

    def __init__(self, model: Model, init_time, times, out: str, products, n_reports, noise_seed):
        self.model, self.init_time, self.times, self.out = model, np.datetime64(init_time, "ns"), times, out
        self.products, self.n_reports, self.noise_seed = products, n_reports, noise_seed
        self.groups: dict = {}
        self.pool = concurrent.futures.ThreadPoolExecutor(8)
        self.pending: list = []

    def write(self, j: int, frame: np.ndarray) -> None:
        """Frame j (members, C, H, W), normalised."""
        import zarr

        self._wait()  # the previous frame
        t = self.times[j - 1 : j]
        dss = _datasets(self.model, self.init_time, frame[:, None], t, self.products, self.n_reports, self.noise_seed)
        for name, ds in dss.items():
            if j == 1:
                path = os.path.join(self.out, f"{name}.zarr")
                since = f"hours since {np.datetime_as_string(self.init_time, 's')}"
                enc = {"time": {"units": since, "dtype": "int64"}}
                enc |= {v: {"chunks": ds[v].shape} for v in ds.data_vars}
                ds.to_zarr(path, mode="w", encoding=enc, consolidated=False)
                g = zarr.open_group(path, mode="r+", use_consolidated=False)
                n = len(self.times)
                arrays = {v: g[v] for v in ds.data_vars}
                for v, a in arrays.items():
                    a.resize((ds.sizes["member"], n, *ds[v].shape[2:]))
                g["time"].resize((n,))
                g["time"][:] = (self.times - self.init_time) // np.timedelta64(1, "h")
                self.groups[name] = (path, arrays)
            else:
                arrays = self.groups[name][1]
                for v in ds.data_vars:
                    self.pending.append(
                        self.pool.submit(arrays[v].__setitem__, (slice(None), j - 1), ds[v].values[:, 0])
                    )

    def _wait(self) -> None:
        """Wait for every pending write; then raise the first failure."""
        pending, self.pending = self.pending, []
        errors = [f.exception() for f in pending]
        for e in errors:
            if e is not None:
                raise e

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        if exc[0] is not None:  # leave the stores unconsolidated: their missing frames read as NaN
            self.pool.shutdown(cancel_futures=True)

    def close(self) -> list[str]:
        """Finish the writes and consolidate each store's metadata; returns the store paths."""
        import zarr

        try:
            self._wait()
        finally:
            self.pool.shutdown()
        for path, _ in self.groups.values():
            zarr.consolidate_metadata(path)
        return [path for path, _ in self.groups.values()]


def run_from_inputs(
    model: Model,
    inputs: dict,
    init_time,
    n_steps: int,
    members: int = 1,
    seed: int = 0,
    precision: str | None = None,
    chunk: int = 4,
    noise=None,
) -> Forecast:
    """The forecast from `build_inputs`' arrays: encode, then n_steps (+ 1 when a product's window reaches past its
    frame time) processor steps; latents kept on the CPU. `noise` replaces the members' drawn noise (`member_noise`)
    with given vectors, {"e": (members, e_dim), "p": (members, >= steps, p_dim)}: to reproduce another code's draws."""
    precision = precision or default_precision(model.device)
    if members > 1 and not model.probabilistic:
        raise ValueError(f"{model.name} is deterministic: members must be 1")
    noise = _member_noises(model, init_time, n_steps, members, seed, noise)
    latents = torch.stack(list(_rollout(model, inputs, n_steps, noise, precision, chunk)), 1)
    return Forecast(
        model,
        np.datetime64(init_time, "ns"),
        n_steps,
        latents,
        torch.from_numpy(inputs["future_meta"]),
        precision,
        seed,
        chunk,
    )


def _member_noises(model: Model, init_time, n_steps: int, members: int, seed: int, noise=None) -> list:
    """Each member's (encoder, processor) noise: drawn (`member_noise`), or taken from `noise` (see run_from_inputs)."""
    cfg = model.net.cfg
    n_p = n_steps + int(cfg.needs_extra_step)
    if noise is None:
        return [member_noise(seed, init_time, m, cfg.e_noise_dim, cfg.p_noise_dim, n_p) for m in range(members)]
    e_all, p_all = (torch.as_tensor(np.asarray(noise[k]), dtype=torch.float32) for k in ("e", "p"))
    if (
        e_all.ndim != 2
        or p_all.ndim != 3
        or e_all.shape[0] < members
        or p_all.shape[0] < members
        or p_all.shape[1] < n_p
        or (e_all.shape[1], p_all.shape[2]) != (cfg.e_noise_dim, cfg.p_noise_dim)
    ):
        raise ValueError(
            f"noise: e {tuple(e_all.shape)}, p {tuple(p_all.shape)}; this run needs e ({members}+, "
            f"{cfg.e_noise_dim}) and p ({members}+, {n_p}+, {cfg.p_noise_dim})"
        )
    return [(e_all[m], p_all[m, :n_p]) for m in range(members)]


def _rollout(model: Model, inputs: dict, n_steps: int, noise, precision: str, chunk: int):
    """Yield z_0 .. z_{n_p} (n_p = n_steps, + 1 with needs_extra_step), each (members, Z, H, W) on the CPU. The
    members run `chunk` at a time, all chunks advancing one step together, so only each chunk's current latent stays
    on the device and no more than the step's latent is held per member."""
    net, dev = model.net, model.device
    cfg = net.cfg
    n = cfg.n_history
    n_p = n_steps + int(cfg.needs_extra_step)
    members = len(noise)

    def t(x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(dev)[None]

    values, valid, meta = t(inputs["values"]).float(), t(inputs["valid"]).float(), t(inputs["meta"]).float()
    tf = torch.cat([t(inputs["time_feats"][: n + n_steps]).float(), t(inputs["time_feats_extra"])[:, None]], 1)
    statics = torch.from_numpy(model.statics).to(dev)
    chunks = []
    with torch.no_grad(), _autocast(dev, precision):
        for s in range(0, members, chunk):
            mc = min(chunk, members - s)
            rep = (lambda x, mc=mc: x.repeat_interleave(mc, 0)) if mc > 1 else (lambda x: x)
            e = torch.stack([noise[m][0] for m in range(s, s + mc)]).to(dev) if cfg.e_noise_dim else None
            p = torch.stack([noise[m][1] for m in range(s, s + mc)]).to(dev) if cfg.p_noise_dim else None
            chunks.append([rep, p, net.encode(rep(values), rep(valid), rep(meta), rep(tf[:, :n]), statics, e)])
    yield torch.cat([z.cpu() for _, _, z in chunks])
    for j in range(1, n_p + 1):
        with torch.no_grad(), _autocast(dev, precision):
            for c in chunks:
                rep, p, z = c
                c[2] = net.step(
                    z, statics, rep(tf[:, n + j - 2]), rep(tf[:, n + j - 1]), None if p is None else p[:, j - 1]
                )
        yield torch.cat([z.cpu() for _, _, z in chunks])


def run(
    model: Model,
    obs: ObservationSource,
    init_time,
    n_steps: int,
    members: int = 1,
    seed: int = 0,
    precision: str | None = None,
    chunk: int = 4,
) -> Forecast:
    """Forecast `n_steps` 6 h steps from the observations up to `init_time` (a frame time: 00, 06, 12 or 18 UTC)."""
    inputs = build_inputs(model, obs, init_time, n_steps)
    return run_from_inputs(model, inputs, init_time, n_steps, members, seed, precision, chunk)


def write(
    model: Model,
    obs: ObservationSource,
    init_time,
    n_steps: int,
    out: str,
    members: int = 1,
    seed: int = 0,
    precision: str | None = None,
    chunk: int = 4,
    products=None,
    obs_noise: bool = False,
    n_reports=1.0,
) -> list[str]:
    """Forecast as `run` does and write the gridded forecast as <out>/<product>.zarr (`Forecast.to_xarray`'s
    datasets), decoding each frame as soon as the latents it needs exist and dropping latents no frame needs any
    more: memory does not grow with lead time, and the device holds `chunk` members at a time (the CPU holds about
    three latents and two decoded frames per member, ~0.2 GB). No `Forecast` is kept, so no point decodes afterwards
    (use `run`). Returns the store paths; a run that fails partway leaves its unwritten frames missing (NaN)."""
    inputs = build_inputs(model, obs, init_time, n_steps)
    return write_from_inputs(
        model, inputs, init_time, n_steps, out, members, seed, precision, chunk, products, obs_noise, n_reports
    )


def write_from_inputs(
    model: Model,
    inputs: dict,
    init_time,
    n_steps: int,
    out: str,
    members: int = 1,
    seed: int = 0,
    precision: str | None = None,
    chunk: int = 4,
    products=None,
    obs_noise: bool = False,
    n_reports=1.0,
    noise=None,
) -> list[str]:
    """`write` from `build_inputs`' arrays; `noise` as in `run_from_inputs`."""
    precision = precision or default_precision(model.device)
    if members > 1 and not model.probabilistic:
        raise ValueError(f"{model.name} is deterministic: members must be 1")
    init = np.datetime64(init_time, "ns")
    noises = _member_noises(model, init, n_steps, members, seed, noise)
    future_meta = torch.from_numpy(inputs["future_meta"])
    times = init + np.arange(1, n_steps + 1) * SIX_HOURS
    os.makedirs(out, exist_ok=True)

    def emit(j, window):
        frame = _decode_frame(model, window, j, future_meta[j - 1], precision, chunk)
        if obs_noise:
            _add_obs_noise(model, frame, range(members), seed, init, j, n_reports)
        writer.write(j, frame)

    with _ZarrWriter(model, init, times, out, products, n_reports, seed if obs_noise else None) as writer:
        window = []  # z_{k-2}, z_{k-1}, z_k: what frame k - 1 reads
        for k, z in enumerate(_rollout(model, inputs, n_steps, noises, precision, chunk)):
            window = [*window, z][-3:]
            if 1 <= k - 1 <= n_steps:
                emit(k - 1, window)
        if not model.net.cfg.needs_extra_step:  # the last frame has no z_{n_steps + 1}
            emit(n_steps, window[-2:])
        return writer.close()


# ------------------------------------------------------------------------------------------------ CLI


def _hour(t: str) -> np.datetime64 | None:
    try:
        return np.datetime64(t, "h")
    except ValueError:
        return None


def main(argv=None) -> None:
    import yaml

    from bbpop import checkpoint

    ap = argparse.ArgumentParser(prog="python -m bbpop.forecast", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="bb-dop", help="bb-dop, bb-pop, or a checkpoint path / URL")
    ap.add_argument(
        "--weights",
        help="directory, gs:// / https:// prefix or hf://<org>/<repo>[@<revision>] holding bb-dop.pt / bb-pop.pt "
        "(or BBPOP_WEIGHTS; default: the Hugging Face release)",
    )
    ap.add_argument("--init", help="init time, e.g. 2025-07-01T00 (00/06/12/18 UTC)")
    ap.add_argument("--steps", type=int, default=None, help="6 h steps (default 40 = 10 days; --demo: 4)")
    ap.add_argument(
        "--demo",
        action="store_true",
        help=f"forecast from the demo inputs on Hugging Face (init {checkpoint.DEMO_INIT}, Typhoon Dolphin), from the "
        "repo of --weights when that is hf://: no observation stores or Arraylake account needed",
    )
    ap.add_argument("--out", required=True, help="output directory: <out>/<product>.zarr")
    ap.add_argument(
        "--obs-root",
        help="observation stores: a local copy, gs:// prefix or arraylake://<org>/<repo>[@<ref>] "
        "(or BBPOP_OBS; default: the published stores)",
    )
    ap.add_argument("--stores", help="YAML {product: store URL}, overriding --obs-root per product")
    ap.add_argument("--members", type=int, default=None, help="ensemble members (probabilistic models; default 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--products", help="comma-separated products to write (default: every trained product)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default=None)
    ap.add_argument("--chunk", type=int, default=4, help="members run together")
    ap.add_argument("--save-latents", action="store_true")
    ap.add_argument(
        "--obs-noise",
        action="store_true",
        help="BB-POP: add the learned observation noise (one report per cell) to every member",
    )
    a = ap.parse_args(argv)
    if a.demo:
        if a.stores or a.obs_root:
            ap.error("--demo reads its own inputs: leave out --obs-root and --stores")
        if a.init and _hour(a.init) != _hour(checkpoint.DEMO_INIT):
            ap.error(f"--demo has inputs for {checkpoint.DEMO_INIT} only")
        a.init = checkpoint.DEMO_INIT
        if a.steps is None:
            a.steps = checkpoint.DEMO_STEPS
    else:
        if not a.init:
            ap.error("give --init (or --demo)")
        stores = None
        if a.stores:
            with open(a.stores) as fh:
                stores = yaml.safe_load(fh)
        obs = ObservationSource(a.obs_root or os.environ.get("BBPOP_OBS"), stores)
    if a.steps is None:
        a.steps = 40
    if a.steps < 1:
        ap.error("--steps must be >= 1")
    if a.seed < 0:
        ap.error("--seed must be >= 0")
    path = checkpoint.model_path(a.model, a.weights)
    if a.demo:  # the inputs from the weights' repo and revision, when that is on Hugging Face
        obs = ObservationSource(str(checkpoint.fetch_demo(path)))
    model = checkpoint.load(path, a.device)
    if a.obs_noise and model.obs_noise is None:
        ap.error(f"--obs-noise: {model.name} has no observation noise (BB-POP only)")
    members = a.members or 1
    products = a.products.split(",") if a.products else None
    if a.save_latents:  # keeps every latent, for point decodes later
        fc = run(model, obs, a.init, a.steps, members, a.seed, a.precision, a.chunk)
        os.makedirs(a.out, exist_ok=True)
        fc.to_zarr(a.out, products, obs_noise=a.obs_noise)
        fc.save(os.path.join(a.out, "latents.pt"))
    else:
        write(model, obs, a.init, a.steps, a.out, members, a.seed, a.precision, a.chunk, products, a.obs_noise)
    print(f"{model.name}: {members} member(s), {a.steps} steps from {a.init} -> {a.out}")


if __name__ == "__main__":
    main()

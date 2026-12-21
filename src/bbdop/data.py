"""Gridded observation stores -> the model's normalised input tensors.

One zarr store per product, `<product>.zarr`, with dims (time, latitude, longitude): 6-hourly frames on the
1.5 deg grid (channels.yaml, `conventions`). Per product the model reads:

  values   the channels it predicts; `valid` = coverage_mask, and the channel's own `<channel>_has_data` when the
           store has one (one mask for the whole product when the schema says `single_mask`)
  meta     per-cell context: view geometry, platform flags, position and time of the report in its cell, counts

Read-time rules from the checkpoint, the same as in training: satellite x channel QC masks, known-bad frames, and
radiosonde per-level drift given as offsets from the launch. Then values and meta are normalised with the
checkpoint's statistics (exactly 0 where invalid) and rounded to float16, as training fed them.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import re
from pathlib import Path

import numpy as np

FRAME_HOURS = 6
MIN_STD = 1e-5
FP16_SAFE = 1e4
# Input-only meta: observation counts, read as log1p(count); never part of the decoder query.
INPUT_ONLY_META = re.compile(r"n_obs(_(IR|VIS|WVCLD|WVCLR|SHIP|BUOY))?")
LAND_FRAC = "LAND_FRAC_ERA5"  # derived meta: ERA5 land fraction at the report position (no store holds it)
SONDE_REL = ("relative_time", "relative_latitude", "relative_longitude")


# ------------------------------------------------------------------------------------------------ schema and stats


@dataclasses.dataclass(frozen=True)
class Product:
    name: str
    values: tuple[str, ...]
    masked: tuple[bool, ...]  # values[i] has its own `<value>_has_data`
    meta: tuple[str, ...]
    known_future: bool  # the product's meta (except input-only and excluded channels) is decoder query
    single_mask: bool = False
    query_exclude: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Schema:
    products: tuple[Product, ...]

    @classmethod
    def from_list(cls, products: list[dict]) -> Schema:
        return cls(
            tuple(
                Product(
                    p["name"],
                    tuple(p["values"]),
                    tuple(p["masked"]),
                    tuple(p["meta"]),
                    bool(p["known_future"]),
                    bool(p.get("single_mask", False)),
                    tuple(p.get("query_exclude", ())),
                )
                for p in products
            )
        )

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.products]

    def product(self, name: str) -> Product:
        return self.products[self.names.index(name)]

    @property
    def value_channels(self) -> list[str]:
        return [f"{p.name}/{v}" for p in self.products for v in p.values]

    @property
    def meta_channels(self) -> list[str]:
        return [f"{p.name}/{m}" for p in self.products for m in p.meta]

    @property
    def meta_known_future(self) -> list[bool]:
        return [
            p.known_future and not INPUT_ONLY_META.fullmatch(m) and m not in p.query_exclude
            for p in self.products
            for m in p.meta
        ]


class Stats:
    """Per-channel mean and std; z = (x - mean) / std, 0 where invalid."""

    def __init__(self, d: dict):
        self.value_channels, self.meta_channels = list(d["value_channels"]), list(d["meta_channels"])
        self.value_mean = np.asarray(d["value_mean"], np.float32)
        self.value_std = _safe_std(d["value_std"])
        self.meta_mean = np.asarray(d["meta_mean"], np.float32)
        self.meta_std = _safe_std(d["meta_std"])


def _safe_std(std) -> np.ndarray:
    std = np.asarray(std, np.float32)
    return np.where(std < MIN_STD, np.float32(1.0), std)  # constant channels pass through unscaled


def standardise(x: np.ndarray, valid: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(n, C, H, W) -> float32 normalised, exactly 0 where invalid or non-finite, clipped to +-1e4."""
    z = np.subtract(x, mean[:, None, None], dtype=np.float32)
    z *= (1.0 / std)[:, None, None]
    np.copyto(z, 0.0, where=~valid)
    np.nan_to_num(z, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(z, -FP16_SAFE, FP16_SAFE, out=z)


# ------------------------------------------------------------------------------------------------ grid and statics


def grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Latitude 90 -> -90 (poles included), longitude [0, 360)."""
    nlat, nlon = shape
    return np.linspace(90.0, -90.0, nlat), np.arange(nlon) * (360.0 / nlon)


def statics_fields(geography: dict[str, np.ndarray], shape) -> tuple[np.ndarray, list[str]]:
    """(S, H, W) float32: land_sea_mask, orography (km), sin / cos of latitude and longitude."""
    lat, lon = grid(shape)
    la, lo = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    fields = [geography["land_sea_mask"], geography["orography_km"], np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)]
    names = ["land_sea_mask", "orography", "sin_lat", "cos_lat", "sin_lon", "cos_lon"]
    return np.stack(fields).astype(np.float32), names


def time_features(t, shape) -> np.ndarray:
    """(5, H, W): sin / cos of local solar hour, sin / cos of day of year, cos of the solar zenith angle."""
    lat, lon = grid(shape)
    t = np.datetime64(t, "s")
    day = (t - t.astype("datetime64[Y]")) / np.timedelta64(1, "D")
    utc_hours = (t - t.astype("datetime64[D]")) / np.timedelta64(1, "h")
    year_angle = 2 * np.pi * day / 365.25
    hour_angle = np.radians((utc_hours - 12.0) * 15.0 + lon)
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + day) / 365.25)
    phi = np.radians(lat)[:, None]
    cos_sza = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)[None, :]
    h, w = shape
    ones = np.ones((h, w))
    return np.stack(
        [
            np.broadcast_to(np.sin(hour_angle), (h, w)),
            np.broadcast_to(np.cos(hour_angle), (h, w)),
            np.sin(year_angle) * ones,
            np.cos(year_angle) * ones,
            cos_sza,
        ]
    ).astype(np.float32)


@functools.cache
def _land_mask() -> np.ndarray:
    with np.load(Path(__file__).with_name("era5_land_sea_mask_0p25.npz")) as z:
        return z["land_sea_mask"].astype(np.float32)


def land_frac(lat, lon) -> np.ndarray:
    """ERA5 0.25 deg land fraction (0-1), bilinear at points; latitude clamps, longitude wraps. Contains modified
    Copernicus Climate Change Service information (ERA5, Hersbach et al. 2020)."""
    m = _land_mask()
    h, w = m.shape
    r = np.clip((90.0 - np.asarray(lat, np.float64)) / 0.25, 0, h - 1)
    c = np.mod(np.asarray(lon, np.float64), 360.0) / 0.25
    r0 = np.minimum(np.floor(r).astype(np.int64), h - 2)
    c0 = np.floor(c).astype(np.int64)
    fr, fc = r - r0, c - c0
    c0, c1 = c0 % w, (c0 + 1) % w
    out = (1 - fr) * ((1 - fc) * m[r0, c0] + fc * m[r0, c1]) + fr * ((1 - fc) * m[r0 + 1, c0] + fc * m[r0 + 1, c1])
    return out.astype(np.float32)


def land_frac_at_reports(rel_lat: np.ndarray, rel_lon: np.ndarray) -> np.ndarray:
    """Land fraction at each cell's report, from its offset from the cell centre (cells, north / east positive)."""
    h, w = rel_lat.shape[-2:]
    deg = 180.0 / (h - 1)
    rel_lat = np.clip(np.nan_to_num(np.asarray(rel_lat, np.float64)), -1.0, 1.0)
    rel_lon = np.clip(np.nan_to_num(np.asarray(rel_lon, np.float64)), -1.0, 1.0)
    lat = 90.0 - deg * np.arange(h)[:, None] + deg * rel_lat
    lon = deg * np.arange(w)[None, :] + deg * rel_lon
    return land_frac(lat, lon)


# ------------------------------------------------------------------------------------------------ stores


# The published observation stores: one group per product in an Arraylake repo, at a fixed tag.
INPUTS = "arraylake://brightband/bb-dop-inputs@v1"
ARRAYLAKE = "arraylake://"
SNAPSHOT_ID = re.compile(r"[0-9A-HJKMNP-TV-Z]{20}")  # an icechunk snapshot id (Crockford base32)


def _split_arraylake(url: str) -> tuple[str, str | None, str]:
    """arraylake://<org>/<repo>[@<tag, branch or snapshot>]/<group> -> (org/repo, ref or None, group)."""
    parts = url[len(ARRAYLAKE) :].strip("/").split("/")
    if len(parts) < 2:
        raise ValueError(f"{url}: expected arraylake://<org>/<repo>[@<ref>][/<group>]")
    repo, _, ref = parts[1].partition("@")
    return f"{parts[0]}/{repo}", ref or None, "/".join(parts[2:])


@functools.cache
def _arraylake_store(repo: str, ref: str | None):
    """A read-only store on `repo` at `ref`: a tag, a branch or a snapshot id (default: branch main). Needs Arraylake
    credentials (`arraylake auth login`)."""
    from arraylake import Client

    r = Client().get_repo(repo)
    if ref is None or ref in r.list_branches():
        return r.readonly_session(branch=ref or "main").store
    tags = r.list_tags()
    if ref in tags:
        return r.readonly_session(tag=ref).store
    if SNAPSHOT_ID.fullmatch(ref):
        return r.readonly_session(snapshot_id=ref).store
    raise ValueError(
        f"{repo}: {ref!r} is not a branch, tag or snapshot id "
        f"(branches: {', '.join(sorted(r.list_branches()))}; tags: {', '.join(sorted(tags)) or 'none'})"
    )


def _open_group(url: str):
    import zarr

    if url.startswith(ARRAYLAKE):
        repo, ref, group = _split_arraylake(url)
        if not group:
            raise ValueError(f"{url}: name the product group, arraylake://<org>/<repo>[@<ref>]/<product>")
        return zarr.open_group(_arraylake_store(repo, ref), path=group, mode="r", zarr_format=3)
    if url.startswith("gs://"):
        return zarr.open_group(url, mode="r", storage_options={"token": "google_default"})
    return zarr.open_group(url, mode="r")


class MissingFrames(KeyError):
    """Frames a read needs that a store does not hold; `first` .. `last` are the frames it does hold."""

    def __init__(self, msg: str, url: str, first, last):
        super().__init__(msg)
        self.url, self.first, self.last = url, first, last


COPIED_FRAMES = "copied_frames"  # store attribute of a bbdop.copy copy: [[first, last] frame time, ...]


class ProductStore:
    """Frames of one product store (local path, gs:// URL, or arraylake:// group)."""

    def __init__(self, url: str):
        self.url = url
        self.group = _open_group(url)
        t = _decode_time(self.group["time"])
        if len(t) > 1 and not (np.diff(t) == np.timedelta64(FRAME_HOURS, "h")).all():
            raise ValueError(f"{url}: frames are not {FRAME_HOURS}-hourly")
        self.times = t
        self.shape = tuple(self.group["coverage_mask"].shape[1:])
        held = self.group.attrs.get(COPIED_FRAMES)  # a partial local copy (bbdop.copy): the frame ranges it holds
        self.held = None if held is None else [tuple(np.datetime64(x, "ns") for x in r) for r in held]

    def index_of(self, t) -> int:
        i = int((np.datetime64(t, "ns") - self.times[0]) // np.timedelta64(FRAME_HOURS, "h"))
        if not 0 <= i < len(self.times) or self.times[i] != np.datetime64(t, "ns"):
            first, last = np.datetime64(self.times[0], "h"), np.datetime64(self.times[-1], "h")
            raise MissingFrames(
                f"{np.datetime64(t, 'h')} is not a frame of {self.url} (it holds {first} .. {last})",
                self.url,
                first,
                last,
            )
        return i

    def read(self, start: int, n: int, names) -> dict[str, np.ndarray]:
        """Frames [start, start + n) of each array, (n, H, W); all arrays fetched concurrently."""
        from zarr.core.sync import sync

        if self.held is not None:
            want = self.times[max(start, 0) : start + n]
            if not all(any(a <= t <= b for a, b in self.held) for t in want):
                spans = ", ".join(f"{np.datetime64(a, 'h')}..{np.datetime64(b, 'h')}" for a, b in self.held) or "none"
                raise ValueError(
                    f"{self.url} is a partial copy holding frames {spans}; frames "
                    f"{np.datetime64(want[0], 'h')}..{np.datetime64(want[-1], 'h')} are not all in it "
                    "(copy them with bbdop.copy, or read the source stores)"
                )

        arrays = [self.group[k]._async_array for k in names]

        async def gather():
            return await asyncio.gather(*(a.getitem(slice(start, start + n)) for a in arrays))

        return {k: np.asarray(v) for k, v in zip(names, sync(gather()))}


def _decode_time(arr) -> np.ndarray:
    raw = arr[:]
    if np.issubdtype(raw.dtype, np.datetime64):
        return raw.astype("datetime64[ns]")
    unit, _, epoch = arr.attrs.get("units", "").partition(" since ")
    scale = {"hours": "h", "minutes": "m", "seconds": "s", "days": "D", "nanoseconds": "ns"}[unit]
    return np.datetime64(epoch.strip().replace(" ", "T")).astype("datetime64[ns]") + raw.astype(f"timedelta64[{scale}]")


class ObservationSource:
    """Where each product's store lives: per-product URLs (`stores`, which win), else under `root`: the group
    `<root>/<product>` of an Arraylake repo (`arraylake://<org>/<repo>[@<ref>]`), or `<root>/<product>.zarr` for a
    directory or gs:// prefix. With neither, the root is the published stores, INPUTS; with `stores` and no root,
    every product read must be in `stores`."""

    def __init__(self, root: str | None = None, stores: dict[str, str] | None = None):
        self.stores = dict(stores or {})
        self.root = root or (None if self.stores else INPUTS)
        self._open: dict[str, ProductStore] = {}

    def url(self, product: str) -> str:
        if product in self.stores:
            return self.stores[product]
        if self.root is None:
            raise KeyError(f"{product}: not in the per-product store URLs, and no observation root was given")
        if self.root.startswith(ARRAYLAKE):
            return f"{self.root.rstrip('/')}/{product}"
        return f"{self.root.rstrip('/')}/{product}.zarr"

    def store(self, product: str) -> ProductStore:
        if product not in self._open:
            self._open[product] = ProductStore(self.url(product))
        return self._open[product]


# ------------------------------------------------------------------------------------------------ frames


@dataclasses.dataclass
class Frames:
    """n consecutive frames in physical units; invalid cells hold arbitrary values."""

    times: np.ndarray  # (n,) datetime64[ns]
    values: np.ndarray  # (n, C, H, W) float32
    valid: np.ndarray  # (n, C, H, W) bool
    meta: np.ndarray  # (n, M, H, W) float32
    meta_valid: np.ndarray  # (n, M, H, W) bool: the product's coverage


def arrays_read(p: Product) -> tuple[str, ...]:
    """The arrays of product `p`'s store that `read_frames` reads (besides `time`)."""
    rel = ("relative_latitude", "relative_longitude") if LAND_FRAC in p.meta else ()
    return (
        "coverage_mask",
        *p.values,
        *(f"{v}_has_data" for v, m in zip(p.values, p.masked) if m),
        *(k for k in p.meta if k != LAND_FRAC),
        *(k for k in rel if k not in p.meta),
    )


def read_frames(source: ObservationSource, schema: Schema, times: np.ndarray, skip=()) -> Frames:
    """The frames at `times` (consecutive) of every product; products in `skip` are not read (all invalid)."""
    first = None
    values, valid, meta, meta_valid = [], [], [], []
    n = len(times)
    for p in schema.products:
        if p.name in skip:
            shape = first.shape if first is not None else None
            if shape is None:
                first = source.store(next(q.name for q in schema.products if q.name not in skip))
                shape = first.shape
            values += [np.zeros((n, *shape), np.float32)] * len(p.values)
            valid += [np.zeros((n, *shape), bool)] * len(p.values)
            meta += [np.zeros((n, *shape), np.float32)] * len(p.meta)
            meta_valid += [np.zeros((n, *shape), bool)] * len(p.meta)
            continue
        st = source.store(p.name)
        if first is None:
            first = st
        if st.shape != first.shape:
            raise ValueError(f"{p.name}: grid {st.shape} differs from {first.shape}")
        start = st.index_of(times[0])
        if start + n > len(st.times):
            first, last = np.datetime64(st.times[0], "h"), np.datetime64(st.times[-1], "h")
            raise MissingFrames(
                f"{np.datetime64(times[-1], 'h')} is past the last frame of {st.url} ({last})", st.url, first, last
            )
        derived = LAND_FRAC in p.meta
        raw = st.read(start, n, arrays_read(p))
        if derived:
            raw[LAND_FRAC] = land_frac_at_reports(raw["relative_latitude"], raw["relative_longitude"])
        cov = raw["coverage_mask"].astype(bool)
        if p.single_mask:  # a cell counts only where every channel is valid
            for v, m in zip(p.values, p.masked):
                if m:
                    cov = cov & raw[f"{v}_has_data"].astype(bool)
        for v, m in zip(p.values, p.masked):
            values.append(raw[v])
            valid.append(cov & raw[f"{v}_has_data"].astype(bool) if m and not p.single_mask else cov)
        for k in p.meta:
            meta.append(np.log1p(np.maximum(raw[k], 0)).astype(np.float32) if INPUT_ONLY_META.fullmatch(k) else raw[k])
            meta_valid.append(cov)
    return Frames(
        times=np.asarray(times, "datetime64[ns]"),
        values=np.stack(values, 1),
        valid=np.stack(valid, 1),
        meta=np.stack(meta, 1),
        meta_valid=np.stack(meta_valid, 1),
    )


# ------------------------------------------------------------------------------------------------ read-time rules


def apply_qc_masks(f: Frames, schema: Schema, rules) -> None:
    """Rules "product/channel:product/is_flag[:since]": the channel is invalid in every cell whose flag is set (from
    `since` on), in place."""
    vc, mc = schema.value_channels, schema.meta_channels
    for rule in rules:
        parts = rule.split(":")
        channel, flag = parts[0], parts[1]
        since = np.datetime64(parts[2], "ns") if len(parts) == 3 and parts[2] else None
        c, k = vc.index(channel), mc.index(flag)
        for t in range(len(f.times)):
            if since is not None and f.times[t] < since:
                continue
            f.valid[t, c] &= ~((f.meta[t, k] > 0.5) & f.meta_valid[t, k])


def apply_bad_frames(f: Frames, schema: Schema, rules) -> None:
    """Rules "product@YYYY-MM-DDTHH": that product's frame is known corrupt and read as absent, in place."""
    for rule in rules:
        product, _, when = rule.partition("@")
        v = [i for i, c in enumerate(schema.value_channels) if c.split("/")[0] == product]
        m = [i for i, c in enumerate(schema.meta_channels) if c.split("/")[0] == product]
        for t in np.flatnonzero(f.times == np.datetime64(when, "ns")):
            f.valid[t, v] = False
            if m:
                f.meta_valid[t, m] = False


def sonde_level_offsets(f: Frames, schema: Schema, product: str) -> None:
    """The sonde product's per-level drift meta (relative_*_P<pa>, as stored: the level's own time / position) becomes
    the level's offset from the cell's launch values, 0 where the level is missing (its stored time is 0), in place."""
    mc = schema.meta_channels
    cell = {v: mc.index(f"{product}/{v}") for v in SONDE_REL}
    level_time = {}
    for i, c in enumerate(mc):
        g = re.fullmatch(rf"{re.escape(product)}/relative_time_(P\d+)", c)
        if g:
            level_time[g.group(1)] = f.meta[:, i].astype(np.float32)
    for i, c in enumerate(mc):
        g = re.fullmatch(rf"{re.escape(product)}/(relative_time|relative_latitude|relative_longitude)_(P\d+)", c)
        if g:
            if g.group(2) not in level_time:
                raise KeyError(f"{product}: level {g.group(2)} has position meta but no relative_time_{g.group(2)}")
            have = level_time[g.group(2)] != 0
            lev = f.meta[:, i].astype(np.float32)
            base = f.meta[:, cell[g.group(1)]].astype(np.float32)
            f.meta[:, i] = np.where(have, lev - base, 0.0)

"""Neutral decoder queries: the query meta used for anything nobody observed.

Each product's decoder reads the latent state at a point plus that product's query meta (view angles, platform,
station elevation, ...). A forecast frame has no observations, and a point query may leave meta out; each such
query channel then takes the value below, chosen to describe a clean, typical observation:

  satellites    nadir view (SAZA 0); the sun at its true position for the point and time; one reference platform,
                the most common in recent training years (geostationary: the operational satellite nearest in
                longitude)
  stations      SELV = the encoder's orography (1.5 deg, bilinear at the point) in km; LAND_FRAC_ERA5 = ERA5's
                0.25 deg land fraction at the point
  sondes        SELV as stations
  GNSS-RO       COSMIC-2 processed by UCAR, line of sight toward north
  aircraft      each layer's centre (dlnp 0)
  AMV           geostationary (is_polar 0)
  ASCAT         Metop-B, right swath, LAND_FRAC = the encoder's land-sea fraction; incidence and azimuth at their
                training means
  marine        a BUFR report from a moored buoy (and a BUFR ship report for SHIP)

A spec is a float (a constant, in the store's raw units), MEAN (the training mean, normalised 0) or a function
f(lat, lon, time_ns, ctx) -> (N,) raw values, ctx a `Context` (the statics, and the sun's position computed once).
Report time and position within the cell are not here: a forecast frame is read at its frame time and cell centres,
a point query at its own time and position.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from bbdop.data import land_frac

MEAN = "mean"


def solar_position(time_ns, lat_deg, lon_deg) -> tuple[np.ndarray, np.ndarray]:
    """(zenith, azimuth clockwise from north) of the sun in degrees (NOAA's low-precision formulas)."""
    t, lat_deg, lon_deg = np.broadcast_arrays(
        np.asarray(time_ns, np.int64), np.asarray(lat_deg, np.float64), np.asarray(lon_deg, np.float64)
    )
    jd = t / 86_400e9 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0
    l0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360.0)
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    mr = np.radians(m)
    c = (
        np.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2 * mr) * (0.019993 - 0.000101 * jc)
        + np.sin(3 * mr) * 0.000289
    )
    omega = np.radians(125.04 - 1934.136 * jc)
    app_long = l0 + c - 0.00569 - 0.00478 * np.sin(omega)
    eps0 = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    eps = np.radians(eps0 + 0.00256 * np.cos(omega))
    decl = np.arcsin(np.sin(eps) * np.sin(np.radians(app_long)))
    y = np.tan(eps / 2) ** 2
    l0r = np.radians(l0)
    eqt = 4 * np.degrees(
        y * np.sin(2 * l0r)
        - 2 * e * np.sin(mr)
        + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
        - 0.5 * y * y * np.sin(4 * l0r)
        - 1.25 * e * e * np.sin(2 * mr)
    )  # minutes
    minutes = np.mod(t / 60e9, 1440.0)
    hour_angle = np.radians(np.mod(minutes + eqt + 4 * lon_deg, 1440.0) / 4 - 180.0)
    lat = np.radians(lat_deg)
    cos_zen = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    zen = np.arccos(np.clip(cos_zen, -1.0, 1.0))
    east = -np.cos(decl) * np.sin(hour_angle)
    north = np.cos(lat) * np.sin(decl) - np.sin(lat) * np.cos(decl) * np.cos(hour_angle)
    azi = np.mod(np.degrees(np.arctan2(east, north)), 360.0)
    return np.degrees(zen), azi


def bilinear(field: np.ndarray, lat, lon) -> np.ndarray:
    """A (H, W) field on the grid (lat 90..-90, lon 0..) bilinear at points; longitude wraps, latitude clamps."""
    h, w = field.shape
    deg = 180.0 / (h - 1)
    r = np.clip((90.0 - np.asarray(lat, np.float64)) / deg, 0, h - 1)
    c = np.mod(np.asarray(lon, np.float64), 360.0) / deg
    r0 = np.minimum(np.floor(r).astype(np.int64), h - 2)
    c0 = np.floor(c).astype(np.int64)
    fr, fc = r - r0, c - c0
    c0, c1 = c0 % w, (c0 + 1) % w
    f = np.asarray(field, np.float64)
    return (1 - fr) * ((1 - fc) * f[r0, c0] + fc * f[r0, c1]) + fr * ((1 - fc) * f[r0 + 1, c0] + fc * f[r0 + 1, c1])


class Context:
    """What spec functions share for one set of points: the statics (fields, names) and the sun's position there,
    computed on first use and reused by every query channel (and product) that needs it."""

    def __init__(self, statics, lat, lon, t):
        self.statics, self._at, self._sun = statics, (lat, lon, t), None

    def sun(self, lat, lon, t) -> tuple[np.ndarray, np.ndarray]:
        """(zenith, azimuth) in radians at the points (cached when they are the context's own)."""
        if not all(a is b for a, b in zip((lat, lon, t), self._at)):
            return tuple(np.radians(solar_position(t, lat, lon)))
        if self._sun is None:
            self._sun = tuple(np.radians(solar_position(t, lat, lon)))
        return self._sun


def _static(name: str) -> Callable:
    def f(lat, lon, t, ctx):
        fields, names = ctx.statics
        return bilinear(np.asarray(fields[list(names).index(name)]), lat, lon)

    return f


def _sun(which: str, fn) -> Callable:
    k = {"zenith": 0, "azimuth": 1}[which]
    return lambda lat, lon, t, ctx: fn(ctx.sun(lat, lon, t)[k])


def _nearest(subs: dict[str, float]) -> dict[str, Callable]:
    """Per platform flag: 1 where its sub-satellite longitude is the nearest to the point."""
    names, lons = list(subs), np.array(list(subs.values()))

    def flag(name):
        def f(lat, lon, t, ctx):
            d = np.abs((np.asarray(lon, np.float64)[:, None] - lons[None] + 180.0) % 360.0 - 180.0)
            return (np.argmin(d, 1) == names.index(name)).astype(np.float64)

        return f

    return {n: flag(n) for n in names}


def _platform(chosen: str, *others: str) -> dict[str, float]:
    return {**dict.fromkeys(others, 0.0), chosen: 1.0}


NADIR = {"sin_SAZA": 0.0, "cos_SAZA": 1.0}
SUN = {
    "sin_SOZA": _sun("zenith", np.sin),
    "cos_SOZA": _sun("zenith", np.cos),
    "sin_SOLAZI": _sun("azimuth", np.sin),
    "cos_SOLAZI": _sun("azimuth", np.cos),
}
VIEW_AZIMUTH = {"sin_BEARAZ": MEAN, "cos_BEARAZ": MEAN}  # undefined at nadir
_POLAR = {**NADIR, **SUN, **VIEW_AZIMUTH}
_SATS = (
    "is_metop_a",
    "is_metop_b",
    "is_metop_c",
    "is_suomi_npp",
    "is_noaa_15",
    "is_noaa_16",
    "is_noaa_17",
    "is_noaa_18",
    "is_noaa_19",
    "is_noaa_20",
    "is_noaa_21",
)
RO = {
    "sin_BEARAZ": 0.0,
    "cos_BEARAZ": 1.0,  # north
    "is_centre_ucar": 1.0,
    "is_mission_cosmic2": 1.0,
    r"is_centre_\w+": 0.0,
    r"is_mission_\w+": 0.0,
}

NEUTRAL: dict[str, dict] = {
    "amsua": {**_POLAR, **_platform("is_metop_b", *_SATS)},
    "atms": {**_POLAR, **_platform("is_noaa_20", *_SATS)},
    "mhs": {**_POLAR, **_platform("is_metop_b", *_SATS)},
    "iasi_pca50": {**_POLAR, **_platform("is_metop_b", *_SATS)},
    "cris_pca50": {**_POLAR, **_platform("is_noaa_20", *_SATS)},
    "goes": {**_POLAR, "is_goes_17": 0.0, "is_goes_19": 0.0, **_nearest({"is_goes_16": -75.2, "is_goes_18": -137.2})},
    "seviri": {
        **NADIR,
        "sin_SOZA": SUN["sin_SOZA"],
        "cos_SOZA": SUN["cos_SOZA"],
        "is_meteosat_8": 0.0,
        "is_meteosat_11": 0.0,
        **_nearest({"is_meteosat_10": 0.0, "is_meteosat_9": 45.5}),
    },
    "himawari": {
        **NADIR,
        "sin_SOZA": SUN["sin_SOZA"],
        "cos_SOZA": SUN["cos_SOZA"],
        **_platform("is_himawari_9", "is_himawari_8"),
    },
    "surface": {"SELV": _static("orography"), "LAND_FRAC_ERA5": lambda la, lo, t, s: land_frac(la, lo)},
    "upper": {"SELV": _static("orography")},
    "gnssro_per_level": RO,
    "gnssro": RO,
    "aircraft": {r"dlnp_L\d+": 0.0},
    "amv": {r"is_polar_\w+": 0.0},
    "ascat": {
        r"INC_(FORE|MID|AFT)": MEAN,
        r"(sin|cos)_AZ_(FORE|MID|AFT)": MEAN,
        "xtrack": MEAN,
        "is_right_swath": 1.0,
        "LAND_FRAC": _static("land_sea_mask"),
        **_platform("is_metop_b", "is_metop_a", "is_metop_c"),
    },
    "marine": {"is_bufr_BUOY": 1.0, "is_moored_BUOY": 1.0, "is_bufr_SHIP": 1.0},
}


def spec(product: str, name: str):
    """The neutral spec of `product`'s query meta `name`: its exact entry, else the first regex entry matching it."""
    table = NEUTRAL.get(product)
    if table is None:
        raise KeyError(f"no neutral query for product {product!r}")
    if name in table:
        return table[name]
    for k, v in table.items():
        if re.fullmatch(k, name):
            return v
    raise KeyError(f"no neutral value for {product}/{name}")


def neutral_meta(product: str, names, lat, lon, valid_time, statics, ctx: Context | None = None):
    """{name: (N,) raw value, or None for the training mean} for each query meta name; statics = (fields, names).
    Pass one `Context` (from `context`) to calls on the same points to share the solar geometry between them."""
    own = context(statics, lat, lon, valid_time)
    if ctx is None:
        ctx = own
    elif not all(np.array_equal(a, b) for a, b in zip(own._at, ctx._at)):
        raise ValueError("ctx is for other points or times than (lat, lon, valid_time)")
    lat, lon, t = ctx._at
    out: dict[str, np.ndarray | None] = {}
    for name in names:
        s = spec(product, name)
        if isinstance(s, str):
            out[name] = None
        elif callable(s):
            out[name] = np.asarray(s(lat, lon, t, ctx), np.float64)
        else:
            out[name] = np.full(lat.shape, float(s))
    return out


def context(statics, lat, lon, valid_time) -> Context:
    """The `Context` of points (lat, lon) at `valid_time` (one time, or one per point)."""
    lat = np.asarray(lat, np.float64).ravel()
    lon = np.asarray(lon, np.float64).ravel()
    t = np.broadcast_to(np.asarray(valid_time, "datetime64[ns]").astype(np.int64).ravel(), lat.shape)
    return Context(statics, lat, lon, t)


CELL = {"relative_time": 0.5, "relative_latitude": 0.0, "relative_longitude": 0.0}


def frame_meta(schema, stats, statics, grid_shape, valid_time) -> np.ndarray:
    """(M, H, W) float32 normalised meta of a forecast frame at `valid_time`: every cell's observation at the frame
    time and the cell centre (relative_time 0.5, relative position 0; each group's time 0.5 and position the training
    mean; no sonde drift), query channels from the neutral table, everything else normalised 0."""
    from bbdop.data import grid

    lat, lon = (np.asarray(a, np.float64) for a in grid(tuple(grid_shape)))
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    kf = schema.meta_known_future
    out = np.zeros((len(schema.meta_channels), *grid_shape), np.float32)
    by_prod: dict[str, list] = {}
    for i, c in enumerate(schema.meta_channels):
        prod, _, m = c.partition("/")
        mean, std = float(stats.meta_mean[i]), float(stats.meta_std[i])
        if m in CELL:
            raw = np.full(lat2.shape, CELL[m])
        elif re.fullmatch(r"relative_(time|latitude|longitude)_P\d+", m):
            raw = np.zeros(lat2.shape)
        elif re.fullmatch(r"relative_time_\w+", m):
            raw = np.full(lat2.shape, 0.5)
        elif re.fullmatch(r"relative_(latitude|longitude)_\w+", m) or not kf[i]:
            continue
        else:
            by_prod.setdefault(prod, []).append((i, m, mean, std))
            continue
        out[i] = (raw - mean) / std
    ctx = context(statics, lat2, lon2, valid_time)  # the sun once per frame, shared by every product
    for prod, xs in by_prod.items():
        got = neutral_meta(prod, [m for _, m, _, _ in xs], lat2, lon2, valid_time, statics, ctx)
        for i, m, mean, std in xs:
            if got[m] is not None:
                out[i] = (np.asarray(got[m]).reshape(lat2.shape) - mean) / std
    return out

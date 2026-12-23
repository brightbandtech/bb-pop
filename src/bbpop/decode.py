"""Decode a forecast's latent states at any points: `Forecast.decode(product, lat, lon, time, **meta)`.

The decoders never need the grid: each product's decoder is a per-point MLP on [the latent state sampled at the
point and blended to its valid time, that product's query meta]. This runs exactly that on a list of points:

  latent  bilinear at the point's fractional (row, col) on the grid (longitude wraps, latitude clamps), in every
          latent, then linear in time between the two latents around the valid time;
  query   the product's query meta, normalised: relative_time from the valid time and the frame whose
          [T - 3 h, T + 3 h) window holds it (so valid times start at init + 3 h, frame 1's window);
          relative_latitude / relative_longitude (where the query has them) from the offset to the nearest cell
          centre; any other channel from the keyword arguments in the store's raw units (channels.yaml: SELV in km,
          angles as sin / cos, flags 0 / 1), else the neutral query (`bbpop.neutral`), else the training mean.

    out = fc.decode("surface", lat=[40.0], lon=[-105.3], time=np.datetime64("2025-07-02T12"), SELV=[1.65])
    out["TMDB"]     # (members, 1) K

Grouped products decode one group with `group=` (aircraft layer "L250", AMV band "IR", marine "SHIP" / "BUOY",
GNSS-RO height "Z050"); without it every group is decoded at the query's time. Keyword names are checked against the
product's query channels and their channels.yaml entries.
"""

from __future__ import annotations

import numpy as np
import torch

from bbpop import channels
from bbpop import neutral as neutral_query
from bbpop.model.net import sample_points

WINDOW_START_H = -3.0  # frame T holds observations in [T - 3 h, T + 3 h)


def query_names(model, product: str) -> list[str]:
    """The meta names in `product`'s decoder query, in the order its decoder reads them."""
    i = model.schema.names.index(product)
    kf_index = model.net.kf_index.tolist()
    return [model.schema.meta_channels[kf_index[k]].split("/", 1)[1] for k in model.net.q_sel[i]]


def check_meta(model, product: str, meta: dict) -> None:
    """Raise if a keyword is not one of `product`'s query channels (listing them, with units, from channels.yaml)."""
    if product not in model.schema.names:
        raise KeyError(f"unknown product {product!r}; products: {model.schema.names}")
    q = query_names(model, product)
    unknown = sorted(set(meta) - set(q))
    if unknown:
        lines = []
        for name in q:
            if name.startswith("relative_"):
                continue  # filled from the point's time and position
            r = channels.rule(product, name, "meta") if channels.has_product(product) else None
            units = f" [{r[0]['units']}]" if r else ""
            lines.append(f"  {name}{units}")
        raise KeyError(f"{product} has no query channel {unknown}; it takes:\n" + "\n".join(lines))
    for name in meta:
        if channels.has_product(product) and channels.rule(product, name, "meta") is None:
            raise KeyError(f"{product}/{name} has no channels.yaml entry")


def decode_points(
    fc,
    product: str,
    lat,
    lon,
    valid_time,
    group=None,
    members=None,
    use_neutral=True,
    meta=None,
    chunk: int = 65536,
    obs_noise: bool = False,
    n_reports=1.0,
    noise_seed=None,
) -> dict[str, np.ndarray]:
    model = fc.model
    net, schema, stats, cfg = model.net, model.schema, model.stats, model.net.cfg
    meta = dict(meta or {})
    check_meta(model, product, meta)
    i = schema.names.index(product)
    ps = schema.products[i]
    lat = np.asarray(lat, np.float64).ravel()
    lon = np.asarray(lon, np.float64).ravel()
    n = lat.size
    if lon.size != n:
        raise ValueError(f"lat has {n} points, lon {lon.size}")
    h = np.broadcast_to(
        ((np.asarray(valid_time, "datetime64[ns]") - fc.init_time) / np.timedelta64(1, "h")).astype(np.float64), (n,)
    )
    P = cfg.frame_hours
    q_names = query_names(model, product)
    groups = sorted({v.rsplit("_", 1)[-1] for v in ps.values}) if i in cfg.groups else []
    if group is not None and group not in groups:
        raise KeyError(f"{product} has no group {group!r}; groups: {groups}")
    u = h / P  # latent steps from z_0
    n_z = fc.latents.shape[1]
    first = (P + WINDOW_START_H) / P  # frame 1's window opens here; earlier times belong to the init's own frame
    if u.min() < first or u.max() > fc.n_steps:
        raise ValueError(
            f"valid times span {u.min() * P:+.1f}..{u.max() * P:+.1f} h from the init; "
            f"the forecast covers {first * P:+.0f}..{fc.n_steps * P:+.0f} h (earlier times are the init's own "
            "observation window, which the forecast does not predict)"
        )
    j = np.clip(np.floor(u + 0.5), 1 if n_z > 1 else 0, n_z - 1)  # the frame whose window holds the time
    rel_time = (h - (j * P + WINDOW_START_H)) / P
    row = (90.0 - lat) / cfg.grid_spacing
    col = np.mod(lon, 360.0) / cfg.grid_spacing
    auto = {"relative_time": rel_time}
    if group is not None:
        auto[f"relative_time_{group}"] = rel_time
    else:  # every group at the query time
        auto.update({m: rel_time for m in q_names if m.startswith("relative_time_") and not m[14:].startswith("P")})
    for name in q_names:
        own = group is None or name.endswith(f"_{group}") or name in ("relative_latitude", "relative_longitude")
        if own and name.startswith("relative_latitude"):
            auto[name] = -(row - np.rint(row))  # rows run north to south
        if own and name.startswith("relative_longitude"):
            auto[name] = col - np.rint(col)
    if use_neutral:
        others = {v.rsplit("_", 1)[-1] for v in ps.values} - {group}
        todo = [
            m
            for m in q_names
            if m not in meta
            and m not in auto
            and not m.startswith("relative_")
            and (group is None or not any(m.endswith(f"_{g}") for g in others))
        ]
        got = neutral_query.neutral_meta(product, todo, lat, lon, valid_time, (model.statics, model.statics_names))
        auto.update({k: v for k, v in got.items() if v is not None})
    q = np.zeros((n, len(q_names)), np.float32)
    for k, name in enumerate(q_names):
        raw = meta.get(name, auto.get(name))
        if raw is None:
            continue  # the training mean
        m = stats.meta_channels.index(f"{product}/{name}")
        q[:, k] = (np.broadcast_to(np.asarray(raw, np.float64), (n,)) - stats.meta_mean[m]) / stats.meta_std[m]
    np.clip(q, -cfg.input_clip, cfg.input_clip, out=q)

    cols = list(range(len(ps.values)))
    if group is not None:
        cols = [k for k, v in enumerate(ps.values) if v.endswith(f"_{group}")]
    vidx = [stats.value_channels.index(f"{product}/{ps.values[c]}") for c in cols]
    head = net.decoders[i]
    dev = next(head.parameters()).device
    dt = next(head.parameters()).dtype
    k0 = np.clip(np.floor(u), 0, max(n_z - 2, 0)).astype(np.int64)
    k1 = np.minimum(k0 + 1, n_z - 1)
    w = (u - k0).astype(np.float32)
    sel = list(range(fc.members) if members is None else members)
    out = np.empty((len(sel), n, len(cols)), np.float32)
    from bbpop.forecast import _autocast

    with torch.no_grad(), _autocast(dev, fc.precision):
        for mi, m in enumerate(sel):
            zall = fc.latents[m].to(dev)  # (K, Z, H, W)
            for a in range(0, n, chunk):
                sl = slice(a, min(a + chunk, n))
                r = torch.as_tensor(row[sl], device=dev)
                c = torch.as_tensor(col[sl], device=dev)
                ww = torch.as_tensor(w[sl], device=dev)[:, None]
                z0 = sample_points(zall, torch.as_tensor(k0[sl], device=dev), r, c).float()
                z1 = sample_points(zall, torch.as_tensor(k1[sl], device=dev), r, c).float()
                x = torch.cat([(1 - ww) * z0 + ww * z1, torch.as_tensor(q[sl], device=dev)], 1)
                # (n_values, N): 1x1 convs on points
                o = net.decode_inputs(i, x.t()[None, :, :, None].to(dt), torch.round(r))[0, :, :, 0].float()
                out[mi, sl] = o[cols].t().cpu().numpy()
    if obs_noise:
        from bbpop.forecast import obs_noise_sigma, point_noise_rng

        sig = obs_noise_sigma(model, np.broadcast_to(n_reports, (n,)), vidx).T  # (N, C)
        seed = fc.seed if noise_seed is None else noise_seed
        for mi, m in enumerate(sel):
            # one draw per (point, channel) of the whole product, then this call's channels: a channel's noise at a
            # point does not depend on `group`; distinct queries draw independently, a repeated query repeats
            eps = point_noise_rng(seed, fc.init_time, m, product, lat, lon, h).standard_normal(
                (n, len(ps.values)), dtype=np.float32
            )
            out[mi] += sig * eps[:, cols]
    phys = out * stats.value_std[vidx] + stats.value_mean[vidx]
    return {ps.values[c]: phys[:, :, k] for k, c in enumerate(cols)}

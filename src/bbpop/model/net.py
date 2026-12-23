"""The encoder / processor / decoder network.

  E (encode)  the stem and a graph transformer map the `n_history` input frames (values, input masks and meta of
              every product, plus statics and time features) to a latent state z_0 at the last input time t0:
              `head_dim` channels per grid cell.
  P (step)    a second graph transformer steps z_T to z_{T+6h} = z_T + P(z_T, statics, time features at T and
              T + 6 h). The same weights at every step; no lead time.
  D (decode)  per product, a two-layer 1x1 MLP reads z sampled at an observation's position (bilinear) and blended
              linearly in time between the latents around its valid time, plus that product's query meta (view
              geometry, platform, station elevation, ...), and predicts the product's channels. Grouped products
              (aircraft pressure layers, AMV bands, ship / buoy reports, GNSS-RO heights) decode each group as its
              own observation: at the group's own time and position, its query holding only that group's meta.
              Products in `v_decoders` have a second decoder for their meridional wind (V), which also reads the
              latitude; its output replaces the V channels of the first.

Probabilistic model: a noise vector enters every LayerNorm of E (one draw per member, held for the forecast) and of
P (a fresh draw per member and step) through conditional scale and shift maps. The decoder has no noise.

All values and meta are normalised with the checkpoint's statistics; 0 is the training mean and every missing
input. Shapes: B samples (members), F input frames, C value channels, M meta channels, H x W grid.
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F
from torch import nn

from bbpop.model.graph import GraphConfig, GraphTransformer
from bbpop.model.stem import CellAttnStem


@dataclasses.dataclass
class ModelConfig:
    n_values: int
    n_meta: int
    n_statics: int
    n_history: int
    known_future: tuple[bool, ...]  # per meta channel: part of the decoder query
    mask_index: tuple[int, ...]  # value channels whose `valid` the stem reads as input masks
    products: tuple[dict, ...]  # per product: name, values / masks / meta channel indices
    grid_shape: tuple[int, int]
    grid_spacing: float
    encoder: dict  # GraphConfig sizes (dim, depth, num_heads, ffw_hidden, cap_deg)
    processor: dict
    # Per product: (time, lat, lon meta index, their means and stds, window start in hours from the frame time).
    position: tuple
    # Grouped products: {product index: (per group: its product-local value columns, per group: (time index,
    # mean, std, lat index, mean, std, lon index, mean, std, (all the group's own meta indices)))}
    groups: dict
    head_dim: int = 512
    head_hidden: int = 512
    n_time: int = 5
    input_clip: float = 10.0
    frame_hours: float = 6.0
    stem_dim: int = 128
    stem_hidden: int = 128
    stem_layers: int = 2
    stem_heads: int = 4
    stem_queries: int = 8
    e_noise_dim: int = 0
    p_noise_dim: int = 0
    # Products with a V-wind decoder: {product index: its product-local V columns, in the decoder's output order}.
    v_decoders: dict = dataclasses.field(default_factory=dict)
    v_hidden: int = 512

    @property
    def n_context(self) -> int:
        return self.n_statics + (self.n_history + 1) * self.n_time

    @property
    def needs_extra_step(self) -> bool:
        """A product whose window reaches past its frame time needs z one step beyond the last forecast frame."""
        return any(r[-1] > -self.frame_hours for r in self.position)


class VDecoder(nn.Module):
    """A product's V-wind channels from its decoder input x = [z, query] (..., C) and s = sin(latitude) (..., 1):
    a two-layer MLP on [x, z s, s]."""

    def __init__(self, n_in: int, n_z: int, hidden: int, n_out: int):
        super().__init__()
        self.n_z = n_z
        self.hidden = nn.Linear(n_in + n_z + 1, hidden)
        self.output = nn.Linear(hidden, n_out)

    def forward(self, x, s):
        s = s.to(x.dtype)
        return self.output(F.gelu(self.hidden(torch.cat([x, x[..., : self.n_z] * s, s], -1)))).float()


class Net(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mask_index", torch.tensor(cfg.mask_index, dtype=torch.long), persistent=False)
        kf = torch.tensor(cfg.known_future, dtype=torch.bool)
        self.register_buffer("kf_index", torch.nonzero(kf).flatten(), persistent=False)
        self.kf_pos = {int(c): k for k, c in enumerate(torch.nonzero(kf).flatten())}
        # per product, its query channels' positions within the known-future meta
        self.q_sel = [[self.kf_pos[c] for c in p["meta"] if c in self.kf_pos] for p in cfg.products]
        self.stem = CellAttnStem(
            cfg.products,
            cfg.n_history,
            cfg.n_context,
            cfg.stem_dim,
            cfg.stem_hidden,
            cfg.stem_layers,
            cfg.stem_heads,
            cfg.stem_queries,
        )
        grid = {"grid_shape": tuple(cfg.grid_shape), "grid_spacing": cfg.grid_spacing}
        self.encoder = GraphTransformer(
            GraphConfig(
                in_channels=cfg.stem_queries * cfg.stem_dim + cfg.n_context,
                out_channels=cfg.head_dim,
                cond_dim=cfg.e_noise_dim,
                **grid,
                **cfg.encoder,
            )
        )
        self.processor = GraphTransformer(
            GraphConfig(
                in_channels=cfg.head_dim + cfg.n_statics + 2 * cfg.n_time,
                out_channels=cfg.head_dim,
                cond_dim=cfg.p_noise_dim,
                **grid,
                **cfg.processor,
            )
        )
        self.encoder_noise = nn.Linear(cfg.e_noise_dim, cfg.e_noise_dim) if cfg.e_noise_dim else None
        self.processor_noise = nn.Linear(cfg.p_noise_dim, cfg.p_noise_dim) if cfg.p_noise_dim else None
        self.decoders = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(cfg.head_dim + len(self.q_sel[i]), cfg.head_hidden, 1),
                nn.GELU(),
                nn.Conv2d(cfg.head_hidden, max(len(p["values"]), 1), 1),
            )
            for i, p in enumerate(cfg.products)
        )
        self.v_decoders = nn.ModuleDict(
            {
                str(i): VDecoder(cfg.head_dim + len(self.q_sel[i]), cfg.head_dim, cfg.v_hidden, len(cols))
                for i, cols in cfg.v_decoders.items()
            }
        )

    def set_attention(self, mode: str | None) -> None:
        """ "flex", "blocked", "dense" or None (flex on CUDA, blocked elsewhere); see bbpop.model.graph."""
        self.encoder.attention = self.processor.attention = mode

    # ---------------------------------------------------------------------------------------------------- E, P

    def encode(self, values, valid, meta, time_feats, statics, noise=None) -> torch.Tensor:
        """z_0 (B, head_dim, H, W) from the input frames: values / valid (B, F, C, H, W), meta (B, F, M, H, W),
        time_feats (B, F, n_time, H, W) at the input frames; statics (S, H, W); noise (B, e_noise_dim) or None."""
        clip = self.cfg.input_clip
        b = values.shape[0]
        tf = torch.cat([time_feats, time_feats[:, -1:]], 1)  # t0's features again where a step's next frame goes
        ctx = torch.cat([statics.expand(b, -1, -1, -1), tf.flatten(1, 2)], 1).clamp(-clip, clip)
        x = self.stem(
            values.clamp(-clip, clip), valid.index_select(2, self.mask_index), meta.clamp(-clip, clip), valid, ctx
        )
        c = self.encoder_noise(noise.to(x.dtype)) if self.encoder_noise is not None and noise is not None else None
        return self.encoder(x, c)

    def step(self, z, statics, tf_now, tf_next, noise=None) -> torch.Tensor:
        """z_{T+6h} from z_T (B, head_dim, H, W); tf_now / tf_next (B, n_time, H, W); noise (B, p_noise_dim)."""
        b = z.shape[0]
        x = torch.cat([z, statics.expand(b, -1, -1, -1).to(z.dtype), tf_now.to(z.dtype), tf_next.to(z.dtype)], 1)
        c = self.processor_noise(noise.to(z.dtype)) if self.processor_noise is not None and noise is not None else None
        return z + self.processor(x, c)

    # ---------------------------------------------------------------------------------------------------- D

    def decode_frame(self, zs, j: int, meta) -> torch.Tensor:
        """Frame j's value channels (B, C, H, W), normalised, from latents zs (z_0 at t0, z_k at t0 + 6k h; needs
        z_{j-1} .. z_{j+1}) and the frame's meta (B, M, H, W): its query channels condition the decoders, its
        relative time / position channels place each cell's observation."""
        cfg = self.cfg
        kf = meta.index_select(1, self.kf_index).clamp(-cfg.input_clip, cfg.input_clip)
        z = zs[j]
        z_next = zs[j + 1] if j + 1 < len(zs) else None
        out = z.new_zeros(z.shape[0], cfg.n_values, *z.shape[-2:])
        for i, p in enumerate(cfg.products):
            if not p["values"]:
                continue
            if i in cfg.groups:
                o = self._decode_groups(i, j, zs[j - 1], z, z_next, kf, meta, *cfg.groups[i])
            else:
                o = self._decode_product(i, j, zs[j - 1], z, z_next, kf, meta)
            out[:, torch.tensor(p["values"], device=z.device)] = o.to(out.dtype)
        return out

    def _decode_product(self, i, j, z_prev, z, z_next, kf, meta):
        """Product i in frame j: z at each cell's observation position, blended to its time; the product's query."""
        ti, la, lo, tm, ts, lam, las, lom, los, start = self.cfg.position[i]
        dlat = meta[:, la] * las + lam  # offsets from the cell centre, in cells (north positive)
        dlon = meta[:, lo] * los + lom
        z_prev, z = sample(z_prev, -dlat, dlon), sample(z, -dlat, dlon)  # rows run north to south
        z_next = None if z_next is None else sample(z_next, -dlat, dlon)
        P = self.cfg.frame_hours
        u = j + (start + P * (meta[:, ti] * ts + tm)) / P  # valid time in steps from z_0
        w1 = (u - (j - 1)).clamp(0, 1)[:, None]
        zp = (1 - w1) * z_prev + w1 * z
        if z_next is not None:
            w2 = (u - j).clamp(0, 1)[:, None]
            zp = torch.where((u >= j)[:, None], (1 - w2) * z + w2 * z_next, zp)
        sel = self.q_sel[i]
        q = kf.index_select(1, torch.tensor(sel, device=kf.device)) if sel else kf[:, :0]
        rows = torch.arange(zp.shape[2], device=zp.device)
        return self.decode_inputs(i, torch.cat([zp, q.to(zp.dtype)], 1), rows)

    def decode_inputs(self, i, x, rows):
        """Product i's channels (B, C, N, W) from its decoder's input x = [z, query] (B, Cin, N, W); rows (N,): the
        grid row of each x[:, :, n], whose latitude the V-wind decoder reads (the nearest row, for a point)."""
        o = self.decoders[i](x)
        if i not in self.cfg.v_decoders:
            return o
        lat = 90.0 - rows.float() * (180.0 / (self.cfg.grid_shape[0] - 1))
        s = torch.sin(torch.deg2rad(lat)).view(1, -1, 1, 1).expand(x.shape[0], -1, x.shape[3], 1)
        v = self.v_decoders[str(i)](x.movedim(1, -1), s).movedim(-1, 1)
        return o.index_copy(1, torch.tensor(self.cfg.v_decoders[i], device=x.device), v.to(o.dtype))

    def _decode_groups(self, i, j, z_prev, z, z_next, kf, meta, group_cols, group_meta):
        """Product i's channels, each group decoded as its own observation: the cell's time / position replaced by
        the group's, the group's own query slots kept and every other group's zeroed (normalised mean)."""
        clip = self.cfg.input_clip
        ti, la, lo, tm, ts, lam, las, lom, los = self.cfg.position[i][:9]
        cell = ((ti, tm, ts), (la, lam, las), (lo, lom, los))
        slots = sorted({self.kf_pos[m] for gm in group_meta for m in gm[9] if m in self.kf_pos})
        out = None
        for cols, gm in zip(group_cols, group_meta):
            if not cols:
                continue
            mp, kq = meta.clone(), kf.clone()
            own = {self.kf_pos[m] for m in gm[9] if m in self.kf_pos}
            other = [k for k in slots if k not in own]
            if other:
                kq[:, other] = 0
            for c, (mi, cm, cs) in enumerate(cell):
                src, sm, ss = gm[3 * c : 3 * c + 3]
                if mi < 0 or src < 0:
                    continue
                v = (meta[:, src].float() * ss + sm - cm) / cs  # the group's value in the cell meta's units
                mp[:, mi] = v.to(mp.dtype)
                if mi in self.kf_pos:
                    kq[:, self.kf_pos[mi]] = v.clamp(-clip, clip).to(kq.dtype)
            o = self._decode_product(i, j, z_prev, z, z_next, kq, mp)
            if out is None:
                out = o.clone()
            idx = torch.tensor(cols, device=o.device)
            out[:, idx] = o[:, idx]
        return out


def sample(z, drow, dcol):
    """Bilinear z (B, Z, H, W) at each cell's (row + drow, col + dcol); longitude wraps, latitude clamps."""
    _, _, h, w = z.shape
    zp = torch.cat([z[..., -1:], z, z[..., :1]], -1)  # one wrapped column on each side
    rows = torch.arange(h, device=z.device, dtype=torch.float32)[None, :, None] + drow.float()
    cols = torch.arange(w, device=z.device, dtype=torch.float32)[None, None, :] + dcol.float() + 1
    grid = torch.stack([cols / (w + 1) * 2 - 1, rows / (h - 1) * 2 - 1], -1)
    out = torch.nn.functional.grid_sample(zp.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.to(z.dtype)


def sample_points(z, b, rows, cols):
    """Bilinear z (B, Z, H, W) at points (batch b, fractional row, col): (N, Z), as `sample`."""
    _, _, h, w = z.shape
    rows = rows.float().clamp(0, h - 1)
    r0 = rows.floor().clamp(max=h - 2).long()
    fr = (rows - r0)[:, None]
    cf = cols.float().floor()
    fc = (cols.float() - cf)[:, None]
    c0 = cf.long() % w
    c1 = (c0 + 1) % w
    zf = z.float()

    def at(rr, cc):
        return zf[b, :, rr, cc]

    out = (
        at(r0, c0) * (1 - fr) * (1 - fc)
        + at(r0, c1) * (1 - fr) * fc
        + at(r0 + 1, c0) * fr * (1 - fc)
        + at(r0 + 1, c1) * fr * fc
    )
    return out.to(z.dtype)

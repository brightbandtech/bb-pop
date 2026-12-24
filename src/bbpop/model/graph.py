"""Sparse graph transformer on the grid's cell points: the encoder's and the processor's backbone.

Every cell centre of the 1.5 deg grid is a token. A token attends to all tokens within a geodesic cap (15 deg)
around it. Each block is pre-norm: an affine-free LayerNorm whose scale and offset can be shifted by a per-sample
conditioning vector (the noise of the probabilistic model), multi-head attention, then a tanh-GELU feed-forward layer,
both added to a float32 residual stream. Inputs and outputs are (B, C, H, W).

Attention runs one of three ways, all computing the same function:
  "flex"    torch's FlexAttention with a block-sparse mask, compiled (the default on GPUs; needs Triton);
  "blocked" eager attention over the 128-point blocks of the processing order, each query block against only the
            key blocks within reach of its cap (any device; the default elsewhere);
  "dense"   scaled_dot_product_attention with the full (N, N) mask (small grids and tests).
"""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import nn

GPU_TYPES = ("cuda", "xpu")  # device types that run compiled flex_attention and bf16 by default
BLOCK = 128  # points per attention block (FlexAttention's block size)
_FLEX = None


RECOMPILE_LIMIT = 64  # compiled flex_attention variants (shape x dtype) one process may need


def _flex():
    """flex_attention compiled for static shapes, as in training. Each batch size, grid, head size and dtype is
    its own compiled kernel. Past torch._dynamo's recompile limit (8 by default), dynamo would silently run the
    unfused eager flex_attention: other numerics, and the full score matrix in memory. So the limit is raised,
    and hitting it raises an error instead of falling back."""
    global _FLEX
    if _FLEX is None:
        import torch._dynamo.config as dynamo_config
        from torch.nn.attention.flex_attention import flex_attention

        dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, RECOMPILE_LIMIT)
        dynamo_config.accumulated_recompile_limit = max(dynamo_config.accumulated_recompile_limit, 4 * RECOMPILE_LIMIT)
        dynamo_config.fail_on_recompile_limit_hit = True
        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


@dataclasses.dataclass
class GraphConfig:
    in_channels: int
    out_channels: int
    dim: int = 512
    depth: int = 12
    num_heads: int = 8
    ffw_hidden: int = 2048
    cap_deg: float = 15.0
    cond_dim: int = 0
    grid_shape: tuple[int, int] = (121, 240)
    grid_spacing: float = 1.5
    tile: tuple[int, int] = (8, 16)  # rows x cols of the lat/lon tiles that order the points


class FiLMLayerNorm(nn.Module):
    """Affine-free LayerNorm, then `* (1 + scale) + offset`, in float32. (scale, offset) = a learned pair, plus a
    linear map of the conditioning vector when cond_dim > 0."""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.dim = dim
        self.affine = nn.Parameter(torch.zeros(2 * dim))
        self.film = nn.Linear(cond_dim, 2 * dim) if cond_dim else None

    def forward(self, x: torch.Tensor, c: torch.Tensor | None) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            y = F.layer_norm(x.float(), (self.dim,), eps=1e-5)
            ss = self.affine
            if self.film is not None and c is not None:
                ss = ss + self.film(c.float())[:, None, :]
            scale, offset = ss.chunk(2, dim=-1)
            return y * (scale + 1.0) + offset


class Block(nn.Module):
    def __init__(self, cfg: GraphConfig):
        super().__init__()
        d, h = cfg.dim, cfg.num_heads
        self.h, self.hd = h, d // h
        self.attn_norm = FiLMLayerNorm(d, cfg.cond_dim)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d)
        self.ffw_norm = FiLMLayerNorm(d, cfg.cond_dim)
        self.up = nn.Linear(d, cfg.ffw_hidden)
        self.down = nn.Linear(cfg.ffw_hidden, d)

    def forward(self, x, c, attend):
        b, n, _ = x.shape
        y = self.attn_norm(x, c)

        def heads(t):
            return t.reshape(b, n, self.h, self.hd).transpose(1, 2)

        a = attend(heads(self.q(y)), heads(self.k(y)), heads(self.v(y)))
        a = self.out(a.transpose(1, 2).reshape(b, n, -1))
        with torch.autocast(x.device.type, enabled=False):
            x = x.float() + a.float()
        f = self.down(F.gelu(self.up(self.ffw_norm(x, c)), approximate="tanh"))
        with torch.autocast(x.device.type, enabled=False):
            return x + f.float()


def tile_order(grid_shape: tuple[int, int], tile: tuple[int, int]) -> torch.Tensor:
    """Raster index of each point in processing order: lat/lon tiles of `tile` rows x cols, row-major inside."""
    h, w = grid_shape
    th, tw = tile
    r = torch.arange(h)[:, None].expand(h, w)
    q = torch.arange(w)[None, :].expand(h, w)
    key = ((r // th) * (-(-w // tw)) + q // tw) * (th * tw) + (r % th) * tw + q % tw
    return torch.argsort(key.flatten(), stable=True)


def cap_mask(xyz: torch.Tensor, cap_deg: float) -> torch.Tensor:
    """(N, N) bool: point j within `cap_deg` great-circle degrees of point i."""
    x, y, z = xyz.unbind(-1)
    dot = x[:, None] * x[None, :] + y[:, None] * y[None, :] + z[:, None] * z[None, :]
    return dot >= math.cos(math.radians(cap_deg))


def cap_block_mask(xyz: torch.Tensor, cap_deg: float):
    """FlexAttention's BlockMask of the cap, equal to `create_block_mask`'s. That one evaluates all (N, N) point pairs
    at once (over 10 GB on the 1.5 deg grid); this counts the pairs one row of blocks at a time."""
    from torch.nn.attention.flex_attention import BlockMask

    px, py, pz = xyz.unbind(-1)
    cos_cap = torch.tensor(math.cos(math.radians(cap_deg)), dtype=px.dtype, device=px.device)

    def in_cap(b, h, qi, ki):
        return px[qi] * px[ki] + py[qi] * py[ki] + pz[qi] * pz[ki] >= cos_cap

    n = xyz.shape[0]
    nb = -(-n // BLOCK)
    points = torch.arange(n, device=px.device)
    pairs = []  # per query block, the point pairs within the cap in each key block
    for rows in points.split(BLOCK):
        per_key = in_cap(0, 0, rows[:, None], points[None, :]).sum(0)
        pairs.append(F.pad(per_key, (0, nb * BLOCK - n)).view(nb, BLOCK).sum(1))
    pairs = torch.stack(pairs)
    full = pairs == BLOCK * BLOCK

    def ordered(blocks):  # (1, 1, NB) count and (1, 1, NB, NB) indices, the selected key blocks first
        order = torch.argsort(blocks.int(), dim=-1, descending=True, stable=True)
        return blocks.sum(-1, dtype=torch.int32)[None, None], order.int()[None, None]

    partial = (pairs > 0) & ~full
    return BlockMask.from_kv_blocks(
        *ordered(partial), *ordered(full), BLOCK_SIZE=BLOCK, mask_mod=in_cap, seq_lengths=(n, n)
    )


class BlockedAttention:
    """Exact cap attention without a dense (N, N) score matrix: each 128-point query block attends to the gathered
    key blocks that hold at least one point within its cap, under the exact point mask."""

    def __init__(self, xyz: torch.Tensor, cap_deg: float, max_bytes: float = 1.5e9):
        n = xyz.shape[0]
        self.n, self.nb = n, -(-n // BLOCK)
        pad = self.nb * BLOCK - n
        p = torch.cat([xyz.float(), xyz.new_full((pad, 3), float("nan"))]) if pad else xyz.float()
        cos_cap = math.cos(math.radians(cap_deg))
        blocks = p.view(self.nb, BLOCK, 3)
        reach = []
        for i in range(self.nb):  # key blocks within reach (a superset: the exact test is the mask below)
            d = blocks[i] @ p.T  # (BLOCK, NB * BLOCK); NaN (padding) compares False
            hit = (d >= cos_cap - 1e-5).view(BLOCK, self.nb, BLOCK)
            reach.append(torch.nonzero(hit.any(2).any(0)).flatten())
        self.kmax = max(len(r) for r in reach)
        idx = torch.full((self.nb, self.kmax), self.nb, dtype=torch.long)  # index nb = an all-padding block
        for i, r in enumerate(reach):
            idx[i, : len(r)] = r
        self.kv_blocks = idx
        # exact masks per query block, (NB, BLOCK, KMAX * BLOCK); padding keys and queries masked
        pk = torch.cat([blocks, blocks.new_full((1, BLOCK, 3), float("nan"))])  # (NB + 1, BLOCK, 3)
        keys = pk[idx].view(self.nb, self.kmax * BLOCK, 3)
        # the same elementwise expression as `cap_mask` and the flex mask, so boundary points agree exactly
        qx, qy, qz = (blocks[..., i][:, :, None] for i in range(3))
        kx, ky, kz = (keys[..., i][:, None, :] for i in range(3))
        mask = qx * kx + qy * ky + qz * kz >= cos_cap
        mask[torch.isnan(blocks[..., 0])] = True  # padding queries attend anywhere (their output is dropped)
        self.mask = mask
        self.max_bytes = max_bytes

    def __call__(self, q, k, v):
        b, h, n, d = q.shape
        nb, kmax, dev = self.nb, self.kmax, q.device
        pad = nb * BLOCK - n

        def blk(t):
            t = F.pad(t, (0, 0, 0, pad)) if pad else t
            return t.view(b, h, nb, BLOCK, d)

        qb = blk(q)
        kb = torch.cat([blk(k), k.new_zeros(b, h, 1, BLOCK, d)], 2)  # block nb: padding
        vb = torch.cat([blk(v), v.new_zeros(b, h, 1, BLOCK, d)], 2)
        idx = self.kv_blocks.to(dev)
        mask = self.mask.to(dev)
        per_block = b * h * BLOCK * kmax * BLOCK * 4 * 3  # scores + softmax + gathered k/v, roughly
        step = max(1, int(self.max_bytes // per_block))
        out = []
        for s in range(0, nb, step):
            sl = slice(s, min(s + step, nb))
            kk = kb[:, :, idx[sl]].flatten(3, 4)  # (b, h, nq, kmax * BLOCK, d)
            vv = vb[:, :, idx[sl]].flatten(3, 4)
            out.append(F.scaled_dot_product_attention(qb[:, :, sl], kk, vv, attn_mask=mask[sl]))
        o = torch.cat(out, 2).view(b, h, nb * BLOCK, d)
        return o[:, :, :n]


class GraphTransformer(nn.Module):
    def __init__(self, cfg: GraphConfig):
        super().__init__()
        if cfg.dim % cfg.num_heads:
            raise ValueError(f"dim {cfg.dim} not divisible by num_heads {cfg.num_heads}")
        self.cfg = cfg
        self.attention = None  # "flex", "blocked" or "dense"; None picks flex on GPUs, blocked elsewhere
        h, w = cfg.grid_shape
        lat = 90.0 - cfg.grid_spacing * torch.arange(h, dtype=torch.float64)
        lon = cfg.grid_spacing * torch.arange(w, dtype=torch.float64)
        la = torch.deg2rad(lat[:, None].expand(h, w).flatten())
        lo = torch.deg2rad(lon[None, :].expand(h, w).flatten())
        self.register_buffer("spatial", torch.stack([la.sin(), lo.sin(), lo.cos()], -1).float(), persistent=False)
        xyz = torch.stack([la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()], -1)
        order = tile_order(cfg.grid_shape, cfg.tile)
        self.register_buffer("order", order, persistent=False)
        self.register_buffer("inverse_order", torch.argsort(order), persistent=False)
        self.register_buffer("ordered_xyz", xyz[order].float(), persistent=False)
        self._block_mask = None
        self._blocked = None
        d = cfg.dim
        self.enc0 = nn.Linear(cfg.in_channels + 3, d)
        self.enc1 = nn.Linear(d, d)
        self.enc_norm = FiLMLayerNorm(d, cfg.cond_dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.final_norm = FiLMLayerNorm(d, cfg.cond_dim)
        self.output = nn.Linear(d, cfg.out_channels)

    def _attend(self, device: torch.device):
        return self._attend_mode(self.attention or ("flex" if device.type in GPU_TYPES else "blocked"), device)

    def _attend_mode(self, mode: str, device: torch.device | None = None):
        """attention(q, k, v) over the tile-ordered points, (B, heads, N, head_dim) each."""
        device = device or self.ordered_xyz.device
        if mode == "dense":
            mask = cap_mask(self.ordered_xyz, self.cfg.cap_deg)
            return lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        if mode == "blocked":
            if self._blocked is None:
                self._blocked = BlockedAttention(self.ordered_xyz.cpu(), self.cfg.cap_deg)
            return self._blocked
        if mode != "flex":
            raise ValueError(f"attention {mode!r}: flex, blocked or dense")
        if self._block_mask is None or self._block_mask.kv_indices.device != device:
            self._block_mask = cap_block_mask(self.ordered_xyz, self.cfg.cap_deg)
        bm, flex = self._block_mask, _flex()
        return lambda q, k, v: flex(q, k, v, block_mask=bm)

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        b, _, h, w = x.shape
        if (h, w) != tuple(self.cfg.grid_shape):
            raise ValueError(f"built for grid {self.cfg.grid_shape}, got {(h, w)}")
        t = x.flatten(2).transpose(1, 2)  # (B, N, C), raster order
        t = torch.cat([t, self.spatial.to(t.dtype).expand(b, -1, -1)], -1)
        t = self.enc_norm(self.enc1(F.silu(self.enc0(t))), c)
        t = t[:, self.order]
        attend = self._attend(x.device)
        for blk in self.blocks:
            t = blk(t, c, attend)
        t = self.final_norm(t, c)[:, self.inverse_order]
        return self.output(t).transpose(1, 2).reshape(b, -1, h, w)

"""Input stem: per-cell attention over (product, frame) tokens.

Per product, a small 1x1-conv MLP (shared over frames) turns its values, input masks and meta in one frame into a
token; learned product and frame embeddings are added, and one context token is made from the statics and time
features. Two pre-norm transformer layers attend over the tokens of each cell (absent (product, frame) tokens are
masked out), and `queries` learned queries pool them into queries x dim channels per cell. The output is those
channels followed by the context fields, as the encoder's input.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ProductEncoders(nn.Module):
    """One 1x1-conv MLP per product: (values, masks, meta) of that product in one frame -> `out` features."""

    def __init__(self, products, hidden: int, out: int):
        super().__init__()
        for k, p in enumerate(products):
            for key in ("values", "masks", "meta"):
                self.register_buffer(f"i{k}_{key}", torch.tensor(p.get(key, []), dtype=torch.long), persistent=False)
        self.mlps = nn.ModuleList()
        for p in products:
            c_in = len(p["values"]) + len(p.get("masks", [])) + len(p.get("meta", []))
            self.mlps.append(nn.Sequential(nn.Conv2d(c_in, hidden, 1), nn.GELU(), nn.Conv2d(hidden, out, 1)))

    def forward(self, vals, masks, meta, valid):
        """(B, F, *, H, W) inputs -> features (B, F, P, out, H, W) and coverage (B, F, P, H, W)."""
        b, f = vals.shape[:2]
        feats, cover = [], []
        for k, mlp in enumerate(self.mlps):
            iv, im, ie = (getattr(self, f"i{k}_{key}") for key in ("values", "masks", "meta"))
            parts = [vals.index_select(2, iv)]
            if len(im):
                parts.append(masks.index_select(2, im))
            if len(ie):
                parts.append(meta.index_select(2, ie))
            x = torch.cat(parts, 2).flatten(0, 1)
            y = mlp(x.to(mlp[0].weight.dtype))
            feats.append(y.unflatten(0, (b, f)))
            cover.append(valid.index_select(2, iv).amax(2) > 0)
        return torch.stack(feats, 2), torch.stack(cover, 2)


class TokenBlock(nn.Module):
    """Pre-norm transformer layer over a cell's tokens; `keep` (N, T) masks absent tokens as keys."""

    def __init__(self, d: int, heads: int, hidden: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x, keep):
        n, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.proj(a.transpose(1, 2).reshape(n, t, d))
        return x + self.mlp(self.n2(x))


class CellAttnStem(nn.Module):
    def __init__(
        self, products, n_frames: int, n_context: int, dim: int, hidden: int, layers: int, heads: int, queries: int
    ):
        super().__init__()
        self.enc = ProductEncoders(products, hidden, dim)
        self.product_emb = nn.Parameter(torch.zeros(len(products), dim))
        self.frame_emb = nn.Parameter(torch.zeros(n_frames, dim))
        self.ctx = nn.Sequential(nn.Linear(n_context, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.blocks = nn.ModuleList([TokenBlock(dim, heads, 2 * dim) for _ in range(layers)])
        self.queries = nn.Parameter(torch.zeros(queries, dim))
        self.norm = nn.LayerNorm(dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.heads = heads

    def forward(self, vals, masks, meta, valid, ctx):
        feats, cover = self.enc(vals, masks, meta, valid)  # (B, F, P, d, H, W), (B, F, P, H, W)
        b, f, p, d, h, w = feats.shape
        tok = feats.permute(0, 4, 5, 1, 2, 3).reshape(b * h * w, f * p, d)
        tok = tok + (self.frame_emb[:, None, :] + self.product_emb[None, :, :]).reshape(f * p, d).to(tok.dtype)
        c = self.ctx(ctx.permute(0, 2, 3, 1).reshape(b * h * w, -1).to(tok.dtype))
        tok = torch.cat([c[:, None, :], tok], 1)  # (N, 1 + F*P, d)
        keep = torch.cat(
            [
                torch.ones(b * h * w, 1, dtype=torch.bool, device=tok.device),
                cover.permute(0, 3, 4, 1, 2).reshape(b * h * w, f * p),
            ],
            1,
        )
        for blk in self.blocks:
            tok = blk(tok, keep)
        n, t, _ = tok.shape
        kv = self.kv(self.norm(tok)).view(n, t, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        # repeat, not expand: torch 2.9's bf16 attention on Intel GPUs reads past the end of a broadcast query
        q = self.queries.to(tok.dtype).view(1, -1, self.heads, d // self.heads).transpose(1, 2).repeat(n, 1, 1, 1)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=keep[:, None, None, :])
        out = out.transpose(1, 2).reshape(b, h, w, -1).permute(0, 3, 1, 2)
        return torch.cat([out, ctx.to(out.dtype)], 1)

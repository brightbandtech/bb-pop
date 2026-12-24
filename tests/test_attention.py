"""The CPU attention ("blocked": exact cap attention over 128-point blocks) and the GPU attention ("flex": compiled
flex_attention under a block mask) against dense masked attention."""

import math

import pytest
import torch
import torch.nn.functional as F

from bbpop.model.graph import GPU_TYPES, GraphConfig, GraphTransformer, cap_block_mask, cap_mask

GPU = next((d for d in GPU_TYPES if getattr(torch, d).is_available()), None)


def _net(spacing=7.5, cap=20.0):
    h, w = int(180 / spacing) + 1, int(360 / spacing)
    cfg = GraphConfig(
        in_channels=5,
        out_channels=3,
        dim=64,  # head dim 16: compiled flex_attention needs at least 16
        depth=2,
        num_heads=4,
        ffw_hidden=128,
        cap_deg=cap,
        grid_shape=(h, w),
        grid_spacing=spacing,
        tile=(4, 8),
    )
    torch.manual_seed(0)
    return GraphTransformer(cfg).eval(), (h, w)


@pytest.mark.parametrize("spacing,cap", [(7.5, 20.0), (6.0, 15.0), (1.5, 15.0)])
def test_blocked_matches_dense_attention(spacing, cap):
    net, _ = _net(spacing, cap)
    n = net.ordered_xyz.shape[0]
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(1, 2, n, 8, generator=g) for _ in range(3))
    blocked = net._attend_mode("blocked")(q, k, v)
    # the dense reference needs (rows, N) scores: on the full 1.5 deg grid (N = 29040) all N rows would take ~10 GB, so
    # there it is computed for a spread of query rows (every block, both poles), which it gives exactly
    rows = torch.arange(n) if n <= 8192 else torch.unique(torch.cat([torch.arange(0, n, 61), torch.tensor([n - 1])]))
    xyz = net.ordered_xyz
    mask = cap_mask(xyz, cap)[rows] if n <= 8192 else _cap_rows(xyz, rows, cap)
    dense = F.scaled_dot_product_attention(q[:, :, rows], k, v, attn_mask=mask)
    torch.testing.assert_close(blocked[:, :, rows], dense, atol=2e-6, rtol=1e-5)


def _cap_rows(xyz, rows, cap):
    """Rows `rows` of cap_mask(xyz, cap), computed the same way, without the (N, N) matrix."""
    x, y, z = xyz.unbind(-1)
    i = rows
    dot = x[i, None] * x[None, :] + y[i, None] * y[None, :] + z[i, None] * z[None, :]
    return dot >= math.cos(math.radians(cap))


def test_cap_rows_match_cap_mask():
    net, _ = _net()
    rows = torch.tensor([0, 5, net.ordered_xyz.shape[0] - 1])
    assert torch.equal(_cap_rows(net.ordered_xyz, rows, 20.0), cap_mask(net.ordered_xyz, 20.0)[rows])


def test_blocked_matches_dense_network():
    net, (h, w) = _net()
    x = torch.randn(2, 5, h, w, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        net.attention = "dense"
        a = net(x)
        net.attention = "blocked"
        b = net(x)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("spacing,cap", [(7.5, 20.0), (6.0, 15.0), (6.0, 60.0)])  # the 60 deg cap has full blocks
def test_cap_block_mask_matches_create_block_mask(spacing, cap):
    from torch.nn.attention.flex_attention import create_block_mask

    xyz = _net(spacing, cap)[0].ordered_xyz
    n = xyz.shape[0]
    mask = cap_mask(xyz, cap)
    want = create_block_mask(lambda b, h, q, k: mask[q, k], B=None, H=None, Q_LEN=n, KV_LEN=n, device="cpu")
    got = cap_block_mask(xyz, cap)
    assert got.seq_lengths == want.seq_lengths and got.BLOCK_SIZE == want.BLOCK_SIZE
    assert cap < 60 or want.full_kv_num_blocks.sum() > 0
    for name in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices"):
        a, b = getattr(got, name), getattr(want, name)
        assert a.dtype == b.dtype and torch.equal(a, b), name


@pytest.mark.gpu
@pytest.mark.skipif(GPU is None, reason="needs a CUDA or Intel GPU")
def test_flex_matches_dense_network():
    net, (h, w) = _net()
    net = net.to(GPU)
    x = torch.randn(2, 5, h, w, generator=torch.Generator().manual_seed(2)).to(GPU)
    with torch.no_grad():
        net.attention = "dense"
        a = net(x)
        net.attention = "flex"
        b = net(x)
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

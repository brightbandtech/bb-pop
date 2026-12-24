"""The input stem on the GPU in bf16 (what a forecast runs) against the CPU in fp32. No checkpoint needed."""

import pytest
import torch

from bbpop.model.graph import GPU_TYPES
from bbpop.model.stem import CellAttnStem

GPU = next((d for d in GPU_TYPES if getattr(torch, d).is_available()), None)


@pytest.mark.gpu
@pytest.mark.skipif(GPU is None, reason="needs a CUDA or Intel GPU")
def test_bf16_stem_matches_cpu():
    b, f, h, w = 2, 4, 16, 32
    products = [{"values": [2 * i, 2 * i + 1], "masks": [2 * i, 2 * i + 1], "meta": [i]} for i in range(6)]
    torch.manual_seed(0)
    stem = CellAttnStem(products, f, n_context=5, dim=64, hidden=64, layers=2, heads=4, queries=8).eval()
    torch.nn.init.normal_(stem.queries)  # released stems have distinct queries; they start at zero
    vals, meta, ctx = torch.randn(b, f, 12, h, w), torch.randn(b, f, 6, h, w), torch.randn(b, 5, h, w)
    valid = (torch.rand(b, f, 12, h, w) > 0.7).float()
    x = (vals * valid, valid, meta, valid, ctx)
    with torch.no_grad():
        want = stem(*x)
        with torch.autocast(GPU, torch.bfloat16):
            got = stem.to(GPU)(*(t.to(GPU) for t in x)).float().cpu()
    torch.testing.assert_close(got, want, atol=0.05, rtol=0)

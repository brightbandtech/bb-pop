"""The V-wind decoders ("bbdop/2" checkpoints): they replace the V channels and nothing else, the same way on the grid
and at points."""

import dataclasses

import numpy as np
import pytest
import torch

from bbpop import checkpoint
from bbpop.forecast import Forecast
from bbpop.model.net import ModelConfig, Net
from conftest import SHIPPED, V_FIXED, golden_file, golden_model, golden_model_file

INIT = np.datetime64("2025-07-01T00", "ns")
GRAPH = {"dim": 16, "depth": 1, "num_heads": 2, "ffw_hidden": 16, "cap_deg": 15.0}
CFG = ModelConfig(
    n_values=5,
    n_meta=6,
    n_statics=6,
    n_history=4,
    known_future=(True,) * 6,
    mask_index=(0, 3),
    products=(
        {"name": "a", "values": [0, 1, 2], "masks": [0], "meta": [0, 1, 2]},
        {"name": "b", "values": [3, 4], "masks": [3], "meta": [3, 4, 5]},
    ),
    grid_shape=(13, 24),
    grid_spacing=15.0,
    encoder=GRAPH,
    processor=GRAPH,
    position=((0, 1, 2, 0.5, 0.3, 0.0, 0.3, 0.0, 0.3, -3.0), (3, 4, 5, 0.5, 0.3, 0.0, 0.3, 0.0, 0.3, -3.0)),
    groups={},
    head_dim=8,
    head_hidden=8,
    stem_dim=8,
    stem_hidden=8,
    stem_heads=2,
    stem_queries=1,
)


def _nets():
    torch.manual_seed(0)
    old = Net(CFG).eval()
    new = Net(dataclasses.replace(CFG, v_decoders={0: (2, 0)}, v_hidden=8)).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("v_decoders.0.") for k in missing)
    return old, new


def test_no_v_decoder_by_default():
    old, _ = _nets()
    assert not [k for k in old.state_dict() if k.startswith("v_decoders")]


def test_only_the_v_channels_change():
    old, new = _nets()
    zs, meta = [torch.randn(2, 8, 13, 24) for _ in range(3)], torch.randn(2, 6, 13, 24)
    with torch.no_grad():
        a, b = old.decode_frame(zs, 1, meta), new.decode_frame(zs, 1, meta)
    changed = [c for c in range(5) if not torch.equal(a[:, c], b[:, c])]
    assert changed == [0, 2]  # product 0's columns 2 and 0


def test_output_order_and_latitude():
    """Output k goes to column v_decoders[i][k]; the decoder reads sin(latitude) of the row it is given."""
    _, new = _nets()
    d = new.v_decoders["0"]
    with torch.no_grad():
        for p in d.parameters():
            p.zero_()
        d.hidden.weight[0, -1] = 1.0  # hidden unit 0 = GELU(sin(latitude))
        d.output.weight[0, 0] = 1.0
        d.output.bias[1] = 7.0
        x = torch.randn(1, 8 + 3, 13, 24)
        out = new.decode_inputs(0, x, torch.arange(13))
        want = torch.nn.functional.gelu(torch.sin(torch.deg2rad(90.0 - 15.0 * torch.arange(13.0))))
        assert torch.allclose(out[0, 2], want[:, None].expand(13, 24), atol=1e-6)  # north first
        assert torch.all(out[0, 0] == 7.0)
        # points: the same input and row give the same values as the grid
        pts = new.decode_inputs(0, x[0].flatten(1)[None, :, :, None], torch.arange(13).repeat_interleave(24))
    assert torch.allclose(pts[0, :, :, 0], out[0].flatten(1), atol=1e-5)


def test_loading_is_strict(tmp_path):
    _, new = _nets()
    old = Net(CFG)
    with pytest.raises(RuntimeError, match="v_decoders"):  # V decoders without a config for them, and the reverse
        old.load_state_dict(new.state_dict())
    with pytest.raises(RuntimeError, match="v_decoders"):
        new.load_state_dict(old.state_dict())
    for fmt, v in (("bbdop/1", {0: (2,)}), ("bbdop/2", {}), ("bbdop/3", {})):
        torch.save({"format": fmt, "config": {"groups": {}, "v_decoders": v}}, tmp_path / "ck.pt")
        with pytest.raises(ValueError, match="bbdop/"):
            checkpoint.load(str(tmp_path / "ck.pt"), "cpu")


@pytest.mark.golden
@pytest.mark.parametrize("name", sorted(V_FIXED))
def test_v_fixed_checkpoint_changes_only_v(name):
    """Against the checkpoint it was made from: every weight bit-identical, and on the same latents only the surface,
    radiosonde and aircraft V channels differ, on the grid and at points."""

    def raw(n):
        return torch.load(golden_file(golden_model_file(n)), map_location="cpu", weights_only=True, mmap=True)

    a, b = raw(SHIPPED[name]), raw(V_FIXED[name])
    assert a["format"] == "bbdop/1" and b["format"] == "bbdop/2"
    assert all(torch.equal(v, b["weights"][k]) for k, v in a["weights"].items())
    assert all(k.startswith("v_decoders.") for k in set(b["weights"]) - set(a["weights"]))

    fcs = []
    for n in (SHIPPED[name], V_FIXED[name]):
        model = golden_model(n, "cpu")
        cfg = model.net.cfg
        g = torch.Generator().manual_seed(0)
        lat = torch.randn(1, 2 + int(cfg.needs_extra_step), cfg.head_dim, *cfg.grid_shape, generator=g)
        fm = torch.zeros(1, cfg.n_meta, *cfg.grid_shape, dtype=torch.float16)
        fcs.append(Forecast(model, INIT, 1, lat, fm, "fp32", 0))
    old, new = fcs
    channels = old.model.schema.value_channels
    want = {c for c in channels if c == "surface/V" or c.startswith(("upper/V_", "aircraft/V_"))}
    assert len(want) == 29
    x, y = old.frame(1), new.frame(1)
    assert {c for k, c in enumerate(channels) if not np.array_equal(x[:, k], y[:, k])} == want

    lats, lons = np.array([-60.2, -44.1, 0.3, 51.7]), np.array([10.0, 200.4, 300.2, 5.9])
    for product in ("surface", "upper", "aircraft", "marine", "amv"):
        p, q = (f.decode(product, lats, lons, INIT + np.timedelta64(6, "h")) for f in (old, new))
        assert {f"{product}/{c}" for c in p if not np.array_equal(p[c], q[c])} == {
            c for c in want if c.startswith(f"{product}/")
        }

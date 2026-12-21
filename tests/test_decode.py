"""Forecast.decode (the shipped BB-POP, 2 members): keyword validation, shapes and the time range, on random latents
(no forecast run)."""

import numpy as np
import pytest
import torch

from bbdop.decode import query_names
from bbdop.forecast import Forecast
from conftest import SHIPPED, golden_model

INIT = np.datetime64("2025-07-01T00", "ns")


@pytest.fixture(scope="module")
def fc():
    model = golden_model(SHIPPED["bb-pop"], "cpu")
    cfg = model.net.cfg
    n_steps = 2
    k = n_steps + 1 + int(cfg.needs_extra_step)
    g = torch.Generator().manual_seed(0)
    lat = torch.randn(2, k, cfg.head_dim, *cfg.grid_shape, generator=g)
    fm = torch.zeros(n_steps, cfg.n_meta, *cfg.grid_shape, dtype=torch.float16)
    return Forecast(model, INIT, n_steps, lat, fm, "fp32", 0)


pytestmark = pytest.mark.golden


def test_decode_shapes(fc):
    out = fc.decode("surface", lat=[40.0, -33.9], lon=[-105.3, 18.4], time=INIT + np.timedelta64(6, "h"))
    p = fc.model.schema.product("surface")
    assert sorted(out) == sorted(p.values)
    assert all(v.shape == (2, 2) and np.isfinite(v).all() for v in out.values())


def test_decode_accepts_query_keywords(fc):
    names = [m for m in query_names(fc.model, "surface") if not m.startswith("relative_")]
    assert "SELV" in names
    a = fc.decode("surface", lat=[40.0], lon=[-105.3], time=INIT + np.timedelta64(3, "h"), SELV=[0.0])
    b = fc.decode("surface", lat=[40.0], lon=[-105.3], time=INIT + np.timedelta64(3, "h"), SELV=[3.0])
    assert any(not np.allclose(a[k], b[k]) for k in a), "SELV changed nothing"


def test_decode_rejects_unknown_keyword(fc):
    with pytest.raises(KeyError, match="SELV"):  # the message lists the channels it takes
        fc.decode("surface", lat=[40.0], lon=[-105.3], time=INIT, elevation=[1.6])


def test_decode_rejects_unknown_product_and_group(fc):
    with pytest.raises(KeyError):
        fc.decode("no_such_product", lat=[0.0], lon=[0.0], time=INIT)
    with pytest.raises(KeyError):
        fc.decode("aircraft", lat=[0.0], lon=[0.0], time=INIT, group="L999")


def test_decode_rejects_times_outside_forecast(fc):
    with pytest.raises(ValueError):
        fc.decode("surface", lat=[0.0], lon=[0.0], time=INIT + np.timedelta64(13, "h"))
    with pytest.raises(ValueError):
        fc.decode("surface", lat=[0.0], lon=[0.0], time=INIT - np.timedelta64(1, "h"))
    with pytest.raises(ValueError, match="init's own"):  # the init's window: before frame 1's
        fc.decode("surface", lat=[0.0], lon=[0.0], time=INIT + np.timedelta64(2, "h"))
    fc.decode("surface", lat=[0.0], lon=[0.0], time=INIT + np.timedelta64(3, "h"))  # frame 1's window opens


def test_decode_group(fc):
    out = fc.decode("aircraft", lat=[40.0], lon=[-105.3], time=INIT + np.timedelta64(6, "h"), group="L250")
    assert out and all(k.endswith("_L250") for k in out)

"""Forecast.to_zarr (what the CLI writes, frame by frame) gives exactly to_xarray's datasets. On random latents."""

import numpy as np
import pytest
import torch
import xarray as xr

from bbdop.forecast import Forecast
from conftest import SHIPPED, golden_model

INIT = np.datetime64("2025-07-01T00", "ns")
pytestmark = pytest.mark.golden


@pytest.fixture(scope="module")
def fc():
    model = golden_model(SHIPPED["bb-pop"], "cpu")
    cfg = model.net.cfg
    n_steps = 2
    k = n_steps + 1 + int(cfg.needs_extra_step)
    g = torch.Generator().manual_seed(0)
    lat = torch.randn(2, k, cfg.head_dim, *cfg.grid_shape, generator=g)
    fm = torch.zeros(n_steps, cfg.n_meta, *cfg.grid_shape, dtype=torch.float16)
    return Forecast(model, INIT, n_steps, lat, fm, "fp32", 3)


def test_to_zarr_equals_to_xarray(fc, tmp_path):
    products = ["surface", "aircraft"]
    want = fc.to_xarray(products, obs_noise=True)
    paths = fc.to_zarr(str(tmp_path), products, obs_noise=True)
    assert sorted(paths) == sorted(str(tmp_path / f"{p}.zarr") for p in products)
    for p in products:
        got = xr.open_zarr(tmp_path / f"{p}.zarr").load()
        xr.testing.assert_identical(got, want[p])

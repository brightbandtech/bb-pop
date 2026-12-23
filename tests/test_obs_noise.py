"""Observation noise (BB-POP): off by default; white with the learned per-report sigma / sqrt(n_reports); repeatable
from its seed. On random latents (no forecast run)."""

import numpy as np
import pytest
import torch

from bbpop.forecast import Forecast, obs_noise_rng, obs_noise_sigma
from conftest import SHIPPED, golden_model

INIT = np.datetime64("2025-07-01T00", "ns")
pytestmark = pytest.mark.golden


def _forecast(name, members=2):
    model = golden_model(name, "cuda" if torch.cuda.is_available() else "cpu")
    cfg = model.net.cfg
    n_steps = 1
    k = n_steps + 1 + int(cfg.needs_extra_step)
    g = torch.Generator().manual_seed(0)
    lat = torch.randn(members, k, cfg.head_dim, *cfg.grid_shape, generator=g)
    fm = torch.zeros(n_steps, cfg.n_meta, *cfg.grid_shape, dtype=torch.float16)
    return Forecast(model, INIT, n_steps, lat, fm, "fp32", 3)


@pytest.fixture(scope="module")
def pop():
    return _forecast(SHIPPED["bb-pop"])  # the shipped BB-POP: a bundle without it fails rather than test another


@pytest.fixture(scope="module")
def clean(pop):
    return pop.frame(1)


@pytest.fixture(scope="module")
def noisy(pop):
    return pop.frame(1, obs_noise=True)  # each full-frame decode takes ~30 s on a CPU: shared by the tests


def test_sigmas_are_loaded(pop):
    s = pop.model.obs_noise
    assert s is not None and s.shape == (pop.model.net.cfg.n_values,)
    assert np.all(s > 0) and np.all(s < 1)  # normalised units


def test_off_by_default(pop, clean):
    assert np.array_equal(pop.frame(1, obs_noise=False), clean)


def test_frame_noise_is_white_with_the_sigma(pop, clean, noisy):
    z = (noisy - clean) / pop.model.obs_noise[None, :, None, None]
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
    per_channel = z.std(axis=(0, 2, 3))
    assert np.all(np.abs(per_channel - 1) < 0.02)
    assert abs(np.corrcoef(z[0].ravel(), z[1].ravel())[0, 1]) < 0.01  # members draw independently


def test_n_reports_scales_by_one_over_sqrt_n(pop, clean, noisy):
    d4 = pop.frame(1, obs_noise=True, n_reports=4) - clean
    np.testing.assert_allclose(d4, (noisy - clean) / 2, rtol=1e-4, atol=1e-6)
    sig = obs_noise_sigma(pop.model, np.array([0.2, 1.0, 4.0]))  # fewer than one report counts as one
    np.testing.assert_allclose(sig[:, 0], sig[:, 1])
    np.testing.assert_allclose(sig[:, 2], sig[:, 1] / 2)


def test_noise_repeats_from_its_seed(pop, noisy):
    alone = pop.frame(1, members=[1], obs_noise=True)[0]  # again, for one member alone: the same up to rounding
    np.testing.assert_allclose(alone, noisy[1], rtol=0, atol=1e-5)
    shape = noisy.shape[1:]
    a = obs_noise_rng(pop.seed, pop.init_time, 1, 1).standard_normal(shape, dtype=np.float32)
    b = obs_noise_rng(11, pop.init_time, 1, 1).standard_normal(shape, dtype=np.float32)
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.01  # another noise_seed draws afresh


def test_decode_noise_in_physical_units(pop):
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(-80, 80, 20000), rng.uniform(0, 360, 20000)
    t = INIT + np.timedelta64(6, "h")
    clean = pop.decode("surface", lat, lon, t)
    noisy = pop.decode("surface", lat, lon, t, obs_noise=True)
    again = pop.decode("surface", lat, lon, t, obs_noise=True)
    stats = pop.model.stats
    for ch in clean:
        i = stats.value_channels.index(f"surface/{ch}")
        sig = obs_noise_sigma(pop.model, channels=[i])[0] * stats.value_std[i]
        z = (noisy[ch] - clean[ch]) / sig
        assert abs(z.std() - 1) < 0.02 and abs(z.mean()) < 0.02, ch
        assert np.array_equal(noisy[ch], again[ch])
    quarter = pop.decode("surface", lat, lon, t, obs_noise=True, n_reports=np.full(lat.size, 4.0))
    ch = next(iter(clean))
    ulp = np.spacing(np.abs(clean[ch]).max())  # float32 rounding of large physical values (Pa)
    np.testing.assert_allclose(quarter[ch] - clean[ch], (noisy[ch] - clean[ch]) / 2, rtol=1e-3, atol=4 * ulp)


def test_decode_noise_is_drawn_per_query(pop):
    lat, lon = np.array([40.0, -33.9]), np.array([-105.3, 18.4])
    t6, t9 = INIT + np.timedelta64(6, "h"), INIT + np.timedelta64(4, "h")

    def noise(lat, lon, t, **kw):
        a, b = pop.decode("surface", lat, lon, t, obs_noise=True, **kw), pop.decode("surface", lat, lon, t, **kw)
        return np.stack([a[c] - b[c] for c in a])

    n6 = noise(lat, lon, t6)
    assert np.array_equal(n6, noise(lat, lon, t6))  # a repeated query repeats its noise
    assert not np.allclose(n6, noise(lat, lon, t9), rtol=0, atol=0)  # another time draws afresh
    assert not np.allclose(n6[:, :, 1:], noise(lat[1:], lon[1:], t6), rtol=0, atol=0)  # the same point, another query


def test_decode_noise_does_not_depend_on_group(pop):
    product = "aircraft"
    if product not in pop.model.schema.names:
        pytest.skip("no aircraft product")
    lat, lon, t = np.array([40.0]), np.array([-105.3]), INIT + np.timedelta64(6, "h")
    every = pop.decode(product, lat, lon, t, obs_noise=True)
    one = pop.decode(product, lat, lon, t, group="L250", obs_noise=True)
    for ch, v in one.items():
        # same noise on the channel; the clean values differ by the group's query, so compare the noise alone
        ref_one, ref_every = pop.decode(product, lat, lon, t, group="L250"), pop.decode(product, lat, lon, t)
        np.testing.assert_allclose(v - ref_one[ch], every[ch] - ref_every[ch], rtol=1e-4, atol=1e-3)


def test_xarray_records_the_noise(pop):
    ds = pop.to_xarray(["surface"], obs_noise=True)["surface"]
    assert ds.attrs["observation_noise"].startswith("per-report sigma")
    assert "n_reports 1" in ds.attrs["observation_noise"] and "noise seed 3" in ds.attrs["observation_noise"]
    assert pop.to_xarray(["surface"])["surface"].attrs["observation_noise"] == "none"


def test_deterministic_model_has_none():
    dop = _forecast("bb-dop", members=1)
    assert dop.model.obs_noise is None
    with pytest.raises(ValueError, match="no observation noise"):
        dop.frame(1, obs_noise=True)

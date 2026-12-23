"""Member noise: one encoder vector per (init, member), one processor vector per (init, member, step); every init
draws afresh, and a forecast repeats from its seed. No checkpoint needed."""

import numpy as np
import pytest

from bbpop.forecast import member_noise, obs_noise_rng

A, B = np.datetime64("2025-07-01T00"), np.datetime64("2025-07-01T06")


def test_repeats_from_its_seed():
    e1, p1 = member_noise(0, A, 2, 32, 32, 5)
    e2, p2 = member_noise(0, A, 2, 32, 32, 5)
    assert np.array_equal(e1, e2) and np.array_equal(p1, p2)


@pytest.mark.parametrize("other", [(0, B, 2), (0, A, 3), (1, A, 2)], ids=["init", "member", "seed"])
def test_inits_members_and_seeds_draw_independently(other):
    e1, p1 = member_noise(0, A, 2, 32, 32, 5)
    e2, p2 = member_noise(*other, 32, 32, 5)
    x, y = np.concatenate([e1, p1.ravel()]), np.concatenate([e2, p2.ravel()])
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.3  # 192 samples: independent draws, not the same vector


def test_steps_draw_afresh_and_do_not_depend_on_the_horizon():
    _, p5 = member_noise(0, A, 0, 32, 32, 5)
    _, p9 = member_noise(0, A, 0, 32, 32, 9)
    assert np.array_equal(p5, p9[:5])
    assert not np.allclose(p5[0], p5[1])


def test_correlation_across_many_inits_is_null():
    inits = A + np.arange(200) * np.timedelta64(6, "h")
    e = np.stack([member_noise(0, t, 3, 32, 0, 0)[0].numpy() for t in inits])  # member 3 at every init
    assert np.abs(e.mean(0)).max() < 0.35  # no fixed per-member vector (one would give |mean| ~ 1)


def test_obs_noise_differs_across_inits():
    a = obs_noise_rng(0, A, 0, 1).standard_normal(1000)
    b = obs_noise_rng(0, B, 0, 1).standard_normal(1000)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.15


def test_negative_seed_raises():
    with pytest.raises(ValueError, match="seed"):
        member_noise(-1, A, 0, 4, 4, 1)

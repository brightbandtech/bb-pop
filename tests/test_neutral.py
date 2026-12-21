"""The neutral query's shared context (no checkpoint needed)."""

import numpy as np
import pytest

from bbdop import neutral


def test_context_must_match_the_points():
    statics = (np.zeros((1, 4, 8)), ["orography"])
    lat, lon, t = np.array([10.0, 20.0]), np.array([30.0, 40.0]), np.datetime64("2025-07-01T06", "ns")
    ctx = neutral.context(statics, lat, lon, t)
    with pytest.raises(ValueError, match="other points"):
        neutral.neutral_meta("surface", [], lat + 1, lon, t, statics, ctx)
    assert neutral.neutral_meta("surface", [], lat, lon, t, statics, ctx) == {}

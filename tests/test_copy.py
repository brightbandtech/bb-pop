"""A partial local copy (bbpop.copy) records the frames it holds; reading any other frame raises instead of
returning fill. On a tiny synthetic store (no network)."""

import numpy as np
import pytest
import zarr

from bbpop.data import COPIED_FRAMES, ProductStore


def _store(path, held):
    g = zarr.open_group(str(path), mode="w", zarr_format=3)
    t = g.create_array("time", shape=(8,), dtype="int64")
    t[:] = np.arange(8) * 6
    t.attrs["units"] = "hours since 2025-01-01 00:00:00"
    g.create_array("coverage_mask", shape=(8, 2, 3), dtype="bool", fill_value=False)
    if held is not None:
        g.attrs[COPIED_FRAMES] = held
    return ProductStore(str(path))


def test_full_store_reads_anything(tmp_path):
    st = _store(tmp_path / "s.zarr", None)
    assert st.read(0, 8, ["coverage_mask"])["coverage_mask"].shape == (8, 2, 3)


def test_partial_copy_reads_inside_raises_outside(tmp_path):
    st = _store(tmp_path / "s.zarr", [["2025-01-01T12:00:00", "2025-01-02T00:00:00"]])  # frames 2..4
    assert st.read(2, 3, ["coverage_mask"])["coverage_mask"].shape == (3, 2, 3)
    with pytest.raises(ValueError, match="partial copy"):
        st.read(1, 3, ["coverage_mask"])
    with pytest.raises(ValueError, match="partial copy"):
        st.read(4, 2, ["coverage_mask"])


def test_interrupted_copy_holds_nothing(tmp_path):
    st = _store(tmp_path / "s.zarr", [])
    with pytest.raises(ValueError, match="holding frames none"):
        st.read(0, 1, ["coverage_mask"])


def test_copy_of_a_partial_copy_holds_only_its_frames(tmp_path):
    from types import SimpleNamespace

    from bbpop.copy import copy
    from bbpop.data import ObservationSource

    _store(tmp_path / "src" / "p.zarr", [["2025-01-01T12:00:00", "2025-01-02T00:00:00"]])  # frames 2..4
    product = SimpleNamespace(name="p", values=(), masked=(), meta=())
    model = SimpleNamespace(inputs={}, schema=SimpleNamespace(products=[product]))
    copy(model, ObservationSource(str(tmp_path / "src")), str(tmp_path / "dst"), "2025-01-01T18", "2025-01-02T18")
    st = ProductStore(str(tmp_path / "dst" / "p.zarr"))
    assert st.held == [(np.datetime64("2025-01-01T12", "ns"), np.datetime64("2025-01-02T00", "ns"))]
    with pytest.raises(ValueError, match="partial copy"):
        st.read(5, 1, ["coverage_mask"])

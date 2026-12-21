"""Where products are read from: the published Arraylake stores by default, local or gs:// roots, per-product URLs.
No network."""

import numpy as np
import pytest
import zarr

from bbdop import data
from bbdop.data import INPUTS, MissingFrames, ObservationSource, ProductStore, _open_group, _split_arraylake


def test_default_is_the_published_stores():
    assert ObservationSource().url("surface") == f"{INPUTS}/surface"


def test_roots_and_overrides():
    assert ObservationSource("/data/obs").url("upper") == "/data/obs/upper.zarr"
    assert ObservationSource("gs://b/obs/").url("upper") == "gs://b/obs/upper.zarr"
    assert ObservationSource("arraylake://org/repo@main").url("upper") == "arraylake://org/repo@main/upper"
    assert ObservationSource(None, {"upper": "/x/u.zarr"}).url("upper") == "/x/u.zarr"
    assert ObservationSource("/data/obs", {"upper": "/x/u.zarr"}).url("surface") == "/data/obs/surface.zarr"


def test_stores_without_a_root_must_cover_every_product():
    with pytest.raises(KeyError, match="no observation root"):
        ObservationSource(None, {"upper": "/x/u.zarr"}).url("surface")


def test_arraylake_url_needs_a_group():
    with pytest.raises(ValueError, match="name the product group"):
        _open_group("arraylake://org/repo@v1")


class _Repo:
    def list_branches(self):
        return {"main"}

    def list_tags(self):
        return {"v1"}

    def readonly_session(self, **kw):
        return type("S", (), {"store": kw})()


@pytest.fixture
def fake_arraylake(monkeypatch):
    import arraylake

    monkeypatch.setattr(arraylake, "Client", lambda: type("C", (), {"get_repo": lambda self, name: _Repo()})())
    data._arraylake_store.cache_clear()
    yield
    data._arraylake_store.cache_clear()


@pytest.mark.parametrize(
    "ref, kw",
    [
        (None, {"branch": "main"}),
        ("main", {"branch": "main"}),
        ("v1", {"tag": "v1"}),
        ("MXRZWMFMWS3NAXDWJN8G", {"snapshot_id": "MXRZWMFMWS3NAXDWJN8G"}),
    ],
)
def test_arraylake_refs(fake_arraylake, ref, kw):
    assert data._arraylake_store("org/repo", ref) == kw


def test_unknown_arraylake_ref_lists_tags(fake_arraylake):
    with pytest.raises(ValueError, match=r"'V1' is not a branch, tag or snapshot id .*tags: v1"):
        data._arraylake_store("org/repo", "V1")


@pytest.mark.parametrize(
    "url, parts",
    [
        ("arraylake://brightband/bb-dop-inputs@v1/surface", ("brightband/bb-dop-inputs", "v1", "surface")),
        ("arraylake://org/repo/a/b", ("org/repo", None, "a/b")),
        ("arraylake://org/repo@abc123", ("org/repo", "abc123", "")),
    ],
)
def test_split_arraylake(url, parts):
    assert _split_arraylake(url) == parts


def test_split_arraylake_needs_a_repo():
    with pytest.raises(ValueError, match="expected arraylake://"):
        _split_arraylake("arraylake://org")


def test_init_outside_the_store_names_its_range(tmp_path):
    g = zarr.open_group(str(tmp_path / "s.zarr"), mode="w", zarr_format=3)
    t = g.create_array("time", shape=(4,), dtype="int64")
    t[:] = np.arange(4) * 6
    t.attrs["units"] = "hours since 2025-01-01 00:00:00"
    g.create_array("coverage_mask", shape=(4, 2, 3), dtype="bool", fill_value=False)
    st = ProductStore(str(tmp_path / "s.zarr"))
    with pytest.raises(MissingFrames, match=r"it holds 2025-01-01T00 \.\. 2025-01-01T18") as e:
        st.index_of(np.datetime64("2025-01-02T00"))
    assert (e.value.first, e.value.last) == (np.datetime64("2025-01-01T00"), np.datetime64("2025-01-01T18"))

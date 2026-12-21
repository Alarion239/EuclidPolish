"""The ``study`` viewer collection: the attached fields of a saved ensemble study from the
fetched-field cache (LR, gate, mean, HR, BHR, holes, members hidden), 404
"fetch the field first" until fetched."""
from __future__ import annotations

import numpy as np
import pytest

from euclid_polish_lab.studies import cache as study_cache
from euclid_polish_lab.studies import fields
from euclid_polish_lab.web.helpers import viewer_data
from euclid_polish_lab.web.helpers.viewer_data import ViewerError
from tests._studies_fixtures import LABELS, STUDY_ID, field_record, place_study, saved_product


@pytest.fixture
def remote(tmp_path, monkeypatch):
    return place_study(tmp_path, monkeypatch)


def _fetch(remote, fid, products=None):
    record = field_record(fid)
    fields.fetch_field(remote, STUDY_ID, record, record["remote_dir"], study_cache.FieldCache(),
                       products=products)


def test_meta_lists_the_attached_fields_and_tiers(remote):
    meta = viewer_data.get_meta("study", {"study": STUDY_ID})
    assert meta["count"] == 4 and meta["collection"] == "study"
    assert [o["id"] for o in meta["objects"]] == ["test-00000", "test-00001", "test-00002",
                                                  "blackout-00002"]
    assert all(o["fetched"] is False for o in meta["objects"])
    keys = [t["key"] for t in meta["tiers"]]
    assert keys[:6] == ["lr", "sr", "mean", "hr", "bhr", "mask"]
    members = [t for t in meta["tiers"] if t["key"].startswith("member")]
    assert len(members) == 3 and all(t["hidden"] for t in members)
    assert meta["member_labels"] == LABELS and meta["default_tier"] == "sr"
    assert "mask" not in meta["objects"][1]["tiers"] and "mask" in meta["objects"][3]["tiers"]
    # Member tiers are listed per object only once fetched; the others are
    # dimmed by the viewer with the reason from ``missing_tier_labels``.
    assert not [t for t in meta["objects"][1]["tiers"] if t.startswith("member")]
    assert meta["missing_tier_labels"] == {"member0": "fetch member 01 first",
                                           "member1": "fetch member 02 first",
                                           "member2": "fetch member 03 first"}


def test_a_cube_needs_the_field_fetched_first(remote):
    with pytest.raises(ViewerError) as err:
        viewer_data.get_cube("study", 1, "hr", {"study": STUDY_ID})
    assert err.value.code == 404 and "fetch the field first" in str(err.value)


def test_fetched_cubes_serve_every_product(remote):
    _fetch(remote, "test-00001")
    params = {"study": STUDY_ID}
    meta = viewer_data.get_meta("study", params)
    assert meta["objects"][1]["fetched"] is True
    hr, info = viewer_data.get_cube("study", 1, "hr", params)
    np.testing.assert_array_equal(hr, saved_product("test-00001", "hr"))
    assert info["unit"] == "e-" and info["pixscale"] > 0
    gate, _ = viewer_data.get_cube("study", 1, "sr", params)
    np.testing.assert_array_equal(gate, saved_product("test-00001", "gate"))
    with pytest.raises(ViewerError) as err:
        viewer_data.get_cube("study", 1, "member1", params)
    assert err.value.code == 404 and "fetch member 02 first" in str(err.value)
    _fetch(remote, "test-00001", ["member_02"])
    meta = viewer_data.get_meta("study", params)
    assert meta["objects"][1]["fetched_members"] == [1]
    assert [t for t in meta["objects"][1]["tiers"] if t.startswith("member")] == ["member1"]
    member, info = viewer_data.get_cube("study", 1, "member1", params)
    np.testing.assert_array_equal(member, saved_product("test-00001", "member_02"))
    assert "02·psnr" in info["label"]
    bhr, _ = viewer_data.get_cube("study", 1, "bhr", params)
    assert bhr.shape == hr.shape and not np.array_equal(bhr, hr)
    lr, info = viewer_data.get_cube("study", 1, "lr", params)
    assert lr.shape == (8, 8, 4)
    with pytest.raises(ViewerError):
        viewer_data.get_cube("study", 1, "mask", params)       # a natural field has no holes


def test_a_field_without_the_scale_of_its_hr_refuses_the_blurred_hr(remote, monkeypatch):
    _fetch(remote, "test-00001")
    monkeypatch.setattr(study_cache.FieldCache, "read_json", lambda *_args: {"target": {"fwhm_arcsec": 0.066}})
    with pytest.raises(ViewerError, match="no pixel scale of its HR") as err:
        viewer_data.get_cube("study", 1, "bhr", {"study": STUDY_ID})
    assert err.value.code == 415


def test_unknown_study_is_404():
    with pytest.raises(ViewerError) as err:
        viewer_data.get_meta("study", {"study": "20260101-000000-nope"})
    assert err.value.code == 404

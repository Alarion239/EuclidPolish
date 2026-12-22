"""Focused tests for durable viewer-result bundles and grid rendering."""
from __future__ import annotations

import hashlib
import itertools
import json
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from flask import Flask
from PIL import Image
from pypdf import PdfReader

from euclid_polish_lab.web.helpers import viewer_data
from euclid_polish_lab.web.routes import viewer
from euclid_polish_lab.web.saved_results import bundles, grid, grid_geometry, panels, recipes, save, summary


def _cube(side: int, channel_values: tuple[float, ...]) -> np.ndarray:
    y, x = np.mgrid[:side, :side]
    return np.stack(
        [value + 0.1 * y + 0.01 * x for value in channel_values],
        axis=-1,
    ).astype(np.float32)


@pytest.fixture
def saved_result_client(tmp_path, monkeypatch):
    root = tmp_path / "viewer-results"
    monkeypatch.setenv("EUCLID_POLISH_RESULTS_DIR", str(root))

    cubes = {
        "LR": (_cube(12, (100.0, 200.0, 300.0, 400.0)), 0.2),
        "SR": (_cube(24, (110.0, 210.0, 310.0, 410.0)), 0.1),
        "HR": (_cube(48, (120.0, 220.0, 320.0, 420.0)), 0.05),
        "morph": (_cube(24, (1.0, 2.0, 3.0, 4.0)), 0.1),
        "lr": (_cube(12, (100.0, 200.0, 300.0, 400.0)), 0.2),
        "sr": (_cube(24, (110.0, 210.0, 310.0, 410.0)), 0.1),
        "jwst": (_cube(30, (10.0,)), 0.04),
        "jwst_colour": (_cube(30, (10.0, 20.0, 30.0)), 0.04),
    }

    def fake_meta(collection: str, params: dict[str, str]):
        if collection == "evaluation":
            tiers = [
                {"key": "LR", "label": "LR"},
                {"key": "SR", "label": "SR"},
                {"key": "HR", "label": "HR"},
                {"key": "morph", "label": "movie"},
            ]
            return {
                "collection": collection,
                "count": 1,
                "tiers": tiers,
                "default_tier": "SR",
                "band_names": ["VIS", "Y_E", "J_E", "H_E"],
                "objects": [{
                    "label": "synthetic lens 7",
                    "subdir": "syn-lens-7",
                    "tiers": [item["key"] for item in tiers],
                }],
            }
        if collection == "nexus-field":
            assert params.get("field") in {"nexus-f200w", "nexus-f444w"}
            tiers = [
                {"key": "lr", "label": "Euclid"},
                {"key": "sr", "label": "SR"},
                {"key": "jwst", "label": "NEXUS F200W"},
            ]
            return {
                "collection": collection,
                "count": 1,
                "tiers": tiers,
                "default_tier": "lr",
                "band_names": ["VIS", "Y_E", "J_E", "H_E"],
                "objects": [{"label": "NEXUS tile 12", "tiers": ["lr", "sr", "jwst"]}],
            }
        if collection == "jwst-euclid":
            tiers = [
                {"key": "lr", "label": "Euclid"},
                {"key": "sr", "label": "SR"},
                {"key": "jwst", "label": "JWST"},
            ]
            return {
                "collection": collection,
                "count": 1,
                "tiers": tiers,
                "default_tier": "lr",
                "band_names": ["VIS", "Y_E", "J_E", "H_E"],
                "objects": [{
                    "label": "paired field 2",
                    "tiers": ["lr", "sr", "jwst"],
                    "jwst_bands": ["colour", "F200W"],
                }],
            }
        raise viewer_data.ViewerError(404, "unknown collection")

    def fake_cube(collection: str, index: int, tier: str, params: dict[str, str]):
        assert index == 0
        if tier == "jwst" and collection == "jwst-euclid" and (
            params.get("jwst_band") or "colour"
        ).upper() != "F200W":
            cube, pixscale = cubes["jwst_colour"]
            return cube.copy(), {
                "label": "derived JWST colour",
                "pixscale": pixscale,
                "bands": ["JWST-R", "JWST-G", "JWST-B"],
                "display_scale": 5.0,
                "direct_rgb": True,
                "transfer_group": "jwst",
            }
        cube, pixscale = cubes[tier]
        if tier == "jwst":
            band = "F444W" if params.get("field") == "nexus-f444w" else "F200W"
            return cube.copy(), {
                "label": f"NEXUS {band}",
                "pixscale": pixscale,
                "bands": [band],
                "display_scale": 10.0,
                "transfer_group": "jwst",
            }
        info = {
            "label": tier,
            "pixscale": pixscale,
            "bands": ["VIS", "Y_E", "J_E", "H_E"],
            "transfer_group": "euclid",
        }
        if collection in {"nexus-field", "jwst-euclid"}:
            info["display_scale"] = 2.0 if tier == "lr" else 4.0
        return cube.copy(), info

    monkeypatch.setattr(viewer_data, "get_meta", fake_meta)
    monkeypatch.setattr(viewer_data, "get_cube", fake_cube)

    app = Flask(__name__)
    app.config.update(TESTING=True)
    viewer.register(app)
    return app.test_client(), root, cubes


def _synthetic_payload() -> dict:
    return {
        "collection": "evaluation",
        "index": 0,
        "tiers": ["LR", "SR", "HR"],
        "params": {"bhr_fwhm_arcsec": "0.066"},
        "selection": {
            "u": 0.5,
            "v": 0.5,
            "angular_side_arcsec": 1.0,
            "relative_side": 0.25,
            "revision": 3,
        },
        "display": {
            "color": "VIS_H",
            "knee": 125.0,
            "gain": 1.2,
            "transfers": {"euclid": {"knee": 125.0, "gain": 1.2}},
        },
    }


def _post_result(client, payload: dict | None = None) -> dict:
    response = client.post("/viewer/results", json=payload or _synthetic_payload())
    assert response.status_code == 201, response.get_json()
    body = response.get_json()
    assert body["id"] == body["result_id"] == body["result"]["id"]
    assert response.headers["Location"] == f"/viewer/results/{body['id']}"
    return body


def test_mixed_resolution_crop_is_raw_hashed_and_atomic(saved_result_client):
    client, root, cubes = saved_result_client
    body = _post_result(client)
    result_id = body["id"]
    manifest_path = root / result_id / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["complete"] is True
    assert manifest["logical_tiers"] == ["dirty", "sr", "hr"]
    assert manifest["wcs_preserved"] is False
    assert manifest["display"]["applied_to_fits"] is False
    assert manifest["display"]["knee"] == 125.0
    assert manifest["source"]["regime"] == "synthetic"
    assert manifest["selection"]["angular_side_arcsec"] == 1.0
    assert {tier: bounds["side_pixels"] for tier, bounds in manifest["bounds"].items()} == {
        "dirty": 5,
        "sr": 10,
        "hr": 20,
    }
    assert all(
        bounds["actual_angular_side_arcsec"] == pytest.approx(1.0)
        for bounds in manifest["bounds"].values()
    )

    source_key = {"dirty": "LR", "sr": "SR", "hr": "HR"}
    for logical, key in source_key.items():
        entry = manifest["files"][logical]
        path = root / result_id / entry["filename"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        saved = np.moveaxis(np.asarray(fits.getdata(path)), 0, -1)
        bounds = manifest["bounds"][logical]
        expected = cubes[key][0][
            bounds["y0"]:bounds["y1"], bounds["x0"]:bounds["x1"], :
        ]
        np.testing.assert_array_equal(saved, expected)
        header = fits.getheader(path)
        assert header["DSPAPPL"] is False
        assert header["WCSKEEP"] is False

    # The content-addressed ID is stable and an identical form submission is
    # idempotent rather than creating a second bundle.
    payload = _synthetic_payload()
    form = {
        "collection": payload["collection"],
        "index": str(payload["index"]),
        "tiers": json.dumps(payload["tiers"]),
        "params": json.dumps(payload["params"]),
        "selection": json.dumps(payload["selection"]),
        "display": json.dumps(payload["display"]),
    }
    repeated = client.post("/viewer/results", data=form)
    assert repeated.status_code == 201
    assert repeated.get_json()["id"] == result_id
    assert [path.name for path in root.iterdir()] == [result_id]


def test_resubmission_after_the_clock_ticks_is_idempotent(saved_result_client, monkeypatch):
    # astropy stamps the CHECKSUM/DATASUM comments with the wall-clock second
    # by default. The ID hashes the FITS bytes, so a stamp would give the same
    # selection a new ID whenever a second boundary passed between saves.
    client, root, _cubes = saved_result_client
    clock = itertools.count()
    monkeypatch.setattr(
        fits.hdu.base._ValidHDU, "_get_timestamp",
        lambda _hdu: f"2026-01-01T00:00:{next(clock) % 60:02d}",
    )

    result_id = _post_result(client)["id"]
    assert _post_result(client)["id"] == result_id
    assert [path.name for path in root.iterdir()] == [result_id]
    for path in sorted((root / result_id).glob("*.fits")):
        with fits.open(path) as hdul:
            assert hdul[0].verify_checksum() == 1
            assert hdul[0].verify_datasum() == 1


def test_submission_validation_and_path_safety(saved_result_client, monkeypatch):
    client, root, _cubes = saved_result_client

    duplicate = _synthetic_payload()
    duplicate["tiers"] = ["LR", "lr"]
    assert client.post("/viewer/results", json=duplicate).status_code == 400

    morph = _synthetic_payload()
    morph["tiers"] = ["morph"]
    response = client.post("/viewer/results", json=morph)
    assert response.status_code == 400
    assert "morph" in response.get_json()["error"]

    path_like = {
        **_synthetic_payload(),
        "collection": "nexus-field",
        "tiers": ["lr"],
        "params": {"field": "../../secret"},
    }
    assert client.post("/viewer/results", json=path_like).status_code == 400

    outside = _synthetic_payload()
    outside["selection"] = {"u": 1.01, "v": 0.5, "angularSide": 1.0}
    assert client.post("/viewer/results", json=outside).status_code == 400

    edge = _synthetic_payload()
    edge["selection"] = {"u": 0.05, "v": 0.5, "angularSide": 1.0}
    response = client.post("/viewer/results", json=edge)
    assert response.status_code == 422
    assert "matched crop" in response.get_json()["error"]

    huge = _synthetic_payload()
    huge["selection"] = {"u": 0.5, "v": 0.5, "angularSide": 121.0}
    assert client.post("/viewer/results", json=huge).status_code == 400

    relative = _synthetic_payload()
    relative["selection"] = {"u": 0.5, "v": 0.5, "relativeSide": 0.25}
    assert client.post("/viewer/results", json=relative).status_code == 400
    relative["selection"]["relativeFallbackSafe"] = True
    assert client.post("/viewer/results", json=relative).status_code == 201

    nonfinite = _synthetic_payload()
    nonfinite["selection"] = {"u": float("nan"), "v": 0.5, "angularSide": 1.0}
    with pytest.raises(bundles.ViewerResultError, match="finite") as error:
        save.save_result(nonfinite)
    assert error.value.code == 400

    original_get_cube = viewer_data.get_cube

    def zero_pixscale(*args, **kwargs):
        cube, info = original_get_cube(*args, **kwargs)
        return cube, {**info, "pixscale": 0.0}

    monkeypatch.setattr(viewer_data, "get_cube", zero_pixscale)
    response = client.post("/viewer/results", json=_synthetic_payload())
    assert response.status_code == 415
    assert "pixel scale" in response.get_json()["error"]

    assert client.get("/viewer/results/not-a-result/panel.png?tier=dirty&mode=VIS").status_code == 404
    assert client.get("/viewer/results/grid.png?result=../escape&row=dirty:VIS").status_code == 404
    assert not (root.parent / "escape").exists()


def test_partial_write_never_publishes_bundle(saved_result_client, monkeypatch):
    client, root, _cubes = saved_result_client
    original = save._write_fits
    writes = 0

    def fail_second(*args, **kwargs):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("simulated disk failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(save, "_write_fits", fail_second)
    response = client.post("/viewer/results", json=_synthetic_payload())
    assert response.status_code == 500
    assert response.get_json() == {"error": "could not save the viewer result"}
    assert root.is_dir()
    assert list(root.iterdir()) == []
    assert client.get("/viewer/results").get_json()["results"] == []


def test_list_panel_and_a4_five_by_three_grid(saved_result_client, tmp_path):
    client, root, _cubes = saved_result_client
    result_id = _post_result(client)["id"]

    listing = client.get("/viewer/results")
    assert listing.status_code == 200
    payload = listing.get_json()
    assert payload["axis_defaults"] == {"columns": "results", "rows": "recipes"}
    assert payload["limits"] == {"max_results": 12, "max_rows": 16}
    assert payload["supported"]["transfer"] == {
        "kind": "asinh_absolute",
        "knee_e": 100.0,
        "white_e": 3000.0,
    }
    summary = payload["results"][0]
    assert summary["id"] == result_id
    assert summary["regime"] == "synthetic"
    assert all(isinstance(recipe, str) and ":" in recipe for recipe in summary["recipes"])
    assert "dirty:VIS_H" in summary["recipes"]
    labels = {option["key"]: option["label"] for option in summary["recipe_options"]}
    assert labels["dirty:VIS"] == "VIS Dirty"
    assert labels["sr:H_E"] == "H_E SR"
    assert labels["hr:VIS_H"] == "VIS + H_E HR"

    detail = client.get(f"/viewer/results/{result_id}")
    assert detail.status_code == 200
    assert detail.get_json()["result"] == summary

    panel = client.get(f"/viewer/results/{result_id}/panel.png?tier=dirty&mode=VIS_H")
    assert panel.status_code == 200
    assert panel.mimetype == "image/png"
    panel_path = tmp_path / "panel.png"
    panel_path.write_bytes(panel.data)
    with Image.open(panel_path) as image:
        assert image.size == (5, 5)
        assert image.mode == "RGB"

    query = [
        *(('result', result_id) for _ in range(3)),
        ("row", "dirty:VIS"),
        ("row", "dirty:H_E"),
        ("row", "dirty:VIS_H"),
        ("row", "sr:VIS"),
        ("row", "sr:VIS_H"),
        ("dpi", "120"),
    ]
    png = client.get("/viewer/results/grid.png", query_string=query)
    assert png.status_code == 200
    assert png.mimetype == "image/png"
    grid_png = tmp_path / "grid.png"
    grid_png.write_bytes(png.data)
    with Image.open(grid_png) as image:
        assert image.height > image.width
        assert image.size == (992, 1403)

    assert client.get(
        "/viewer/results/grid.png",
        query_string=[("result", result_id), ("row", "dirty:VIS"), ("dpi", "71")],
    ).status_code == 400

    pdf = client.get("/viewer/results/grid.pdf", query_string=query)
    assert pdf.status_code == 200
    assert pdf.mimetype == "application/pdf"
    assert pdf.data.startswith(b"%PDF")
    grid_pdf = tmp_path / "grid.pdf"
    grid_pdf.write_bytes(pdf.data)
    reader = PdfReader(grid_pdf)
    assert len(reader.pages) == 1
    media_box = reader.pages[0].mediabox
    assert float(media_box.width) == pytest.approx(210.0 / 25.4 * 72.0, abs=0.1)
    assert float(media_box.height) == pytest.approx(297.0 / 25.4 * 72.0, abs=0.1)

    # A manifest without every referenced FITS file is never listed.
    incomplete_id = "vr-" + "0" * 24
    incomplete = root / incomplete_id
    incomplete.mkdir()
    bad_manifest = json.loads((root / result_id / "manifest.json").read_text())
    bad_manifest["id"] = incomplete_id
    (incomplete / "manifest.json").write_text(json.dumps(bad_manifest))
    ids = [item["id"] for item in client.get("/viewer/results").get_json()["results"]]
    assert ids == [result_id]

    # A syntactically valid ID cannot escape the result root through a local
    # symlink, even if the target otherwise contains a complete-looking copy.
    linked_id = "vr-" + "1" * 24
    outside = tmp_path / "outside-bundle"
    shutil.copytree(root / result_id, outside)
    linked_manifest = json.loads((outside / "manifest.json").read_text())
    linked_manifest["id"] = linked_id
    (outside / "manifest.json").write_text(json.dumps(linked_manifest))
    (root / linked_id).symlink_to(outside, target_is_directory=True)
    ids = [item["id"] for item in client.get("/viewer/results").get_json()["results"]]
    assert ids == [result_id]
    assert client.get(
        f"/viewer/results/{linked_id}/panel.png?tier=dirty&mode=VIS"
    ).status_code == 404


def test_grid_geometry_budget_downsampling_and_cache(saved_result_client, monkeypatch):
    client, _root, _cubes = saved_result_client
    result_id = _post_result(client)["id"]
    rows = [
        ("dirty", "VIS"),
        ("dirty", "H_E"),
        ("dirty", "VIS_H"),
        ("sr", "VIS"),
        ("sr", "VIS_H"),
    ]
    geometry = grid_geometry.grid_geometry(5, 3, 120)

    gap, side = grid_geometry.GRID_GAP_MM, geometry.cell_side_mm
    assert geometry.cell_side_pixels == round(side / 25.4 * 120)
    first = geometry.cell_corner_mm(0, 0)
    right = geometry.cell_corner_mm(0, 1)
    below = geometry.cell_corner_mm(1, 0)
    last = geometry.cell_corner_mm(4, 2)
    assert right[0] - (first[0] + side) == pytest.approx(gap)
    assert first[1] - (below[1] + side) == pytest.approx(gap)
    # The table (row titles + cells) is centred across the page, at least
    # one gap from each edge, and hangs from the top padding.
    table_left = geometry.grid_left_mm - geometry.row_title_track_mm
    right_margin = grid_geometry.A4_WIDTH_MM - (last[0] + side)
    assert table_left == pytest.approx(right_margin)
    assert table_left >= gap - 1e-9
    grid_top = first[1] + side
    assert grid_geometry.A4_HEIGHT_MM - grid_top - grid_geometry.COLUMN_TITLE_TRACK_MM == pytest.approx(gap)
    assert last[1] >= gap - 1e-9

    original_render = panels.render_modes
    calls: list[tuple[str, tuple[str, ...], int | None]] = []

    def recording_render(manifest_arg, logical, modes, *, target_side_pixels=None):
        rendered = original_render(
            manifest_arg, logical, modes, target_side_pixels=target_side_pixels,
        )
        calls.append((logical, tuple(modes), target_side_pixels))
        assert all(
            panel.shape == (
                geometry.cell_side_pixels,
                geometry.cell_side_pixels,
                3,
            ) and panel.dtype == np.uint8
            for panel in rendered.values()
        )
        return rendered

    monkeypatch.setattr(grid, "render_modes", recording_render)
    body = grid.render_grid(
        [result_id, result_id, result_id],
        [f"{tier}:{mode}" for tier, mode in rows],
        "png",
        120,
    )
    assert body.startswith(b"\x89PNG")
    assert calls == [
        ("dirty", ("VIS", "H_E", "VIS_H"), geometry.cell_side_pixels),
        ("sr", ("VIS", "VIS_H"), geometry.cell_side_pixels),
    ]

    original_output_budget = grid.MAX_GRID_OUTPUT_PIXELS
    original_source_budget = grid.MAX_GRID_SOURCE_BYTES
    original_memory_budget = grid.MAX_GRID_RENDER_BYTES
    monkeypatch.setattr(grid, "MAX_GRID_OUTPUT_PIXELS", 1)
    with pytest.raises(bundles.ViewerResultError, match="output-pixel budget") as error:
        grid.render_grid([result_id], ["dirty:VIS"], "png", 120)
    assert error.value.code == 413
    monkeypatch.setattr(grid, "MAX_GRID_OUTPUT_PIXELS", original_output_budget)
    monkeypatch.setattr(grid, "MAX_GRID_SOURCE_BYTES", 1)
    with pytest.raises(bundles.ViewerResultError, match="request I/O budget") as error:
        grid.render_grid([result_id], ["dirty:VIS"], "png", 120)
    assert error.value.code == 413
    monkeypatch.setattr(grid, "MAX_GRID_SOURCE_BYTES", original_source_budget)
    monkeypatch.setattr(grid, "MAX_GRID_RENDER_BYTES", 1)
    with pytest.raises(bundles.ViewerResultError, match="render-memory budget") as error:
        grid.render_grid([result_id], ["dirty:VIS"], "png", 120)
    assert error.value.code == 413
    monkeypatch.setattr(grid, "MAX_GRID_RENDER_BYTES", original_memory_budget)


def test_euclid_display_scale_applies_to_lr_sr_and_composite(saved_result_client):
    client, _root, cubes = saved_result_client
    payload = {
        "collection": "nexus-field",
        "index": 0,
        "tiers": ["lr", "sr"],
        "params": {"field": "nexus-f200w"},
        "selection": {"u": 0.5, "v": 0.5, "angular_side_arcsec": 0.4},
        "display": {"color": "VIS_H", "knee": 100.0, "gain": 1.0},
    }
    manifest = bundles.get_result(_post_result(client, payload)["id"])
    assert manifest["files"]["dirty"]["display_scale"] == 2.0
    assert manifest["files"]["sr"]["display_scale"] == 4.0

    dirty = panels.render_modes(
        manifest, "dirty", ["VIS", "VIS_H"],
    )
    sr = panels.render_modes(manifest, "sr", ["H_E"])

    dirty_bounds = manifest["bounds"]["dirty"]
    dy, dx = dirty_bounds["y0"], dirty_bounds["x0"]
    dirty_vis_raw = cubes["lr"][0][dy, dx, 0]
    dirty_h_raw = cubes["lr"][0][dy, dx, 3]
    vis = panels._absolute_asinh(np.asarray(dirty_vis_raw), display_scale=2.0)
    h_band = panels._absolute_asinh(np.asarray(dirty_h_raw), display_scale=2.0)
    expected_vis = panels._rgb_uint8(np.repeat(vis[..., None], 3, axis=-1))
    expected_composite = panels._rgb_uint8(
        panels._vis_h_color(vis, h_band)
    )
    np.testing.assert_array_equal(dirty["VIS"][0, 0], expected_vis)
    np.testing.assert_array_equal(dirty["VIS_H"][0, 0], expected_composite)

    sr_bounds = manifest["bounds"]["sr"]
    sy, sx = sr_bounds["y0"], sr_bounds["x0"]
    sr_h_raw = cubes["sr"][0][sy, sx, 3]
    sr_h = panels._absolute_asinh(np.asarray(sr_h_raw), display_scale=4.0)
    expected_sr_h = panels._rgb_uint8(np.repeat(sr_h[..., None], 3, axis=-1))
    np.testing.assert_array_equal(sr["H_E"][0, 0], expected_sr_h)


def test_jwst_save_requires_exact_explicit_native_f200w(saved_result_client):
    client, _root, _cubes = saved_result_client
    base = {
        "collection": "jwst-euclid",
        "index": 0,
        "tiers": ["jwst"],
        "params": {},
        "selection": {"u": 0.5, "v": 0.5, "angular_side_arcsec": 0.4},
        "display": {"color": "F200W", "knee": 100.0, "gain": 1.0},
    }
    response = client.post("/viewer/results", json=base)
    assert response.status_code == 422
    assert "explicit native F200W" in response.get_json()["error"]

    derived = {**base, "params": {"jwst_band": "colour"}}
    response = client.post("/viewer/results", json=derived)
    assert response.status_code == 422
    assert "derived/default color" in response.get_json()["error"]

    native = {**base, "params": {"jwst_band": "F200W"}}
    result = _post_result(client, native)["result"]
    assert result["bands"]["jwst"] == ["F200W"]
    assert result["recipes"] == ["jwst:native"]

    wrong_filter = {
        **base,
        "collection": "nexus-field",
        "params": {"field": "nexus-f444w"},
    }
    response = client.post("/viewer/results", json=wrong_filter)
    assert response.status_code == 422
    assert "other filters" in response.get_json()["error"]


def test_saved_fits_checksum_is_cached_and_tampering_is_rejected(
    saved_result_client, monkeypatch,
):
    client, root, _cubes = saved_result_client
    result_id = _post_result(client)["id"]
    manifest = bundles.get_result(result_id)
    path = root / result_id / manifest["files"]["dirty"]["filename"]
    bundles._sha256_of_state.cache_clear()
    original_sha = bundles.file_sha256
    calls = 0

    def counting_sha(path_arg):
        nonlocal calls
        calls += 1
        return original_sha(path_arg)

    monkeypatch.setattr(bundles, "file_sha256", counting_sha)
    url = f"/viewer/results/{result_id}/panel.png?tier=dirty&mode=VIS"
    assert client.get(url).status_code == 200
    assert client.get(url).status_code == 200
    assert calls == 1

    with path.open("ab") as stream:
        stream.write(b"tamper")
    response = client.get(url)
    assert response.status_code == 409
    assert "checksum" in response.get_json()["error"]
    assert calls == 2
    assert client.get("/viewer/results").get_json()["results"] == []


def test_grid_row_titles_are_sized_to_their_text(saved_result_client):
    """A one-column sheet: the row titles sit beside the cells (a text-wide
    track, horizontal), not centred in the whole spare page width, and never
    below the minimum title size."""
    labels = ["VIS Dirty", "H_E Dirty", "VIS + H_E Dirty", "VIS SR", "H_E SR", "VIS + H_E SR"]
    gap = grid_geometry.GRID_GAP_MM
    geometry = grid_geometry.grid_geometry(6, 1, 120, row_labels=labels)
    widest = max(grid_geometry.text_width_mm(label, geometry.title_font_pt) for label in labels)
    assert geometry.row_labels_horizontal
    assert geometry.title_font_pt >= grid_geometry.MIN_GRID_TITLE_PT
    # the track is the text plus one gap on each side, no wider
    assert geometry.row_title_track_mm == pytest.approx(widest + 2 * gap)
    # the table is centred: equal margins left and right
    table_left = geometry.grid_left_mm - geometry.row_title_track_mm
    assert table_left == pytest.approx(
        grid_geometry.A4_WIDTH_MM - (geometry.grid_left_mm + geometry.cell_side_mm))

    wide = grid_geometry.grid_geometry(3, 5, 120, row_labels=labels[:3])
    assert not wide.row_labels_horizontal            # width-bound: rotated in the narrow track
    assert wide.row_title_track_mm == pytest.approx(grid_geometry.MIN_ROW_TITLE_TRACK_MM)
    assert wide.title_font_pt >= grid_geometry.MIN_GRID_TITLE_PT
    # a long column title is shortened to its cell
    fitted = grid_geometry.fit_label("cached tile ra0273.07050_decp066.36241", wide.title_font_pt, wide.cell_side_mm)
    assert grid_geometry.text_width_mm(fitted, wide.title_font_pt) <= wide.cell_side_mm
    assert fitted.endswith("…")


def test_grid_marks_missing_cells_in_place(saved_result_client, tmp_path):
    """``missing=blank`` draws every available cell and a grey "Not
    available" cell where a result lacks the row's recipe; without it the
    request is refused as before."""
    client, _root, _cubes = saved_result_client
    synthetic_id = _post_result(client)["id"]
    real_payload = {
        "collection": "nexus-field", "index": 0, "tiers": ["lr", "sr", "jwst"],
        "params": {"field": "nexus-f200w"},
        "selection": {"u": 0.5, "v": 0.5, "angular_side_arcsec": 0.4},
        "display": {"color": "VIS_H", "knee": 100.0, "gain": 1.0},
    }
    real_id = _post_result(client, real_payload)["id"]
    query = [("result", synthetic_id), ("result", real_id), ("row", "dirty:VIS"), ("row", "hr:VIS"), ("dpi", "120")]
    assert client.get("/viewer/results/grid.png", query_string=query).status_code == 400
    png = client.get("/viewer/results/grid.png", query_string=[*query, ("missing", "blank")])
    assert png.status_code == 200
    out = tmp_path / "partial.png"
    out.write_bytes(png.data)
    geometry = grid_geometry.grid_geometry(2, 2, 120, row_labels=["VIS Dirty", "VIS HR"])
    with Image.open(out) as image:
        rgb = np.asarray(image.convert("RGB"))

    def centre(row, col):
        left, bottom = geometry.cell_corner_mm(row, col)
        x = (left + geometry.cell_side_mm / 2) / grid_geometry.A4_WIDTH_MM * rgb.shape[1]
        y = (1 - (bottom + geometry.cell_side_mm * 0.2) / grid_geometry.A4_HEIGHT_MM) * rgb.shape[0]
        return rgb[int(y), int(x)].astype(int)

    grey = np.array(grid.GRID_MISSING_RGB)
    assert np.abs(centre(1, 1) - grey).max() <= 2          # the real result has no HR: grey
    assert np.abs(centre(1, 0) - grey).max() > 2           # the synthetic HR cell is drawn
    assert np.abs(centre(0, 1) - grey).max() > 2
    only_missing = [("result", real_id), ("row", "hr:VIS"), ("missing", "blank")]
    response = client.get("/viewer/results/grid.png", query_string=only_missing)
    assert response.status_code == 400
    assert "no grid cell" in response.get_json()["error"]
    assert client.get("/viewer/results/grid.png",
                      query_string=[*query, ("missing", "maybe")]).status_code == 400


def test_grid_recipes_are_intersection_of_every_result(saved_result_client):
    client, _root, _cubes = saved_result_client
    synthetic_id = _post_result(client)["id"]
    real_payload = {
        "collection": "nexus-field",
        "index": 0,
        "tiers": ["lr", "sr", "jwst"],
        "params": {"field": "nexus-f200w"},
        "selection": {"u": 0.5, "v": 0.5, "angular_side_arcsec": 0.4},
        "display": {"color": "VIS_H", "knee": 100.0, "gain": 1.0},
    }
    real = _post_result(client, real_payload)["result"]
    assert real["regime"] == "real"
    assert "jwst:native" in real["recipes"]
    assert {
        option["key"]: option["label"] for option in real["recipe_options"]
    }["jwst:native"] == "JWST F200W"

    common = [
        ("result", synthetic_id),
        ("result", real["id"]),
        ("row", "dirty:VIS"),
        ("row", "sr:VIS_H"),
        ("dpi", "120"),
    ]
    assert client.get("/viewer/results/grid.png", query_string=common).status_code == 200

    missing_from_real = [
        ("result", synthetic_id),
        ("result", real["id"]),
        ("row", "hr:VIS"),
    ]
    response = client.get("/viewer/results/grid.png", query_string=missing_from_real)
    assert response.status_code == 400
    assert "every result" in response.get_json()["error"]

    missing_from_synthetic = [
        ("result", synthetic_id),
        ("result", real["id"]),
        ("row", "jwst:native"),
    ]
    assert client.get(
        "/viewer/results/grid.png", query_string=missing_from_synthetic
    ).status_code == 400

    # With no explicit rows, defaults are also drawn only from the common
    # recipe intersection; the unmatched HR and JWST panels are not blanks.
    defaults = [("result", synthetic_id), ("result", real["id"]), ("dpi", "120")]
    assert client.get("/viewer/results/grid.png", query_string=defaults).status_code == 200


def test_only_exact_f200w_is_advertised_as_nexus_native():
    base = {
        "files": {
            "jwst": {
                "bands": ["F200W"],
                "direct_rgb": False,
            },
        },
    }
    assert recipes.supported_recipes(base) == [("jwst", "native")]
    base["files"]["jwst"]["bands"] = ["F444W"]
    assert recipes.supported_recipes(base) == []
    base["files"]["jwst"]["bands"] = ["F200W", "F444W"]
    assert recipes.supported_recipes(base) == []


def test_every_euclid_band_is_a_sheet_row_in_band_order():
    """Figures › Sheet rows: VIS, Y, J and H each as one grey band, then VIS + H."""
    base = {"files": {"sr": {"bands": ["VIS", "Y_E", "J_E", "H_E"]},
                      "dirty": {"bands": ["VIS", "J_E"]}}}
    found = recipes.supported_recipes(base)
    assert [f"{tier}:{mode}" for tier, mode in found] == ["dirty:VIS", "dirty:J_E", "sr:VIS", "sr:Y_E", "sr:J_E", "sr:H_E", "sr:VIS_H"]
    assert recipes.recipe_label("sr", "Y_E") == "Y_E SR" and recipes.recipe_label("dirty", "J_E") == "J_E Dirty"


def test_a_y_band_panel_renders_grey(saved_result_client):
    client, _root, _cubes = saved_result_client
    result_id = _post_result(client)["id"]
    ok = client.get(f"/viewer/results/{result_id}/panel.png?tier=sr&mode=Y_E")
    assert ok.status_code == 200
    rgb = np.asarray(Image.open(BytesIO(ok.data)).convert("RGB"), dtype=np.int16)
    assert np.all(rgb[..., 0] == rgb[..., 1]) and np.all(rgb[..., 1] == rgb[..., 2])
    bad = client.get(f"/viewer/results/{result_id}/panel.png?tier=sr&mode=K")
    assert bad.status_code == 400 and "Y_E" in bad.get_json()["error"]


def test_jwst_native_honors_saved_display_scale(saved_result_client, tmp_path):
    client, _root, cubes = saved_result_client
    payload = {
        "collection": "nexus-field",
        "index": 0,
        "tiers": ["jwst"],
        "params": {"field": "nexus-f200w"},
        "selection": {"u": 0.5, "v": 0.5, "angularSide": 0.4},
        "display": {"color": "F200W", "knee": 100.0, "gain": 1.0},
    }
    result_id = _post_result(client, payload)["id"]
    response = client.get(
        f"/viewer/results/{result_id}/panel.png?tier=jwst&mode=native"
    )
    assert response.status_code == 200
    path = tmp_path / "jwst.png"
    path.write_bytes(response.data)
    with Image.open(path) as image:
        pixel = np.asarray(image)[0, 0, 0]
    raw_first_crop_pixel = float(cubes["jwst"][0][10, 10, 0])
    expected = np.arcsinh(
        raw_first_crop_pixel * 10.0 / panels.ASINH_KNEE_E
    ) / np.arcsinh(30.0)
    assert int(pixel) == pytest.approx(round(255.0 * expected), abs=1)


def test_a_plain_sr_row_names_the_model_every_column_shares():
    def crop(spec):
        entry = {"source_tier": f"m:{spec}", "bands": ["VIS"]} if spec else {"source_tier": "sr", "bands": ["VIS"]}
        return {"files": {"sr": entry}}

    shared = [crop("universal:member_257"), crop("universal:member_257")]
    assert recipes.sr_row_model(shared) == "EuclidPOLISH 257"
    assert recipes.recipe_label("sr", "VIS", recipes.sr_row_model(shared)) == "VIS SR · EuclidPOLISH 257"
    mixed = [crop("universal:member_257"), crop("universal:member_279")]
    assert recipes.sr_row_model(mixed) == "mixed models"
    assert recipes.sr_row_model([crop("universal:member_257"), crop(None)]) == "mixed models"
    assert recipes.sr_row_model([crop(None), {"files": {}}]) is None
    assert recipes.recipe_label("dirty", "VIS", "EuclidPOLISH 257") == "VIS Dirty"


def test_the_jwst_image_of_an_older_crop_is_named_by_the_one_filter_it_holds():
    entry = {"bands": ["F200W"], "source_label": "NEXUS F090W·F115W·F150W·F200W (native)"}
    assert summary.public_source_label("jwst", entry) == "JWST F200W (native)"
    assert summary.public_source_label("dirty", {"bands": ["VIS"], "source_label": "LR"}) == "LR"


def test_the_sheet_titles_a_plain_sr_row_with_the_shared_model(saved_result_client, monkeypatch):
    client, _root, _cubes = saved_result_client
    identifier = _post_result(client)["id"]
    drawn = []
    monkeypatch.setattr(grid, "sr_row_model", lambda manifests: "EuclidPOLISH 257")
    monkeypatch.setattr(grid, "_draw_row_titles", lambda _figure, _geometry, labels: drawn.extend(labels))
    grid.render_grid([identifier], ["sr:VIS", "dirty:VIS"], "png", 150)
    assert drawn == ["VIS SR · EuclidPOLISH 257", "VIS Dirty"]

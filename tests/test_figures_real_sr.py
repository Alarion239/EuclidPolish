"""Home's cached real-SR previews (routes/figures.py ``/api/figures/real-sr``):
the stored outputs and the older tile SRs, newest first, never run a model."""
from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from flask import Flask
from PIL import Image

from euclid_polish_lab.eval.real_tiles import listing, tile_entry
from euclid_polish_lab.eval.stored_models import locations, model_list, model_specs, output_store, prediction
from euclid_polish_lab.web.helpers import real_sr_previews
from euclid_polish_lab.web.routes import figures


def _spec(fingerprint: str) -> SimpleNamespace:
    return SimpleNamespace(
        spec="production", slug=model_specs.spec_slug("production"), kind="production",
        label="Production · Universal 279", fingerprint=fingerprint, reads=("279·psnr",),
        member_fingerprints=("f1",))


def _sr(side: int) -> np.ndarray:
    y, x = np.mgrid[:side, :side]
    blob = np.exp(-((x - side / 2) ** 2 + (y - side / 2) ** 2) / (2 * (side / 8) ** 2))
    return np.stack([200.0 * (i + 1) * blob + 1.0 for i in range(4)], axis=-1).astype(np.float32)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(locations, "outputs_root", lambda: tmp_path / "outputs")
    monkeypatch.setattr(model_list, "current_fingerprints", lambda specs=None: {"production": "fp-now"})
    monkeypatch.setattr(listing, "list_entries", lambda source: [])
    real_sr_previews._rendered_thumbnail.cache_clear()
    older = output_store.save_output("nexus", "f200w-0040", _spec("fp-old"), _sr(256),
                                      lr_header=None, lr_sha=None)
    output_store.update_output_meta("nexus", "f200w-0040", "production",
                                     {"created": "2026-09-01T00:00:00+00:00"})
    output_store.save_output("tile", "ra0273.07050_decp066.36241", _spec("fp-now"), _sr(128),
                              lr_header=None, lr_sha=None)
    # a non-production output and a sidecar without its FITS are ignored
    output_store.save_output("nexus", "f200w-0042", SimpleNamespace(**{**vars(_spec("x")), "spec": "mean", "slug": "mean"}),
                              _sr(32), lr_header=None, lr_sha=None)
    (tmp_path / "outputs" / "pair" / "p1").mkdir(parents=True)
    (tmp_path / "outputs" / "pair" / "p1" / "production.json").write_text('{"spec": "production", "file": "production.fits"}')
    app = Flask(__name__)
    app.config.update(TESTING=True)
    figures.register(app)
    return app.test_client(), older


def test_lists_the_newest_production_outputs_with_their_state(store):
    http, _older = store
    body = http.get("/api/figures/real-sr").get_json()
    assert body["total"] == 2
    assert [item["ref"] for item in body["items"]] == ["tile/ra0273.07050_decp066.36241", "nexus/f200w-0040"]
    assert [item["state"] for item in body["items"]] == ["current", "stale"]
    first = body["items"][0]
    assert first["source_label"] == "Cached 25.6″ tiles"
    assert first["thumb"] == "/api/figures/real-sr/tile/ra0273.07050_decp066.36241.jpg"
    assert http.get("/api/figures/real-sr?limit=1").get_json()["items"][0]["source"] == "tile"
    assert http.get("/api/figures/real-sr?limit=x").status_code == 400


def test_thumbnail_is_a_memoised_colour_jpeg(store):
    http, _older = store
    response = http.get("/api/figures/real-sr/nexus/f200w-0040.jpg?size=96")
    assert response.status_code == 200 and response.mimetype == "image/jpeg"
    with Image.open(io.BytesIO(response.data)) as image:
        assert image.mode == "RGB" and max(image.size) == 96
    assert real_sr_previews.real_sr_thumbnail("nexus", "f200w-0040", 96) is real_sr_previews.real_sr_thumbnail("nexus", "f200w-0040", 96)


def test_thumbnail_refuses_missing_and_unsafe_tiles(store):
    http, _older = store
    assert http.get("/api/figures/real-sr/nexus/f200w-0042.jpg").status_code == 404   # only a mean output
    assert http.get("/api/figures/real-sr/pair/p1.jpg").status_code == 404
    assert http.get("/api/figures/real-sr/-bad/x.jpg").status_code == 400
    assert http.get("/api/figures/real-sr/nexus/f200w-0040.jpg?size=big").status_code == 400


def test_opening_the_list_never_runs_a_model(store, monkeypatch):
    http, _older = store

    def refuse(*args, **kwargs):
        raise AssertionError("a model ran")

    monkeypatch.setattr(prediction, "predict", refuse)
    monkeypatch.setattr(output_store, "save_output", refuse)
    assert http.get("/api/figures/real-sr").status_code == 200
    assert http.get("/api/figures/real-sr/tile/ra0273.07050_decp066.36241.jpg").status_code == 200


def test_lists_an_older_tile_sr_of_an_earlier_production(store, monkeypatch, tmp_path):
    """A tile whose only production SR lies beside the tile (not in the output store) is a picture too."""
    http, _older = store
    path = tmp_path / "old.fits"
    fits.PrimaryHDU(np.moveaxis(_sr(64), -1, 0)).writeto(path)
    record = {"spec": "production", "fingerprint": "fp-old", "member_labels": ["257·psnr"], "path": str(path),
              "file": "old.fits", "legacy": True, "label": "Production · Universal 257",
              "created": "2026-10-30T00:00:00+00:00"}
    entry = tile_entry.TileEntry(source="nexus", id="f200w-0450", label="NEXUS tile", ra=None, dec=None,
                                 shape=(32, 32), extras={"legacy_outputs": {"production": record}})
    monkeypatch.setattr(listing, "list_entries", lambda source: [entry] if source == "nexus" else [])
    monkeypatch.setattr(listing, "get_entry", lambda source, identifier: entry)
    monkeypatch.setattr(listing, "lr_header", lambda entry: None)
    body = http.get("/api/figures/real-sr").get_json()
    assert body["total"] == 3
    item = next(i for i in body["items"] if i["ref"] == "nexus/f200w-0450")
    assert (item["state"], item["made_by"]) == ("stale", "257")
    response = http.get(item["thumb"])
    assert response.status_code == 200 and response.mimetype == "image/jpeg"

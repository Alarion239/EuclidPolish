"""The half-light radius of a TNG donor, counted from its center or from the first ring of pixels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.tng import TNGAtlas, TNGRadiusManifest, TNGRenderer
from euclid_polish.tng.radius_manifest import _manifest_fingerprint, build_manifest
from euclid_polish.tng.renderer import renderer_fingerprint
from euclid_polish.tng.settings import FROM_CENTER, FROM_FIRST_RING, TNGSettings
from tests._stand_ins import write_tng_frame

#: Half the light of an exponential disc lies within this many scale lengths.
HALF_LIGHT = 1.67835
SCALE_LENGTH = 5.0
TRUE_RADIUS = HALF_LIGHT * SCALE_LENGTH
CENTER, FIRST_RING = TNGSettings(halflight_radius=FROM_CENTER), TNGSettings()


@pytest.fixture(scope="module")
def atlas(tmp_path_factory) -> tuple[Path, Path, Path]:
    """One face-on exponential disc of 8.39 pixels half-light radius: atlas, properties, manifest."""
    root = tmp_path_factory.mktemp("disc")
    folder = root / "tng" / "42"
    folder.mkdir(parents=True)
    side = 161
    y, x = np.mgrid[:side, :side] - (side - 1) / 2.0
    frame = np.exp(-np.hypot(x, y) / SCALE_LENGTH).astype(np.float32)
    for orientation in range(1, 6):
        for band in ("VIS", "Y", "J", "H"):
            write_tng_frame(folder / f"TNG42_O{orientation}_Euclid_{band}.fits", frame)
    (folder / Config.Tng.DONE_MARKER).touch()
    properties = root / "properties.csv"
    properties.write_text("id,sfr,mass_stars,m_halo,reff\n42,1,1e10,1e12,2\n")
    manifest = root / "manifest.json"
    assert build_manifest(str(root / "tng"), properties_path=str(properties), output_path=str(manifest),
                          tng=FIRST_RING)["valid"]
    return root / "tng", properties, manifest


def _measured_radius(plane: np.ndarray) -> float:
    """Half-light radius in pixels, from the growth of the light over a tenfold finer grid."""
    fine = np.repeat(np.repeat(np.asarray(plane, np.float64), 10, axis=0), 10, axis=1)
    y, x = np.indices(fine.shape) - (np.array(fine.shape) - 1)[:, None, None] / 2.0
    radius = np.hypot(x, y).ravel()
    order = np.argsort(radius)
    growth = np.cumsum(fine.ravel()[order])
    return float(radius[order][np.searchsorted(growth, growth[-1] / 2.0)]) / 10.0


def test_the_radius_from_the_center_is_that_of_the_disc(atlas):
    _root, _properties, manifest = atlas
    old, new = (TNGRadiusManifest.read(manifest, tng=tng).radius("42", 1) for tng in (FIRST_RING, CENTER))
    # Whole rings of pixels leave 0.15 pixels.
    assert new == pytest.approx(TRUE_RADIUS, abs=0.15)
    assert old == new - 1.0
    assert TNGRadiusManifest.read(manifest, tng=CENTER).max_radius("42") == new


@pytest.mark.parametrize(("tng", "error"), [(CENTER, 0.0), (FIRST_RING, 0.115)],
                         ids=["from_center", "from_first_ring"])
def test_a_rendered_galaxy_has_the_drawn_radius(atlas, tng, error):
    root, properties, manifest = atlas
    donors = TNGAtlas.open(root, properties, manifest, tng=tng)
    target = 0.3
    stamp = TNGRenderer(pixel_scale_arcsec=0.05, tng=tng).render_observed_radius(
        donors.view(donors.galaxies[0], 1), target)
    assert _measured_radius(stamp.data[..., 0]) * 0.05 / target - 1.0 == pytest.approx(error, abs=0.02)


def test_off_changes_neither_the_manifest_nor_the_identity_of_the_renderer(atlas):
    _root, _properties, manifest = atlas
    rows = {(row["subhalo_id"], row["orientation"]): row["native_re_px"]
            for row in json.loads(manifest.read_text())["entries"]}
    assert dict(TNGRadiusManifest.read(manifest, tng=TNGSettings())) == rows
    assert TNGSettings().halflight_radius == FROM_FIRST_RING
    assert TNGRenderer(tng=FIRST_RING).radius_renderer_fingerprint == renderer_fingerprint(False)
    assert TNGRenderer(tng=CENTER).radius_renderer_fingerprint != renderer_fingerprint(False)


def test_a_scene_configuration_records_the_choice():
    config = SkySimulatorConfig(tng=CENTER)
    assert config.tng.halflight_radius == FROM_CENTER
    assert config.tng_radius_renderer_fingerprint != SkySimulatorConfig(tng=FIRST_RING).tng_radius_renderer_fingerprint


def test_a_radius_inside_the_first_ring_cannot_be_corrected(atlas):
    payload = json.loads(atlas[2].read_text())
    payload["entries"][0]["native_re_px"] = 0.5
    payload["manifest_fingerprint"] = _manifest_fingerprint(payload)
    with pytest.raises(ValueError, match="first ring"):
        TNGRadiusManifest.from_payload(payload, tng=CENTER)
    with pytest.raises(ValueError, match="halflight_radius must be one of"):
        TNGSettings(halflight_radius="v2")

"""Golden cases of the clean-scene generator.

Rewrite the reference with ``python -m tests.golden.make_scene_golden``, and only
when a change of the numbers is intended: shard resume and every record set rely
on them.

The galaxies come from a small synthetic TNG atlas written to a temporary folder,
the populations from the reduced payloads of the unit tests.
"""

from __future__ import annotations

import csv
import io
import json
import math
import tempfile
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.sky.generation.cosmos_tng_prior import JointGalaxyPopulationPrior
from euclid_polish.sky.generation.sky_simulator import SkySimulator, SkySimulatorConfig
from euclid_polish.sky.generation.source_catalog import SourceCatalogWriter
from euclid_polish.tng.radius_manifest import build_manifest
from tests.golden.make_forward_golden import star_prior
from tests.golden.store import Golden, main
from tests.test_euclid_galaxy_prior import active_payload

SUITE = "scene"
IMAGE_SIDE = 192

#: id, frame side (pixels of 100 pc), scale radius (pixels), stellar mass (Msun),
#: star-formation rate (Msun/yr). The rates span the ranks the donor match uses.
DONORS = (("101", 80, 5.0, 2e11, 0.0), ("202", 120, 9.0, 1e10, 1.0), ("303", 160, 13.0, 4e10, 20.0))

#: Columns kept for the tolerant comparison; the full catalog is hashed.
TABLE_COLUMNS = (
    "type", "off_field", "x_pix", "y_pix", "subhalo_id", "orientation", "rot_angle", "target_re_arcsec",
    "flux_vis_e", "flux_y_e", "flux_j_e", "flux_h_e", "theta_E_arcsec", "mag_vis", "mag_h_e")
#: Identifies the atlas by path and modification time, so it differs in every run.
LOCATION_FIELD = "radius_manifest_fingerprint"


def _donor_frame(side: int, radius: float, orientation: int, band_index: int) -> np.ndarray:
    """A tilted exponential disc with one off-centre knot, different in every view
    and band, so that a swapped donor, view, turn or band shows."""
    y, x = np.mgrid[:side, :side] - (side - 1) / 2.0
    angle = 0.6 * orientation
    u = x * np.cos(angle) + y * np.sin(angle)
    v = (y * np.cos(angle) - x * np.sin(angle)) / (0.4 + 0.1 * orientation)
    r = np.hypot(u, v)
    disc = np.exp(-r / radius)
    knot = 0.5 * np.exp(-((u - radius) ** 2 + v ** 2) / 4.0) * (3 - band_index)
    frame = 100.0 * (1.0 + 0.3 * band_index) * disc + 20.0 * knot
    frame[np.hypot(x, y) > 0.45 * side] = 0.0
    return frame.astype(">f4")


@lru_cache(maxsize=1)
def _atlas() -> tuple[tempfile.TemporaryDirectory, dict[str, str]]:
    """The synthetic atlas, its property table and its radius manifest, kept until
    the interpreter exits. Returns the folder's owner and the simulator's settings."""
    owner = tempfile.TemporaryDirectory(prefix="golden_tng_")
    root = Path(owner.name).resolve()
    for gid, side, radius, _mass, _sfr in DONORS:
        folder = root / "tng" / gid
        folder.mkdir(parents=True)
        for orientation in range(1, 6):
            for k, band in enumerate(("VIS", "Y", "J", "H")):
                hdu = fits.PrimaryHDU(_donor_frame(side, radius, orientation, k))
                hdu.header["BUNIT"] = "MJy/sr"
                for axis in (1, 2):
                    hdu.header[f"CDELT{axis}"] = 100.0
                    hdu.header[f"CUNIT{axis}"] = "pc"
                hdu.writeto(folder / f"TNG{gid}_O{orientation}_Euclid_{band}.fits")
        (folder / Config.Tng.DONE_MARKER).touch()
    properties = root / "tng_properties.csv"
    properties.write_text("id,sfr,mass_stars,m_halo,reff\n" + "".join(
        f"{gid},{sfr},{mass},1e12,2\n" for gid, _side, _radius, mass, sfr in DONORS))
    manifest = root / "tng_radius_manifest.json"
    build_manifest(str(root / "tng"), properties_path=str(properties), output_path=str(manifest))
    return owner, {"tng_galaxy_dir": str(root / "tng"), "tng_properties_csv": str(properties),
                   "tng_radius_manifest_path": str(manifest)}


def _without_location(value: Any) -> Any:
    """``value`` without the fields that name the temporary atlas."""
    if isinstance(value, dict):
        return {key: _without_location(item) for key, item in value.items() if key != LOCATION_FIELD}
    return value


def _catalog_rows(fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows :class:`SourceCatalogWriter` saves for ``fields``."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sources.csv"
        with SourceCatalogWriter(str(path)) as writer:
            for index, meta in enumerate(fields):
                writer.add_field(index, meta)
        rows = list(csv.DictReader(io.StringIO(path.read_text())))
    for row in rows:
        for key in [key for key in row if key.endswith("_trace")]:
            if row[key]:
                row[key] = _without_location(json.loads(row[key]))
    return [_without_location(row) for row in rows]


def _cell(text: str) -> str | float:
    try:
        value = float(text)
    except ValueError:
        return text
    return value if math.isfinite(value) else text


def simulate(seed: int, *, fields: int = 1, stars_per_arcmin2: float = 0.0,
             infield_bright_stars: bool = False, **counts: Any) -> Golden:
    """``fields`` scenes in a row from one simulator and one generator.

    Parameters
    ----------
    counts
        Passed to :meth:`SkySimulator.simulate_field`.
    """
    prior = JointGalaxyPopulationPrior(active_payload())
    simulator = SkySimulator(prior, SkySimulatorConfig(
        image_size=IMAGE_SIDE, galaxy_density_arcmin2=prior.surface_density_arcmin2,
        star_density_arcmin2=stars_per_arcmin2, star_prior_payload=star_prior(),
        infield_bright_stars=infield_bright_stars, lens_density_arcmin2=0.0, **_atlas()[1]))
    rng = np.random.default_rng(seed)
    results = [simulator.simulate_field(rng, **counts) for _ in range(fields)]
    rows = _catalog_rows([meta for _image, meta in results])
    return Golden(
        arrays={f"sky{i}": np.asarray(image.data) for i, (image, _meta) in enumerate(results)},
        rng_state=rng.bit_generator.state,
        table=tuple(tuple(_cell(row[name]) for name in TABLE_COLUMNS) for row in rows),
        text=json.dumps(rows, sort_keys=True),
    )


CASES: dict[str, Callable[[], Golden]] = {
    "galaxies_and_off_field": partial(simulate, 1, n_stars=0, n_lenses=0),
    "fixed_galaxy_count": partial(simulate, 2, n_galaxies=3, n_stars=0, n_lenses=0),
    "lenses": partial(simulate, 3, n_galaxies=0, n_stars=0, n_lenses=2),
    "stars_recorded": partial(simulate, 4, n_galaxies=1, stars_per_arcmin2=300.0, n_lenses=0),
    "stars_deposited": partial(
        simulate, 4, n_galaxies=1, stars_per_arcmin2=300.0, n_lenses=0, deposit_stars=True,
        infield_bright_stars=True),
    "two_fields_in_a_row": partial(simulate, 5, fields=2, n_stars=2, n_lenses=1),
}


if __name__ == "__main__":
    main(SUITE, CASES, "tests.golden.make_scene_golden")

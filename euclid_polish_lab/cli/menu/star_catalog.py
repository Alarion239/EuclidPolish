"""The local catalog of bright stars: what it holds, queries that add to it, and a map of it."""

from __future__ import annotations

import os
from typing import Any

from questionary import confirm

from euclid_polish.config import Config
from euclid_polish_lab.catalog import CatalogObject
from euclid_polish_lab.catalog.catalog_object import merge_new, summarize
from euclid_polish_lab.cli.menu.archive import ArchiveSession
from euclid_polish_lab.cli.menu.prompts import (
    StopAction,
    ask,
    ask_star_folder,
    report_failure,
    require,
)
from euclid_polish_lab.cli.utils import (
    print_cancelled,
    print_header,
    print_success,
    validate_dec,
    validate_positive_number,
    validate_ra,
)
from euclid_polish_lab.visualization.methods import draw_star_positions

#: Most stars that one query of a region returns.
_REGION_LIMIT = 100_000


def catalog_path(folder: str) -> str:
    return os.path.join(folder, Config.CATALOG_FILE)


# --- what the catalog holds --------------------------------------------------------------------------------

def show_info(session: ArchiveSession) -> None:
    """Count the stars by the state of their cutouts."""
    path = catalog_path(ask_star_folder())
    if not os.path.exists(path):
        print(f"\n⚠️  Catalog not found at {path}")
        offer_query(session)
        return
    summary = summarize(CatalogObject.read(path))
    print_header("📊 Star Catalog Summary")
    print(f"Total stars:        {summary['total']}")
    print(f"Valid:              {summary['valid']} ✓")
    print(f"Corrupted:          {summary['corrupted']} 🔴")
    print(f"Failed downloads:   {summary['failed']} ❌")
    print(f"Pending:            {summary['pending']} ⏳")
    if summary.get("mag_min"):
        print(f"\nMagnitude range:   {summary['mag_min']:.2f} - {summary['mag_max']:.2f}")
    print(f"\nNext ID:            {summary['next_id']}")
    print(f"Catalog file:       {path}")


def draw_positions() -> None:
    """Draw the stars of a catalog on the sky."""
    _draw_positions(ask_star_folder("Select catalog directory:"))


def _draw_positions(folder: str) -> None:
    path = catalog_path(folder)
    if not os.path.exists(path):
        raise StopAction(f"Catalog not found at {path}")
    objects = CatalogObject.read(path)
    if not objects:
        raise StopAction("Catalog is empty — nothing to plot")
    stars = [{"ra": star.ra, "dec": star.dec, "magnitude": star.magnitude,
              "corrupted": star.has_any("corrupted")} for star in objects]
    draw_star_positions(stars, Config.VIS_STAR_POSITIONS)
    print_success(f"Star positions plot saved to {Config.VIS_STAR_POSITIONS} ({len(stars)} stars)")


# --- queries -----------------------------------------------------------------------------------------------

def offer_query(session: ArchiveSession) -> None:
    """Ask whether to fill a missing catalog first."""
    if confirm("Query the catalog first?", default=True).ask():
        query_region(session)


def query_region(session: ArchiveSession) -> None:
    """Add the bright stars of a circle on the sky to the catalog."""
    folder = ask_star_folder()
    ra = ask("Enter RA (degrees, 0-360, default {}): ", 270)
    dec = ask("Enter Dec (degrees, -90 to 90, default {}): ", 66)
    radius = ask("Enter radius (degrees, default {}): ", 1)
    faintest = ask("Enter magnitude limit (default {}): ", 20)
    brightest = input(
        "Bright-end cutoff — min magnitude (Enter to skip; e.g. 15 to drop saturating stars): ").strip()
    require(validate_ra(ra))
    require(validate_dec(dec))
    require(validate_positive_number(radius, "Radius"))
    require(validate_positive_number(faintest, "Magnitude limit"))
    if brightest:
        require(validate_positive_number(brightest, "Min magnitude"))
    magnitude_limit = float(faintest)
    magnitude_min = float(brightest) if brightest else None

    if not confirm("\nQuery Euclid catalog with these parameters?", default=True).ask():
        return
    window = (f"mag<{magnitude_limit}" if magnitude_min is None
              else f"{magnitude_min} < mag < {magnitude_limit}")
    print(f"\nQuerying RA={float(ra):.1f}°, Dec={float(dec):.1f}°, radius={float(radius)}°, {window}...")
    with report_failure("Query"):
        found = session.client().query_bright_stars(
            _REGION_LIMIT, ra=float(ra), dec=float(dec), radius=float(radius),
            magnitude_limit=magnitude_limit, magnitude_min=magnitude_min)
        result = _add_to_catalog(folder, found)
        if result["added"] > 0:
            print_success("Query completed successfully!")
        elif result["total"] > 0:
            print_success("Catalog already has the requested stars")
        _draw_positions(folder)


def query_brightest(session: ArchiveSession) -> None:
    """Add the brightest stars of the archive, or of a circle on the sky, to the catalog."""
    folder = ask_star_folder()
    answer = ask("Number of brightest stars (default {}): ", Config.DEFAULT_BRIGHTEST_N)
    require(validate_positive_number(answer, "num_stars"))
    number = int(float(answer))
    cuts = {**_ask_cone(), **_ask_magnitudes()}
    require_unmasked = confirm(
        "Require mask-free stars (det_quality_flag=0 — no saturation, "
        "blending, or bright-star masks; recommended for ePSF)?", default=True).ask()
    if not session.logged_in:
        print("\n⚠️  Not logged in: async job results are still fetched now, but")
        print("    the job record is garbage-collected after 72h on the server.")
    if not confirm(f"\nQuery brightest {number} stars (async)?", default=True).ask():
        print_cancelled()
        return
    with report_failure("Query"):
        print("\nSubmitting async query...")
        found = session.client().query_bright_stars(number, **cuts, require_unmasked=require_unmasked)
        _add_to_catalog(folder, found, limit=number)
        _draw_positions(folder)


def _ask_cone() -> dict[str, float | None]:
    if not confirm("Restrict to a sky region (cone)?", default=False).ask():
        return {"ra": None, "dec": None, "radius": None}
    ra = input("RA (degrees): ").strip()
    dec = input("Dec (degrees): ").strip()
    radius = ask("Radius (degrees, default {}): ", 1)
    require(validate_ra(ra))
    require(validate_dec(dec))
    require(validate_positive_number(radius, "Radius"))
    return {"ra": float(ra), "dec": float(dec), "radius": float(radius)}


def _ask_magnitudes() -> dict[str, float | None]:
    limits: dict[str, float | None] = {"magnitude_limit": None, "magnitude_min": None}
    if confirm("Apply faint-end magnitude limit?", default=False).ask():
        faintest = ask("Magnitude limit (default {}): ", Config.DEFAULT_MAGNITUDE_LIMIT)
        require(validate_positive_number(faintest, "Magnitude limit"))
        limits["magnitude_limit"] = float(faintest)
    if confirm("Apply bright-end magnitude cutoff (skip saturating stars)?", default=False).ask():
        brightest = input("Min magnitude (brighter than this rejected, e.g. 15): ").strip()
        require(validate_positive_number(brightest, "Min magnitude"))
        limits["magnitude_min"] = float(brightest)
    return limits


def _add_to_catalog(folder: str, found: list[CatalogObject], limit: int | None = None) -> dict[str, Any]:
    """Write the stars that the catalog does not have yet, and say how many."""
    path = catalog_path(folder)
    stars = CatalogObject.read(path)
    result = {**merge_new(stars, found, limit=limit), "total": len(stars)}
    CatalogObject.write(stars, path)
    print(f"\nAdded {result['added']} stars → {result['total']} total in catalog")
    if result["skipped"] > 0:
        print(f"  (Skipped {result['skipped']} duplicate stars)")
    return result


__all__ = ["catalog_path", "draw_positions", "offer_query", "query_brightest", "query_region", "show_info"]

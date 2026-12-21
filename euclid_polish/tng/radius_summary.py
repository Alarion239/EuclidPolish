"""One CSV of the measured native radius and the TNG properties of every galaxy orientation of a manifest."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np

from euclid_polish.io.checksums import file_sha256, json_sha256
from euclid_polish.tng.catalog import TNGPropertyCatalog
from euclid_polish.tng.types import N_ORIENTATIONS, TNG_NATIVE_PC_PER_PIXEL

PARAMETER_SUMMARY_VERSION = 1
PARAMETER_SUMMARY_FIELDS = (
    "subhalo_id", "orientation", "native_re_px", "native_re_kpc",
    "frame_height_px", "frame_width_px", "mass_stars_msun",
    "logmass_stars", "sfr_msun_yr", "m_halo_msun",
    "groupcat_reff_kpc",
)


def parameter_summary_meta_path(path: str | Path) -> Path:
    target = Path(path)
    return target.with_suffix(target.suffix + ".meta.json")


def write_parameter_summary(
    path: str | Path,
    manifest: dict[str, Any],
    *,
    properties_path: str,
) -> dict[str, Any]:
    """Flatten a complete radius manifest and TNG properties into one CSV."""
    if not manifest.get("valid"):
        raise ValueError("cannot summarize an invalid TNG radius manifest")
    properties = TNGPropertyCatalog.read(properties_path)
    rows: list[dict[str, int | float | str]] = []
    galaxy_ids: set[str] = set()
    for entry in manifest.get("entries", []):
        if not entry.get("valid"):
            raise ValueError("radius manifest contains an invalid entry")
        gid = str(entry["subhalo_id"])
        props = properties.get(gid)
        mass = (
            props.stellar_mass_msun if props is not None else float("nan")
        )
        native_re_px = float(entry["native_re_px"])
        shape = entry.get("shape") or []
        if (
            not np.isfinite(mass) or mass <= 0.0
            or not np.isfinite(native_re_px) or native_re_px <= 0.0
            or len(shape) != 2
        ):
            raise ValueError(f"TNG{gid} has incomplete summary parameters")
        row = {
            "subhalo_id": gid,
            "orientation": int(entry["orientation"]),
            "native_re_px": native_re_px,
            "native_re_kpc": (
                native_re_px * TNG_NATIVE_PC_PER_PIXEL / 1000.0
            ),
            "frame_height_px": int(shape[0]),
            "frame_width_px": int(shape[1]),
            "mass_stars_msun": mass,
            "logmass_stars": float(np.log10(mass)),
            "sfr_msun_yr": (
                props.sfr_msun_yr if props is not None else float("nan")
            ),
            "m_halo_msun": (
                props.halo_mass_msun if props is not None else float("nan")
            ),
            "groupcat_reff_kpc": (
                props.stellar_halfmass_radius_kpc
                if props is not None else float("nan")
            ),
        }
        rows.append(row)
        galaxy_ids.add(gid)
    rows.sort(key=lambda row: (int(str(row["subhalo_id"])), int(row["orientation"])))

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PARAMETER_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(cast(Any, rows))
    os.replace(temporary, target)
    meta = {
        "version": PARAMETER_SUMMARY_VERSION,
        "kind": "tng_atlas_parameters",
        "valid": True,
        "algorithm_version": manifest.get("algorithm_version"),
        "manifest_fingerprint": manifest.get("manifest_fingerprint"),
        "atlas_inventory_fingerprint": manifest.get(
            "atlas_inventory_fingerprint"
        ),
        "properties_sha256": file_sha256(properties_path),
        "csv_sha256": file_sha256(target),
        "row_count": len(rows),
        "galaxy_count": len(galaxy_ids),
        "orientations_per_galaxy": N_ORIENTATIONS,
    }
    meta["summary_fingerprint"] = json_sha256(meta)
    meta_target = parameter_summary_meta_path(target)
    meta_tmp = meta_target.with_suffix(meta_target.suffix + ".tmp")
    meta_tmp.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    os.replace(meta_tmp, meta_target)
    return meta

#!/usr/bin/env python3
"""Plot offline pixelisation diagnostics for the one-pass TNG radius renderer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from euclid_polish.instrument import EUCLID
from euclid_polish.settings import get_settings
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig, default_radius_manifest_path
from euclid_polish.tng._image import radius_int_grid
from euclid_polish.tng.atlas import TNGGalaxy
from euclid_polish.tng.radius_manifest import TNGRadiusManifest
from euclid_polish.tng.renderer import TNGRenderer
from euclid_polish.tng.settings import TNGSettings
from euclid_polish.tng.types import (
    NominalRadiusGeometry,
    RenderedTNG,
    TNGView,
)

DEFAULT_TARGETS = (0.03, 0.05, 0.10, 0.30, 1.0, 10.0)


def _targets(value: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not values or any(not np.isfinite(item) or item <= 0.0 for item in values):
        raise argparse.ArgumentTypeError("targets must be positive finite arcseconds")
    return values


def _halflight_radius_px(rendered: RenderedTNG, band: str = "VIS") -> float:
    """Measure a rendered electron plane without erasing its unit distinction."""
    plane = np.asarray(rendered.plane(band), dtype=np.float64)
    positive = np.where(np.isfinite(plane) & (plane > 0.0), plane, 0.0)
    total = float(positive.sum())
    if total <= 0.0:
        return float("nan")
    profile = np.bincount(
        radius_int_grid(positive.shape).ravel(),
        weights=positive.ravel(),
    )
    cumulative = np.cumsum(profile)
    index = min(
        int(np.searchsorted(cumulative, 0.5 * total)),
        cumulative.size - 1,
    )
    if index <= 0:
        return 0.5
    lower, upper = cumulative[index - 1], cumulative[index]
    subpixel = (0.5 * total - lower) / (upper - lower) if upper > lower else 0.0
    return float(index - 1 + subpixel)


def build_diagnostic(
    *,
    tng_dir: str,
    manifest_path: str,
    targets: tuple[float, ...],
    image_size: int,
) -> dict:
    tng = TNGSettings.from_environment()
    manifest = TNGRadiusManifest.read(manifest_path, tng=tng)
    galaxies = TNGGalaxy.discover(tng_dir, tng=tng)
    if not galaxies:
        raise ValueError(f"no complete TNG galaxies under {tng_dir!r}")
    max_output_side = 2 * int(image_size) + 1
    renderer = TNGRenderer(
        pixel_scale_arcsec=EUCLID.hr_scale_arcsec,
        max_output_side=max_output_side,
        tng=tng,
    )
    rows: list[dict] = []
    skipped_enlargements = 0
    for galaxy_index, galaxy in enumerate(galaxies):
        subhalo_id = galaxy.subhalo_id
        for orientation in range(1, 6):
            view = TNGView(
                galaxy_dir=galaxy.directory,
                subhalo_id=str(subhalo_id),
                orientation=orientation,
                native_re_px=manifest.radius(subhalo_id, orientation),
                radius_manifest_fingerprint=manifest.fingerprint,
            )
            for target_index, target in enumerate(targets):
                if not view.can_render(target, renderer.pixel_scale_arcsec):
                    skipped_enlargements += 1
                    continue
                seed = (
                    10_000 * galaxy_index + 100 * orientation + target_index
                )
                rendered = renderer.render_observed_radius(
                    view,
                    target,
                    rng=np.random.default_rng(seed),
                )
                geometry = rendered.trace.geometry
                if not isinstance(geometry, NominalRadiusGeometry):
                    raise TypeError("radius renderer returned non-nominal geometry")
                measured = _halflight_radius_px(rendered) * rendered.pixel_scale_arcsec
                rows.append({
                    "subhalo_id": str(subhalo_id),
                    "orientation": orientation,
                    "target_re_arcsec": geometry.target_re_arcsec,
                    "offline_measured_re_arcsec": float(measured),
                    "radius_scale_factor": geometry.scale_factor,
                    "render_support_clipped": rendered.trace.render_support_clipped,
                    "stamp_shape": list(rendered.shape),
                })
    return {
        "radius_rendering": renderer.radius_rendering,
        "radius_renderer_fingerprint": renderer.radius_renderer_fingerprint,
        "radius_manifest_fingerprint": manifest.fingerprint,
        "pixel_scale_arcsec": EUCLID.hr_scale_arcsec,
        "image_size": int(image_size),
        "max_output_side": max_output_side,
        "targets_arcsec": list(targets),
        "skipped_enlargement_count": skipped_enlargements,
        "rows": rows,
    }


def plot_diagnostic(payload: dict, output: str) -> None:
    rows = payload["rows"]
    target = np.asarray([row["target_re_arcsec"] for row in rows])
    measured = np.asarray([row["offline_measured_re_arcsec"] for row in rows])
    clipped = np.asarray([row["render_support_clipped"] for row in rows])
    bounds = (
        min(float(np.min(target)), float(np.min(measured))) * 0.8,
        max(float(np.max(target)), float(np.max(measured))) * 1.25,
    )
    figure, axis = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    axis.plot(bounds, bounds, color="#2b2b2b", linewidth=1.5, label="one-to-one")
    if np.any(~clipped):
        axis.scatter(
            target[~clipped], measured[~clipped], s=24,
            facecolors="none", edgecolors="#2478d4", linewidths=1.2,
            label="full rendered support",
        )
    if np.any(clipped):
        axis.scatter(
            target[clipped], measured[clipped], s=28,
            color="#e25543", marker="x", linewidths=1.4,
            label="field-bounded support",
        )
    pixel_scale = float(payload["pixel_scale_arcsec"])
    axis.axvline(
        pixel_scale, color="#888888", linestyle="--", linewidth=1.0,
        label=f"one HR pixel = {pixel_scale:g} arcsec",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(bounds)
    axis.set_ylim(bounds)
    axis.set_xlabel("Nominal Euclid Sersic half-light radius [arcsec]")
    axis.set_ylabel("Offline pixel-remeasured half-light radius [arcsec]")
    axis.grid(True, which="both", linewidth=0.5, alpha=0.22)
    axis.legend(frameon=False, fontsize=8)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tng-dir", default=get_settings().path("tng_skirt_dir"))
    parser.add_argument("--manifest", default=default_radius_manifest_path())
    parser.add_argument(
        "--targets", type=_targets,
        default=DEFAULT_TARGETS,
        help="comma-separated nominal half-light radii in arcsec",
    )
    parser.add_argument("--image-size", type=int, default=SkySimulatorConfig.image_size)
    parser.add_argument(
        "--output",
        default=os.path.join(
            get_settings().data_dir, "_tng_infographics",
            "tng_radius_rendering_diagnostic.png",
        ),
    )
    parser.add_argument("--json", default="")
    args = parser.parse_args(argv)
    if args.image_size <= 0:
        parser.error("--image-size must be positive")
    payload = build_diagnostic(
        tng_dir=args.tng_dir, manifest_path=args.manifest,
        targets=args.targets, image_size=args.image_size,
    )
    plot_diagnostic(payload, args.output)
    json_path = args.json or str(Path(args.output).with_suffix(".json"))
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "plot": args.output,
        "json": json_path,
        "rows": len(payload["rows"]),
        "skipped_enlargements": payload["skipped_enlargement_count"],
        "renderer": payload["radius_rendering"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

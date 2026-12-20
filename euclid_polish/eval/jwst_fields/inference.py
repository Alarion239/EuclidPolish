"""SR of saved pairs and of the tiles of NEXUS fields by one stored model."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import nexus_tiles, pair_input
from euclid_polish.eval.real_tiles import nexus, pairs
from euclid_polish.eval.stored_models import model_list, model_specs, output_store, prediction, sr_cache
from euclid_polish.io import atomic
from euclid_polish.io.archive_values import safe_name, write_json


class TileMembers:
    """:class:`prediction.MemberSource` over one LR tile: each member's SR
    is computed at most once (``runner.predict(lr, label)``)."""

    def __init__(self, runner: Any, lr_e: np.ndarray,
                 on_member: Callable[[str], None] | None = None) -> None:
        self._runner = runner
        self._lr = np.asarray(lr_e, np.float32)
        self._cache: dict[str, np.ndarray] = {}
        self._on_member = on_member

    def get(self, label: str) -> np.ndarray:
        if label not in self._cache:
            if self._on_member is not None:
                self._on_member(label)
            self._cache[label] = np.asarray(self._runner.predict(self._lr, label), np.float32)
        return self._cache[label]


def write_sr_fits(path: Path, sr_hwc: np.ndarray, lr_header: Any, *,
                  source_name: str, spec: str) -> None:
    """Atomically write an SR cube ``(C, 2H, 2W)`` whose WCS is the LR WCS
    magnified ×2 (``CRPIX → 2·CRPIX − 0.5``, ``CD / 2``; the pixel-shuffle
    geometry of ``training.inference.scaled_wcs_header``)."""
    header = output_store.sr_header(lr_header)
    header["BUNIT"] = ("electron", "SR electrons per SR pixel")
    header["SRCFILE"] = str(source_name)[:68]
    header["SRMODE"] = "STARFULL"
    header["SPEC"] = str(spec)[:68]
    with atomic.temporary_sibling(path, ".fits") as temporary:
        fits.PrimaryHDU(np.moveaxis(np.asarray(sr_hwc, np.float32), -1, 0),
                        header=header).writeto(temporary, overwrite=True,
                                               output_verify="silentfix")
        os.replace(temporary, path)


def selected_positions(manifest: Mapping[str, Any],
                        tiles: Iterable[int | str] | None) -> set[int] | None:
    """List positions of a NEXUS tile subset given as source indices or
    real-tile ids (``f200w-0040``); ``None`` = every tile."""
    if tiles is None:
        return None
    rows = manifest.get("tiles") or []
    by_id = {nexus.nexus_tile_id(manifest, tile, i): i for i, tile in enumerate(rows)
             if isinstance(tile, Mapping)}
    by_source = {int(tile.get("source_index", tile.get("index", i))): i
                 for i, tile in enumerate(rows) if isinstance(tile, Mapping)}
    wanted: set[int] = set()
    for item in tiles:
        text = str(item).strip()
        if text in by_id:
            wanted.add(by_id[text])
        elif text.isdigit() and int(text) in by_source:
            wanted.add(by_source[int(text)])
        else:
            raise ValueError(f"unknown NEXUS tile {item!r}")
    return wanted


def run_starfull_nexus_field_inference(
    identifier: str,
    *,
    tiles: Iterable[int | str] | None = None,
    spec: str = model_specs.SPEC_PRODUCTION,
    progress: Any | None = None,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Run one model spec on the complete NEXUS Euclid tiles.

    ``tiles`` restricts the run to a subset (source indices or real-tile ids
    ``<filter>-NNNN``); ``spec`` is any available
    :mod:`~euclid_polish.eval.stored_models.model_list` spec. The four archive
    inputs must already exist: inference never asks the archive for a
    duplicate cutout.

    * ``production`` writes the per-tile SR of the ``nexus-field`` viewer
      (``tiles/starfull_combiner_NNNN.fits`` + the tile's ``inference``
      record). A completed SR is reused only while its recorded identity —
      model and checkpoint fingerprints — matches the production spec now;
      stale SRs are atomically replaced.
    * any other spec writes the model output store (source ``nexus``), reused
      while its fingerprint matches.
    """
    identifier = safe_name(identifier)
    directory = nexus.nexus_field_root() / identifier
    manifest_path = directory / "manifest.json"
    manifest = nexus.read_field_manifest(identifier)
    if manifest is None:
        raise RuntimeError("saved NEXUS tiled field not found")
    rows = manifest.get("tiles", [])
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("saved NEXUS tiled field has no Euclid VIS tiles")
    try:
        model = model_list.resolve_spec(spec)
    except KeyError as exc:
        raise RuntimeError(str(exc)) from exc
    if not model.available:
        raise RuntimeError(f"model {model.spec} is unavailable: {model.reason}")
    production = model.spec == model_specs.SPEC_PRODUCTION
    identity = nexus_tiles.spec_identity(model)
    wanted = selected_positions(manifest, tiles)

    remaining: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(rows):
        if wanted is not None and index not in wanted:
            continue
        if not isinstance(item, dict) or not nexus_tiles.has_bands(
            directory, item, Config.LR_INPUT_BAND_NAMES,
        ):
            continue
        if production:
            if nexus_tiles.sr_is_current(directory, item, identity):
                continue
        else:
            cached = output_store.list_outputs("nexus", nexus.nexus_tile_id(manifest, item, index))
            if (cached.get(model.spec) or {}).get("fingerprint") == model.fingerprint:
                continue
        remaining.append((index, item))
    if not remaining:
        return manifest

    runner = runner if runner is not None else prediction.CheckpointRunner()
    completed = 0
    failed: list[dict[str, Any]] = []
    for order, (index, tile) in enumerate(remaining, start=1):
        try:
            if progress:
                progress(order - 1, len(remaining),
                         f"{model.spec} · NEXUS tile {order}/{len(remaining)}")
            lr_cube, lr_header = nexus_tiles.cache_tile_lr(directory, tile)
            sr = prediction.predict(model, TileMembers(runner, lr_cube))
            source_index = int(tile.get("source_index", tile.get("index", index)))
            if production:
                sr_relative = f"tiles/starfull_combiner_{source_index:04d}.fits"
                write_sr_fits(directory / sr_relative, sr, lr_header,
                              source_name=str(tile.get("lr_file", "")), spec=model.spec)
                tile["inference"] = {
                    "mode": "starfull", **identity,
                    "spec": model.spec, "spec_fingerprint": model.fingerprint,
                    "combiner_label": model.label,
                    "member_labels": list(model.reads),
                    "pixel_scale_arcsec": float(Config.DEFAULT_PIXEL_SCALE),
                    "shape": [int(value) for value in sr.shape],
                    "files": {"lr": str(tile["lr_file"]), "starfull": sr_relative},
                }
            else:
                output_store.save_output(
                    "nexus", nexus.nexus_tile_id(manifest, tile, index), model, sr,
                    lr_header=lr_header, lr_sha=sr_cache.array_sha(lr_cube),
                    extra={"field_id": identifier, "source_file": str(tile.get("lr_file", ""))})
            completed += 1
        except Exception as exc:  # noqa: BLE001 - retain successfully inferred neighbouring tiles
            failed.append({"index": index, "error": str(exc)})
        if production:
            manifest["inference"] = {
                "mode": "starfull", **identity,
                "spec": model.spec, "spec_fingerprint": model.fingerprint,
                "combiner_label": model.label,
                "requested_tile_count": len(remaining), "completed_now": completed,
                "failed": failed,
            }
            write_json(manifest_path, manifest)
        if progress:
            progress(order, len(remaining), f"{model.spec} · NEXUS tile {order}/{len(remaining)}")
    if not completed and failed:
        raise RuntimeError(f"{model.spec} could not infer any NEXUS tile: {failed[0]['error']}")
    return manifest


def run_starfull_pair_inference(
    identifier: str, *, spec: str = model_specs.SPEC_PRODUCTION,
    progress: Any | None = None, runner: Any | None = None,
) -> dict[str, Any]:
    """Run one model spec (default: the production model) on a saved pair's
    four-band Euclid input (:func:`pair_lr_input`); writes
    ``starfull_inference/starfull_combiner.fits`` (production) with the SR
    WCS = LR WCS ×2, and records ``inference`` in the manifest."""
    try:
        model = model_list.resolve_spec(spec)
    except KeyError as exc:
        raise RuntimeError(str(exc)) from exc
    if not model.available:
        raise RuntimeError(f"model {model.spec} is unavailable: {model.reason}")
    lr_cube, vis_header, manifest = pair_input.pair_lr_input(identifier, progress=progress)
    pair_dir = pairs.pair_root() / safe_name(identifier)
    if progress:
        progress(5, 8, f"running {model.label}")
    runner = runner if runner is not None else prediction.CheckpointRunner()
    starfull = prediction.predict(model, TileMembers(runner, lr_cube))
    lr_relative = str(manifest["lr_input"]["file"]) if "lr_input" in manifest else (
        "starfull_inference/euclid_lr_vis_y_j_h.fits")
    slug = "starfull_combiner" if model.spec == model_specs.SPEC_PRODUCTION else model.slug
    sr_path = pair_dir / "starfull_inference" / f"{slug}.fits"
    write_sr_fits(sr_path, starfull, vis_header, source_name=Path(lr_relative).name,
                  spec=model.spec)
    if progress:
        progress(7, 8, "publishing STARFULL inference")
    record = {
        "mode": "starfull",
        **nexus_tiles.spec_identity(model),
        "spec": model.spec, "spec_fingerprint": model.fingerprint,
        "combiner_label": model.label,
        "member_labels": list(model.reads),
        "pixel_scale_arcsec": float(Config.DEFAULT_PIXEL_SCALE),
        "input_registration": {
            "reference_band": "VIS",
            "method": "bilinear WCS sampling",
            "source_padding_vis_pixels": 8,
        },
        "shape": [int(value) for value in starfull.shape],
        "files": {"lr": lr_relative, "starfull": str(sr_path.relative_to(pair_dir))},
    }
    if model.spec == model_specs.SPEC_PRODUCTION:
        manifest["inference"] = record
    else:
        manifest.setdefault("model_inference", {})[model.spec] = record
    write_json(pair_dir / "manifest.json", manifest)
    if progress:
        progress(8, 8, "STARFULL inference complete")
    return manifest

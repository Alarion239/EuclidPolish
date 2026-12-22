"""Real tiles, model catalogue and experiments (contract C9, spec §9.1–9.2):
the data of Sky › Targets (tile listings and cards) and Sky › Compare (model
comparisons on real tiles, the only producer of the real-holes numbers).

Everything here is local (or talks to the public Euclid archive from a local
job) and works with FASRC disconnected — nothing is gated. Errors under
``/api/real/``, ``/api/models`` and ``/api/experiments`` are JSON
(:func:`errors.json_errors_for`).
"""

from __future__ import annotations

import functools
import io
import math
import os
from collections.abc import Callable, Mapping

import numpy as np
from astropy.io import fits
from flask import Response, jsonify, request

from euclid_polish.config import Config
from euclid_polish_lab.catalog import q1_cutouts
from euclid_polish_lab.eval import tile_experiments
from euclid_polish_lab.eval.real_tiles import (
    cached_tiles,
    catalog_targets,
    headers,
    listing,
    tile_entry,
    tile_results,
)
from euclid_polish_lab.eval.stored_models import model_list, model_specs, output_store
from euclid_polish_lab.io import disk
from euclid_polish_lab.web import errors
from euclid_polish_lab.web.errors import flag_arg
from euclid_polish_lab.web.helpers import panel, sky_atlas, tile_download
from euclid_polish_lab.web.helpers.paths import root_of, safe_relpath
from euclid_polish_lab.web.jobs import REGISTRY, start_exclusive


def _fail(message: str, status: int = 400, **extra):
    return jsonify({"ok": False, "error": message, **extra}), status


def _float_arg(source, name: str) -> float:
    try:
        value = float(source.get(name, ""))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number (degrees)") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


_OUTPUT_KEYS = ("label", "kind", "fingerprint", "created", "experiment_id", "file",
                "member_labels", "combiner_kind", "lr_sha", "shape", "legacy", "origin")


def _model_rows(entry: tile_entry.TileEntry, current: dict[str, str | None], *,
                recorded: Callable[[], Mapping], full: bool) -> tuple[dict, dict]:
    """``(models, outputs)`` of a tile: one row per spec with an output (the
    C9 store or a legacy SR read in place, :func:`tile_results.tile_outputs`)
    that the panel lists (:func:`.panel.is_panel_spec`; older outputs
    stay on disk). ``recorded`` gives the metrics of finished comparisons
    (:func:`tile_experiments.recorded_metrics`), for an output that stores none."""
    outputs = {spec: meta for spec, meta in tile_results.tile_outputs(entry, current).items()
               if panel.is_panel_spec(spec)}
    rows = {}
    for spec, meta in outputs.items():
        metrics = meta.get("metrics")
        if not metrics and meta.get("fingerprint"):
            metrics = recorded().get((entry.ref, spec, meta["fingerprint"]))
        metrics = metrics or {}
        row = {"state": output_store.output_state(meta, current),
               "legacy": bool(meta.get("legacy"))}
        if full:
            row.update({key: meta.get(key) for key in _OUTPUT_KEYS if key != "legacy"})
            row["metrics"] = {key: metrics.get(key) for key in (
                "per_band", "summary") if key in metrics}
            row["image_url"] = (f"/api/real/{entry.source}/{entry.id}/image.fits"
                                f"?tier=m:{spec}&band=VIS")
        else:
            row.update({key: meta.get(key) for key in (
                "label", "fingerprint", "created", "experiment_id", "file", "origin")})
            row["summary"] = metrics.get("summary")
            # Per-band total SR/LR flux of a scored output (Sky › Targets plots
            # and sorts it without opening every card).
            flux = {band: values.get("flux_ratio")
                    for band, values in (metrics.get("per_band") or {}).items()
                    if isinstance(values, dict) and values.get("flux_ratio") is not None}
            if flux:
                row["flux_ratio"] = flux
        rows[spec] = row
    return rows, outputs


def _inspectable(path) -> str | None:
    """A FITS path as Files (``/files?fits=``) opens it, or ``None`` outside
    the inspectable roots."""
    if path is None:
        return None
    real = os.path.realpath(path)
    return safe_relpath(real) if root_of(real) is not None else None


def _files(entry: tile_entry.TileEntry, outputs: dict) -> dict[str, str]:
    """``{"lr": path, "sr": path, "m:<spec>": path}`` of the tile's FITS that
    Files can open (the card's "Open in Files"; ``sr`` is a catalogue
    object's own evaluation SR)."""
    out = {}
    lr = _inspectable(listing.lr_path(entry))
    if lr:
        out["lr"] = lr
    sr = _inspectable(catalog_targets.catalogue_sr_path(entry))
    if sr:
        out["sr"] = sr
    for spec, meta in outputs.items():
        path = _inspectable(tile_results.output_path(entry, spec, meta))
        if path:
            out[f"m:{spec}"] = path
    return out


def _card(entry: tile_entry.TileEntry) -> dict:
    specs = model_list.list_specs()
    current = model_list.current_fingerprints(specs)
    models, outputs = _model_rows(entry, current, full=True,
                                  recorded=tile_experiments.recorded_metrics)
    q1_tile = (q1_cutouts.choose_q1_tile(entry.ra, entry.dec, 0.0)
               if entry.ra is not None and entry.dec is not None else None)
    tiers = ["lr"] + (["jwst"] if entry.has_jwst else []) + [f"m:{spec}" for spec in models]
    return {
        **entry.to_dict(),
        "models": models,
        "production_state": sky_atlas.production_state(
            entry, current.get(model_specs.SPEC_PRODUCTION), outputs),
        "legacy": entry.extras.get("legacy_sr"),
        "runnable_models": [item.spec for item in panel.panel_specs(specs) if item.available],
        "experiments": tile_experiments.experiments_for_tile(entry.source, entry.id),
        "disk": tile_results.disk_usage(entry),
        "q1_tile": q1_tile.to_dict() if q1_tile is not None else None,
        "image_urls": {tier: (f"/api/real/{entry.source}/{entry.id}/image.fits"
                              f"?tier={tier}&band=VIS") for tier in tiers},
        "files": _files(entry, outputs),
        "viewer": {"collection": "real", "params": {"source": entry.source}, "id": entry.id},
    }


def _image(entry: tile_entry.TileEntry, tier: str, band: str) -> tuple[np.ndarray, fits.Header, str]:
    """``(2-D plane, WCS header, unit)`` of one tier/band of a real tile."""
    if tier == "lr":
        tile = listing.get_tile(entry.source, entry.id, entry=entry)
        bands = [b.upper() for b in entry.bands]
        if band.upper() not in bands:
            raise ValueError(f"band must be one of {', '.join(entry.bands)}")
        header = tile.wcs_header or fits.Header()
        return tile.lr_e[..., bands.index(band.upper())], header, "electron"
    if tier == "jwst":
        planes = listing.jwst_planes(entry)
        if not planes:
            raise tile_entry.RealTileError(404, f"{entry.ref} has no JWST image")
        # a Euclid band picks its matched NIRCam filter (VIS → F090W …)
        wanted = Config.JWST_PARTNER_FILTER.get(band, band).upper()
        plane = next((p for p in planes if p["band"].upper() == wanted), None)
        if plane is None and band.upper() in ("", "VIS", "JWST"):
            plane = planes[0]
        if plane is None:
            raise ValueError(f"JWST band must be one of {', '.join(p['band'] for p in planes)}")
        header = headers.wcs_only_header(plane["header"]) or fits.Header()
        return np.asarray(plane["data"], np.float32), header, "MJy/sr"
    if tier.startswith("m:"):
        spec = model_specs.canonical_spec(tier[2:])
        current = model_list.current_fingerprints().get(spec)
        try:
            cube, header, _meta = tile_results.load_output(entry, spec, current=current)
        except FileNotFoundError:
            raise tile_entry.RealTileError(
                404, f"{spec} has not been run on {entry.ref} yet") from None
        bands = [b.upper() for b in tile_entry.BAND_NAMES]
        if band.upper() not in bands:
            raise ValueError(f"band must be one of {', '.join(tile_entry.BAND_NAMES)}")
        return cube[..., bands.index(band.upper())], headers.wcs_only_header(header) \
            or fits.Header(), "electron"
    raise ValueError("tier must be lr, jwst or m:<spec>")


def _q1_refusal(ra: float, dec: float, force: bool):
    """The 400 answer when a 25.6″ tile cannot be cached at ``(ra, dec)``
    (``None`` when it can): outside every committed Q1 MER polygon, or —
    unless ``force`` — inside only tiles the noise campaign measured as
    unobserved (``rejected``)."""
    tile = q1_cutouts.choose_q1_tile(ra, dec, tile_download.TILE_SIZE_ARCSEC)
    if tile is None:
        return _fail(f"({ra:.5f}, {dec:+.5f}) is outside the Euclid Q1 MER footprints",
                     code="outside_q1")
    if tile.rejected and not force:
        return _fail(f"every Q1 MER tile containing ({ra:.5f}, {dec:+.5f}) was measured "
                     f"unobserved (tile {tile.tile}: {tile.rejected}); pass force=1 to try "
                     "anyway", code="unobserved_q1", tile=tile.tile)
    return None


def _register_tiles(app):
    @app.errorhandler(tile_entry.RealTileError)
    def _real_tile_error(exc: tile_entry.RealTileError):
        return jsonify({"ok": False, "error": str(exc)}), exc.code

    @app.get("/api/real/sources")
    def api_real_sources():
        return jsonify(panel.sources_payload())

    @app.get("/api/real/<source>")
    def api_real_list(source: str):
        entries = listing.list_entries(source)
        current = model_list.current_fingerprints()
        recorded = functools.cache(tile_experiments.recorded_metrics)    # read once, if needed
        tiles = []
        for entry in entries:
            row = entry.to_dict()
            row["models"], outputs = _model_rows(entry, current, full=False, recorded=recorded)
            row["production_state"] = sky_atlas.production_state(
                entry, current.get(model_specs.SPEC_PRODUCTION), outputs)
            tiles.append(row)
        return jsonify({"source": source, **listing.tile_source(source).to_dict(),
                        "count": len(tiles), "tiles": tiles})

    @app.get("/api/real/<source>/<identifier>")
    def api_real_card(source: str, identifier: str):
        return jsonify(_card(listing.get_entry(source, identifier)))

    @app.get("/api/real/<source>/<identifier>/image.fits")
    def api_real_image(source: str, identifier: str):
        entry = listing.get_entry(source, identifier)
        tier = (request.args.get("tier") or "lr").strip()
        band = (request.args.get("band") or "VIS").strip()
        try:
            plane, header, unit = _image(entry, tier, band)
        except ValueError as exc:
            return _fail(str(exc))
        out = fits.Header()
        out.update(header)
        out["BUNIT"] = unit
        out["TIER"] = tier[:68]
        out["BAND"] = band[:68]
        out["REALTILE"] = entry.ref[:68]
        buffer = io.BytesIO()
        fits.PrimaryHDU(np.asarray(plane, np.float32), header=out).writeto(
            buffer, output_verify="silentfix")
        slug = tier.replace(":", "-")
        response = Response(buffer.getvalue(), mimetype="application/fits")
        response.headers["Content-Disposition"] = (
            f'inline; filename="{entry.source}-{entry.id}-{slug}-{band}.fits"')
        response.headers["Cache-Control"] = "no-cache"
        return response


def _register_tile_jobs(app):
    @app.post("/api/real/tiles")
    def api_real_cache_tile():
        try:
            ra = _float_arg(request.form, "ra")
            dec = _float_arg(request.form, "dec")
            specs = model_specs.parse_specs(request.form.get("run", ""))
        except ValueError as exc:
            return _fail(str(exc))
        if not (0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0):
            return _fail("ra must be in [0, 360) and dec in [-90, 90]")
        refusal = _q1_refusal(ra, dec, flag_arg("force"))
        if refusal is not None:
            return refusal
        identifier = cached_tiles.real_tile_id(ra, dec)
        experiment_id = tile_experiments.new_experiment_id() if specs else None

        def target(cap):
            manifest = tile_download.cache_tile(ra, dec, progress=cap.tick)
            result = {"tile": manifest["id"], "ref": f"tile/{manifest['id']}"}
            if specs:
                record = tile_experiments.run_experiment(
                    [("tile", manifest["id"])], specs, experiment_id=experiment_id,
                    label=f"cached tile {manifest['id']}", job_id=cap.job.job_id,
                    progress=cap.tick, check_cancelled=cap.check_cancelled)
                result["experiment"] = tile_experiments.job_result(record)
            return result

        # One job per tile id: a second click on the same spot re-attaches
        # instead of writing the same raw/LR files concurrently.
        payload, status = start_exclusive(
            f"cache real tile ({ra:.5f}, {dec:+.5f})" + (f" + {', '.join(specs)}" if specs else ""),
            target, kind="real-tile", key=identifier, per_key=True)
        if payload.get("already_running"):
            experiment_id = None                    # this request started nothing
        return jsonify({**payload, "id": identifier, "ref": f"tile/{identifier}",
                        "experiment_id": experiment_id}), status

    @app.post("/api/real/<source>/<identifier>/delete-outputs")
    def api_real_delete_outputs(source: str, identifier: str):
        entry = listing.get_entry(source, identifier)
        result = tile_experiments.delete_tile_outputs(entry.source, entry.id)
        sky_atlas.invalidate()
        return jsonify({"ok": True, "ref": entry.ref, **result})


def _register_models(app):
    @app.get("/api/models")
    def api_models():
        return jsonify(panel.catalog_payload())

    @app.post("/api/experiments")
    def api_experiments_start():
        try:
            refs = listing.parse_refs(request.form.get("tiles", ""))
            specs = model_specs.parse_specs(request.form.get("models", ""))
            entries, runnable, skipped = tile_experiments.plan(refs, specs)
        except disk.DiskSpaceError as exc:
            return _fail(str(exc), 507, code="insufficient_storage",
                         needed_bytes=exc.needed, free_bytes=exc.free)
        except ValueError as exc:
            return _fail(str(exc))
        label = (request.form.get("label") or "").strip()[:200]
        experiment_id = tile_experiments.new_experiment_id()

        def target(cap):
            record = tile_experiments.run_experiment(
                refs, specs, experiment_id=experiment_id, label=label,
                job_id=cap.job.job_id, progress=cap.tick,
                check_cancelled=cap.check_cancelled)
            sky_atlas.invalidate()
            return tile_experiments.job_result(record)

        job_id = REGISTRY.spawn(
            f"experiment · {len(entries)} tile(s) × {len(runnable)} model(s)", target,
            kind="real-experiment")
        return jsonify({"ok": True, "job_id": job_id, "experiment_id": experiment_id,
                        "tiles": [entry.ref for entry in entries],
                        "models": [item.spec for item in runnable], "skipped": skipped})

    @app.get("/api/experiments")
    def api_experiments_list():
        return jsonify({"experiments": tile_experiments.list_experiments()})

    @app.get("/api/experiments/<experiment_id>")
    def api_experiment_get(experiment_id: str):
        try:
            return jsonify(tile_experiments.get_experiment(experiment_id))
        except KeyError:
            return _fail(f"unknown experiment {experiment_id!r}", 404)


def register(app):
    errors.json_errors_for(app, "/api/real/", "/api/models", "/api/experiments")
    _register_tiles(app)
    _register_tile_jobs(app)
    _register_models(app)

"""The stored outputs of models on real tiles: one FITS cube and one JSON sidecar per tile and spec.

Outputs of specs that combined several networks (``mean``, ``rbf``, ``gate:<variant>``) open like any other.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish.eval.stored_models import locations, model_list, model_specs
from euclid_polish.io import atomic as atomic_files
from euclid_polish.io import fits_values

#: SR grid magnification of every network.
SR_FACTOR = int(Config.DEFAULT_REBIN_FACTOR)


def _write_sidecar(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_files.write_json(path, payload, indent=2, sort_keys=True, allow_nan=False)


_STRUCTURAL_CARDS = frozenset({
    "SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "EXTEND", "BZERO",
    "BSCALE", "XTENSION", "PCOUNT", "GCOUNT", "EXTNAME", "EXTVER", "CHECKSUM",
    "DATASUM", "COMMENT", "HISTORY", "", "WCSAXES", "LONPOLE", "LATPOLE", "MJDREF",
})
_WCS_CARD = re.compile(r"^(CTYPE|CRVAL|CRPIX|CDELT|CUNIT|CROTA)\d$|^(CD|PC)\d_\d$")


def sr_header(lr_header: fits.Header | None, factor: int = SR_FACTOR) -> fits.Header:
    """Header of an SR grid: the LR celestial WCS magnified ``factor``×.

    ``CRPIX → factor·CRPIX − (factor − 1)/2`` and ``CD /= factor`` — the
    pixel-shuffle geometry of ``training.inference.scaled_wcs_header`` — always
    written in the compact 2-axis CD form, whatever mix of CD / PC+CDELT (or
    a cube's third axis) the LR header carries. Non-WCS cards are kept.
    """
    header = fits.Header()
    if lr_header is None:
        return header
    for key in list(lr_header.keys()):
        if key in _STRUCTURAL_CARDS or _WCS_CARD.match(key):
            continue
        try:
            header[key] = lr_header[key]
        except (ValueError, KeyError):
            continue
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(lr_header).celestial
    except Exception:  # noqa: BLE001 - the SR simply carries no WCS then
        return header
    if not wcs.has_celestial:
        return header
    matrix = np.asarray(wcs.pixel_scale_matrix, np.float64) / float(factor)
    offset = (factor - 1) / 2.0
    header["CTYPE1"], header["CTYPE2"] = str(wcs.wcs.ctype[0]), str(wcs.wcs.ctype[1])
    header["CRVAL1"], header["CRVAL2"] = float(wcs.wcs.crval[0]), float(wcs.wcs.crval[1])
    header["CRPIX1"] = float(wcs.wcs.crpix[0]) * factor - offset
    header["CRPIX2"] = float(wcs.wcs.crpix[1]) * factor - offset
    header["CD1_1"], header["CD1_2"] = float(matrix[0, 0]), float(matrix[0, 1])
    header["CD2_1"], header["CD2_2"] = float(matrix[1, 0]), float(matrix[1, 1])
    return header


def save_output(source: str, identifier: str, spec: model_list.ModelSpec, sr: np.ndarray, *,
                lr_header: fits.Header | None, lr_sha: str | None,
                extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Persist one (tile, spec) SR + its sidecar; returns the sidecar."""
    directory = locations.output_dir(source, identifier)
    directory.mkdir(parents=True, exist_ok=True)
    cube = np.asarray(sr, np.float32)
    header = sr_header(lr_header)
    header["BUNIT"] = ("electron", "SR electrons per SR pixel")
    header["SPEC"] = (spec.spec[:68], "model spec")
    header["SPECFP"] = (str(spec.fingerprint or "")[:68], "model spec fingerprint")
    header["BANDS"] = ",".join(Config.LR_INPUT_BAND_NAMES[:cube.shape[-1]])
    path = directory / f"{spec.slug}.fits"
    with atomic_files.temporary_sibling(path, ".fits") as temporary:
        fits.PrimaryHDU(np.moveaxis(cube, -1, 0), header=header).writeto(
            temporary, overwrite=True, output_verify="silentfix")
        os.replace(temporary, path)
    meta = {
        "spec": spec.spec, "slug": spec.slug, "kind": spec.kind, "label": spec.label,
        "fingerprint": spec.fingerprint,
        "member_labels": list(spec.reads),
        "member_fingerprints": list(spec.member_fingerprints),
        "lr_sha": lr_sha, "shape": [int(v) for v in cube.shape],
        "file": path.name, "created": datetime.now(UTC).isoformat(),
        "source": source, "id": identifier,
        **dict(extra or {}),
    }
    _write_sidecar(directory / f"{spec.slug}.json", meta)
    return meta


def update_output_meta(source: str, identifier: str, spec: str,
                       patch: Mapping[str, Any]) -> dict[str, Any]:
    path = locations.output_dir(source, identifier) / f"{model_specs.spec_slug(spec)}.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(dict(patch))
    _write_sidecar(path, meta)
    return meta


def list_outputs(source: str, identifier: str) -> dict[str, dict[str, Any]]:
    """``{spec: sidecar}`` of every cached output of one tile."""
    try:
        directory = locations.output_dir(source, identifier)
    except ValueError:
        return {}
    out: dict[str, dict[str, Any]] = {}
    if not directory.is_dir():
        return out
    for path in sorted(directory.glob("*.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (isinstance(meta, dict) and meta.get("spec")
                and (directory / str(meta.get("file", ""))).is_file()):
            out[str(meta["spec"])] = meta
    return out


def load_output(source: str, identifier: str, spec: str
                ) -> tuple[np.ndarray, fits.Header, dict[str, Any]]:
    """``(cube (2H, 2W, 4), header, sidecar)``; :class:`FileNotFoundError`."""
    directory = locations.output_dir(source, identifier)
    slug = model_specs.spec_slug(spec)
    meta_path, path = directory / f"{slug}.json", directory / f"{slug}.fits"
    if not (meta_path.is_file() and path.is_file()):
        raise FileNotFoundError(f"no {spec} output for {source}/{identifier}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    planes, header = fits_values.read_image(str(path))
    return np.moveaxis(planes, 0, -1), header, meta


def output_state(meta: Mapping[str, Any], current: Mapping[str, str | None]) -> str:
    """``current`` | ``stale`` | ``unavailable`` (the spec cannot run now)."""
    now = current.get(str(meta.get("spec")))
    if now is None:
        return "unavailable"
    return "current" if meta.get("fingerprint") == now else "stale"


def delete_outputs(source: str, identifier: str,
                   specs: Iterable[str] | None = None) -> list[str]:
    """Remove cached outputs (all, or ``specs``); returns removed paths."""
    directory = locations.output_dir(source, identifier)
    if not directory.is_dir():
        return []
    # Exact file names: variant names may hold dots (``gate:v1`` vs ``gate:v1.2``).
    wanted = None if specs is None else {
        f"{model_specs.spec_slug(spec)}{suffix}" for spec in specs for suffix in (".fits", ".json")}
    removed: list[str] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix not in (".fits", ".json") or path.name.startswith("."):
            continue
        if wanted is not None and path.name not in wanted:
            continue
        path.unlink()
        removed.append(str(path))
    if not any(directory.iterdir()):
        directory.rmdir()
    return removed

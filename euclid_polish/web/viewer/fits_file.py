"""``fits``: every image HDU of one FITS file of the Files page.

Parameters: ``path`` is relative to the project and stays inside the folders that the Files page lists.
``hdu`` is the index of an image HDU, or ``b:<prefix>`` for a group of four band HDUs; the default is the
first group, else the first image. ``stack=planes`` shows the planes of a four-band cube one by one instead of
as one color image. ``bin`` is the display binning (default: the side stays below 2048 pixels) and
``render=log`` the logarithmic view. The objects are the planes of the selected HDU. The tiers are all image
HDUs (``h<index>``) and band groups (``b:<prefix>``), so HDUs compare side by side through their WCS.
"""

from __future__ import annotations

import math
import os
import re
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from werkzeug.exceptions import HTTPException

from euclid_polish.config import Config
from euclid_polish.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from euclid_polish.web.helpers import fits_inspect
from euclid_polish.web.helpers.paths import _resolve_inspectable_fits, _safe_relpath
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, robust_display_scale
from euclid_polish.web.viewer.headers import unit_from_header

_SUMMARY_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_SUMMARY_CACHE_MAX = 64
#: Tiers beyond this many (other than the selected one) are hidden chips.
_SHOWN_TIERS = 12
_NOT_IN_CHANNEL = re.compile(r"[^A-Za-z0-9_.+-]")


def _file_summary(params: dict[str, str]) -> tuple[str, dict[str, Any]]:
    raw = (params.get("path") or "").strip()
    if not raw:
        raise ViewerError(400, "pass ?path=<project-relative FITS path>")
    try:
        real = _resolve_inspectable_fits(raw)
    except HTTPException as exc:
        raise ViewerError(exc.code or 400, exc.description or "bad FITS path") from exc
    stat = os.stat(real)
    key = (real, int(stat.st_mtime_ns), int(stat.st_size))
    summary = _SUMMARY_CACHE.get(key)
    if summary is None:
        try:
            summary = fits_inspect.file_summary(real)
        except fits_inspect.InspectError as exc:
            raise ViewerError(exc.code, str(exc)) from exc
        _SUMMARY_CACHE[key] = summary
        if len(_SUMMARY_CACHE) > _SUMMARY_CACHE_MAX:
            _SUMMARY_CACHE.popitem(last=False)
    else:
        _SUMMARY_CACHE.move_to_end(key)
    return real, summary


def _viewable_images(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [h for h in summary["hdus"] if h.get("type") == "image" and h.get("viewable")]


def _is_color_cube(hdu: Mapping[str, Any], params: dict[str, str]) -> bool:
    """A 3-D cube of the four Euclid bands, served as one colour cube."""
    return (hdu.get("ndim") == 3 and bool(hdu.get("bands"))
            and (params.get("stack") or "bands") != "planes")


def _selection(params: dict[str, str], summary: Mapping[str, Any]) -> dict[str, Any]:
    """The HDU (or band group) whose planes are the objects."""
    images = _viewable_images(summary)
    groups = summary.get("band_groups") or []
    raw = (params.get("hdu") or "").strip()
    if raw.startswith("b:"):
        for group in groups:
            if group["id"] == raw:
                return {"group": group, "key": group["id"]}
        raise ViewerError(404, f"no band group {raw!r} in this file")
    if raw:
        try:
            wanted = int(raw)
        except ValueError as exc:
            raise ViewerError(400, f"bad hdu {raw!r}") from exc
        for hdu in summary["hdus"]:
            if hdu["index"] == wanted:
                if hdu in images:
                    return {"hdu": hdu, "key": f"h{wanted}"}
                raise ViewerError(415, f"HDU {wanted} ({hdu.get('name')}) is not a viewable image: "
                                       f"{hdu.get('reason') or hdu.get('type')}")
        raise ViewerError(404, f"no HDU {wanted} in this file")
    # A file of band HDUs opens as its colour composite (as the Files page).
    if groups:
        return {"group": groups[0], "key": groups[0]["id"]}
    if images:
        return {"hdu": images[0], "key": f"h{images[0]['index']}"}
    raise ViewerError(415, "this file has no image HDU to display")


def _unit(bunit: str | None) -> str:
    return unit_from_header({"BUNIT": bunit or ""}, default="arb")


def _display_bin(params: dict[str, str]) -> int | None:
    raw = (params.get("bin") or "").strip()
    if not raw or raw == "auto":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ViewerError(400, f"bad bin {raw!r}") from exc
    if value < 1 or value > 256:
        raise ViewerError(400, "bin must be 1–256")
    return value


def _tier_serves(hdu: Mapping[str, Any], plane: int, params: dict[str, str]) -> bool:
    planes = int(hdu.get("planes") or 0)
    return _is_color_cube(hdu, params) or planes == 1 or plane < planes


_NISP_HDU_SUFFIX = re.compile(r"(^|_)([YJH])_E$", re.IGNORECASE)


def _hdu_label(name: str | None, index: int) -> str:
    """An image HDU's tier label: its name in words first, the index second
    ("LR_VIS" → "LR VIS · HDU 1", "SR_Y_E" → "SR Y · HDU 6"), so the chip
    (the part before " · ") says what the image is."""
    raw = str(name or "").strip()
    pretty = _NISP_HDU_SUFFIX.sub(r"\1\2", raw).replace("_", " ").strip()
    return f"{pretty} · HDU {index}" if pretty else f"HDU {index}"


def _group_label(group: Mapping[str, Any]) -> str:
    """A 4-band HDU group's label: "LR colour · VIS Y J H"."""
    head = str(group.get("prefix") or "").rstrip("_- ").strip()
    bands = " ".join(_NISP_HDU_SUFFIX.sub(r"\1\2", str(b)) for b in group.get("bands") or BAND_NAMES)
    return f"{head} colour · {bands}" if head else f"Colour · {bands}"


#: White-point cache: (file, mtime, size, selection) → the plane's bright end (e⁻).
_WHITE_CACHE: OrderedDict[tuple[Any, ...], float | None] = OrderedDict()
#: The percentile the white point of a bright file sits at: the core of the
#: poster galaxy (VIS 12.2 AB, 0.1 % of its pixels above 31 k e⁻) keeps its
#: structure; a few hot pixels above it do not set the scale.
_WHITE_PERCENTILE = 99.99


def _white(real: str, selected: Mapping[str, Any]) -> float | None:
    """The bright end (e⁻) of the selected HDU's first plane (a group's VIS
    HDU), or None when the selection is not in electrons (or has no finite
    pixel). Archive-rate groups count in electrons (MAGZERO), as served."""
    group, hdu = selected.get("group"), selected.get("hdu")
    source = group if group is not None else hdu
    if source is None:
        return None
    stat = os.stat(real)
    key = (real, int(stat.st_mtime_ns), int(stat.st_size), selected["key"])
    if key in _WHITE_CACHE:
        _WHITE_CACHE.move_to_end(key)
        return _WHITE_CACHE[key]
    white: float | None = None
    bunit = source.get("bunit")
    index = int(group["hdus"][0]) if group is not None else int(hdu["index"])
    band = (group["bands"][0] if group is not None else hdu.get("band"))
    try:
        served = fits_inspect.read_plane(real, index, 0)
    except fits_inspect.InspectError:
        served = None
    if served is not None:
        factor = 1.0 if _unit(bunit) == "e-" else _electron_factor(served, bunit, band)
        finite = served.data[np.isfinite(served.data)]
        if factor is not None and finite.size:
            white = float(np.percentile(finite, _WHITE_PERCENTILE)) * float(factor)
    _WHITE_CACHE[key] = white
    if len(_WHITE_CACHE) > _SUMMARY_CACHE_MAX:
        _WHITE_CACHE.popitem(last=False)
    return white


def _meta(params: dict[str, str]) -> dict[str, Any]:
    real, summary = _file_summary(params)
    _display_bin(params)
    selected = _selection(params, summary)
    images = _viewable_images(summary)
    groups = summary.get("band_groups") or []
    tiers: list[dict[str, Any]] = []
    for position, hdu in enumerate(images):
        key = f"h{hdu['index']}"
        tier = {"key": key, "label": _hdu_label(hdu.get("name"), int(hdu["index"])),
                "unit": _unit(hdu.get("bunit"))}
        if position >= _SHOWN_TIERS and key != selected["key"]:
            tier["hidden"] = True
        tiers.append(tier)
    for group in groups:
        tiers.append({"key": group["id"], "label": _group_label(group),
                      "unit": _unit(group.get("bunit"))})

    wcs = (selected.get("group") or selected.get("hdu") or {}).get("wcs")
    position = ({"ra": float(wcs["ra"]), "dec": float(wcs["dec"])} if wcs else {})
    hdu = selected.get("hdu")
    if hdu is None or _is_color_cube(hdu, params):
        label = "4-band colour" if hdu is None else f"{hdu['name']} · bands"
        objects = [{"id": "p0", "label": label, **position}]
        planes = 1
    else:
        shape = tuple(hdu["shape"])
        planes = min(int(hdu["planes"]), fits_inspect.MAX_PLANES)
        keys = [t["key"] for t in tiers]
        by_key = {f"h{h['index']}": h for h in images}
        objects = []
        for plane in range(planes):
            serving = [k for k in keys if k.startswith("b:") or _tier_serves(by_key[k], plane, params)]
            objects.append({
                "id": f"p{plane}",
                "label": fits_inspect.plane_label(shape, plane, hdu.get("bands")),
                "tiers": serving, **position,
            })
    meta: dict[str, Any] = {
        "count": len(objects),
        "tiers": tiers,
        "default_tier": selected["key"],
        "band_names": list(BAND_NAMES),
        "objects": objects,
        "source": _safe_relpath(real),
        "empty_label": "No image planes in this HDU.",
        "fits": {
            "path": _safe_relpath(real), "hdu": selected["key"], "planes": planes,
            "planes_truncated": bool(hdu is not None and int(hdu.get("planes") or 0) > planes),
            "stacked": bool(hdu is None or _is_color_cube(hdu, params)),
        },
    }
    if (params.get("render") or "") == "log":
        meta["render_mode"] = "log"
    else:
        # A bright file (the poster galaxy's core is ~100× the default white of
        # 30·K0 = 3000 e⁻): its white point moves to the plane's bright end, so
        # the core keeps its structure; every tier of the file shares it.
        white = _white(real, selected)
        if white is not None and white > 30.0 * float(Config.STRETCH_SCALE_E):
            meta["default_asinh"] = white / 30.0
    return meta


def _channel_name(name: str | None, fallback: str) -> str:
    cleaned = _NOT_IN_CHANNEL.sub("_", str(name or ""))[:32].strip("_")
    return cleaned or fallback


def _plane_info(served: fits_inspect.Plane) -> tuple[dict[str, Any] | None, float]:
    """The compact WCS and pixel scale (″) of a served (binned) plane."""
    wcs, _constructed = fits_inspect.celestial_wcs(served.header, served.full_shape, served.primary)
    keywords = celestial_wcs_keywords(fits_inspect.binned_wcs(wcs, served.bin, served.offset))
    if wcs is not None:
        matrix = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)
        scale = math.sqrt(abs(float(np.linalg.det(matrix)))) * 3600.0
    else:
        raw = served.header.get("PIXSCALE", served.header.get("PXSCALE", 0.0))
        try:
            scale = float(cast(str | float, raw) or 0.0)
        except (TypeError, ValueError):
            scale = 0.0
    if not (math.isfinite(scale) and scale > 0):
        # No WCS and no PIXSCALE: assume the Euclid VIS grid (the wire format
        # needs a positive scale); the Files page says the scale is assumed.
        scale = float(Config.VIS_PIXEL_SCALE_ARCSEC)
    return keywords, scale * served.bin


def _electron_factor(served: fits_inspect.Plane, bunit: str | None, band: str | None) -> float | None:
    """e⁻ per ADU/s of an archive-rate Euclid band plane (its ``MAGZERO``), else None."""
    if _unit(bunit) != "ADU/s" or band not in BAND_NAMES:
        return None
    raw = served.header.get("MAGZERO", (served.primary or {}).get("MAGZERO"))
    try:
        magzero = float(cast(str | float, raw))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(magzero):
        return None
    return adu_per_s_to_electrons_factor(magzero, Config.get_band(band))


def _read_plane(real: str, hdu: int, plane: int, bin_factor: int | None) -> fits_inspect.Plane:
    try:
        return fits_inspect.read_plane(real, hdu, plane, bin=bin_factor)
    except fits_inspect.InspectError as exc:
        raise ViewerError(exc.code, str(exc)) from exc


def _cube(index: int, tier: str, params: dict[str, str]):
    real, summary = _file_summary(params)
    bin_factor = _display_bin(params)
    selected = _selection(params, summary)
    tier = tier or selected["key"]
    if index < 0:
        raise ViewerError(404, "index out of range")
    if tier.startswith("b:"):
        group = next((g for g in summary.get("band_groups") or [] if g["id"] == tier), None)
        if group is None:
            raise ViewerError(404, f"no band group {tier!r}")
        served = [_read_plane(real, h, 0, bin_factor) for h in group["hdus"]]
        head, bands = served[0], list(group["bands"])
        name, bunit = _group_label(group), group.get("bunit")
        factors = [_electron_factor(p, bunit, b) for p, b in zip(served, bands, strict=True)]
        if all(f is not None for f in factors):
            # Archive-rate bands: one colour cube in electrons (MAGZERO), so the
            # composite colours are physical, as in every other collection.
            cube = np.stack([p.data * np.float32(f) for p, f in zip(served, factors, strict=True)], axis=-1)
            bunit, name = "electron", f"{name} · e- via MAGZERO"
        else:
            cube = np.stack([p.data for p in served], axis=-1)
    elif tier.startswith("h"):
        try:
            hdu_index = int(tier[1:])
        except ValueError as exc:
            raise ViewerError(400, f"bad tier {tier!r}") from exc
        hdu = next((h for h in _viewable_images(summary) if h["index"] == hdu_index), None)
        if hdu is None:
            raise ViewerError(404, f"HDU {hdu_index} is not a viewable image")
        bunit = hdu.get("bunit")
        if _is_color_cube(hdu, params):
            served = [_read_plane(real, hdu_index, k, bin_factor) for k in range(int(hdu["planes"]))]
            cube = np.stack([p.data for p in served], axis=-1)
            head, bands = served[0], list(hdu["bands"])
            name = f"{hdu['name']} · bands"
        else:
            plane = 0 if int(hdu["planes"]) == 1 else index
            if plane >= int(hdu["planes"]):
                raise ViewerError(404, f"HDU {hdu_index} has no plane {plane}")
            head = _read_plane(real, hdu_index, plane, bin_factor)
            cube = head.data[..., None]
            plane_name = fits_inspect.plane_label(head.shape, plane, hdu.get("bands"))
            bands_of = hdu.get("bands") if len(head.shape) == 3 else None
            band = hdu.get("band") or (bands_of[plane] if bands_of else None)
            bands = [_channel_name(band or hdu["name"], "data")]
            name = hdu["name"] if plane_name == "image" else f"{hdu['name']} · {plane_name}"
    else:
        raise ViewerError(400, f"bad tier {tier!r}")
    keywords, pixscale = _plane_info(head)
    unit = _unit(bunit)
    label = name + (f" · binned x{head.bin}" if head.bin > 1 else "")
    info: dict[str, Any] = {
        "label": label.encode("latin-1", "replace").decode("latin-1"),
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": pixscale,
        "unit": unit,
        "wcs": keywords,
        "bands": tuple(bands),
    }
    factor = _electron_factor(head, bunit, bands[0]) if len(bands) == 1 else None
    if factor is not None:
        # An archive-rate band: display as its electrons (MAGZERO), readout native.
        info["display_scale"] = factor
    elif unit != "e-":
        # Unknown units: put the robust bright end at white (display only; the
        # served values and the readout stay native).
        info["display_scale"] = robust_display_scale(cube)
    return cube, info


COLLECTION = Collection("fits", _meta, _cube)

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
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from werkzeug.exceptions import HTTPException

from euclid_polish.io.tolerant import finite
from euclid_polish_lab.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish_lab.web.helpers import fits_inspect
from euclid_polish_lab.web.helpers.paths import resolve_inspectable_fits, safe_relpath
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError
from euclid_polish_lab.web.viewer.display import (
    ASINH_KNEE_E,
    BAND_NAMES,
    LR_PIXEL_SCALE,
    robust_display_scale,
)
from euclid_polish_lab.web.viewer.headers import electrons_per_adu_s, unit_name

#: Image HDUs after this many are hidden chips, except the selected one.
_SHOWN_TIERS = 12
#: The viewer's white is this many knees of its stretch.
_WHITE_KNEES = 30.0
#: The percentile of a bright file that becomes its white. The core of the poster galaxy (VIS 12.2 AB, 0.1 %
#: of its pixels above 31 k e⁻) keeps its structure, and a few hot pixels above it do not set the scale.
_WHITE_PERCENTILE = 99.99
_NOT_IN_CHANNEL = re.compile(r"[^A-Za-z0-9_.+-]")
_NISP_SUFFIX = re.compile(r"(^|_)([YJH])_E$", re.IGNORECASE)


# ------------------------------------------------------------------ the file and its tiers

def _hdu_label(name: str | None, index: int) -> str:
    """The label of an image HDU: what it is first ("LR_VIS" → "LR VIS · HDU 1", "SR_Y_E" → "SR Y · HDU 6"),
    because the chip shows the part before " · "."""
    words = _NISP_SUFFIX.sub(r"\1\2", str(name or "").strip()).replace("_", " ").strip()
    return f"{words} · HDU {index}" if words else f"HDU {index}"


def _group_label(group: Mapping[str, Any]) -> str:
    """The label of a group of band HDUs: "LR colour · VIS Y J H"."""
    prefix = str(group.get("prefix") or "").rstrip("_- ").strip()
    bands = " ".join(_NISP_SUFFIX.sub(r"\1\2", str(band)) for band in group.get("bands") or BAND_NAMES)
    return f"{prefix} colour · {bands}" if prefix else f"Colour · {bands}"


@dataclass(frozen=True)
class _ImageHdu:
    """One image HDU: a single image, a stack of planes, or a cube of the four bands."""

    row: Mapping[str, Any]

    @property
    def index(self) -> int:
        return int(self.row["index"])

    @property
    def key(self) -> str:
        return f"h{self.index}"

    @property
    def label(self) -> str:
        return _hdu_label(self.row.get("name"), self.index)

    @property
    def bunit(self) -> str:
        return self.row.get("bunit") or ""

    @property
    def planes(self) -> int:
        return int(self.row.get("planes") or 0)

    @property
    def first_band(self) -> str | None:
        return self.row.get("band")

    def is_color(self, params: Params) -> bool:
        """Whether this is a four-band cube that the request wants as one color image."""
        return (self.row.get("ndim") == 3 and bool(self.row.get("bands"))
                and (params.get("stack") or "bands") != "planes")

    def serves(self, plane: int, params: Params) -> bool:
        return self.is_color(params) or self.planes == 1 or plane < self.planes


@dataclass(frozen=True)
class _BandGroup:
    """Four image HDUs that hold the four bands of one image."""

    row: Mapping[str, Any]

    @property
    def index(self) -> int:
        return int(self.row["hdus"][0])

    @property
    def key(self) -> str:
        return self.row["id"]

    @property
    def label(self) -> str:
        return _group_label(self.row)

    @property
    def bunit(self) -> str:
        return self.row.get("bunit") or ""

    @property
    def first_band(self) -> str | None:
        return self.row["bands"][0]

    def serves(self, plane: int, params: Params) -> bool:
        return True


@dataclass(frozen=True)
class _File:
    """A FITS file, what it holds, and the state of it that was read."""

    path: str
    mtime_ns: int
    size: int
    rows: list[dict[str, Any]]
    images: list[_ImageHdu]
    groups: list[_BandGroup]

    def group(self, key: str) -> _BandGroup | None:
        return next((group for group in self.groups if group.key == key), None)

    def image(self, index: int) -> _ImageHdu | None:
        return next((image for image in self.images if image.index == index), None)


@lru_cache(maxsize=64)
def _summary_of_version(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """The summary of one state of a file; the last two arguments only tell the states apart."""
    return fits_inspect.file_summary(path)


def _open_file(params: Params) -> _File:
    raw = (params.get("path") or "").strip()
    if not raw:
        raise ViewerError(400, "pass ?path=<project-relative FITS path>")
    try:
        path = resolve_inspectable_fits(raw)
    except HTTPException as exc:
        raise ViewerError(exc.code or 400, exc.description or "bad FITS path") from exc
    stat = os.stat(path)
    try:
        summary = _summary_of_version(path, stat.st_mtime_ns, stat.st_size)
    except fits_inspect.InspectError as exc:
        raise ViewerError(exc.code, str(exc)) from exc
    rows = summary["hdus"]
    images = [_ImageHdu(row) for row in rows if row.get("type") == "image" and row.get("viewable")]
    groups = [_BandGroup(group) for group in summary.get("band_groups") or []]
    return _File(path, stat.st_mtime_ns, stat.st_size, rows, images, groups)


def _selected(file: _File, params: Params) -> _ImageHdu | _BandGroup:
    """The HDU or band group of the request. A file with band HDUs opens as its color image."""
    raw = (params.get("hdu") or "").strip()
    if not raw:
        if not file.groups and not file.images:
            raise ViewerError(415, "this file has no image HDU to display")
        return file.groups[0] if file.groups else file.images[0]
    if raw.startswith("b:"):
        group = file.group(raw)
        if group is None:
            raise ViewerError(404, f"no band group {raw!r} in this file")
        return group
    try:
        wanted = int(raw)
    except ValueError as exc:
        raise ViewerError(400, f"bad hdu {raw!r}") from exc
    image = file.image(wanted)
    if image is not None:
        return image
    row = next((row for row in file.rows if row["index"] == wanted), None)
    if row is None:
        raise ViewerError(404, f"no HDU {wanted} in this file")
    raise ViewerError(415, f"HDU {wanted} ({row.get('name')}) is not a viewable image: "
                           f"{row.get('reason') or row.get('type')}")


def _display_bin(params: Params) -> int | None:
    """The requested binning, None for the automatic one."""
    raw = (params.get("bin") or "").strip()
    if not raw or raw == "auto":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ViewerError(400, f"bad bin {raw!r}") from exc
    if not 1 <= value <= 256:
        raise ViewerError(400, "bin must be 1–256")
    return value


# ------------------------------------------------------------------ meta

def _electron_factor(plane: fits_inspect.Plane, bunit: str, band: str | None) -> float | None:
    """Electrons over the stack per ADU/s of an archive image of a Euclid band, None for any other image."""
    if unit_name(bunit, "arb") != "ADU/s" or band not in BAND_NAMES:
        return None
    header = plane.header if "MAGZERO" in plane.header or plane.primary is None else plane.primary
    return electrons_per_adu_s(header, band)


@lru_cache(maxsize=64)
def _bright_end(path: str, mtime_ns: int, size: int, hdu: int, bunit: str, band: str | None) -> float | None:
    """The bright end (e⁻) of the first plane of an HDU, None when it is not in electrons or is all NaN."""
    try:
        plane = fits_inspect.read_plane(path, hdu, 0)
    except fits_inspect.InspectError:
        return None
    factor = 1.0 if unit_name(bunit, "arb") == "e-" else _electron_factor(plane, bunit, band)
    values = plane.data[np.isfinite(plane.data)]
    if factor is None or not values.size:
        return None
    return float(np.percentile(values, _WHITE_PERCENTILE)) * factor


def _tiers(file: _File, selected_key: str) -> list[dict[str, Any]]:
    tiers: list[dict[str, Any]] = []
    for position, image in enumerate(file.images):
        hidden = position >= _SHOWN_TIERS and image.key != selected_key
        tiers.append({"key": image.key, "label": image.label, "unit": unit_name(image.bunit, "arb"),
                      **({"hidden": True} if hidden else {})})
    tiers += [{"key": group.key, "label": group.label, "unit": unit_name(group.bunit, "arb")}
              for group in file.groups]
    return tiers


def _objects(file: _File, selected: _ImageHdu | _BandGroup, params: Params) -> list[dict[str, Any]]:
    """The planes of the selected HDU with the tiers that have such a plane; a color image is one object."""
    wcs = selected.row.get("wcs")
    position = {"ra": float(wcs["ra"]), "dec": float(wcs["dec"])} if wcs else {}
    if isinstance(selected, _BandGroup):
        return [{"id": "p0", "label": "4-band colour", **position}]
    if selected.is_color(params):
        return [{"id": "p0", "label": f"{selected.row['name']} · bands", **position}]
    shape = tuple(selected.row["shape"])
    return [{
        "id": f"p{plane}",
        "label": fits_inspect.plane_label(shape, plane, selected.row.get("bands")),
        "tiers": [tier.key for tier in (*file.images, *file.groups) if tier.serves(plane, params)],
        **position,
    } for plane in range(min(selected.planes, fits_inspect.MAX_PLANES))]


def _meta(params: Params) -> dict[str, Any]:
    file = _open_file(params)
    _display_bin(params)
    selected = _selected(file, params)
    objects = _objects(file, selected, params)
    stacked = isinstance(selected, _BandGroup) or selected.is_color(params)
    meta: dict[str, Any] = {
        "count": len(objects),
        "tiers": _tiers(file, selected.key),
        "default_tier": selected.key,
        "band_names": list(BAND_NAMES),
        "objects": objects,
        "source": safe_relpath(file.path),
        "empty_label": "No image planes in this HDU.",
        "fits": {
            "path": safe_relpath(file.path),
            "hdu": selected.key,
            "planes": len(objects),
            "planes_truncated": isinstance(selected, _ImageHdu) and selected.planes > len(objects),
            "stacked": stacked,
        },
    }
    if params.get("render") == "log":
        return meta | {"render_mode": "log"}
    # A bright file gets its own white, the same for all its tiers, so that a galaxy core keeps its structure.
    white = _bright_end(file.path, file.mtime_ns, file.size,
                        selected.index, selected.bunit, selected.first_band)
    if white is not None and white > _WHITE_KNEES * ASINH_KNEE_E:
        meta["default_asinh"] = white / _WHITE_KNEES
    return meta


# ------------------------------------------------------------------ cubes

@dataclass(frozen=True)
class _Shown:
    """The planes of one tile of the viewer, one per channel."""

    planes: list[fits_inspect.Plane]
    bands: list[str]
    label: str
    bunit: str


def _read_plane(file: _File, hdu: int, plane: int, bin_factor: int | None) -> fits_inspect.Plane:
    try:
        return fits_inspect.read_plane(file.path, hdu, plane, bin=bin_factor)
    except fits_inspect.InspectError as exc:
        raise ViewerError(exc.code, str(exc)) from exc


def _image_planes(file: _File, image: _ImageHdu, index: int, params: Params) -> _Shown:
    bin_factor = _display_bin(params)
    name, bands = image.row["name"], image.row.get("bands")
    if image.is_color(params):
        planes = [_read_plane(file, image.index, plane, bin_factor) for plane in range(image.planes)]
        return _Shown(planes, list(image.row["bands"]), f"{name} · bands", image.bunit)
    plane = 0 if image.planes == 1 else index
    if plane >= image.planes:
        raise ViewerError(404, f"HDU {image.index} has no plane {plane}")
    served = _read_plane(file, image.index, plane, bin_factor)
    plane_name = fits_inspect.plane_label(served.shape, plane, bands)
    band = image.first_band or (bands[plane] if bands and len(served.shape) == 3 else None)
    channel = _NOT_IN_CHANNEL.sub("_", str(band or name or ""))[:32].strip("_") or "data"
    label = name if plane_name == "image" else f"{name} · {plane_name}"
    return _Shown([served], [channel], label, image.bunit)


def _shown(file: _File, tier: str, index: int, params: Params) -> _Shown:
    if tier.startswith("b:"):
        group = file.group(tier)
        if group is None:
            raise ViewerError(404, f"no band group {tier!r}")
        planes = [_read_plane(file, hdu, 0, _display_bin(params)) for hdu in group.row["hdus"]]
        return _Shown(planes, list(group.row["bands"]), group.label, group.bunit)
    if not tier.startswith("h"):
        raise ViewerError(400, f"bad tier {tier!r}")
    try:
        hdu = int(tier[1:])
    except ValueError as exc:
        raise ViewerError(400, f"bad tier {tier!r}") from exc
    image = file.image(hdu)
    if image is None:
        raise ViewerError(404, f"HDU {hdu} is not a viewable image")
    return _image_planes(file, image, index, params)


def _grid(plane: fits_inspect.Plane) -> tuple[dict[str, Any] | None, float]:
    """``(WCS keywords, pixel scale in arcsec)`` of a plane as it is served, after its binning."""
    wcs, _constructed = fits_inspect.celestial_wcs(plane.header, plane.full_shape, plane.primary)
    keywords = celestial_wcs_keywords(fits_inspect.binned_wcs(wcs, plane.bin, plane.offset))
    if wcs is not None:
        scale = math.sqrt(abs(float(np.linalg.det(np.asarray(wcs.pixel_scale_matrix, np.float64))))) * 3600.0
    else:
        scale = finite(plane.header.get("PIXSCALE", plane.header.get("PXSCALE"))) or 0.0
    if not (math.isfinite(scale) and scale > 0):
        # The viewer needs a scale: that of VIS is assumed, and the Files page says so.
        scale = LR_PIXEL_SCALE
    return keywords, scale * plane.bin


def _cube(index: int, tier: str, params: Params) -> Served:
    file = _open_file(params)
    _display_bin(params)
    tier = tier or _selected(file, params).key
    if index < 0:
        raise ViewerError(404, "index out of range")
    shown = _shown(file, tier, index, params)
    first = shown.planes[0]
    factors = [_electron_factor(plane, shown.bunit, band)
               for plane, band in zip(shown.planes, shown.bands, strict=True)]
    in_electrons = [plane.data * np.float32(factor)
                    for plane, factor in zip(shown.planes, factors, strict=True) if factor is not None]
    label, unit = shown.label, unit_name(shown.bunit, "arb")
    if tier.startswith("b:") and len(in_electrons) == len(shown.planes):
        # The bands of an archive image have their own zeropoints: the colors are physical only in electrons.
        cube = np.stack(in_electrons, axis=-1)
        label, unit = f"{label} · e- via MAGZERO", "e-"
    else:
        cube = np.stack([plane.data for plane in shown.planes], axis=-1)
    if first.bin > 1:
        label += f" · binned x{first.bin}"
    keywords, pixel_scale = _grid(first)
    info: dict[str, Any] = {
        # The label travels in an HTTP header, which is Latin-1.
        "label": label.encode("latin-1", "replace").decode("latin-1"),
        "asinh": ASINH_KNEE_E,
        "pixscale": pixel_scale,
        "unit": unit,
        "wcs": keywords,
        "bands": tuple(shown.bands),
    }
    if len(factors) == 1 and factors[0] is not None:
        # Shown like its electrons; the served values stay in ADU/s.
        info["display_scale"] = factors[0]
    elif unit != "e-":
        info["display_scale"] = robust_display_scale(cube)
    return cube, info


COLLECTION = Collection("fits", _meta, _cube)

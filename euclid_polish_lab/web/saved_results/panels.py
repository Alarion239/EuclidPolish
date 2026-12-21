"""One tier of a saved result as an image.

There is one stretch for all results: the same number of electrons always gives the same brightness, so panels
can be compared by eye. A stretch by percentiles would not allow that.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage

from euclid_polish_lab.web.saved_results.bundles import (
    ViewerResultError,
    get_result,
    read_cube,
    recorded_shape,
    result_file,
)
from euclid_polish_lab.web.saved_results.recipes import (
    DISPLAY_MODES,
    SINGLE_BANDS,
    supported_recipes,
    thumbnail_recipe,
)

ASINH_KNEE_E = 100.0
ASINH_WHITE_E = 30.0 * ASINH_KNEE_E
MIN_THUMB_SIDE = 8
MAX_THUMB_SIDE = 2048


# ------------------------------------------------------------------ the stretch

def _absolute_asinh(values: np.ndarray, *, display_scale: float = 1.0) -> np.ndarray:
    """Brightness from 0 to 1: linear below the knee, logarithmic above it, 1 from the white on."""
    electrons = np.nan_to_num(np.asarray(values, dtype=np.float64) * display_scale,
                              nan=0.0, posinf=ASINH_WHITE_E, neginf=0.0)
    brightness = np.arcsinh(np.clip(electrons, 0.0, None) / ASINH_KNEE_E)
    return np.clip(brightness / math.asinh(ASINH_WHITE_E / ASINH_KNEE_E), 0.0, 1.0).astype(np.float32)


def _vis_h_color(vis: np.ndarray, h_band: np.ndarray) -> np.ndarray:
    """VIS in cyan-blue and H_E in amber-red, from their brightnesses."""
    red = h_band + 0.08 * vis
    green = 0.54 * (vis + h_band)
    blue = vis + 0.08 * h_band
    rgb = np.stack((red, green, blue), axis=-1)
    return np.power(np.clip(rgb, 0.0, 1.0), 0.92).astype(np.float32)


def _stretched_rgb(rgb: np.ndarray) -> np.ndarray:
    """A color image with the stretch applied to its mean, so that its colors stay."""
    intensity = np.mean(rgb, axis=-1)
    brightness = _absolute_asinh(intensity)
    gain = np.divide(brightness, intensity, out=np.zeros_like(brightness), where=intensity > 1.0e-30)
    return rgb * gain[..., None]


def _resampled(values: np.ndarray, side_pixels: int | None) -> np.ndarray:
    """One raw band at the size of the output, before the stretch and before any color image is made of it."""
    plane = np.asarray(values, dtype=np.float32)
    if side_pixels is None or plane.shape == (side_pixels, side_pixels):
        return plane
    if side_pixels < 1:
        raise ViewerResultError(413, "grid cells are too small to render")
    resized = PILImage.fromarray(plane).resize((side_pixels, side_pixels), PILImage.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float32)


def _rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_modes(manifest: Mapping[str, Any], logical: str, modes: Sequence[str], *,
                 target_side_pixels: int | None = None) -> dict[str, np.ndarray]:
    """One tier in several modes, as 8-bit RGB images. The file is read once for all of them."""
    if not modes or any(mode not in DISPLAY_MODES for mode in modes):
        raise ViewerResultError(400, "mode must be VIS, Y_E, J_E, H_E, VIS_H, or native")
    path, entry = result_file(manifest, logical)
    cube = read_cube(path, entry)
    bands = [str(band) for band in entry.get("bands", [])]
    recorded_scale = entry.get("display_scale")
    display_scale = (float(recorded_scale)
                     if isinstance(recorded_scale, (int, float)) and recorded_scale > 0.0 else 1.0)

    @cache
    def brightness(channel: int) -> np.ndarray:
        plane = _resampled(cube[..., channel], target_side_pixels)
        return _absolute_asinh(plane, display_scale=display_scale)

    def gray(channel: int) -> np.ndarray:
        return np.repeat(brightness(channel)[..., None], 3, axis=-1)

    def image(mode: str) -> np.ndarray:
        if mode in SINGLE_BANDS:
            if mode not in bands:
                raise ViewerResultError(404, f"saved tier has no {mode} band")
            return gray(bands.index(mode))
        if mode == "VIS_H":
            if "VIS" not in bands or "H_E" not in bands:
                raise ViewerResultError(404, "saved tier has no VIS-H_E band pair")
            return _vis_h_color(brightness(bands.index("VIS")), brightness(bands.index("H_E")))
        if cube.shape[-1] == 1:
            return gray(0)
        if entry.get("direct_rgb") and cube.shape[-1] >= 3:
            rgb = np.stack([_resampled(cube[..., channel], target_side_pixels)
                            for channel in range(3)], axis=-1)
            return _stretched_rgb(np.clip(np.nan_to_num(rgb * display_scale), 0.0, None))
        raise ViewerResultError(400, "native mode requires one band or a direct-RGB cube")

    return {mode: _rgb_uint8(image(mode)) for mode in dict.fromkeys(modes)}


# ------------------------------------------------------------------ the address of a panel

@dataclass(frozen=True)
class PanelRequest:
    """A panel to draw. ``size`` is the side of a thumbnail in pixels, None for the size of the crop."""

    manifest: Mapping[str, Any]
    logical: str
    mode: str
    size: int | None
    etag: str


def _thumbnail_size(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        size = int(str(value).strip())
    except ValueError as exc:
        raise ViewerResultError(400, "size must be an integer") from exc
    if not MIN_THUMB_SIDE <= size <= MAX_THUMB_SIDE:
        raise ViewerResultError(400, f"size must be from {MIN_THUMB_SIDE} to {MAX_THUMB_SIDE} pixels")
    return size


def panel_request(result_id: str, tier: str = "", mode: str = "", size: object = None) -> PanelRequest:
    """Check a request for a panel. Without a tier and a mode it is the thumbnail of the result.

    The ETag names the content, because the id of a result is a hash of its files. Its last part is the
    version of the rendering: a change of how panels look needs a new one.
    """
    manifest = get_result(result_id)
    logical, mode = tier.strip().lower(), mode.strip()
    if not logical and not mode:
        recipe = thumbnail_recipe(supported_recipes(manifest))
        if recipe is None:
            raise ViewerResultError(404, "saved result has no renderable panel")
        logical, mode = recipe.rsplit(":", 1)
    side = _thumbnail_size(size)
    identity = str(manifest.get("identity_sha256") or manifest["id"])[:24]
    return PanelRequest(manifest, logical, mode, side, etag=f"{identity}-{logical}-{mode}-{side or 0}-r1")


def render_panel_png(request: PanelRequest) -> bytes:
    """A panel as PNG. A size above that of the crop has no effect: the browser enlarges panels itself."""
    target = None
    if request.size is not None:
        _path, entry = result_file(request.manifest, request.logical)
        height, width, _channels = recorded_shape(entry)
        target = request.size if request.size < min(height, width) else None
    images = render_modes(request.manifest, request.logical, [request.mode], target_side_pixels=target)
    output = BytesIO()
    PILImage.fromarray(images[request.mode]).save(output, format="PNG")
    return output.getvalue()


def result_fits(result_id: str, logical: str) -> tuple[Path, str]:
    """``(FITS file, name for the download)`` of one saved tier."""
    manifest = get_result(result_id)
    logical = logical.strip().lower()
    path, _entry = result_file(manifest, logical)
    return path, f"{manifest['id']}_{logical}.fits"

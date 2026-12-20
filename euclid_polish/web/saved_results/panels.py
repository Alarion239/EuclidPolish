"""One tier of a saved result as an image."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage

from euclid_polish.web.saved_results.bundles import (
    ViewerResultError,
    get_result,
    read_cube,
    recorded_shape,
    result_file,
)
from euclid_polish.web.saved_results.recipes import (
    DISPLAY_MODES,
    SINGLE_BANDS,
    supported_recipes,
    thumbnail_recipe,
)

# The publication renderer intentionally has one absolute transfer.  Unlike a
# percentile stretch, the same number of input electrons always maps to the
# same output intensity across tiers and saved results.
ASINH_KNEE_E = 100.0
ASINH_WHITE_E = 30.0 * ASINH_KNEE_E
#: Thumbnail sides accepted by ``panel.png?size=`` (never upsampled).
MIN_THUMB_SIDE = 8
MAX_THUMB_SIDE = 2048


def _absolute_asinh(values: np.ndarray, *, display_scale: float = 1.0) -> np.ndarray:
    clean = np.nan_to_num(
        np.asarray(values, dtype=np.float64) * display_scale,
        nan=0.0,
        posinf=ASINH_WHITE_E,
        neginf=0.0,
    )
    norm = math.asinh(ASINH_WHITE_E / ASINH_KNEE_E)
    return np.clip(
        np.arcsinh(np.clip(clean, 0.0, None) / ASINH_KNEE_E) / norm,
        0.0,
        1.0,
    ).astype(np.float32)



def _vis_h_false_colour(vis: np.ndarray, h_band: np.ndarray) -> np.ndarray:
    """Map absolute-transfer VIS to cyan-blue and H_E to amber-red."""
    red = h_band + 0.08 * vis
    green = 0.54 * (vis + h_band)
    blue = vis + 0.08 * h_band
    rgb = np.stack((red, green, blue), axis=-1)
    return np.power(np.clip(rgb, 0.0, 1.0), 0.92).astype(np.float32)



def _resample_plane(values: np.ndarray, target_side_pixels: int | None) -> np.ndarray:
    """Resample one raw plane before any RGB/display allocation."""
    plane = np.asarray(values, dtype=np.float32)
    if target_side_pixels is None or plane.shape == (target_side_pixels, target_side_pixels):
        return plane
    if target_side_pixels < 1:
        raise ViewerResultError(413, "grid cells are too small to render")
    image = PILImage.fromarray(plane)
    resized = image.resize(
        (target_side_pixels, target_side_pixels),
        resample=PILImage.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.float32)



def _rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)



def render_modes(
    manifest: Mapping[str, Any],
    logical: str,
    modes: Sequence[str],
    *,
    target_side_pixels: int | None = None,
) -> dict[str, np.ndarray]:
    """Render several modes from one FITS read, returning compact RGB uint8."""
    requested = list(dict.fromkeys(modes))
    if not requested or any(mode not in DISPLAY_MODES for mode in requested):
        raise ViewerResultError(400, "mode must be VIS, Y_E, J_E, H_E, VIS_H, or native")
    path, entry = result_file(manifest, logical)
    cube = read_cube(path, entry)
    bands = [str(item) for item in entry.get("bands", [])]
    display_scale_raw = entry.get("display_scale")
    display_scale = (
        float(display_scale_raw)
        if isinstance(display_scale_raw, (int, float)) and float(display_scale_raw) > 0.0
        else 1.0
    )
    plane_cache: dict[int, np.ndarray] = {}

    def plane(index: int) -> np.ndarray:
        if index not in plane_cache:
            plane_cache[index] = _resample_plane(cube[..., index], target_side_pixels)
        return plane_cache[index]

    rendered: dict[str, np.ndarray] = {}
    for mode in requested:
        if mode in SINGLE_BANDS:
            if mode not in bands:
                raise ViewerResultError(404, f"saved tier has no {mode} band")
            gray = _absolute_asinh(
                plane(bands.index(mode)), display_scale=display_scale,
            )
            rendered[mode] = _rgb_uint8(np.repeat(gray[..., None], 3, axis=-1))
            continue
        if mode == "VIS_H":
            if "VIS" not in bands or "H_E" not in bands:
                raise ViewerResultError(404, "saved tier has no VIS-H_E band pair")
            vis = _absolute_asinh(
                plane(bands.index("VIS")), display_scale=display_scale,
            )
            h_band = _absolute_asinh(
                plane(bands.index("H_E")), display_scale=display_scale,
            )
            rendered[mode] = _rgb_uint8(_vis_h_false_colour(vis, h_band))
            continue
        if cube.shape[-1] == 1:
            gray = _absolute_asinh(plane(0), display_scale=display_scale)
            rendered[mode] = _rgb_uint8(np.repeat(gray[..., None], 3, axis=-1))
            continue
        if bool(entry.get("direct_rgb")) and cube.shape[-1] >= 3:
            rgb = np.stack([plane(index) for index in range(3)], axis=-1)
            rgb = np.clip(np.nan_to_num(rgb * display_scale), 0.0, None)
            intensity = np.mean(rgb, axis=-1)
            luminance = _absolute_asinh(intensity)
            rescale = np.divide(
                luminance,
                intensity,
                out=np.zeros_like(luminance),
                where=intensity > 1.0e-30,
            )
            rendered[mode] = _rgb_uint8(rgb * rescale[..., None])
            continue
        raise ViewerResultError(400, "native mode requires one band or a direct-RGB cube")
    return rendered



@dataclass(frozen=True)
class PanelRequest:
    """One resolved ``panel.png`` request (validated before any render)."""

    manifest: Mapping[str, Any]
    logical: str
    mode: str
    size: int | None
    etag: str



def panel_request(result_id: str, tier: str = "", mode: str = "",
                  size: Any = None) -> PanelRequest:
    """Validate a panel request. Empty ``tier``/``mode`` = the result's
    thumbnail recipe; ``size`` = the thumbnail side (px, never upsampled).
    The ETag is content-addressed (the id hashes the saved FITS)."""
    manifest = get_result(result_id)
    logical, clean_mode = tier.strip().lower(), mode.strip()
    if not logical and not clean_mode:
        recipe = thumbnail_recipe([item["key"] for item in supported_recipes(manifest)])
        if recipe is None:
            raise ViewerResultError(404, "saved result has no renderable panel")
        logical, clean_mode = recipe.split(":", 1)
    side: int | None = None
    if size not in (None, ""):
        try:
            side = int(str(size).strip())
        except ValueError as exc:
            raise ViewerResultError(400, "size must be an integer") from exc
        if not MIN_THUMB_SIDE <= side <= MAX_THUMB_SIDE:
            raise ViewerResultError(
                400, f"size must be from {MIN_THUMB_SIDE} to {MAX_THUMB_SIDE} pixels")
    identity = str(manifest.get("identity_sha256") or manifest["id"])[:24]
    etag = f"{identity}-{logical}-{clean_mode}-{side or 0}-r1"
    return PanelRequest(manifest, logical, clean_mode, side, etag)



def render_panel_png(request: PanelRequest) -> bytes:
    """PNG of one saved panel; a ``size`` smaller than the crop downsamples
    it (LANCZOS on the raw plane, before the transfer), a larger one does not
    upsample (the browser scales it, pixelated)."""
    target = None
    if request.size is not None:
        _path, entry = result_file(request.manifest, request.logical)
        height, width, _channels = recorded_shape(entry)
        if request.size < min(height, width):
            target = request.size
    rgb = render_modes(
        request.manifest, request.logical, [request.mode], target_side_pixels=target,
    )[request.mode]
    output = BytesIO()
    PILImage.fromarray(rgb, mode="RGB").save(output, format="PNG")
    return output.getvalue()



def result_fits(result_id: str, logical: str) -> tuple[Path, str]:
    """``(verified FITS path, download name)`` of one saved tier."""
    manifest = get_result(result_id)
    path, _entry = result_file(manifest, logical.strip().lower())
    return path, f"{manifest['id']}_{logical.strip().lower()}.fits"


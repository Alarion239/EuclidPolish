"""An A4 sheet of saved results: one column per result, one row per recipe."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from euclid_polish.web.saved_results.bundles import ViewerResultError, get_result, recorded_shape
from euclid_polish.web.saved_results.grid_geometry import (
    A4_HEIGHT_MM,
    A4_WIDTH_MM,
    DEFAULT_GRID_DPI,
    MAX_GRID_DPI,
    MAX_GRID_RESULTS,
    MAX_GRID_ROWS,
    MIN_GRID_DPI,
    GridGeometry,
    fit_label,
    grid_geometry,
    text_size_mm,
)
from euclid_polish.web.saved_results.panels import render_modes
from euclid_polish.web.saved_results.recipes import (
    default_grid_recipes,
    parse_recipe,
    recipe_label,
    supported_recipes,
)
from euclid_polish.web.saved_results.summary import list_results, result_summary

GRID_TITLE_COLOR = "#111111"
#: A cell whose result lacks the row's recipe (``missing=blank``).
GRID_MISSING_RGB = (226, 226, 226)
GRID_MISSING_TEXT = "Not available"
GRID_MISSING_TEXT_COLOR = "#606060"
GRID_MISSING_MODES = ("refuse", "blank")
MAX_GRID_OUTPUT_PIXELS = 36_000_000
MAX_GRID_SOURCE_BYTES = 512 * 1024 * 1024
MAX_GRID_RENDER_BYTES = 384 * 1024 * 1024
_GRID_CANVAS_BYTES_PER_PIXEL = 8


def _grid_geometry_for(
    manifests: Sequence[Mapping[str, Any]],
    recipes: Sequence[tuple[str, str]],
    dpi: int,
) -> GridGeometry:
    """The geometry :func:`render_grid` draws these results and recipes with."""
    return grid_geometry(
        len(recipes), len(manifests), dpi,
        row_labels=[recipe_label(logical, mode) for logical, mode in recipes],
        column_labels=[str(result_summary(manifest)["label"]) for manifest in manifests],
    )



def _grid_request_budget(
    manifests: Sequence[Mapping[str, Any]],
    recipes: Sequence[tuple[str, str]],
    geometry: GridGeometry,
    available: Sequence[set[tuple[str, str]]] | None = None,
) -> dict[str, int]:
    """Validate page, source-I/O, and peak working-memory pixel budgets.

    ``available`` (per result) limits the cells to the recipes each result
    supports (``missing=blank``: the rest are drawn as blank cells)."""
    page_pixels = geometry.page_width_pixels * geometry.page_height_pixels
    if page_pixels > MAX_GRID_OUTPUT_PIXELS:
        raise ViewerResultError(413, "requested A4 raster exceeds the output-pixel budget")

    unique_sources: dict[tuple[str, str], tuple[int, int, int]] = {}
    unique_panels: set[tuple[str, str, str]] = set()
    for index, manifest in enumerate(manifests):
        result_id = str(manifest.get("id") or "")
        files = manifest.get("files", {})
        if not isinstance(files, Mapping):
            raise ViewerResultError(415, "saved result file metadata is invalid")
        for logical, mode in recipes:
            if available is not None and (logical, mode) not in available[index]:
                continue
            entry = files.get(logical)
            if not isinstance(entry, Mapping):
                raise ViewerResultError(404, f"saved result has no {logical} tier")
            unique_sources[(result_id, logical)] = recorded_shape(entry)
            unique_panels.add((result_id, logical, mode))

    source_bytes = sum(
        height * width * channels * np.dtype(np.float32).itemsize
        for height, width, channels in unique_sources.values()
    )
    if source_bytes > MAX_GRID_SOURCE_BYTES:
        raise ViewerResultError(413, "grid source FITS exceed the request I/O budget")

    largest_source_plane_bytes = max(
        height * width * np.dtype(np.float32).itemsize
        for height, width, _channels in unique_sources.values()
    )
    panel_cache_bytes = (
        len(unique_panels) * geometry.cell_side_pixels**2 * 3 * np.dtype(np.uint8).itemsize
    )
    canvas_working_bytes = page_pixels * _GRID_CANVAS_BYTES_PER_PIXEL
    # One source plane is converted from the read-only FITS memmap at a time.
    # Forty bytes/output pixel covers the largest transient path: two stretched
    # float planes, a float RGB composite, and transfer/resize temporaries.
    panel_working_bytes = geometry.cell_side_pixels**2 * 40
    estimated_peak_bytes = (
        canvas_working_bytes
        + panel_cache_bytes
        + largest_source_plane_bytes
        + panel_working_bytes
    )
    if estimated_peak_bytes > MAX_GRID_RENDER_BYTES:
        raise ViewerResultError(413, "grid exceeds the server render-memory budget")
    return {
        "page_pixels": page_pixels,
        "source_bytes": source_bytes,
        "panel_cache_bytes": panel_cache_bytes,
        "estimated_peak_bytes": estimated_peak_bytes,
    }



def _grid_panel_cache(
    manifests: Sequence[Mapping[str, Any]],
    recipes: Sequence[tuple[str, str]],
    target_side_pixels: int,
    available: Sequence[set[tuple[str, str]]] | None = None,
) -> dict[tuple[str, str, str], np.ndarray]:
    """Render every unique panel once at exactly its output-cell resolution
    (only the recipes a result supports when ``available`` is given)."""
    manifests_by_id = {str(manifest["id"]): manifest for manifest in manifests}
    modes_by_source: OrderedDict[tuple[str, str], list[str]] = OrderedDict()
    for index, manifest in enumerate(manifests):
        result_id = str(manifest["id"])
        for logical, mode in recipes:
            if available is not None and (logical, mode) not in available[index]:
                continue
            key = (result_id, logical)
            modes = modes_by_source.setdefault(key, [])
            if mode not in modes:
                modes.append(mode)

    cache: dict[tuple[str, str, str], np.ndarray] = {}
    for (result_id, logical), modes in modes_by_source.items():
        rendered = render_modes(
            manifests_by_id[result_id],
            logical,
            modes,
            target_side_pixels=target_side_pixels,
        )
        for mode, rgb in rendered.items():
            cache[(result_id, logical, mode)] = rgb
    return cache



def render_grid(
    result_ids: Sequence[str],
    rows: Sequence[str],
    output_format: str,
    dpi: Any = DEFAULT_GRID_DPI,
    missing: str = "refuse",
) -> bytes:
    """Render results as columns and tier/mode recipes as rows.

    ``missing="refuse"`` (default) requires every recipe for every result;
    ``missing="blank"`` draws every available cell and a grey "Not
    available" cell where a result lacks the row's recipe."""
    if output_format not in {"png", "pdf"}:
        raise ViewerResultError(400, "grid format must be png or pdf")
    if missing not in GRID_MISSING_MODES:
        raise ViewerResultError(400, "grid missing must be refuse or blank")
    if isinstance(dpi, bool):
        raise ViewerResultError(400, "grid dpi must be an integer")
    try:
        render_dpi = int(dpi)
    except (TypeError, ValueError) as exc:
        raise ViewerResultError(400, "grid dpi must be an integer") from exc
    if str(dpi).strip() != str(render_dpi) or not MIN_GRID_DPI <= render_dpi <= MAX_GRID_DPI:
        raise ViewerResultError(
            400,
            f"grid dpi must be an integer from {MIN_GRID_DPI} to {MAX_GRID_DPI}",
        )
    ids = list(result_ids)
    if not ids:
        ids = [item["id"] for item in list_results()["results"]]
    if not ids:
        raise ViewerResultError(404, "no saved viewer results are available")
    if len(ids) > MAX_GRID_RESULTS:
        raise ViewerResultError(413, f"a grid supports at most {MAX_GRID_RESULTS} results")
    manifests = [get_result(result_id) for result_id in ids]

    recipes = [parse_recipe(row) for row in rows] if rows else default_grid_recipes(manifests)
    if not recipes:
        raise ViewerResultError(400, "no supported grid recipes are available")
    if len(recipes) > MAX_GRID_ROWS:
        raise ViewerResultError(413, f"a grid supports at most {MAX_GRID_ROWS} rows")
    supported_by_result = [
        {(recipe["tier"], recipe["mode"]) for recipe in supported_recipes(manifest)}
        for manifest in manifests
    ]
    available: list[set[tuple[str, str]]] | None = None
    if missing == "refuse":
        supported_intersection = set.intersection(*supported_by_result)
        if any(recipe not in supported_intersection for recipe in recipes):
            raise ViewerResultError(400, "every grid recipe must be available for every result")
    else:
        available = [{recipe for recipe in recipes if recipe in supported}
                     for supported in supported_by_result]
        if not any(available):
            raise ViewerResultError(400, "no grid cell is available for these results and rows")

    geometry = _grid_geometry_for(manifests, recipes, render_dpi)
    _grid_request_budget(manifests, recipes, geometry, available)
    panel_cache = _grid_panel_cache(manifests, recipes, geometry.cell_side_pixels, available)

    nrows = len(recipes)
    font_pt = geometry.title_font_pt
    figure = Figure(figsize=(A4_WIDTH_MM / 25.4, A4_HEIGHT_MM / 25.4), facecolor="white")
    FigureCanvasAgg(figure)

    for row_index, (logical, mode) in enumerate(recipes):
        for col_index, manifest in enumerate(manifests):
            left, bottom, width, height = geometry.panel_bounds_mm(row_index, col_index)
            axis = figure.add_axes([
                left / A4_WIDTH_MM,
                bottom / A4_HEIGHT_MM,
                width / A4_WIDTH_MM,
                height / A4_HEIGHT_MM,
            ])
            axis.set_axis_off()
            rgb = panel_cache.get((str(manifest["id"]), logical, mode))
            if rgb is not None:
                axis.imshow(rgb, origin="upper", interpolation="nearest", aspect="equal")
                continue
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, 1.0)
            axis.add_patch(Rectangle(
                (0.0, 0.0), 1.0, 1.0, transform=axis.transAxes, edgecolor="none",
                facecolor=tuple(channel / 255.0 for channel in GRID_MISSING_RGB)))
            text_width = text_size_mm(GRID_MISSING_TEXT, font_pt)[0]
            axis.text(0.5, 0.5, GRID_MISSING_TEXT, transform=axis.transAxes, ha="center", va="center",
                      fontsize=font_pt * min(1.0, 0.85 * geometry.cell_side_mm / max(text_width, 1e-6)),
                      color=GRID_MISSING_TEXT_COLOR)

    grid_top_mm = (
        geometry.grid_bottom_mm
        + nrows * geometry.cell_side_mm
        + (nrows - 1) * geometry.gap_mm
    )
    for index, manifest in enumerate(manifests):
        label = fit_label(str(result_summary(manifest)["label"]), font_pt, geometry.cell_side_mm)
        figure.text(
            (
                geometry.grid_left_mm
                + index * (geometry.cell_side_mm + geometry.gap_mm)
                + geometry.cell_side_mm / 2.0
            ) / A4_WIDTH_MM,
            (grid_top_mm + geometry.column_title_track_mm / 2.0) / A4_HEIGHT_MM,
            label,
            ha="center",
            va="center",
            fontsize=font_pt,
            color=GRID_TITLE_COLOR,
        )
    table_left_mm = geometry.grid_left_mm - geometry.row_title_track_mm
    for index, (logical, mode) in enumerate(recipes):
        _left, bottom, _width, height = geometry.panel_bounds_mm(index, 0)
        label = recipe_label(logical, mode)
        y = (bottom + height / 2.0) / A4_HEIGHT_MM
        if geometry.row_labels_horizontal:
            figure.text(geometry.row_title_right_mm / A4_WIDTH_MM, y, label,
                        ha="right", va="center", fontsize=font_pt, color=GRID_TITLE_COLOR)
        else:
            figure.text((table_left_mm + geometry.row_title_track_mm / 2.0) / A4_WIDTH_MM, y,
                        fit_label(label, font_pt, geometry.cell_side_mm),
                        ha="center", va="center", rotation=90, fontsize=font_pt, color=GRID_TITLE_COLOR)

    output = BytesIO()
    figure.savefig(
        output,
        format=output_format,
        dpi=render_dpi,
        facecolor="white",
        edgecolor="none",
    )
    body = output.getvalue()
    figure.clear()
    panel_cache.clear()
    return body


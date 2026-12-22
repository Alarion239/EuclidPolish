"""An A4 sheet of saved results: one column per result, one row per recipe (a tier in one mode)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from euclid_polish_lab.web.saved_results.bundles import (
    ViewerResultError,
    file_tier,
    get_result,
    recorded_shape,
)
from euclid_polish_lab.web.saved_results.grid_geometry import (
    A4_HEIGHT_MM,
    A4_WIDTH_MM,
    COLUMN_TITLE_TRACK_MM,
    DEFAULT_GRID_DPI,
    GRID_GAP_MM,
    MAX_GRID_DPI,
    MAX_GRID_RESULTS,
    MAX_GRID_ROWS,
    MIN_GRID_DPI,
    GridGeometry,
    fit_label,
    grid_geometry,
    text_width_mm,
    to_inches,
)
from euclid_polish_lab.web.saved_results.panels import render_modes
from euclid_polish_lab.web.saved_results.recipes import (
    default_grid_recipes,
    parse_recipe,
    recipe_label,
    sr_row_model,
    supported_recipes,
)
from euclid_polish_lab.web.saved_results.summary import list_results, result_label

GRID_TITLE_COLOR = "#111111"
#: A cell whose result does not have the recipe of the row (``missing=blank``).
GRID_MISSING_RGB = (226, 226, 226)
GRID_MISSING_TEXT = "Not available"
GRID_MISSING_TEXT_COLOR = "#606060"

MAX_GRID_OUTPUT_PIXELS = 36_000_000
MAX_GRID_SOURCE_BYTES = 512 * 1024 * 1024
MAX_GRID_RENDER_BYTES = 384 * 1024 * 1024
_FLOAT_BYTES = 4
_CANVAS_BYTES_PER_PIXEL = 8
#: Two stretched bands and a color image of floats, with the temporary arrays of their making.
_PANEL_BYTES_PER_PIXEL = 40

#: ``(tier, mode)``
Recipe = tuple[str, str]


# ------------------------------------------------------------------ the request

def _requested_dpi(value: object) -> int:
    text = str(value).strip()
    try:
        dpi = int(text)
    except ValueError as exc:
        raise ViewerResultError(400, "grid dpi must be an integer") from exc
    if text != str(dpi) or not MIN_GRID_DPI <= dpi <= MAX_GRID_DPI:
        raise ViewerResultError(400, f"grid dpi must be an integer from {MIN_GRID_DPI} to {MAX_GRID_DPI}")
    return dpi


def _requested_results(result_ids: Sequence[str]) -> list[dict[str, Any]]:
    """The manifests of the results, of all of them when none is named."""
    identifiers = list(result_ids) or [item["id"] for item in list_results()["results"]]
    if not identifiers:
        raise ViewerResultError(404, "no saved viewer results are available")
    if len(identifiers) > MAX_GRID_RESULTS:
        raise ViewerResultError(413, f"a grid supports at most {MAX_GRID_RESULTS} results")
    return [get_result(identifier) for identifier in identifiers]


def _requested_recipes(rows: Sequence[str], manifests: Sequence[Mapping[str, Any]]) -> list[Recipe]:
    recipes = [parse_recipe(row) for row in rows] if rows else default_grid_recipes(manifests)
    if not recipes:
        raise ViewerResultError(400, "no supported grid recipes are available")
    if len(recipes) > MAX_GRID_ROWS:
        raise ViewerResultError(413, f"a grid supports at most {MAX_GRID_ROWS} rows")
    return recipes


def _available_recipes(manifests: Sequence[Mapping[str, Any]], recipes: Sequence[Recipe],
                       missing: str) -> list[list[Recipe]]:
    """Which recipes each result has. With ``missing="refuse"`` every result must have all of them."""
    available = []
    for manifest in manifests:
        supported = set(supported_recipes(manifest))
        available.append([recipe for recipe in dict.fromkeys(recipes) if recipe in supported])
    if missing == "refuse" and any(len(found) < len(set(recipes)) for found in available):
        raise ViewerResultError(400, "every grid recipe must be available for every result")
    if not any(available):
        raise ViewerResultError(400, "no grid cell is available for these results and rows")
    return available


# ------------------------------------------------------------------ the panels

def _check_budget(manifests: Sequence[Mapping[str, Any]], available: Sequence[Sequence[Recipe]],
                  geometry: GridGeometry) -> None:
    """Refuse a sheet that would read or hold too much at once, before anything is read."""
    page_pixels = geometry.page_width_pixels * geometry.page_height_pixels
    if page_pixels > MAX_GRID_OUTPUT_PIXELS:
        raise ViewerResultError(413, "requested A4 raster exceeds the output-pixel budget")
    shapes = {}
    panels = set()
    for manifest, recipes in zip(manifests, available, strict=True):
        for logical, mode in recipes:
            shapes[manifest["id"], logical] = recorded_shape(manifest["files"][file_tier(manifest, logical)])
            panels.add((manifest["id"], logical, mode))
    source_values = sum(height * width * channels for height, width, channels in shapes.values())
    if source_values * _FLOAT_BYTES > MAX_GRID_SOURCE_BYTES:
        raise ViewerResultError(413, "grid source FITS exceed the request I/O budget")
    # All panels are kept until the page is drawn, but only one band of one file is converted at a time.
    cell_pixels = geometry.cell_side_pixels**2
    peak_bytes = (
        page_pixels * _CANVAS_BYTES_PER_PIXEL
        + len(panels) * cell_pixels * 3
        + max(height * width for height, width, _channels in shapes.values()) * _FLOAT_BYTES
        + cell_pixels * _PANEL_BYTES_PER_PIXEL
    )
    if peak_bytes > MAX_GRID_RENDER_BYTES:
        raise ViewerResultError(413, "grid exceeds the server render-memory budget")


def _render_panels(manifests: Sequence[Mapping[str, Any]], available: Sequence[Sequence[Recipe]],
                   side_pixels: int) -> dict[tuple[str, str, str], np.ndarray]:
    """``{(result, tier, mode): image}`` at the size of a cell; a file is read once for all its modes."""
    panels = {}
    results = {manifest["id"]: (manifest, recipes)
               for manifest, recipes in zip(manifests, available, strict=True)}
    for identifier, (manifest, recipes) in results.items():
        for logical in dict.fromkeys(logical for logical, _mode in recipes):
            modes = [mode for tier, mode in recipes if tier == logical]
            for mode, image in render_modes(manifest, logical, modes, target_side_pixels=side_pixels).items():
                panels[identifier, logical, mode] = image
    return panels


# ------------------------------------------------------------------ the page

def _draw_cell(figure: Figure, geometry: GridGeometry, row: int, column: int,
               image: np.ndarray | None) -> None:
    left, bottom = geometry.cell_corner_mm(row, column)
    side = geometry.cell_side_mm
    axis = figure.add_axes((left / A4_WIDTH_MM, bottom / A4_HEIGHT_MM,
                            side / A4_WIDTH_MM, side / A4_HEIGHT_MM))
    axis.set_axis_off()
    if image is not None:
        axis.imshow(image, origin="upper", interpolation="nearest", aspect="equal")
        return
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, transform=axis.transAxes, edgecolor="none",
                             facecolor=tuple(channel / 255.0 for channel in GRID_MISSING_RGB)))
    font_pt = geometry.title_font_pt
    shrink = min(1.0, 0.85 * side / max(text_width_mm(GRID_MISSING_TEXT, font_pt), 1e-6))
    axis.text(0.5, 0.5, GRID_MISSING_TEXT, transform=axis.transAxes, ha="center", va="center",
              fontsize=font_pt * shrink, color=GRID_MISSING_TEXT_COLOR)


def _draw_column_titles(figure: Figure, geometry: GridGeometry, labels: Sequence[str]) -> None:
    grid_top = A4_HEIGHT_MM - GRID_GAP_MM - COLUMN_TITLE_TRACK_MM
    for column, label in enumerate(labels):
        left, _bottom = geometry.cell_corner_mm(0, column)
        figure.text((left + geometry.cell_side_mm / 2.0) / A4_WIDTH_MM,
                    (grid_top + COLUMN_TITLE_TRACK_MM / 2.0) / A4_HEIGHT_MM,
                    fit_label(label, geometry.title_font_pt, geometry.cell_side_mm),
                    ha="center", va="center", fontsize=geometry.title_font_pt, color=GRID_TITLE_COLOR)


def _draw_row_titles(figure: Figure, geometry: GridGeometry, labels: Sequence[str]) -> None:
    font_pt = geometry.title_font_pt
    for row, label in enumerate(labels):
        _left, bottom = geometry.cell_corner_mm(row, 0)
        y = (bottom + geometry.cell_side_mm / 2.0) / A4_HEIGHT_MM
        if geometry.row_labels_horizontal:
            figure.text((geometry.grid_left_mm - GRID_GAP_MM) / A4_WIDTH_MM, y, label,
                        ha="right", va="center", fontsize=font_pt, color=GRID_TITLE_COLOR)
        else:
            x = geometry.grid_left_mm - geometry.row_title_track_mm / 2.0
            figure.text(x / A4_WIDTH_MM, y, fit_label(label, font_pt, geometry.cell_side_mm),
                        ha="center", va="center", rotation=90, fontsize=font_pt, color=GRID_TITLE_COLOR)


def render_grid(result_ids: Sequence[str], rows: Sequence[str], output_format: str,
                dpi: object = DEFAULT_GRID_DPI, missing: str = "refuse") -> bytes:
    """The sheet as ``png`` or ``pdf``.

    ``missing`` decides about a result that does not have the recipe of some row: ``refuse`` the sheet, or
    draw a ``blank`` gray cell that says so.
    """
    if output_format not in {"png", "pdf"}:
        raise ViewerResultError(400, "grid format must be png or pdf")
    if missing not in {"refuse", "blank"}:
        raise ViewerResultError(400, "grid missing must be refuse or blank")
    page_dpi = _requested_dpi(dpi)
    manifests = _requested_results(result_ids)
    recipes = _requested_recipes(rows, manifests)
    available = _available_recipes(manifests, recipes, missing)
    sr_model = sr_row_model(manifests)
    row_labels = [recipe_label(logical, mode, sr_model) for logical, mode in recipes]
    geometry = grid_geometry(len(recipes), len(manifests), page_dpi, row_labels)
    _check_budget(manifests, available, geometry)
    panels = _render_panels(manifests, available, geometry.cell_side_pixels)

    figure = Figure(figsize=(to_inches(A4_WIDTH_MM), to_inches(A4_HEIGHT_MM)), facecolor="white")
    FigureCanvasAgg(figure)
    for row, (logical, mode) in enumerate(recipes):
        for column, manifest in enumerate(manifests):
            _draw_cell(figure, geometry, row, column, panels.get((manifest["id"], logical, mode)))
    _draw_column_titles(figure, geometry, [result_label(manifest) for manifest in manifests])
    _draw_row_titles(figure, geometry, row_labels)
    output = BytesIO()
    figure.savefig(output, format=output_format, dpi=page_dpi, facecolor="white", edgecolor="none")
    return output.getvalue()

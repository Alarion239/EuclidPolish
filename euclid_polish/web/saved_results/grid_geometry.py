"""Where the cells and titles of an A4 sheet of saved results go."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

from euclid_polish.web.saved_results.bundles import ViewerResultError

MAX_GRID_RESULTS = 12
MAX_GRID_ROWS = 16
MIN_GRID_DPI = 72
MAX_GRID_DPI = 600
DEFAULT_GRID_DPI = 300


A4_WIDTH_MM = 210.0



A4_HEIGHT_MM = 297.0

GRID_GAP_MM = 4.0
MIN_ROW_TITLE_TRACK_MM = 12.0
MIN_COLUMN_TITLE_TRACK_MM = 10.0
#: Row / column title size: 20 % of the cell side, within these bounds.
MIN_GRID_TITLE_PT = 7.0
MAX_GRID_TITLE_PT = 10.0
# Text measurement for the grid titles (matplotlib's font cache is not
# thread-safe; the Flask server renders in threads).
_TEXT_LOCK = threading.Lock()
_TEXT_TO_PATH = TextToPath()


@dataclass(frozen=True)
class GridGeometry:
    """One A4 image-table layout expressed entirely in physical millimetres."""

    rows: int
    columns: int
    dpi: int
    gap_mm: float
    outer_padding_mm: float
    row_title_track_mm: float
    column_title_track_mm: float
    cell_side_mm: float
    grid_left_mm: float
    grid_bottom_mm: float
    page_width_pixels: int
    page_height_pixels: int
    cell_side_pixels: int
    #: Row and column title size (points).
    title_font_pt: float = MIN_GRID_TITLE_PT
    #: Row titles read horizontally, right-aligned one gap left of the cells
    #: (when the page has the width), else rotated in the narrow track.
    row_labels_horizontal: bool = False
    #: Where horizontal row titles end (their right edge, mm from the left).
    row_title_right_mm: float = 0.0

    def panel_bounds_mm(self, row: int, column: int) -> tuple[float, float, float, float]:
        """Return ``left, bottom, width, height`` for a top-indexed cell."""
        left = self.grid_left_mm + column * (self.cell_side_mm + self.gap_mm)
        bottom = self.grid_bottom_mm + (self.rows - 1 - row) * (
            self.cell_side_mm + self.gap_mm
        )
        return left, bottom, self.cell_side_mm, self.cell_side_mm



def text_size_mm(text: str, font_pt: float) -> tuple[float, float]:
    """Width and height (mm) of one line of ``text`` at ``font_pt``."""
    with _TEXT_LOCK:
        width, height, _descent = _TEXT_TO_PATH.get_text_width_height_descent(
            text, FontProperties(size=font_pt), ismath=False)
    return width * 25.4 / 72.0, height * 25.4 / 72.0



def fit_label(label: str, font_pt: float, max_width_mm: float) -> str:
    """``label`` shortened with an ellipsis until it is ``max_width_mm`` wide."""
    if text_size_mm(label, font_pt)[0] <= max_width_mm:
        return label
    low, high = 0, len(label)
    while low < high:                      # the longest prefix that fits
        mid = (low + high + 1) // 2
        if text_size_mm(f"{label[:mid].rstrip()}…", font_pt)[0] <= max_width_mm:
            low = mid
        else:
            high = mid - 1
    return f"{label[:low].rstrip()}…"



def _title_font_pt(cell_side_mm: float) -> float:
    return max(MIN_GRID_TITLE_PT, min(MAX_GRID_TITLE_PT, cell_side_mm * 0.2))



def grid_geometry(
    rows: int,
    columns: int,
    dpi: int,
    row_labels: Sequence[str] = (),
    column_labels: Sequence[str] = (),
) -> GridGeometry:
    """Fit square panels on A4 using one exact physical gap value.

    Every panel is square and every inter-cell gap is ``GRID_GAP_MM``. The
    title tracks are sized to their text: the column titles take one line
    above the cells, the row titles read horizontally one gap left of the
    cells when the page has the width (a tall sheet) and rotated in the
    narrow minimum track otherwise. The table (row titles + cells) hangs one
    gap below the top edge, centred across the page, at least one gap from
    every edge — spare page is left blank rather than put between a title
    and its cells.
    """
    del column_labels  # one line each: the track does not depend on them
    if rows < 1 or columns < 1:
        raise ViewerResultError(400, "grid needs at least one row and one result")
    width_for_cells = (
        A4_WIDTH_MM
        - 2.0 * GRID_GAP_MM
        - MIN_ROW_TITLE_TRACK_MM
        - (columns - 1) * GRID_GAP_MM
    )
    height_for_cells = (
        A4_HEIGHT_MM
        - 2.0 * GRID_GAP_MM
        - MIN_COLUMN_TITLE_TRACK_MM
        - (rows - 1) * GRID_GAP_MM
    )
    side = min(width_for_cells / columns, height_for_cells / rows)
    if not math.isfinite(side) or side <= 0.0:
        raise ViewerResultError(413, "grid has too many rows or results for A4")
    font_pt = _title_font_pt(side)

    cells_width = columns * side + (columns - 1) * GRID_GAP_MM
    cells_height = rows * side + (rows - 1) * GRID_GAP_MM
    spare_width = A4_WIDTH_MM - 2.0 * GRID_GAP_MM - cells_width
    widest = max((text_size_mm(label, font_pt)[0] for label in row_labels), default=0.0)
    horizontal_track = widest + 2.0 * GRID_GAP_MM
    horizontal = bool(row_labels) and horizontal_track <= spare_width + 1.0e-9
    row_title_track = horizontal_track if horizontal else MIN_ROW_TITLE_TRACK_MM
    column_title_track = MIN_COLUMN_TITLE_TRACK_MM
    if (
        row_title_track + cells_width > A4_WIDTH_MM - 2.0 * GRID_GAP_MM + 1.0e-8
        or column_title_track + cells_height > A4_HEIGHT_MM - 2.0 * GRID_GAP_MM + 1.0e-8
    ):
        raise ViewerResultError(413, "grid title tracks do not fit on A4")

    table_left = (A4_WIDTH_MM - row_title_track - cells_width) / 2.0
    grid_left = table_left + row_title_track
    grid_top = A4_HEIGHT_MM - GRID_GAP_MM - column_title_track
    page_width_pixels = int(round(A4_WIDTH_MM / 25.4 * dpi))
    page_height_pixels = int(round(A4_HEIGHT_MM / 25.4 * dpi))
    cell_side_pixels = int(round(side / 25.4 * dpi))
    if cell_side_pixels < 1:
        raise ViewerResultError(413, "grid cells are too small to render")
    return GridGeometry(
        rows=rows,
        columns=columns,
        dpi=dpi,
        gap_mm=GRID_GAP_MM,
        outer_padding_mm=GRID_GAP_MM,
        row_title_track_mm=row_title_track,
        column_title_track_mm=column_title_track,
        cell_side_mm=side,
        grid_left_mm=grid_left,
        grid_bottom_mm=grid_top - cells_height,
        page_width_pixels=page_width_pixels,
        page_height_pixels=page_height_pixels,
        cell_side_pixels=cell_side_pixels,
        title_font_pt=font_pt,
        row_labels_horizontal=horizontal,
        row_title_right_mm=grid_left - GRID_GAP_MM,
    )


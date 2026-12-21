"""Where the cells and titles of an A4 sheet of saved results go.

Every cell is a square and every gap is ``GRID_GAP_MM``. The titles of the columns take one line above the
cells. Those of the rows are to the left, horizontal when the page has room for them and turned otherwise. The
table hangs below the top edge and is centered across the page; the rest of the page stays empty.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

from euclid_polish_lab.web.saved_results.bundles import ViewerResultError

MAX_GRID_RESULTS = 12
MAX_GRID_ROWS = 16
MIN_GRID_DPI = 72
MAX_GRID_DPI = 600
DEFAULT_GRID_DPI = 300

A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
GRID_GAP_MM = 4.0
MIN_ROW_TITLE_TRACK_MM = 12.0
COLUMN_TITLE_TRACK_MM = 10.0
#: Titles have 20 % of the side of a cell as their size, within these bounds.
MIN_GRID_TITLE_PT = 7.0
MAX_GRID_TITLE_PT = 10.0
_MM_PER_INCH = 25.4
_PT_PER_INCH = 72.0

# The font cache of matplotlib is not safe for the threads of the server.
_TEXT_LOCK = threading.Lock()
_TEXT_TO_PATH = TextToPath()


def to_pixels(length_mm: float, dpi: int) -> int:
    return round(length_mm / _MM_PER_INCH * dpi)


def to_inches(length_mm: float) -> float:
    return length_mm / _MM_PER_INCH


# ------------------------------------------------------------------ text

def text_width_mm(text: str, font_pt: float) -> float:
    """The width of one line of text."""
    with _TEXT_LOCK:
        width, _height, _descent = _TEXT_TO_PATH.get_text_width_height_descent(
            text, FontProperties(size=font_pt), ismath=False)
    return width * _MM_PER_INCH / _PT_PER_INCH


def fit_label(label: str, font_pt: float, max_width_mm: float) -> str:
    """The label, cut with an ellipsis where it is wider than ``max_width_mm``."""
    if text_width_mm(label, font_pt) <= max_width_mm:
        return label
    low, high = 0, len(label)
    while low < high:  # the longest start of the label that fits
        middle = (low + high + 1) // 2
        if text_width_mm(f"{label[:middle].rstrip()}…", font_pt) <= max_width_mm:
            low = middle
        else:
            high = middle - 1
    return f"{label[:low].rstrip()}…"


# ------------------------------------------------------------------ the table

@dataclass(frozen=True)
class GridGeometry:
    """The layout of a sheet in millimeters from the lower left corner of the page."""

    rows: int
    columns: int
    dpi: int
    cell_side_mm: float
    title_font_pt: float
    row_labels_horizontal: bool
    row_title_track_mm: float

    @property
    def cells_width_mm(self) -> float:
        return self.columns * self.cell_side_mm + (self.columns - 1) * GRID_GAP_MM

    @property
    def cells_height_mm(self) -> float:
        return self.rows * self.cell_side_mm + (self.rows - 1) * GRID_GAP_MM

    @property
    def grid_left_mm(self) -> float:
        table_left = (A4_WIDTH_MM - self.row_title_track_mm - self.cells_width_mm) / 2.0
        return table_left + self.row_title_track_mm

    @property
    def grid_bottom_mm(self) -> float:
        return A4_HEIGHT_MM - GRID_GAP_MM - COLUMN_TITLE_TRACK_MM - self.cells_height_mm

    @property
    def page_width_pixels(self) -> int:
        return to_pixels(A4_WIDTH_MM, self.dpi)

    @property
    def page_height_pixels(self) -> int:
        return to_pixels(A4_HEIGHT_MM, self.dpi)

    @property
    def cell_side_pixels(self) -> int:
        return to_pixels(self.cell_side_mm, self.dpi)

    def cell_corner_mm(self, row: int, column: int) -> tuple[float, float]:
        """``(left, bottom)`` of a cell; row 0 is at the top."""
        step = self.cell_side_mm + GRID_GAP_MM
        return self.grid_left_mm + column * step, self.grid_bottom_mm + (self.rows - 1 - row) * step


def grid_geometry(rows: int, columns: int, dpi: int, row_labels: Sequence[str] = ()) -> GridGeometry:
    """The largest cells with which the table fits on the page."""
    if rows < 1 or columns < 1:
        raise ViewerResultError(400, "grid needs at least one row and one result")
    width = A4_WIDTH_MM - 2.0 * GRID_GAP_MM - MIN_ROW_TITLE_TRACK_MM - (columns - 1) * GRID_GAP_MM
    height = A4_HEIGHT_MM - 2.0 * GRID_GAP_MM - COLUMN_TITLE_TRACK_MM - (rows - 1) * GRID_GAP_MM
    side = min(width / columns, height / rows)
    if not math.isfinite(side) or side <= 0.0:
        raise ViewerResultError(413, "grid has too many rows or results for A4")
    if to_pixels(side, dpi) < 1:
        raise ViewerResultError(413, "grid cells are too small to render")
    font_pt = max(MIN_GRID_TITLE_PT, min(MAX_GRID_TITLE_PT, side * 0.2))
    widest = max((text_width_mm(label, font_pt) for label in row_labels), default=0.0)
    track = widest + 2.0 * GRID_GAP_MM
    spare_width = A4_WIDTH_MM - 2.0 * GRID_GAP_MM - (columns * side + (columns - 1) * GRID_GAP_MM)
    horizontal = bool(row_labels) and track <= spare_width + 1.0e-9
    return GridGeometry(
        rows=rows,
        columns=columns,
        dpi=dpi,
        cell_side_mm=side,
        title_font_pt=font_pt,
        row_labels_horizontal=horizontal,
        row_title_track_mm=track if horizontal else MIN_ROW_TITLE_TRACK_MM,
    )

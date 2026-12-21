"""Pages and statistics of table extensions."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.io.tolerant import finite
from euclid_polish_lab.web.helpers.fits_inspect.headers import table_columns
from euclid_polish_lab.web.helpers.fits_inspect.opening import InspectError, hdu_at, is_table, open_fits
from euclid_polish_lab.web.helpers.fits_inspect.statistics import array_stats

TABLE_PAGE_MAX = 2000
TABLE_STATS_MAX_ROWS = 2_000_000
TABLE_UNIQUE_MAX_ROWS = 200_000


def _column_kind(column: np.ndarray) -> str:
    arr = np.asarray(column)
    if arr.dtype.kind == "O" or arr.ndim > 1:
        return "array"
    if arr.dtype.kind == "b":
        return "bool"
    if arr.dtype.kind in "iuf":
        return "numeric"
    return "text"


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii", "replace").rstrip()
    return str(value).rstrip()


def _cells(column: np.ndarray, kind: str) -> list[Any]:
    """JSON-safe cells of a (row-selected) column: non-finite floats → None,
    bytes decoded, arrays ≤ 16 values as lists, larger ones as a preview."""
    if kind == "numeric":
        arr = np.asarray(column)
        if arr.dtype.kind == "f":
            return [v if math.isfinite(v) else None for v in arr.astype(np.float64).tolist()]
        return arr.tolist()
    if kind == "bool":
        return [bool(v) for v in np.asarray(column).tolist()]
    if kind == "text":
        return [_text(v) for v in np.asarray(column).tolist()]
    out: list[Any] = []
    for value in column:
        arr = np.asarray(value)
        if arr.dtype.kind in "iufb" and arr.size <= 16:
            out.append([finite(v) if arr.dtype.kind == "f" else v for v in arr.ravel().tolist()])
        elif arr.dtype.kind in "iuf" and arr.size:
            head = ", ".join(f"{float(v):.4g}" for v in arr.ravel()[:3])
            out.append(f"[{head}, … ×{arr.size}]")
        else:
            out.append(_text(value) if arr.ndim == 0 else f"[{arr.size} values]")
    return out


def _table_hdu(hdul: fits.HDUList, hdu_index: int) -> Any:
    hdu = hdu_at(hdul, hdu_index)
    if not is_table(hdu):
        raise InspectError(415, f"HDU {hdu_index} is not a table")
    return hdu


def _rows_of(hdu: Any, hdu_index: int) -> Any:
    """The records of a table, ``None`` when it has none."""
    try:
        return hdu.data
    except (OSError, ValueError, TypeError) as exc:
        raise InspectError(422, f"cannot read table HDU {hdu_index}: {exc}") from exc


def _sort_order(column: np.ndarray, desc: bool) -> np.ndarray:
    """Stable order; NaN / empty always last (either direction)."""
    arr = np.asarray(column)
    if arr.dtype.kind == "f":
        known = np.isfinite(arr)
        rows = np.flatnonzero(known)
        order = rows[np.argsort(arr[rows], kind="stable")]
        if desc:
            order = order[::-1]
        return np.concatenate([order, np.flatnonzero(~known)])
    if arr.dtype.kind in "SU":
        arr = np.char.lower(np.char.strip(arr.astype("U")))
    order = np.argsort(arr, kind="stable")
    return order[::-1] if desc else order


def table_page(path: str, hdu_index: int, *, offset: int = 0, limit: int = 200,
               sort: str | None = None, desc: bool = False) -> dict[str, Any]:
    """Rows ``offset … offset+limit`` (optionally sorted by one column)."""
    limit = max(1, min(int(limit), TABLE_PAGE_MAX))
    offset = max(0, int(offset))
    with open_fits(path) as hdul:
        hdu = _table_hdu(hdul, hdu_index)
        columns = table_columns(hdu)
        data = _rows_of(hdu, hdu_index)
        total = 0 if data is None else len(data)
        for column in columns:
            column["kind"] = "text" if data is None else _column_kind(data[column["name"]])
        if sort:
            _check_sortable(sort, columns)
        if data is None or offset >= total:
            chosen = np.zeros(0, dtype=np.int64)
        elif sort:
            chosen = _sort_order(data[sort], desc)[offset:offset + limit]
        else:
            chosen = np.arange(offset, min(offset + limit, total), dtype=np.int64)
        cells = [] if data is None or not chosen.size else [
            _cells(data[column["name"]][chosen], column["kind"]) for column in columns]
    return {
        "hdu": hdu_index, "total": total, "offset": offset, "limit": limit,
        "sort": sort or None, "desc": bool(desc), "columns": columns,
        "rows": [list(row) for row in zip(*cells, strict=True)], "row_index": [int(i) for i in chosen],
    }


def _check_sortable(name: str, columns: list[dict[str, Any]]) -> None:
    kinds = {column["name"]: column["kind"] for column in columns}
    if name not in kinds:
        raise InspectError(400, f"unknown column {name!r}")
    if kinds[name] == "array":
        raise InspectError(400, f"cannot sort by the array column {name!r}")


def _column_stats(column: np.ndarray, kind: str, total: int) -> dict[str, Any]:
    arr = np.asarray(column)
    out: dict[str, Any] = {"kind": kind, "n": int(total)}
    if kind == "numeric":
        stats = array_stats(arr, bins=32)
        out.update({k: stats[k] for k in ("n_finite", "n_nan", "min", "max", "mean", "std",
                                          "median", "mad_std", "percentiles", "histogram")})
        out["n_null"] = stats["n"] - stats["n_finite"]
        if arr.dtype.kind in "iu" and arr.size <= TABLE_UNIQUE_MAX_ROWS:
            out["n_unique"] = int(np.unique(arr).size)
    elif kind == "bool":
        out["n_true"] = int(np.count_nonzero(arr))
        out["n_false"] = int(arr.size - np.count_nonzero(arr))
    elif kind == "text":
        sample = arr[:TABLE_UNIQUE_MAX_ROWS]
        values, counts = np.unique(np.char.strip(sample.astype("U")), return_counts=True)
        order = np.argsort(-counts, kind="stable")[:8]
        out["n_unique"] = int(values.size)
        out["n_empty"] = int(counts[values == ""].sum()) if (values == "").any() else 0
        out["top"] = [[str(values[i]), int(counts[i])] for i in order]
        out["unique_sampled"] = bool(arr.size > TABLE_UNIQUE_MAX_ROWS)
    else:
        out["shape"] = list(arr.shape[1:]) if arr.dtype.kind != "O" else None
    return out


def table_stats(path: str, hdu_index: int) -> dict[str, Any]:
    """Per-column statistics (a strided sample above :data:`TABLE_STATS_MAX_ROWS`)."""
    with open_fits(path) as hdul:
        hdu = _table_hdu(hdul, hdu_index)
        columns = table_columns(hdu)
        data = _rows_of(hdu, hdu_index)
        total = 0 if data is None else len(data)
        step = max(1, math.ceil(total / TABLE_STATS_MAX_ROWS))
        out = []
        for column in columns:
            name = column["name"]
            if data is None:
                out.append({"name": name, "kind": "text", "n": 0})
                continue
            values = data[name][::step]
            kind = _column_kind(values)
            out.append({"name": name, "unit": column["unit"], **_column_stats(values, kind, total)})
    return {"hdu": hdu_index, "total": total, "sampled": step if step > 1 else None, "columns": out}

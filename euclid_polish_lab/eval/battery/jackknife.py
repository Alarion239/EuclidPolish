"""Errors from the scatter between test fields: every statistic again without one field at a time.

A statistic is computed on ``F + 1`` rows: the first uses all fields, row ``i + 1`` all but field ``i``. The
difference of two networks is the difference of their rows, so that what a field does to both cancels.
"""
from __future__ import annotations

import numpy as np


def leave_one_out(per_field: np.ndarray) -> np.ndarray:
    """Sums over the fields, shape ``(F, ...)`` to ``(F + 1, ...)``: all of them, then all but each."""
    parts = np.asarray(per_field, np.float64)
    total = parts.sum(axis=0, keepdims=True)
    return np.concatenate([total, total - parts])


def estimate(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(value, standard error)`` of a statistic with rows as :func:`leave_one_out` gives them.

    The error is NaN with fewer than two fields, and where the statistic does not exist without some field.
    """
    rows = np.asarray(rows, np.float64)
    without = rows[1:]
    n = len(without)
    if n < 2:
        return rows[0], np.full(rows.shape[1:], np.nan)
    spread = ((without - without.mean(axis=0)) ** 2).sum(axis=0)
    return rows[0], np.sqrt((n - 1) / n * spread)

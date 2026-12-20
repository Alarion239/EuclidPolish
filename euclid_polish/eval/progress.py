"""A progress bar for evaluations that run in a terminal or a notebook.

The runners of the evaluation report through a callback ``on_progress(done, total, label)``. They use
:func:`tqdm_progress` if the caller gives none.
"""

from __future__ import annotations

from collections.abc import Callable

from tqdm.auto import tqdm


def tqdm_progress(desc: str = "eval") -> Callable[[int, int, str], None]:
    """Return an ``(done, total, label)`` callback backed by a ``tqdm`` bar.

    The bar is created on the first call (so ``total`` is known) and updated in
    place; the current label is shown as the bar's postfix. If ``total`` changes
    between phases the bar is resized. The bar closes itself once ``done`` reaches
    ``total`` so the caller's final ``(total, total, "done")`` tick tidies up.
    """
    state: dict = {"bar": None}

    def _cb(done: int, total: int, label: str = "") -> None:
        total = max(int(total), 1)
        bar = state["bar"]
        if bar is None:
            bar = state["bar"] = tqdm(total=total, desc=desc)
        if total != bar.total:
            bar.total = total
            bar.refresh()
        bar.n = min(int(done), total)
        if label:
            bar.set_postfix_str(label)
        bar.refresh()
        if bar.n >= total:
            bar.close()
            state["bar"] = None

    return _cb

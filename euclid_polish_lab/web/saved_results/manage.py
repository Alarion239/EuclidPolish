"""Renaming and deleting saved results."""

from __future__ import annotations

import contextlib
import secrets
import shutil
from typing import Any

from euclid_polish_lab.web.saved_results.bundles import (
    ViewerResultError,
    get_result,
    results_root,
    write_json,
)
from euclid_polish_lab.web.saved_results.layouts import forget_result
from euclid_polish_lab.web.saved_results.request import clean_label
from euclid_polish_lab.web.saved_results.summary import result_summary, source_label

MAX_LABEL_CHARS = 120


def rename_result(result_id: str, label: object) -> dict[str, Any]:
    """Set the label of a result, or go back to that of its object with an empty one.

    The id of the result stays, because the label is not part of what it is a hash of.
    """
    manifest = get_result(result_id)
    clean = clean_label(label, name="label", maximum=MAX_LABEL_CHARS, allow_empty=True)
    manifest.pop("label", None)
    if clean and clean != source_label(manifest.get("source") or {}):
        manifest["label"] = clean
    try:
        write_json(results_root() / manifest["id"] / "manifest.json", manifest)
    except OSError as exc:
        raise ViewerResultError(500, "could not rename the viewer result") from exc
    return result_summary(manifest)


def delete_result(result_id: str) -> str:
    """Delete a result and take it out of every grid layout.

    The folder is renamed first, so that the result leaves the list at once and never shows half deleted.
    """
    identifier = get_result(result_id)["id"]
    root = results_root()
    doomed = root / f".deleting-{identifier}-{secrets.token_hex(4)}"
    try:
        (root / identifier).rename(doomed)
    except OSError as exc:
        raise ViewerResultError(500, "could not delete the viewer result") from exc
    shutil.rmtree(doomed, ignore_errors=True)
    # A layouts file that cannot be read does not keep the result from being deleted.
    with contextlib.suppress(ViewerResultError, OSError):
        forget_result(identifier)
    return identifier

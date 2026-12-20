"""Renaming and deleting saved results."""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
from typing import Any

from euclid_polish.web.saved_results.bundles import ViewerResultError, get_result, results_root, write_json
from euclid_polish.web.saved_results.layouts import forget_results
from euclid_polish.web.saved_results.request import clean_label
from euclid_polish.web.saved_results.summary import result_summary, source_label

#: A user label (rename) and a grid-layout name.
MAX_LABEL_CHARS = 120


def rename_result(result_id: str, label: Any) -> dict[str, Any]:
    """Set (or, with an empty label, clear) a result's user label. The id is
    content-addressed and does not change; the label is not part of it."""
    manifest = dict(get_result(result_id))
    clean = clean_label(label, name="label", maximum=MAX_LABEL_CHARS, allow_empty=True)
    if clean and clean != source_label(manifest.get("source") or {}):
        manifest["label"] = clean
    else:
        manifest.pop("label", None)
    try:
        write_json(results_root() / str(manifest["id"]) / "manifest.json", manifest)
    except OSError as exc:
        raise ViewerResultError(500, "could not rename the viewer result") from exc
    return result_summary(manifest)



def delete_result(result_id: str) -> str:
    """Delete one complete bundle (validated: an id under the results root,
    no symlink). It leaves the listing atomically (renamed first), is then
    removed, and is dropped from every saved grid layout."""
    manifest = get_result(result_id)
    root = results_root()
    directory = root / str(manifest["id"])
    doomed = root / f".deleting-{manifest['id']}-{secrets.token_hex(4)}"
    try:
        os.rename(directory, doomed)
    except OSError as exc:
        raise ViewerResultError(500, "could not delete the viewer result") from exc
    shutil.rmtree(doomed, ignore_errors=True)
    with contextlib.suppress(ViewerResultError, OSError):
        forget_results({str(manifest["id"])})
    return str(manifest["id"])


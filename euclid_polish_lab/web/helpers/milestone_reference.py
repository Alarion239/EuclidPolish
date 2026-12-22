"""Which model ``production`` was in a JWST resolution report.

A report names the spec it measured, and ``production`` is whatever the registry named that day. The
report says it itself (``made_by``, ``scripts/jwst_resolution.py``). For an older one it is read from the
log beside it, and only from the run whose two resolutions are the report's. Today's registry is never
asked: what no stored file says is ``None``, and then only the date is known.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_RESTORED = re.compile(r"Model restored from checkpoint at \S*?/(member_\d+)/ckpt-\d+")
#: Every measured spec ends with one such line (``<spec>: N windows; ½-coherence …``).
_RESULT = "windows; ½-coherence"


def _arcsec(entry: Mapping[str, Any], stretch: str) -> Any:
    return ((entry.get(stretch) or {}).get("resolution_coherence") or {}).get("arcsec")


def _restored_in_log(log: Path, entry: Mapping[str, Any]) -> str | None:
    """The one checkpoint restored for the newest ``production`` run of ``log`` that gave ``entry``."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    wanted = f"asinh_euclid {_arcsec(entry, 'asinh_euclid')}″, asinh_jwst {_arcsec(entry, 'asinh_jwst')}″"
    restored: list[str] = []
    found = None
    for line in lines:
        match = _RESTORED.search(line)
        if match:
            restored.append(match.group(1))
        elif _RESULT in line:
            if line.startswith("production:") and wanted in line:
                found = restored[0] if len(restored) == 1 else None
            restored = []
    return found


def production_reference(report: Path, entry: Mapping[str, Any]) -> dict[str, str | None]:
    """``{model_id, measured_on}`` of the ``production`` entry of the report file ``report``; the date is
    the entry's own, else the day the file was last written."""
    measured = str(entry.get("measured_at") or "")[:10]
    if not measured:
        try:
            measured = datetime.date.fromtimestamp(report.stat().st_mtime).isoformat()
        except OSError:
            measured = ""
    model_id = entry.get("made_by") or _restored_in_log(report.with_suffix(".log"), entry)
    return {"model_id": str(model_id) if model_id else None, "measured_on": measured or None}

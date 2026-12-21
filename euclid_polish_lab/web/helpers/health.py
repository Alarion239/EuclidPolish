"""The health checks of Home, each ``ok | warn | bad | unknown``.

They look at the free disk space, the real SR products against the production
model, whether the production model can run, the noise model of the training
records against the noise model of the generator, and results newer than the last entry
of the tracking log. They read local files only.
"""

from __future__ import annotations

import contextlib
import os
import re
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish.forward.record_sets import provenance
from euclid_polish.sky.observation.noise import NOISE_MODEL
from euclid_polish_lab.eval import tile_experiments
from euclid_polish_lab.eval.stored_models import model_list, model_specs, sr_cache
from euclid_polish_lab.eval.stored_models.score_store import scores_dir
from euclid_polish_lab.io.disk import MIN_FREE_BYTES
from euclid_polish_lab.io.fasrc_cache import records_local_dir
from euclid_polish_lab.tracking.store import TrackingStore
from euclid_polish_lab.web.helpers import sky_atlas, system_facts

ALERTS_TTL_S = 30.0
#: A result newer than the last tracking entry by more than this is "unlogged".
TRACKING_LAG_S = 3600.0

_LOCK = threading.Lock()
_ALERTS: tuple[float, dict[str, Any]] | None = None
_NOISE_CACHE: dict[tuple[str, int, int], str | None] = {}


def _gib(value: float) -> str:
    return f"{value / system_facts.GIB:.1f} GiB"


def check_disk() -> dict[str, Any]:
    disk = system_facts.disk_payload()
    used = disk["used_fraction"]
    pct = f" ({used * 100:.0f} % used)" if used is not None else ""
    title = f"{_gib(disk['free_bytes'])} free on the data disk{pct}"
    detail = (f"Experiments refuse to start when fewer than {_gib(MIN_FREE_BYTES)} "
              f"would stay free; the member-SR cache stops writing below "
              f"{_gib(MIN_FREE_BYTES + sr_cache.BUDGET_BYTES)}.")
    return {"state": disk["level"], "title": title, "detail": detail, "to": "/system/storage",
            "facts": {"free_bytes": disk["free_bytes"], "total_bytes": disk["total_bytes"]}}


#: (sky layer id, real source, label) of the sources that carry production SRs.
_SR_LAYERS = (
    ("nexus-tiles", "nexus", "NEXUS tiles"),
    ("real-tiles", "tile", "Cached 25.6″ tiles"),
    ("real-fields", "field", "Legacy real-field tiles"),
    ("poster", "poster", "Poster galaxy"),
    ("pairs", "pair", "JWST × Euclid pairs"),
)


def check_real_sr() -> dict[str, Any]:
    """Production SR state of every real tile (the sky layers' ``state``)."""
    sources = []
    totals = {"current": 0, "stale": 0, "missing": 0}
    for layer_id, source, label in _SR_LAYERS:
        features = sky_atlas.layer_features(layer_id).get("features") or []
        if not features:
            continue
        counts = {"current": 0, "stale": 0, "missing": 0}
        for feature in features:
            state = (feature.get("props") or {}).get("state")
            if state in counts:
                counts[state] += 1
        for key, value in counts.items():
            totals[key] += value
        sources.append({"source": source, "label": label, **counts})
    facts = {**totals, "sources": sources}
    if totals["stale"]:
        worst = ", ".join(f"{s['label']} {s['stale']}" for s in sources if s["stale"])
        return {"state": "warn",
                "title": f"{totals['stale']} real SR products are stale",
                "detail": (f"{worst}: made by an older model than production. "
                           "Rerun the production model on them from Sky › Targets."),
                "to": "/sky/targets", "facts": facts}
    if totals["current"]:
        return {"state": "ok", "title": f"All {totals['current']} real production SRs are current",
                "detail": None, "to": "/sky/targets", "facts": facts}
    return {"state": "ok", "title": "No real production SRs yet",
            "detail": "Run the production model on real tiles from Sky › Targets.",
            "to": "/sky/targets", "facts": facts}


def check_production() -> dict[str, Any]:
    """Can the production model — the universal model the registry names
    production — run?"""
    specs = model_list.list_specs()
    production = next((spec for spec in specs
                       if spec.spec == model_specs.SPEC_PRODUCTION), None)
    summary = model_list.production_summary(specs) if production is not None else None
    if production is None or summary is None or summary["kind"] != "universal":
        return {"state": "warn", "title": "No universal model is production",
                "detail": "Make one production on Models › Universal.", "to": "/models/universal"}
    facts = {"model": summary["spec"], "label": summary["label"]}
    if production.available:
        return {"state": "ok", "title": f"Production is {summary['label']}",
                "detail": None, "to": "/models/universal", "facts": facts}
    return {"state": "warn", "title": f"The production model {summary['label']} cannot run",
            "detail": production.reason, "to": "/models/universal", "facts": facts}


def record_noise_model(path: str) -> str | None:
    """The noise model that generated a TFRecord (its first record's
    provenance stamp → the generation run in the local provenance store), or
    ``None`` when that run is not recorded locally. Cached per file state."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_size, st.st_mtime_ns)
    if key in _NOISE_CACHE:
        return _NOISE_CACHE[key]
    model = None
    with contextlib.suppress(Exception):
        model = provenance.record_noise_model(path)
    _NOISE_CACHE[key] = model
    return model


def check_records_noise() -> dict[str, Any]:
    """Were the local dirty records generated with today's noise model?"""
    files = sorted(Path(records_local_dir()).glob("dirty_*.tfrecord"))
    if not files:
        return {"state": "unknown", "title": "No local training records",
                "detail": "Sync the records from FASRC in Synthetic › Records.", "to": "/synthetic/records"}
    seen = {path.stem: record_noise_model(str(path)) for path in files}
    wrong = {name: model for name, model in seen.items() if model and model != NOISE_MODEL}
    facts = {"records": seen, "noise_model": NOISE_MODEL}
    if wrong:
        listed = "; ".join(f"{name}: {model}" for name, model in wrong.items())
        return {"state": "bad", "title": "Training records use an older noise model",
                "detail": (f"{listed} — the code uses {NOISE_MODEL}. Regenerate these "
                           "splits (Synthetic › Records › synthetic_generate)."),
                "to": "/synthetic/records", "facts": facts}
    if all(model is None for model in seen.values()):
        return {"state": "unknown", "title": "Noise model of the local records unverified",
                "detail": ("The generation run's provenance is not in the local store (the "
                           "records were generated on FASRC). Only the local splits are "
                           "examined — FASRC-only splits such as dirty_train/hr_train are "
                           "not checked here."),
                "to": "/synthetic/records", "facts": {**facts, "local_only": True}}
    return {"state": "ok", "title": f"Records match {NOISE_MODEL}",
            "detail": None, "to": "/synthetic/records", "facts": facts}


_HEADING = re.compile(
    r"^##\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)\s*$",
    re.MULTILINE)


def last_log_entry(text: str) -> datetime | None:
    """The newest ``## <ISO time>`` heading of the tracking notebook."""
    newest = None
    for match in _HEADING.finditer(text or ""):
        raw = match.group(1).replace("Z", "+00:00")
        try:
            stamp = datetime.fromisoformat(raw)
        except ValueError:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        if newest is None or stamp > newest:
            newest = stamp
    return newest


def _tracked_results() -> list[tuple[str, float]]:
    """(label, mtime) of the results the notebook should mention."""
    out = []
    with contextlib.suppress(OSError):
        out.append(("universal scores", (Path(scores_dir()) / "index.json").stat().st_mtime))
    with contextlib.suppress(OSError):
        newest = max((p.stat().st_mtime for p in tile_experiments.records_root().glob("*.json")),
                     default=None)
        if newest is not None:
            out.append(("experiment", newest))
    return out


def check_tracking() -> dict[str, Any]:
    text = TrackingStore(Config.TRACKING_DIR).read_log()
    last = last_log_entry(text)
    if last is None:
        return {"state": "unknown", "title": "No tracking log entries",
                "detail": "Start a campaign and log results in Notebook › Log.", "to": "/notebook/log"}
    cutoff = last.timestamp() + TRACKING_LAG_S
    newer = sorted(((label, mtime) for label, mtime in _tracked_results() if mtime > cutoff),
                   key=lambda item: item[1], reverse=True)
    facts = {"last_entry": last.isoformat(timespec="seconds"),
             "unlogged": [{"label": label, "at": datetime.fromtimestamp(mtime, UTC).isoformat(
                 timespec="seconds")} for label, mtime in newer]}
    day = last.date().isoformat()
    if newer:
        listed = ", ".join(f"{label} {datetime.fromtimestamp(mtime, UTC).date().isoformat()}"
                           for label, mtime in newer)
        return {"state": "warn", "title": f"Results since the last tracking entry ({day})",
                "detail": f"{listed} — log them in Notebook › Log.", "to": "/notebook/log",
                "facts": facts}
    return {"state": "ok", "title": f"Tracking log up to date (last entry {day})", "detail": None,
            "to": "/notebook/log", "facts": facts}


#: The checks as (id, label, check), in the order of the page.
CHECKS: tuple[tuple[str, str, Callable[[], dict[str, Any]]], ...] = (
    ("disk", "Disk space", check_disk),
    ("real-sr", "Real SR products", check_real_sr),
    ("production", "Production model", check_production),
    ("records-noise", "Records noise model", check_records_noise),
    ("tracking", "Tracking log", check_tracking),
)

_ORDER = {"bad": 0, "warn": 1}


def run_checks() -> list[dict[str, Any]]:
    out = []
    for check_id, label, check in CHECKS:
        try:
            result = check()
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the rest
            result = {"state": "unknown", "title": f"{label}: check failed",
                      "detail": f"{type(exc).__name__}: {exc}"}
        state = result.get("state")
        out.append({
            "id": check_id, "label": label,
            "state": state if state in {"ok", "warn", "bad", "unknown"} else "unknown",
            "title": result.get("title") or label,
            "detail": result.get("detail"),
            "to": result.get("to"),
            **({"action": result["action"]} if result.get("action") else {}),
            **({"facts": result["facts"]} if result.get("facts") is not None else {}),
        })
    return out


def alerts_payload(*, fresh: bool = False) -> dict[str, Any]:
    """Every check, those that need a look first in ``alerts``; memoised for :data:`ALERTS_TTL_S`."""
    global _ALERTS
    with _LOCK:
        cached = _ALERTS
    if not fresh and cached is not None and time.monotonic() - cached[0] < ALERTS_TTL_S:
        return cached[1]
    checks = run_checks()
    counts = {"bad": 0, "warn": 0, "ok": 0, "unknown": 0}
    for check in checks:
        counts[check["state"]] += 1
    alerts = sorted((c for c in checks if c["state"] in _ORDER), key=lambda c: _ORDER[c["state"]])
    payload = {"computed_at": datetime.now(UTC).isoformat(timespec="seconds"), "ttl_s": ALERTS_TTL_S,
               "checks": checks, "alerts": alerts, "counts": counts}
    with _LOCK:
        _ALERTS = (time.monotonic(), payload)
    return payload

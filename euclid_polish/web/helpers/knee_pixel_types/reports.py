"""The folders of the analyses and comparisons: writing, listing and reading them.

Below ``<knee_attribution root>/pixel_types/``: ``<run id>/<model slug>/`` for an
analysis, ``compare_<A>_vs_<B>[_<tag>]/`` for a comparison of two models and
``overview_<tag>/`` for the knee curves of several models. Each holds PNG figures, the
JSON files the browser draws, and ``summary.json``, which makes it a finished one.

The sub-noise knees need care: for ``q ≪ |x|`` every ``asinh(x/q)`` is the same log
stretch up to an offset, so which knee below the noise a model leans on is arbitrary. Two
seeds of one recipe differ there by ±0.6 dex.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.eval import knee_pixel_types as kt
from euclid_polish.io import atomic
from euclid_polish.web.helpers import knee_attribution_runs as runs
from euclid_polish.web.helpers.knee_pixel_types import comparison, comparison_figures, figures, views
from euclid_polish.web.helpers.knee_pixel_types.analysis import BandAnalysis, analyze_band
from euclid_polish.web.helpers.knee_pixel_types.samples import (
    BANDS,
    EDGES,
    KINDS,
    STAMP,
    FieldSet,
    read_field_set,
)

#: Number of knee types (the k of k-means).
DEFAULT_TYPES = 8
#: Called with a short label before each step.
Progress = Callable[[str], None]
#: One model of a run: the run id and the model spec.
ModelRun = tuple[str, str]

_FOLDER = re.compile(r"^[A-Za-z0-9._#-]+$")
_FILE = re.compile(r"^[A-Za-z0-9._-]+\.(png|json)$")
_COMPARISON, _OVERVIEW = "compare_", "overview_"


def _quiet(_label: str) -> None:
    return None


def report_root() -> Path:
    """``<knee_attribution root>/pixel_types``."""
    return runs.root() / "pixel_types"


def model_name(spec: str) -> str:
    """``universal:member_249`` → ``member_249``."""
    return spec.split(":")[-1]


def is_tag(text: str) -> bool:
    """Whether a text can name a folder."""
    return _FOLDER.match(text) is not None


def compare_folder(a: str, b: str, tag: str = "") -> str:
    """``compare_<A>_vs_<B>[_<tag>]`` with every part safe in a path: the milestone
    ``member_257@200000`` becomes ``member_257__200000``."""
    suffix = f"_{runs.slug(tag)}" if tag else ""
    return f"{_COMPARISON}{runs.slug(a)}_vs_{runs.slug(b)}{suffix}"


def _write_summary(folder: Path, summary: Mapping[str, Any]) -> None:
    atomic.write_json(folder / "summary.json", summary, allow_nan=False, default=float)


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #

def _analyze_kind(fields: FieldSet, spec: str, folder: Path, n_types: int, seed: int,
                  progress: Progress) -> dict[str, Any]:
    """Figures and browser files of one kind of field; the entry of ``summary.json``."""
    analyses: dict[str, BandAnalysis] = {}
    for band, name in enumerate(BANDS):
        n = int((fields.samples.band == band).sum())
        if not n:
            continue
        progress(f"{fields.kind} {name}: {n} samples")
        analyses[name] = analyze_band(fields, band, n_types, np.random.default_rng([seed, band]))
    figures.draw_analysis(folder, analyses, fields.knees, fields.kind, spec)
    views.write_analysis(folder, analyses, fields.knees, fields.kind, spec)
    return {name: analysis.summary(fields.kind) for name, analysis in analyses.items()}


def analyze_run(run_id: str, specs: Sequence[str] | None = None, *, n_types: int = DEFAULT_TYPES,
                seed: int = 0, progress: Progress = _quiet) -> list[Path]:
    """Analyze the models of a run.

    Parameters
    ----------
    run_id : str
        A finished knee-attribution run.
    specs : sequence of str, optional
        Models to analyze. Default: every model of the run.
    n_types : int
        Number of knee types.
    seed : int
        Seed of their clustering.
    progress : callable
        Called with a label before each step.

    Returns
    -------
    list of pathlib.Path
        The folder of every model.
    """
    record = runs.get_run(run_id)
    folders = []
    for spec, entry in record["models"].items():
        if specs and spec not in specs:
            continue
        folder = report_root() / run_id / runs.slug(spec)
        folder.mkdir(parents=True, exist_ok=True)
        summary = {"run_id": run_id, "model": spec, "knees": entry["knees"],
                   "params": record["params"], "record_version": record.get("version"),
                   "created": datetime.now(UTC).isoformat(), "stamp_side_hr": STAMP,
                   "units": "LR noise σ per pixel", "group_quantiles": list(kt.GROUP_QUANTILES),
                   "edges_sigma": [float(edge) for edge in EDGES]}
        name = model_name(spec)
        for kind in KINDS:
            progress(f"{name}: {kind}")
            fields = read_field_set(run_id, spec, entry, kind)
            summary[kind] = {} if fields is None else _analyze_kind(
                fields, spec, folder, n_types, seed, lambda label, name=name: progress(f"{name}: {label}"))
        _write_summary(folder, summary)
        folders.append(folder)
    return folders


def _named_models(models: Sequence[ModelRun]) -> dict[str, ModelRun]:
    """The models by short name; a name seen before also gets the end of its run id."""
    named: dict[str, ModelRun] = {}
    for run_id, spec in models:
        if spec not in runs.get_run(run_id).get("models", {}):
            raise KeyError(f"{spec} is not in run {run_id}")
        name = model_name(spec)
        named[name if name not in named else f"{name}#{run_id[-6:]}"] = (run_id, spec)
    return named


def _read_field_sets(named: Mapping[str, ModelRun], kind: str) -> dict[str, FieldSet]:
    """The fields of one kind of every model that has some."""
    found = {}
    for name, (run_id, spec) in named.items():
        fields = read_field_set(run_id, spec, runs.get_run(run_id)["models"][spec], kind)
        if fields is not None:
            found[name] = fields
    return found


def _models_summary(named: Mapping[str, ModelRun], tag: str) -> dict[str, Any]:
    return {"models": {name: spec for name, (_, spec) in named.items()},
            "runs": {name: run_id for name, (run_id, _) in named.items()},
            "created": datetime.now(UTC).isoformat(), "tag": tag}


def _compare_pairs(folder: Path, prepared: comparison.Prepared, kind: str) -> dict[str, Any]:
    """Figure and browser file of every band's shared pixels; their summaries."""
    (name_a, a), (name_b, b) = prepared.items()
    summaries = {}
    for band, name in enumerate(BANDS):
        found = comparison.pairs(a, b, band)
        summaries[name] = {} if found is None else found.summary
        if found is None:
            continue
        views.write_view(folder / f"pairs_{kind}_{name}.json",
                         comparison.pairs_view(found, (name_a, name_b), kind))
        if found.rows:
            comparison_figures.pairs_figure(folder / f"compare_pairs_{kind}_{name}.png", found,
                                            (name_a, name_b), name, kind)
    return summaries


def compare_models(a: ModelRun, b: ModelRun, *, tag: str = "", progress: Progress = _quiet) -> Path:
    """Compare model ``b`` with model ``a`` on the pixels that both runs sampled.

    Parameters
    ----------
    a, b : tuple of (str, str)
        Run id and model spec.
    tag : str
        Suffix of the folder.
    progress : callable
        Called with a label before each step.

    Returns
    -------
    pathlib.Path
        The folder: knee curves, difference of the knee shares, how far around a pixel each
        model looks, and the pixels that ``b`` reads through a lower, the same or a higher knee.
    """
    named = _named_models((a, b))
    name_a, name_b = named
    folder = report_root() / compare_folder(name_a, name_b, tag)
    folder.mkdir(parents=True, exist_ok=True)
    summary = _models_summary(named, tag)
    for kind in KINDS:
        progress(f"compare {' vs '.join(named)}: {kind}")
        prepared = _read_field_sets(named, kind)
        if len(prepared) < 2:
            continue
        comparison_figures.knee_curves_figure(folder / f"compare_knee_{kind}.png", prepared, kind)
        comparison_figures.share_difference_figure(folder / f"compare_share_diff_{kind}.png", prepared, kind)
        look = comparison.look_around(prepared)
        comparison_figures.look_around_figure(folder / f"compare_look_around_{kind}.png", look, kind)
        summary[f"look_around_{kind}"] = comparison.look_around_summary(look, kind)
        summary[kind] = _compare_pairs(folder, prepared, kind)
        views.write_view(folder / f"view_{kind}.json",
                         comparison.comparison_view(prepared, kind, summary[f"look_around_{kind}"]))
    _write_summary(folder, summary)
    return folder


def overview(models: Sequence[ModelRun], tag: str, *, progress: Progress = _quiet) -> Path:
    """Draw the knee curves of two to eight models on one figure per kind of field.

    Parameters
    ----------
    models : sequence of (str, str)
        Run id and model spec of each.
    tag : str
        Name of the folder after ``overview_``.
    progress : callable
        Called with a label before each step.

    Returns
    -------
    pathlib.Path
        The folder.
    """
    most = len(comparison_figures.MODEL_COLORS)
    if not 2 <= len(models) <= most:
        raise ValueError(f"an overview takes 2–{most} models")
    named = _named_models(models)
    folder = report_root() / f"{_OVERVIEW}{runs.slug(tag)}"
    folder.mkdir(parents=True, exist_ok=True)
    summary = _models_summary(named, tag)
    for kind in KINDS:
        progress(f"overview {tag}: {kind}")
        prepared = _read_field_sets(named, kind)
        if len(prepared) >= 2:
            comparison_figures.knee_curves_figure(folder / f"overview_knee_{kind}.png", prepared, kind)
            views.write_view(folder / f"view_{kind}.json", comparison.curves_view(prepared, kind))
            summary[kind] = True
    _write_summary(folder, summary)
    return folder


# --------------------------------------------------------------------------- #
# Listing and reading
# --------------------------------------------------------------------------- #

def _read_summary(folder: Path) -> dict[str, Any]:
    try:
        return json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _created(folder: Path, summary: Mapping[str, Any]) -> str:
    if summary.get("created"):
        return str(summary["created"])
    try:
        return datetime.fromtimestamp((folder / "summary.json").stat().st_mtime, UTC).isoformat()
    except OSError:
        return ""


def _report(folder: Path, summary: Mapping[str, Any]) -> dict[str, Any]:
    """What every kind of report lists."""
    return {"created": _created(folder, summary), "kinds": [kind for kind in KINDS if summary.get(kind)],
            "files": sorted(path.name for path in folder.iterdir()
                            if path.is_file() and _FILE.match(path.name))}


def _analysis_row(run_id: str, folder: Path) -> dict[str, Any]:
    summary = _read_summary(folder)
    return {"folder": f"{run_id}/{folder.name}", "run_id": run_id,
            "model": summary.get("model") or folder.name,
            "params": summary.get("params") or {}} | _report(folder, summary)


def _models_row(folder: Path) -> dict[str, Any]:
    summary = _read_summary(folder)
    return {"folder": folder.name, "models": summary.get("models") or {}, "runs": summary.get("runs") or {},
            "tag": summary.get("tag") or ""} | _report(folder, summary)


def list_reports() -> dict[str, list[dict[str, Any]]]:
    """Every finished report, newest first.

    Returns
    -------
    dict
        ``analyses`` (``folder, run_id, model, created, kinds, files, params``), and
        ``comparisons`` and ``overviews`` (``folder, models, runs, created, kinds, files, tag``).
    """
    root = report_root()
    folders = [path for path in sorted(root.iterdir()) if path.is_dir()] if root.is_dir() else []
    finished = [path for path in folders if (path / "summary.json").is_file()]
    reports = {
        "analyses": [_analysis_row(run.name, folder) for run in folders if runs.is_run_id(run.name)
                     for folder in sorted(run.iterdir()) if (folder / "summary.json").is_file()],
        "comparisons": [_models_row(folder) for folder in finished if folder.name.startswith(_COMPARISON)],
        "overviews": [_models_row(folder) for folder in finished if folder.name.startswith(_OVERVIEW)]}
    for rows in reports.values():
        rows.sort(key=lambda row: row["created"], reverse=True)
    return reports


def _is_report_folder(folder: str) -> bool:
    run_id, _, model = folder.partition("/")
    if model:
        return runs.is_run_id(run_id) and is_tag(model)
    return folder.startswith((_COMPARISON, _OVERVIEW)) and is_tag(folder)


def report_file(folder: str, name: str) -> Path:
    """Path of one PNG or JSON file of a report.

    Raises
    ------
    KeyError
        For a file that does not exist or a name outside the reports.
    """
    if _is_report_folder(folder) and _FILE.match(name):
        root = report_root().resolve()
        path = (root / folder / name).resolve()
        if root in path.parents and path.is_file():
            return path
    raise KeyError("no such pixel-types file")

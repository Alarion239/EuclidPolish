"""Knee-attribution runs: which input knees a multi-knee model relies on, for
which pixels, over synthetic test fields and real tiles (spec
``docs/superpowers/specs/2026-10-15-knee-attribution-design.md``).

A run is a local job over models × fields. Per field it predicts the model's
SR, classes every HR pixel (truth classes on synthetic fields — star/galaxy
cores, wings, outskirts, saturated, sky — and predicted-brightness bins on real
tiles), samples pixels per class and band, and splits each sampled pixel's
sensitivity over the knees (:mod:`euclid_polish_lab.eval.knee_attribution`),
each input band weighted by its noise σ. The record (``<root>/<id>.json``)
keeps every sample and the per-model aggregates over all fields (the
per-input-band knee split only in the aggregates); each field's SR and LR go
to ``<root>/fields/<id>/`` for the console's field explorer.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import re
import uuid
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from euclid_polish.config import Config
from euclid_polish.image.collection import ImageSet
from euclid_polish.image.core import Image as ImageRecord
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish.io.npz import write_npz
from euclid_polish.io.tolerant import read_json
from euclid_polish.model import Model
from euclid_polish.training.inference import infer_checkpoint_asinh_knees
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval import knee_attribution as ka
from euclid_polish_lab.eval.real_tiles import listing
from euclid_polish_lab.eval.stored_models import locations, milestones, model_list, model_specs, score_store
from euclid_polish_lab.eval.stored_models.networks import load_network
from euclid_polish_lab.io import atomic as atomic_files
from euclid_polish_lab.io.fasrc_cache import records_local_dir
from euclid_polish_lab.observability.cancel import JobCancelled
from euclid_polish_lab.web.helpers import panel

#: 5: noise σ from lag-4 differences (the per-pixel σ of resampled NISP,
#: 2.6× the old lag-1 estimate); 4: uniform sampling, per-sample weights and
#: own-band knee splits, the synthetic truth in the field images, one
#: sampling stream per field; 3: adds the local (3×3 LR) splits;
#: 2: shares weighted by each input band's noise σ (1 weighted per electron).
RECORD_VERSION = 5
_RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
_SLUG = re.compile(r"[^A-Za-z0-9._-]+")
#: Most synthetic test fields a run takes (the universal scores' 100).
MAX_SYNTHETIC = 100
MAX_PER_CLASS = 256
MAX_PER_BAND = 8192
#: How a field's pixels are sampled: per class (``per_class`` of each class
#: present), uniformly (``per_band`` pixels per band, classes as common as
#: they are) or both pooled (``mixed``, weights halved).
SAMPLINGS = ("class", "uniform", "mixed")
#: The pixel classes of each kind of field.
_CLASSES = {"synthetic": ka.TRUTH_CLASSES, "real": ka.REAL_CLASSES}
#: Models a run accepts: multi-knee members, served as universal or member specs.
_KINDS = ("universal", "member", "milestone")


@dataclass(frozen=True)
class Sampling:
    """Which pixels of a field a run samples, and whether it also switches each knee off."""

    per_class: int
    seed: int
    ablation: bool
    mode: str
    per_band: int

    def pick(self, codes: np.ndarray, ref: str) -> dict[str, np.ndarray]:
        """The sampled pixels of one field, from its class codes."""
        rng = field_rng(self.seed, ref)
        if self.mode == "uniform":
            return ka.sample_uniform(codes, self.per_band, rng)
        if self.mode == "mixed":
            return ka.sample_mixed(codes, self.per_class, self.per_band, rng)
        return ka.sample_pixels(codes, self.per_class, rng)


class JobProgress(Protocol):
    """What a job reports to: its progress bar, and whether it has been cancelled."""

    def tick(self, current: int, total: int, label: str = "", /) -> None: ...

    def check_cancelled(self) -> None: ...


def root() -> Path:
    """``<inference>/knee_attribution`` (next to the experiments)."""
    return locations.experiments_root().parent / "knee_attribution"


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def is_run_id(text: str) -> bool:
    """Whether a text has the form of :func:`new_run_id`."""
    return _RUN_ID.fullmatch(text) is not None


def check_run_id(identifier: str) -> str:
    if not is_run_id(str(identifier or "")):
        raise KeyError(f"unknown knee-attribution run {identifier!r}")
    return str(identifier)


def slug(text: str) -> str:
    """A path-safe name for a model spec or a field ref."""
    return _SLUG.sub("__", str(text)).strip("_") or "x"


def _record_path(run_id: str) -> Path:
    return root() / f"{check_run_id(run_id)}.json"


def field_path(run_id: str, model_spec: str, ref: str) -> Path:
    """Where a run keeps the images of one field of one model."""
    return root() / "fields" / check_run_id(run_id) / slug(model_spec) / f"{slug(ref)}.npz"


def _write(record: Mapping[str, Any]) -> None:
    atomic_files.write_json(_record_path(str(record["id"])), record, allow_nan=False)


def get_run(run_id: str) -> dict[str, Any]:
    """One run record (:class:`KeyError` when unknown)."""
    record = read_json(_record_path(run_id))
    if record is None:
        raise KeyError(f"unknown knee-attribution run {run_id!r}")
    return record


@lru_cache(maxsize=1)
def _split(path: Path, _stamp: tuple[int, int]) -> tuple[dict[str, Any], dict[tuple[str, str], bytes]]:
    """A record as the console reads it: the record with its fields without their samples, and
    each field with them as compact JSON by ``(model spec, ref)``. Reading a record takes a
    second, so the last one read is kept until its file changes."""
    record = read_json(path)
    if record is None:
        raise KeyError(f"unknown knee-attribution run {path.stem!r}")
    samples: dict[tuple[str, str], bytes] = {}
    models = {}
    for spec, entry in (record.get("models") or {}).items():
        fields = []
        for row in entry.get("fields") or []:
            count = len((row.get("samples") or {}).get("band") or [])
            whole = {**row, "n_samples": count}
            samples[(spec, str(row.get("ref")))] = json.dumps(whole, separators=(",", ":")).encode()
            fields.append({key: value for key, value in whole.items() if key != "samples"})
        models[spec] = {**entry, "fields": fields}
    return {**record, "models": models}, samples


def _served(run_id: str) -> tuple[dict[str, Any], dict[tuple[str, str], bytes]]:
    path = _record_path(run_id)
    try:
        info = path.stat()
    except OSError as error:
        raise KeyError(f"unknown knee-attribution run {run_id!r}") from error
    return _split(path, (info.st_mtime_ns, info.st_size))


def run_view(run_id: str) -> dict[str, Any]:
    """One run with its aggregates; each field has ``n_samples`` in place of ``samples``
    (:class:`KeyError` when unknown). The dict is shared: do not change it."""
    return _served(run_id)[0]


def field_samples(run_id: str, model_spec: str, ref: str) -> dict[str, Any]:
    """One field of one model with its samples (:class:`KeyError` when there is none)."""
    row = _served(run_id)[1].get((model_spec, ref))
    if row is None:
        raise KeyError(f"run {run_id!r} has no field {ref!r} of model {model_spec!r}")
    return {**json.loads(row), "model": model_spec}


#: A record is tens of MB of samples behind a head of a few hundred characters.
_HEAD_CHARS = 1 << 16
#: Where the samples of a record start. No string of the head can hold it, because JSON escapes quotes.
_SAMPLES = ', "models": {'


def _read_head(path: Path) -> dict[str, Any]:
    """What a record says before its samples: the whole record when no samples start in its first part."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read(_HEAD_CHARS)
        head, samples, _rest = text.partition(_SAMPLES)
        return json.loads(head + "}" if samples else text + handle.read())


def _summary(path: Path) -> dict[str, Any] | None:
    try:
        record = _read_head(path)
    except (OSError, ValueError):
        return None
    params = record.get("params") or {}
    return {"id": record.get("id"), "created": record.get("created"),
            "finished": record.get("finished"), "status": record.get("status"),
            "models": params.get("models", []), "synthetic": params.get("synthetic", 0),
            "tiles": params.get("tiles", []), "per_class": params.get("per_class"),
            "sampling": params.get("sampling", "class"), "per_band": params.get("per_band"),
            "seed": params.get("seed"), "version": record.get("version")}


def list_runs(limit: int = 200) -> list[dict[str, Any]]:
    """Run summaries, newest first, without reading the samples."""
    folder = root()
    if not folder.is_dir():
        return []
    rows = (_summary(path) for path in sorted(folder.glob("*.json"), reverse=True)[:limit])
    return [row for row in rows if row is not None]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

def _knees_of(folder: str) -> tuple[tuple[float, ...] | None, str | None]:
    """The input knees of the network in ``folder``, and ``None``; or no knees and the reason its
    ``origin.json`` cannot be read, so that one damaged file does not hide the other models."""
    try:
        return infer_checkpoint_asinh_knees(folder), None
    except (DamagedFileError, OSError) as error:
        return None, str(error)


def candidate_models() -> list[dict[str, Any]]:
    """The panel's universal and milestone specs (:func:`.panel.panel_specs`)
    with their knees: available when the catalogue runs them and they read
    several knees (a milestone reads its member's knees)."""
    base = locations.ensemble_dir()
    out = []
    for item in panel.panel_specs():
        if item.kind not in _KINDS or len(item.reads) != 1:
            continue
        if item.kind == "milestone":
            member, _ = model_specs.milestone_of(item.reads[0])
            folder = str(milestones.local_root() / member)
        else:
            folder = os.path.join(base, ensemble_registry.member_name(item.reads[0]))
        knees, damaged = _knees_of(folder)
        details = dict(item.details or {})
        reason = damaged or item.reason
        if damaged is None and item.available and (not knees or len(knees) < 2):
            reason = "a single-knee model (nothing to split over knees)"
        out.append({"spec": item.spec, "label": item.label, "kind": item.kind,
                    "knees": [float(q) for q in knees] if knees else [],
                    "depth": details.get("num_res_blocks"),
                    "available": bool(damaged is None and item.available and knees and len(knees) >= 2),
                    "reason": None if (damaged is None and item.available and knees and len(knees) >= 2)
                    else reason})
    return out


def _load(spec: str) -> tuple[ka.KneeNet, Model]:
    """The network of one spec, and as a function of its knees."""
    item = model_list.resolve_spec(spec)
    if item.kind not in _KINDS or len(item.reads) != 1:
        raise ValueError(f"{spec}: not a single multi-knee model")
    model = load_network(item.reads[0]).model
    return ka.KneeNet.from_member(model), model


# --------------------------------------------------------------------------- #
# Fields
# --------------------------------------------------------------------------- #

def synthetic_indices(n: int) -> list[int]:
    """The first ``n`` of the universal scores' test fields (else 0…n−1)."""
    identity = score_store.read_scores().get("identity") or {}
    indices = [int(i) for i in identity.get("indices") or []] or list(range(MAX_SYNTHETIC))
    return indices[:max(0, int(n))]


def _images_at(path: str, indices: Sequence[int]) -> Iterator[ImageRecord | None]:
    """The image of each of the sorted ``indices``, ``None`` where the file lacks it
    (a file holds its images in index order)."""
    images = iter(ImageSet.read(path, num_images=max(indices) + 1))
    image = next(images, None)
    for index in indices:
        while image is not None and (image.index or 0) < index:
            image = next(images, None)
        yield image if image is not None and image.index == index else None


def _synthetic_fields(indices: Sequence[int]
                      ) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """``(ref, lr_e, galaxy_e, star_e)`` per wanted test field, the truth
    components blurred to the target PSF: galaxy = the starless clean scene,
    star = the starfull HR target minus it."""
    if not indices:
        return
    records_dir = records_local_dir()
    wanted = sorted({int(index) for index in indices})
    streams = [_images_at(tfrecord_path(records_dir, kind), wanted)
               for kind in ("dirty_test", "hr_test", "clean_test")]
    fwhm = float(Config.TARGET_PSF_FWHM_ARCSEC)
    for index, lr, hr, clean in zip(wanted, *streams, strict=True):
        if lr is None or hr is None or clean is None:
            continue
        hr_e = np.asarray(hr.data, np.float32)
        clean_e = np.asarray(clean.data, np.float32)
        h = min(hr_e.shape[0], clean_e.shape[0])
        w = min(hr_e.shape[1], clean_e.shape[1])
        hr_e, clean_e = hr_e[:h, :w], clean_e[:h, :w]
        galaxy = np.asarray(blur_target_array(clean_e, fwhm,
                                              pixel_scale_arcsec=hr.pixel_scale_arcsec), np.float32)
        star = np.asarray(blur_target_array(hr_e - clean_e, fwhm,
                                            pixel_scale_arcsec=hr.pixel_scale_arcsec), np.float32)
        # A star between the pixels has negative weights, which only the blur turns into light.
        yield f"test/{index}", np.asarray(lr.data, np.float32), galaxy, np.clip(star, 0.0, None)


def _real_lr(ref: str) -> np.ndarray:
    source, _, identifier = ref.partition("/")
    tile = listing.get_tile(source, identifier)
    if not tile.entry.model_ready:
        raise ValueError(f"{ref}: not a 4-band tile")
    return np.asarray(tile.lr_e, np.float32)


# --------------------------------------------------------------------------- #
# Request
# --------------------------------------------------------------------------- #

def parse_request(form: Mapping[str, Any]) -> dict[str, Any]:
    """Validated run parameters from the POST form (:class:`ValueError`)."""
    specs = model_specs.parse_specs(str(form.get("models", "") or ""))
    if not specs:
        raise ValueError("name at least one multi-knee model (models)")
    usable = {m["spec"]: m for m in candidate_models()}
    for spec in specs:
        row = usable.get(spec)
        if row is None:
            try:
                model_list.resolve_spec(spec)
            except model_list.UnknownModelError as exc:
                raise ValueError(str(exc)) from exc
            raise ValueError(f"{spec}: not a universal or member model")
        if not row["available"]:
            raise ValueError(f"{spec}: {row['reason'] or 'unavailable'}")

    def number(key: str, default: int, lo: int, hi: int) -> int:
        raw = str(form.get(key, "") or "").strip()
        try:
            value = int(raw) if raw else default
        except ValueError as exc:
            raise ValueError(f"{key} must be a whole number") from exc
        if not lo <= value <= hi:
            raise ValueError(f"{key} must lie in [{lo}, {hi}]")
        return value

    synthetic = number("synthetic", 20, 0, MAX_SYNTHETIC)
    per_class = number("per_class", 24, 1, MAX_PER_CLASS)
    per_band = number("per_band", 512, 1, MAX_PER_BAND)
    sampling = str(form.get("sampling", "") or "class").strip().lower()
    if sampling not in SAMPLINGS:
        raise ValueError(f"sampling must be one of {', '.join(SAMPLINGS)}")
    seed = number("seed", 0, 0, 2 ** 31 - 1)
    tiles = [f"{s}/{i}" for s, i in listing.parse_refs(str(form.get("tiles", "") or ""))]
    for ref in tiles:
        source, _, identifier = ref.partition("/")
        try:
            listing.get_entry(source, identifier)
        except Exception as exc:  # noqa: BLE001 — an unknown tile is a 400
            raise ValueError(f"{ref}: {exc}") from exc
    if synthetic == 0 and not tiles:
        raise ValueError("pick synthetic test fields or real tiles")
    ablation = str(form.get("ablation", "1")).strip().lower() not in ("0", "false", "no")
    return {"models": specs, "synthetic": synthetic, "tiles": tiles,
            "per_class": per_class, "seed": seed, "ablation": ablation,
            "sampling": sampling, "per_band": per_band}


# --------------------------------------------------------------------------- #
# The job
# --------------------------------------------------------------------------- #

def field_rng(seed: int, ref: str) -> np.random.Generator:
    """One field's sampling stream, from the seed and the field alone: every
    model of a run (and any run with the same seed) draws the same uniform
    pixels of a field, so models can be compared pixel by pixel."""
    return np.random.default_rng([int(seed), zlib.crc32(str(ref).encode("utf-8"))])


def _round(values: np.ndarray, digits: int) -> list:
    return np.round(np.asarray(values, np.float64), digits).tolist()


def _field_samples(net: ka.KneeNet, lr_e: np.ndarray, picked: Mapping[str, np.ndarray], values: np.ndarray,
                   class_names: Sequence[str], *, ablation: bool, sigma_e: np.ndarray
                   ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """One field's samples: ``(JSON row samples, numpy part for aggregate)``.
    The per-input knee splits (C × K per sample) and the local band shares
    only go to the part: they would multiply the record's size. Each row
    keeps its own band's knee split (``knee_share_own`` and
    ``knee_share_own_local``: the split of the input band it predicts, the
    one comparable across retrains) and its ``weight`` (field pixels it
    stands for)."""
    shares = ka.attribute(net, lr_e, picked, ablation=ablation, sigma_e=sigma_e)
    band, y, x = picked["band"], picked["y"], picked["x"]
    value_e = values[y, x, band].astype(np.float64)
    rows = np.arange(band.size)
    own = shares["knee_share_by_input"][rows, band]
    own_local = shares["knee_share_by_input_local"][rows, band]
    part = {"band": band, "code": picked["code"], "value_e": value_e,
            "knee_share": shares["knee_share"], "band_share": shares["band_share"],
            "knee_share_by_input": shares["knee_share_by_input"],
            "knee_share_local": shares["knee_share_local"],
            "band_share_local": shares["band_share_local"],
            "knee_share_by_input_local": shares["knee_share_by_input_local"],
            "ablation_share": shares.get("ablation_share",
                                         np.zeros_like(shares["knee_share"]))}
    row = {"band": band.astype(int).tolist(), "y": y.astype(int).tolist(),
           "x": x.astype(int).tolist(),
           "class": [class_names[int(c)] for c in picked["code"]],
           "value_e": _round(value_e, 4),
           "weight": _round(picked["weight"], 3),
           "knee_share": _round(shares["knee_share"], 4),
           "knee_share_own": _round(own, 4),
           "knee_share_own_local": _round(own_local, 4),
           "knee_share_local": _round(shares["knee_share_local"], 4),
           "ablation_share": _round(part["ablation_share"], 4),
           "band_share": _round(shares["band_share"], 4),
           "sensitivity": _round(shares["sensitivity"], 6)}
    return row, part


def _save_field(run_id: str, spec: str, ref: str, sr_e: np.ndarray, lr_e: np.ndarray,
                truth_e: np.ndarray | None = None) -> str:
    """The field's SR and LR (and a synthetic field's truth, for the pixel
    types' stamps) as float16 display copies."""
    path = field_path(run_id, spec, ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    limit = float(np.finfo(np.float16).max)                 # display copies: clip, never inf
    planes = {"sr": sr_e, "lr": lr_e} | ({} if truth_e is None else {"truth": truth_e})
    with atomic_files.temporary_sibling(path, suffix=".tmp.npz") as tmp:
        write_npz(tmp, {k: np.clip(v, -limit, limit).astype(np.float16) for k, v in planes.items()},
                  compressed=True)
        os.replace(tmp, path)
    return (f"/api/knee-attribution/{run_id}/field/{slug(spec)}/{slug(ref)}.png")


def _one_field(run_id: str, spec: str, net: ka.KneeNet, member: Model, ref: str, lr_e: np.ndarray | None,
               truth: tuple[np.ndarray, np.ndarray] | None, sampling: Sampling
               ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """One field of one model: ``(the record's field row, the aggregate part)``.

    A synthetic field classes its pixels by ``truth`` (galaxies, stars). A real tile has no truth and is
    classed by the predicted image; its ``lr_e`` is None and is read here.
    """
    # One clean LR for the SR, the classes and the attribution alike (a
    # non-finite pixel would turn the SR around it into NaN).
    lr_e = np.nan_to_num(np.asarray(_real_lr(ref) if lr_e is None else lr_e, np.float32),
                         nan=0.0, posinf=0.0, neginf=0.0)
    sr_e = np.asarray(member.upsample_array(lr_e), np.float32)
    if truth is not None:
        kind = "synthetic"
        h, w = sr_e.shape[:2]
        galaxy, star = truth
        codes, values = ka.truth_classes(galaxy[:h, :w], star[:h, :w], lr_e)
    else:
        kind = "real"
        codes, values = ka.real_classes(sr_e, lr_e)
    sigma_e = ka.noise_sigma(lr_e)
    row, part = _field_samples(net, lr_e, sampling.pick(codes, ref), values, _CLASSES[kind],
                               ablation=sampling.ablation, sigma_e=sigma_e)
    image = _save_field(run_id, spec, ref, sr_e, lr_e, None if truth is None else values)
    return ({"ref": ref, "kind": kind, "shape": list(sr_e.shape[:2]), "image": image,
             "noise_sigma_e": _round(sigma_e, 4), "samples": row}, part)


def job_knee_attribution(cap: JobProgress, *, run_id: str, models: Sequence[str], synthetic: int,
                         tiles: Sequence[str], per_class: int, seed: int,
                         ablation: bool = True, sampling: str = "class",
                         per_band: int = 512) -> dict[str, Any]:
    """The job: every model over every field, the record rewritten after each
    model; ``{run_id, status, errors}``. A cancelled run keeps the models it
    finished, status ``cancelled``."""
    pixels = Sampling(int(per_class), int(seed), bool(ablation), str(sampling), int(per_band))
    record: dict[str, Any] = {
        "version": RECORD_VERSION, "id": run_id,
        "created": datetime.now(UTC).isoformat(), "finished": None, "status": "running",
        "params": {"models": list(models), "synthetic": int(synthetic), "tiles": list(tiles),
                   "per_class": pixels.per_class, "seed": pixels.seed, "ablation": pixels.ablation,
                   "sampling": pixels.mode, "per_band": pixels.per_band},
        "models": {}, "errors": {}}
    _write(record)
    try:
        _run_models(cap, record, run_id, models, synthetic_indices(synthetic), tiles, pixels)
    except (JobCancelled, KeyboardInterrupt):
        record["status"] = "cancelled"
        raise
    except Exception as exc:
        # Never leave a dead run saying "running": reports refuse those forever.
        record["status"] = "failed"
        record["errors"]["_run"] = f"{type(exc).__name__}: {exc}"
        raise
    else:
        record["status"] = "done" if record["models"] else "failed"
    finally:
        record["finished"] = datetime.now(UTC).isoformat()
        _write(record)
    return {"run_id": run_id, "status": record["status"], "errors": record["errors"]}


def _run_models(cap: JobProgress, record: dict[str, Any], run_id: str, models: Sequence[str],
                indices: Sequence[int], tiles: Sequence[str], sampling: Sampling) -> None:
    """Every model over every field into ``record`` (rewritten after each model)."""
    n_fields = len(indices) + len(tiles)
    total = max(1, len(models) * n_fields)
    done = 0
    for spec in models:
        try:
            net, member = _load(spec)
        except Exception as exc:  # noqa: BLE001 — one model never stops the others
            record["errors"][spec] = f"{type(exc).__name__}: {exc}"
            done += n_fields
            continue
        entry: dict[str, Any] = {"knees": list(net.knees), "bands": list(Config.LR_INPUT_BAND_NAMES),
                                 "depth": net.depth, "aggregate": {}, "fields": []}
        parts: dict[str, list[dict[str, np.ndarray]]] = {"synthetic": [], "real": []}

        fields = itertools.chain(
            ((ref, lr_e, (galaxy, star)) for ref, lr_e, galaxy, star in _synthetic_fields(indices)),
            ((ref, None, None) for ref in tiles))
        for ref, lr_e, truth in fields:
            cap.check_cancelled()
            cap.tick(done, total, f"{spec}: {ref}")
            try:
                field, part = _one_field(run_id, spec, net, member, ref, lr_e, truth, sampling)
                entry["fields"].append(field)
                parts[field["kind"]].append(part)
            except Exception as exc:  # noqa: BLE001 — one field never stops the run
                record["errors"][f"{spec}|{ref}"] = f"{type(exc).__name__}: {exc}"
            done += 1
        for kind, kind_parts in parts.items():
            if kind_parts:
                entry["aggregate"][kind] = ka.aggregate(kind_parts, _CLASSES[kind], len(entry["bands"]),
                                                        net.knees)
        record["models"][spec] = entry
        _write(record)
    cap.tick(total, total, "done")


# --------------------------------------------------------------------------- #
# Field images
# --------------------------------------------------------------------------- #

def field_png(run_id: str, model_slug: str, ref_slug: str, *, band: str = "VIS",
              layer: str = "sr") -> bytes:
    """A stored field as an 8-bit asinh-scaled PNG (rows as stored, so the
    samples' ``(y, x)`` index it directly; LR shown at its own size)."""
    path = root() / "fields" / check_run_id(run_id) / slug(model_slug) / f"{slug(ref_slug)}.npz"
    if not path.is_file():
        raise KeyError("no such field image")
    bands = list(Config.LR_INPUT_BAND_NAMES)
    if band not in bands:
        raise ValueError(f"band must be one of {bands}")
    if layer not in ("sr", "lr"):
        raise ValueError("layer must be sr or lr")
    with np.load(path) as stored:
        plane = np.asarray(stored[layer][..., bands.index(band)], np.float32)
    plane = np.nan_to_num(plane, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(plane, [1.0, 99.7])
    scale = max(float(hi - lo), 1e-6)
    stretched = np.arcsinh(np.clip(plane - lo, 0.0, None) / (0.02 * scale)) / np.arcsinh(50.0)
    img8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img8, mode="L").save(buf, format="PNG")
    return buf.getvalue()

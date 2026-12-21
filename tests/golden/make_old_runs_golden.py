"""Record how the code reads the files of old runs: ``origin.json``, checkpoint stamps and provenance sidecars.

The files are in ``tests/fixtures/old_runs``:

``members/member_257``, ``member_258``, ``member_279``
    ``origin.json`` and ``provenance.json`` of the lab's networks (279 is the production model).
``members/member_269``
    A run of 22 November that predates ``blank_pixels`` and ``real_equivariance_mask``.
``members/member_291``
    The network of the viewer, with every data option of December (no stamp: the copy came from a milestone).
``members/member_10``, ``member_100``
    No older network is left on this machine. These two have the keys and the order that the writer wrote at
    commit fd1bb658 (July, POLISH at the default knee) and 7f9e8ca1 (September, POLISH at one recorded knee),
    with invented seeds and times.
``prov``, ``records``
    One sidecar of a training, a generation and an inference run, two sidecars of sky records, and a record
    file with the header and the stamp of a real record around 3 x 3 blank pixels.

Absolute paths of the cluster were replaced by ``/data/EuclidPolish``. The weights are not part of the fixtures:
each case writes a tiny random network of the right shape next to the copied files.

For each member the reference holds the recipe it records, the model spec and the network that loading reads
from it, what a continued or forked run of ``scripts/train_ensemble.py`` takes from it (with the command that
the console's Train page writes), and what the console shows of it. For the provenance files it holds what the
provenance API reads: ids, kinds, parents and the inputs of the staleness check.

Rewrite the reference with ``python -m tests.golden.make_old_runs_golden``, and only when a change is intended.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import tensorflow as tf
from astropy.io import fits

import euclid_polish as ep
from euclid_polish.cli import app
from euclid_polish.image.tfio import deserialize_image
from euclid_polish.inference import read_model_spec, training_record
from euclid_polish.model import Model
from euclid_polish.provenance.checkpoint import model_id_of_checkpoint, read_checkpoint_provenance
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.lineage import Lineage
from euclid_polish.provenance.records import record_from_dict
from euclid_polish.provenance.store import ProvStore
from euclid_polish.training import inference as checkpoint_facts
from euclid_polish.training.recipe import TrainingRecipe, recorded_settings
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.sr_provenance import write_sr_provenance
from euclid_polish_lab.eval.stored_models import checkpoints, model_details
from euclid_polish_lab.web.helpers import model_table, provenance_index, training_jobs
from tests._inference_fixtures import save_checkpoint
from tests.golden import make_member_training_golden, make_training_commands_golden

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "old_runs"
REFERENCE = Path(__file__).with_name("old_runs.json")
MEMBERS = tuple(sorted(path.name for path in (FIXTURES / "members").iterdir()))
#: Folders below a member that read the member's ``origin.json``.
TRACKS = ("loss_best", "final", "milestones/step_000200000")
#: The tiny networks: one band per channel at one knee, or the 8 knees of EuclidPOLISH with a learned head.
_POLISH_NETWORK = {"nchan_in": 4, "nchan_out": 4}
_EUCLID_POLISH_NETWORK = {"nchan_in": 32, "nchan_out": 4, "input_knees": 8, "learned_output_knee": 10.0,
                          "learned_knee_bounds": (0.01, 1.0e4)}
_FOLDER = "<folder>"
_STAGED_RECORDS = re.compile(r"euclid_records_\w+")


def origin_of(member: str) -> dict[str, Any]:
    """The copied ``origin.json`` of a member."""
    return json.loads((FIXTURES / "members" / member / "origin.json").read_text(encoding="utf-8"))


def _outcome(read: Callable[[], Any]) -> dict[str, Any]:
    """``{"value": ...}``, or ``{"error": ...}`` with the type and the message of what it raised."""
    try:
        return {"value": read()}
    except (Exception, SystemExit) as error:  # an error is an outcome the reference keeps
        return {"error": f"{type(error).__name__}: {error}"}


def _plain(value: Any, folder: Path | None = None) -> Any:
    """``value`` as JSON has it, with the temporary folder as ``<folder>`` and without the random name of the
    folder that the training script copies the records to."""
    text = json.dumps(value, default=str, ensure_ascii=False)
    if folder is not None:
        text = text.replace(str(folder.resolve()), _FOLDER).replace(str(folder), _FOLDER)
    return json.loads(_STAGED_RECORDS.sub("euclid_records", text))


@contextlib.contextmanager
def member_folder(member: str) -> Iterator[Path]:
    """A copy of the member's files with a tiny network in it and in each of :data:`TRACKS`."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "ensemble" / member
        shutil.copytree(FIXTURES / "members" / member, folder)
        network = _EUCLID_POLISH_NETWORK if origin_of(member).get("asinh_knees") else _POLISH_NETWORK
        for track in ("", *TRACKS):
            save_checkpoint(folder / track, **network)
        yield folder


# -- what the files say -- #

def recipe_facts(member: str) -> dict[str, Any]:
    """The settings of the run as :mod:`euclid_polish.training.recipe` reads them."""
    origin = origin_of(member)
    recipe = _outcome(lambda: TrainingRecipe.from_origin(origin))
    out = {"recorded_settings": _outcome(lambda: recorded_settings(origin)),
           "from_origin": _outcome(lambda: recipe["value"].to_dict()) if "value" in recipe else recipe}
    if "value" in recipe:
        out["origin_of_a_fork"] = _outcome(lambda: recipe["value"].to_origin(op="fork",
                                                                           forked_from=f"{member}·psnr"))
    return out


def _checkpoint_facts(folder: Path) -> dict[str, Any]:
    """What :mod:`euclid_polish.training.inference` reads of ``origin.json`` for one checkpoint folder."""
    readers = {
        "asinh_knee": checkpoint_facts.infer_checkpoint_asinh_knee,
        "asinh_knees": checkpoint_facts.infer_checkpoint_asinh_knees,
        "output_knee_start": checkpoint_facts.infer_checkpoint_output_knee_start,
        "artifact_mask": checkpoint_facts.infer_checkpoint_artifact_mask,
        "refuse_starless": checkpoint_facts.refuse_starless,
        "model_spec": lambda path: read_model_spec(path).to_dict(),
        "training_record_keys": lambda path: list(training_record(path)),
    }
    return {name: _outcome(lambda read=read: read(str(folder))) for name, read in readers.items()}


def loading_facts(member: str) -> dict[str, Any]:
    """The spec, the network and the description that loading the member reads from its files."""
    with member_folder(member) as folder:
        def network() -> dict[str, Any]:
            model = Model.load(folder)
            return {"network_settings": dataclasses.asdict(model.network_settings), "id": model.id}

        def described() -> str:
            # The folder of the network starts the description, so the model stands at a fixed name.
            return app._describe_model(str(folder))

        out = {
            "member": _checkpoint_facts(folder),
            **{track: _checkpoint_facts(folder / track) for track in TRACKS},
            "Model.load": _outcome(network),
            "load_model spec": _outcome(lambda: ep.load_model(folder).spec.to_dict()),
            "cli info": _outcome(described),
            "checkpoint stamp": _outcome(lambda: _stamp(folder)),
        }
        return _plain(out, folder.parent)


def _stamp(folder: Path) -> dict[str, Any] | None:
    stamp = read_checkpoint_provenance(str(folder))
    return None if stamp is None else {"stamp": stamp.to_dict(), "model_id": str(model_id_of_checkpoint(str(folder)))}


# -- what continuing or forking it uses -- #

def console_form(member: str, mode: str) -> dict[str, str]:
    """The form of the Train page that continues or forks ``member``. A fork names the loss of its source, as
    the page does: its default, l1, is that of POLISH."""
    batch = {**make_training_commands_golden.BATCH, **make_training_commands_golden.FAST}
    if mode == "continue":
        return {"mode": "continue", "members": member, "continue_basis": "extra", "extra_steps": "500", **batch}
    return {"mode": "fork", "fork_from": member, "fork_track": "psnr", "count": "1", "steps": "1000",
            "loss": origin_of(member)["loss_norm"], **batch}


def _script_arguments(command: list[str]) -> list[str]:
    """The arguments of a console command for :func:`make_member_training_golden.run_case`: without the
    program, and with the star prior as the file that the case writes instead of the text of the console."""
    arguments = list(command[1:])
    at = arguments.index("--star-prior-json")
    del arguments[at:at + 2]
    return arguments


def run_facts(member: str) -> dict[str, Any]:
    """The console command that continues or forks the member, and what the script decides from it."""
    origins = {name: origin_of(name) for name in MEMBERS}
    out = {}
    for mode in ("continue", "fork"):
        command = make_training_commands_golden.command(console_form(member, mode))
        with mock.patch.dict(make_member_training_golden.ORIGINS, origins, clear=True):
            run = _outcome(lambda command=command: make_member_training_golden.run_case(_script_arguments(command)))
        out[mode] = {"console command": command, "train_ensemble": run}
    return out


# -- what the console shows of it -- #

def console_facts(member: str) -> dict[str, Any]:
    """The rows and verdicts of the console that come from ``origin.json``."""
    origin = origin_of(member)
    with member_folder(member) as folder:
        row = _outcome(lambda: model_table._row(member, str(folder), model_details.read_origin(str(folder)), None))
        if "value" in row:
            row["value"].pop("size_mb")         # the size of the tiny network, not of the record
        fork = {"mode": "fork", "member_names": ["member_900"], "params": {"fork_from": member}}
        out = {
            "is_universal_origin": ensemble_registry.is_universal_origin(origin),
            "member_is_starless": _outcome(lambda: ensemble_registry.member_is_starless(str(folder))),
            "models row": row,
            "fork inherits": _outcome(lambda: training_jobs.ledger_member_recipes([fork], base=str(folder.parent))),
            "unrunnable_reason": _outcome(lambda: checkpoints.unrunnable_reason(str(folder), "fingerprint")),
        }
        return _plain(out, folder.parent)


# -- provenance -- #

def _sidecars() -> list[Path]:
    return sorted(path for path in FIXTURES.rglob("*.json") if path.parent.name in ("prov", "records"))


def sidecar_facts() -> dict[str, Any]:
    """Each sidecar as :func:`record_from_dict` reads it."""
    out = {}
    for path in _sidecars():
        stored = json.loads(path.read_text(encoding="utf-8"))
        record = record_from_dict(stored)
        out[path.name] = {
            "round_trip_equal": record.to_dict() == stored,
            "id": str(record.id), "kind": record.kind, "class": type(record).__name__,
            "parents": [str(item) for item in record.parents],
            "produced_by": str(getattr(record, "produced_by", None)),
            "inputs": [str(item) for item in getattr(record, "inputs", ())],
            "seed": getattr(record, "seed", None),
            "config": getattr(getattr(record, "config", None), "config_type", None),
        }
    return out


def _lineage_facts(store: ProvStore, ids: list[str], current: ProvId) -> dict[str, Any]:
    lineage = Lineage(store)
    return {pid: {"ancestors": sorted(map(str, lineage.ancestors(ProvId(pid)))),
                  "descendants": sorted(map(str, lineage.descendants(ProvId(pid)))),
                  "model_of": str(lineage.model_of(ProvId(pid))),
                  "is_stale": lineage.is_stale(ProvId(pid), current)} for pid in ids}


def _console_index(root: Path) -> dict[str, Any]:
    index = provenance_index.build_index(prov_dir=str(root / "prov"), data_dirs=[str(root / "records")],
                                         ckpt_root=str(root / "members"), current_models=[])
    keys = ("kind", "source", "category", "status", "format", "label", "git", "dirty", "config_type", "seed",
            "produced_by", "parents", "inputs", "outputs", "member")
    return {"counts": index.counts(),
            "entries": {pid: {key: entry[key] for key in keys} | {"verdict": index.verdict(pid),
                                                                   "models": index.models_of(pid)}
                        for pid, entry in sorted(index.entries.items())}}


def _record_file(root: Path) -> dict[str, Any]:
    raw = next(iter(tf.data.TFRecordDataset(str(root / "records" / "dirty_validate.tfrecord"))))
    image = deserialize_image(raw)
    return {"band_names": list(image.band_names), "role": image.role.value, "index": image.index,
            "subset": image.subset, "is_clean": image.is_clean, "pixel_scale_arcsec": image.pixel_scale_arcsec,
            "shape": list(image.data.shape), "stamp": None if image.stamp is None else image.stamp.to_dict()}


def _sr_product(root: Path, store: ProvStore, current: ProvId) -> dict[str, Any]:
    """Staleness of a product made now by an old network: its parents and the verdict of the library."""
    folder = root / "members" / "member_279"
    stamp = write_sr_provenance(fits.Header(), checkpoint_dir=str(folder), sr_fits_path=str(root / "sr" / "SR.fits"),
                                store=store, git={"short": "0000000"})
    lineage = Lineage(store)
    return {"parents": [str(item) for item in stamp.parents],
            "model_of": str(lineage.model_of(stamp.id)),
            "is_stale against member_279": lineage.is_stale(stamp.id, current),
            "is_stale against another model": lineage.is_stale(stamp.id, ProvId("12345678"))}


def provenance_facts() -> dict[str, Any]:
    """What the provenance store, the lineage and the console read of the copied files."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "old_runs"
        shutil.copytree(FIXTURES, root)
        store = ProvStore(str(root / "prov"), [str(root / "prov"), str(root / "records"), str(root / "members")],
                          create=False)
        current = model_id_of_checkpoint(str(root / "members" / "member_279"))
        assert current is not None
        ids = sorted(str(record.id) for record in store.all_records())
        stamped = sorted(str(model_id_of_checkpoint(str(folder))) for folder in (root / "members").iterdir()
                         if (folder / "provenance.json").is_file())
        out = {
            "sidecars": sidecar_facts(),
            "indexed": ids,
            "stamped": stamped,
            # A checkpoint stamp reserves its id; the generation run of the records is not in the copy.
            "exists": {pid: store.exists(ProvId(pid)) for pid in [*ids, *stamped, "36b5283e"]},
            "find": {kind: sorted(str(record.id) for record in store.find(kind=kind))
                     for kind in ("trainingrun", "generationrun", "inferencerun", "skytfrecordartifact")},
            "lineage": _lineage_facts(store, ids, current),
            "record file": _record_file(root),
            "console index": _console_index(root),
            "sr product": _sr_product(root, store, current),
        }
        return _plain(out, root)


def describe() -> dict[str, Any]:
    """Everything the reference holds."""
    members = {}
    for member in MEMBERS:
        with contextlib.redirect_stdout(io.StringIO()):
            members[member] = {"origin": origin_of(member), "recipe": _plain(recipe_facts(member)),
                               "loading": loading_facts(member), "runs": _plain(run_facts(member)),
                               "console": console_facts(member)}
    return {"members": members, "provenance": provenance_facts()}


def main() -> None:
    """Write the reference file."""
    REFERENCE.write_text(json.dumps(describe(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

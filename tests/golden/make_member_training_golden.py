"""Golden cases of ``scripts/train_ensemble.py``: argv -> specs, ``origin.json``, Model keywords, printed lines.

A stand-in model records its arguments, so no case trains. The flags, the keys of ``origin.json`` and the printed
lines are read by the console, by job files and by members trained years apart.

Rewrite the reference with ``python -m tests.golden.make_member_training_golden``, and only when a change is
intended.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.forward.record_sets.description import RecordedScenes
from euclid_polish.forward.record_sets.observation import RecordedObservation
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.training.origin import write_origin
from euclid_polish.training.settings import FACTS, NetworkSettings
from euclid_polish_lab import ensemble
from euclid_polish_lab.training import members
from euclid_polish_lab.training.members import CHANGED_PREFIX, MemberTrainSpec
from scripts import train_ensemble
from tests.golden.old_defaults import with_old_flags

#: The record files of the runs are empty. This is what they would say about themselves.
RECORDED_AS_TRAINED = RecordedObservation({}, "shared", complete=True, psf_kernels={})
REFERENCE = Path(__file__).with_name("member_training.json")
STEP = 2000

_EIGHT = "0.001,0.01,0.1,1,10,100,1000,10000"
_UNIVERSAL = ["--asinh-knees", _EIGHT, "--learn-output-knee", "--knee-loss", "balanced"]
_LIVE = ["--forward-onthefly", "1"]
#: The balanced l2 loss at every knee.
_EUCLID = [*_UNIVERSAL, "--loss", "l2"]
_ADD = ["--mode", "add", "--count", "1", "--steps", "10000", "--base-seed", "7"]

#: A member like the production model, and older ones that record less.
ORIGINS: dict[str, dict[str, Any]] = {
    "member_30": {
        "op": "fork", "forked_from": "member_20·psnr", "seed": 11, "target_steps": 900000, "num_res_blocks": 16,
        "asinh_knee": None, "target_psf_fwhm_arcsec": 0.066, "loss_norm": "l2", "noise_aug": 0.0,
        "bootstrap": None, "forward_onthefly": True, "batch_size": 4, "psf_subset": 64, "crops_per_field": 8,
        "hr_crop_size": 256, "psf_warp_prob": 1.0, "psf_warp_alpha_max": 5.0, "psf_warp_sigma": 3.0,
        "saturation_mask_prob": 0.5, "icnr": False, "starless": False, "jit_compile": True,
        "mixed_precision": True, "asinh_knees": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
        "knee_loss": "balanced", "loss_floor": 1.0,
        "learned_output_knee": {"init_e": 10.0, "min_e": 0.01, "max_e": 10000.0}, "blank_pixels": "dr1",
        "isotropy_penalty": 0.5, "isotropy_knee": 0.01, "isotropy_scales": [[128.0, 2.0, 3.0, 1.0],
                                                                             [128.0, 3.0, 6.0, 1.0]],
        "isotropy_tolerance": 0.05, "real_equivariance": 0.3, "real_equivariance_tiles": "tiles.npy",
        "real_equivariance_batch": 2, "real_equivariance_ramp": [0.2, 0.4], "real_equivariance_mask": [4, 4]},
    "member_31": {
        "num_res_blocks": 16, "loss_norm": "l2", "target_psf_fwhm_arcsec": 0.0, "forward_onthefly": True,
        "asinh_knees": [0.1, 1.0, 10.0], "knee_loss": "balanced", "learned_output_knee": {"init_e": 0.1},
        "noise_texture_jitter": True, "galaxy_blur_prob": 0.5, "galaxy_blur_fwhm_max": 0.3,
        "galaxy_flux_scale_prob": 0.05, "smooth_light_prob": 0.2, "nisp_artefacts": "mask",
        "bright_stars": "far,nisp_taper", "isotropy_penalty": 0.5, "real_equivariance": 0.1,
        "real_equivariance_tiles": "tiles.npy"},
    "member_32": {"num_res_blocks": 32, "loss_norm": "l2", "asinh_knee": 30.0, "starless": False},
    "member_33": {"num_res_blocks": 16, "loss_norm": "l1", "noise_aug": 0.0, "bootstrap": None},
}

CASES: dict[str, list[str]] = {
    "defaults": ["--base-seed", "7"],
    "readme_production": [
        "--mode", "add", "--count", "1", "--steps", "1900000", "--base-seed", "7", "--loss", "l2",
        "--num-res-blocks", "16", "--asinh-knees", _EIGHT, "--output-knee", "10", "--learn-output-knee",
        "--knee-loss", "balanced", "--isotropy-penalty", "0.5", "--isotropy-knee", "0.01", "--xla", "--bf16",
        "--forward-onthefly", "1", "--batch-size", "4"],
    "readme_member_spec": [
        "--mode", "add", "--count", "2", "--steps", "200000", "--base-seed", "7", "--loss", "l2", *_LIVE,
        "--batch-size", "4", "--num-res-blocks", "16", "--xla", "--bf16", "--member-spec", json.dumps([
            {"asinh_knees": [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000], "learn_output_knee": True,
             "knee_loss": "balanced", "isotropy_penalty": 0.5}, {"asinh_knee": 30}])],
    "readme_continue": ["--mode", "continue", "--members", "member_30", "--target-steps", "100000", *_LIVE,
                        "--base-seed", "7"],
    "one_knee": [*_ADD, "--member-names", "member_40", "--loss", "l2", "--asinh-knee", "30", "--icnr",
                 "--starless", "0", "--target-psf-fwhm-arcsec", "0", "--num-res-blocks", "8"],
    "observation_and_scene_options": [
        *_ADD, *_LIVE, "--noise-aug", "0", "--bootstrap", "0", "--psf-subset", "16", "--crops-per-field", "4",
        "--hr-crop-size", "128", "--psf-warp-prob", "0.5", "--psf-warp-alpha-max", "5", "--psf-warp-sigma", "2",
        "--saturation-mask-prob", "0.5", "--noise-texture-jitter", "--galaxy-blur-prob", "0.5",
        "--galaxy-blur-fwhm-max", "0.3", "--galaxy-flux-scale-prob", "0.05", "--smooth-light-prob", "0.2",
        "--nisp-artefacts", "real", "--blank-pixels", "dr1", "--bright-stars", "on"],
    "penalties_of_euclid_polish": [
        *_ADD, *_EUCLID, *_LIVE, "--isotropy-penalty", "0.5", "--isotropy-knee", "0.1",
        "--isotropy-scales", "128:2:3,64:3:21:0.5", "--isotropy-tolerance", "0",
        "--real-equivariance", "0.3", "--real-equivariance-tiles", "tiles.npy", "--real-equivariance-batch", "2",
        "--real-equivariance-ramp", "0.1,0.2", "--real-equivariance-mask", "2,3"],
    "member_spec_all_keys": [*_ADD, "--count", "2", "--member-spec", json.dumps([
        {"seed": 99, "num_res_blocks": 4, "loss": "l2", "asinh_knees": [0.1, 1, 10], "output_knee": 1,
         "learn_output_knee": True, "icnr": True, "knee_loss": "balanced", "loss_floor": 0.5,
         "forward_onthefly": True, "psf_subset": 8, "psf_warp_prob": 0.25, "psf_warp_alpha_max": 4,
         "psf_warp_sigma": 1.5, "saturation_mask_prob": 0.1, "noise_texture_jitter": True, "noise_aug": 0,
         "nisp_artefacts": "mask", "blank_pixels": "q1", "bright_stars": "far,infield", "crops_per_field": 2,
         "hr_crop_size": 64, "bootstrap": 0, "starless": False, "galaxy_blur_prob": 0.1,
         "galaxy_blur_fwhm_max": 0.2, "galaxy_flux_scale_prob": 0.1, "smooth_light_prob": 0.1,
         "isotropy_penalty": 0.25, "isotropy_knee": 1, "isotropy_scales": [[64, 3, 21], [32, 2, 4, 0.5]],
         "isotropy_tolerance": 0.1, "real_equivariance": 0.1, "real_equivariance_tiles": "tiles.npy",
         "real_equivariance_batch": None, "real_equivariance_ramp": [0, 1], "real_equivariance_mask": [0, 0],
         "xla": True, "bf16": False},
        {"asinh_knee": 10, "bf16": True}])],
    "run_settings": [
        *_ADD, "--batch-size", "2", "--evaluate-every", "500", "--milestones", "5000,1000", "--lr-peak", "1e-3",
        "--lr-final", "1e-5", "--lr-warmup-steps", "100", "--plateau-lr-enabled", "1", "--plateau-lr-factor",
        "0.25", "--plateau-lr-patience", "3000", "--plateau-lr-min-delta", "0.1", "--plateau-lr-min-delta-rel",
        "0.02", "--plateau-lr-cooldown", "1000", "--plateau-lr-min-lr", "1e-7", "--plateau-lr-metric",
        "psnr_stretched", "--plateau-rollback-min-gap", "0.5", "--plateau-lr-recovery", "0"],
    "continue_members_that_record_less": [
        "--mode", "continue", "--members", "member_31,member_32,member_33", "--extra-steps", "500", *_LIVE,
        "--base-seed", "7"],
    "continue_with_changes": [
        "--mode", "continue", "--members", "member_30", "--extra-steps", "500", *_LIVE, "--base-seed", "7",
        "--member-spec", json.dumps([{"loss": "l2", "isotropy_penalty": 0.1, "xla": False, "loss_floor": 0.5,
                                      "blank_pixels": "q1", "seed": 3}])],
    "continue_to_a_reached_target": ["--mode", "continue", "--members", "member_30", "--target-steps", "1000"],
    "fork_with_penalties": [
        "--mode", "fork", "--fork-from", "member_30", "--count", "1", "--steps", "900000", "--base-seed", "7",
        "--loss", "l2", "--output-knee", "10", *_UNIVERSAL, *_LIVE, "--loss-floor", "1", "--isotropy-penalty",
        "0.5", "--real-equivariance", "0.3", "--real-equivariance-tiles", "tiles.npy", "--xla", "--bf16"],
}


class RecordingModel:
    """Stands in for ``Model``: keeps its arguments and takes a recorded network from ``origin.json``."""

    calls: list[dict[str, Any]] = []

    def __init__(self, checkpoint_dir: str, **kwargs: Any) -> None:
        self.folder = Path(checkpoint_dir)
        self.call = {"member": self.folder.name, "model": kwargs}
        self.calls.append(self.call)
        source = Path(kwargs.get("init_weights_from") or checkpoint_dir) / "origin.json"
        recorded = json.loads(source.read_text()) if source.exists() else {}
        known = {name: recorded.get(name) or kwargs.get(name)
                 for name in ("num_res_blocks", "asinh_knee", "asinh_knees")}
        learned = recorded.get("learned_output_knee") or {}
        self.network_settings = NetworkSettings(
            **known, learn_output_knee=bool(known["asinh_knees"]), icnr=kwargs.get("icnr", False),
            output_knee=learned.get("init_e") or kwargs.get("output_knee"))

    def train(self, lr_path: str, hr_path: str, *, origin: dict[str, Any] | None, **kwargs: Any) -> None:
        if origin is not None:
            write_origin(self.folder, origin)
        self.call["train"] = {"lr_path": lr_path, "hr_path": hr_path, **kwargs}


def _plain(value: Any, folder: str) -> Any:
    """``value`` as JSON has it, without the temporary folder and without functions."""
    if callable(value):
        return "<function>"
    return json.loads(json.dumps(value).replace(folder, "<tmp>"))


def _spec(spec: MemberTrainSpec) -> dict[str, Any]:
    """A job as the reference has it: settings under their keyword of ``Model.train``, no depth as null."""
    return {FACTS[name].keyword if name in FACTS else name: value for name, value in dataclasses.asdict(spec).items()} | {
        "num_res_blocks": spec.num_res_blocks or None}


def run_case(argv: list[str]) -> dict[str, Any]:
    """Run the script with ``argv`` on fake members; return everything it decided and printed."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base, records, scratch = root / "ensemble", root / "records", root / "scratch"
        records.mkdir()
        scratch.mkdir()
        for name in ("dirty_train", "clean_train", "hr_train", "dirty_validate", "clean_validate", "hr_validate"):
            Path(tfrecord_path(str(records), name)).touch()
        (root / "stars.json").write_text('{"kind": "stellar_prior"}')
        for name, origin in ORIGINS.items():
            folder = base / name
            folder.mkdir(parents=True)
            (folder / "origin.json").write_text(json.dumps(origin))
            tf.train.Checkpoint(step=tf.Variable(STEP)).save(str(folder / "ckpt"))
        full = ["--base-dir", str(base), "--records-dir", str(records), *with_old_flags(argv)]
        if "--forward-onthefly" in argv or any("forward_onthefly" in item for item in argv):
            full += ["--star-prior-file", str(root / "stars.json")]
        specs: list[Any] = []
        build_specs, stdout = train_ensemble.build_specs, io.StringIO()

        def recording_build_specs(args: argparse.Namespace, folder: str) -> list[Any]:
            specs.extend(build_specs(args, folder))
            return list(specs)

        RecordingModel.calls = []
        before = set(base.glob("member_*"))
        with (mock.patch.object(train_ensemble, "build_specs", recording_build_specs),
              mock.patch.object(train_ensemble, "require_usable_inputs", lambda specs, **options: None),
              mock.patch.object(members, "_record_noise_model", lambda path: Config.NOISE_MODEL),
              mock.patch.object(members, "_recorded_observation", lambda path: RECORDED_AS_TRAINED),
              mock.patch.object(members, "_recorded_scenes", lambda path: RecordedScenes({}, complete=True)),
              mock.patch.object(members, "live_star_population", lambda star_prior: {}),
              mock.patch.object(members, "scene_differences", lambda *args, **options: []),
              mock.patch.object(members, "observation_differences", lambda recorded, ours, **_options: []),
              mock.patch.object(members, "_test_sources", lambda path: "shared"),
              mock.patch.object(members, "kernel_fingerprints", lambda *args, **options: {}),
              mock.patch.object(ensemble, "live_kernels", lambda settings: {}),
              mock.patch.object(ensemble, "Model", RecordingModel),
              mock.patch.dict("os.environ", {"TMPDIR": str(scratch)}),
              mock.patch("sys.argv", ["train_ensemble.py", *full]),
              contextlib.redirect_stdout(stdout)):
            code = train_ensemble.main()
        origins = {folder.name: json.loads((folder / "origin.json").read_text())
                   for folder in sorted(set(base.glob("member_*")) - before)}
        for origin in origins.values():
            assert origin["created_at"]
            assert "commit" in origin
            origin.update(created_at="<time>", commit="<commit>")
        # The lines on changed recorded values have their own test.
        lines = [line for line in stdout.getvalue().splitlines()
                 if "staged" not in line and not line.startswith(CHANGED_PREFIX)]
        return _plain({"exit": code, "specs": [_spec(spec) for spec in specs], "origins": origins,
                       "calls": [{key: {k: _plain(v, tmp) for k, v in item.items()}
                                  if isinstance(item, dict) else item for key, item in call.items()}
                                 for call in RecordingModel.calls],
                       "stdout": lines}, tmp)


def _dump(reference: dict[str, Any]) -> str:
    """JSON with one line per spec field group, short enough to read in a diff."""
    parts = []
    for section, entries in reference.items():
        rows = ",\n".join(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}"
                          for key, value in entries.items())
        parts.append(f"{json.dumps(section)}: {{\n{rows}\n}}")
    return "{" + ",\n".join(parts) + "}\n"


def main() -> None:
    """Write the reference file."""
    reference = {"cases": {name: run_case(argv) for name, argv in CASES.items()}}
    REFERENCE.write_text(_dump(reference), encoding="utf-8")


if __name__ == "__main__":
    main()

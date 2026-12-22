"""Record sets made by parallel workers: the shards, their merge, and ``scripts/run_pipeline.py`` over them.

Records pair by position, so the merge of the shards in the order of their numbers must keep the scenes,
targets and inputs aligned and readable by the loader of the training data.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.forward.record_sets import parallel
from euclid_polish.forward.record_sets.files import (
    SPLITS,
    concatenate,
    is_complete,
    remove_files,
)
from euclid_polish.forward.record_sets.request import (
    OBSERVATION_STREAM,
    SCENE_STREAM,
    resolve_seed,
    split_rng,
)
from euclid_polish.forward.record_sets.shards import KeptFields, keep_split, merge_shards, shard_bounds
from euclid_polish.forward.record_sets.starfull import observe_with_stars
from euclid_polish.image import Image, ImageSet
from euclid_polish.image.tfio import read_images, tfrecord_path
from euclid_polish.provenance.records import ConfigSnapshot
from euclid_polish.psf.psf_library import load_all_band_psfs
from euclid_polish.sky.generation.cosmos_tng_prior import (
    JOINT_EUCLID_GALAXY_KIND,
    JOINT_EUCLID_GALAXY_VERSION,
)
from euclid_polish.sky.generation.gen_provenance import GenerateAndConvolveProvenanceConfig
from euclid_polish.sky.generation.priors.magnitude_law import StraightMagnitudeLaw
from euclid_polish.sky.generation.sky_simulator import (
    SkySimulator,
    SkySimulatorConfig,
)
from euclid_polish.sky.generation.source_catalog import read_sources
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.tng import TNGAtlas, TNGPropertyCatalog, TNGRadiusManifest, TNGSettings
from scripts import run_pipeline as rp
from tests._record_sets import STAMPS, InlinePool, make_shard, shard_maker, small_models
from tests._star_fixtures import fixture_star_color_model
from tests.test_sky_simulator import StaticPrior


def _count(path: str) -> int:
    return sum(1 for _ in tf.data.TFRecordDataset(path))


def test_a_split_replays_from_the_seed_of_the_run():
    """Same seed, same draws; another split, seed or stream draws something else."""
    draws = split_rng(42, "train", SCENE_STREAM).random(5)
    assert (draws == split_rng(42, "train", SCENE_STREAM).random(5)).all()
    assert not (draws == split_rng(42, "validate", SCENE_STREAM).random(5)).all()
    assert not (draws == split_rng(43, "train", SCENE_STREAM).random(5)).all()
    assert not (draws == split_rng(42, "train", OBSERVATION_STREAM).random(5)).all()


def test_a_run_takes_the_given_seed_or_a_fresh_one():
    assert resolve_seed(123) == 123
    assert resolve_seed(-1) != resolve_seed(-1)


def test_generation_repairs_radius_manifest_once_in_parent(monkeypatch):
    calls = []

    def ensure(tng_dir, **kwargs):
        calls.append((tng_dir, kwargs))
        return {"valid": True, "repaired": True,
                "reused_count": 5700, "measured_count": 70}

    class ReporterStub:
        def set_stage(self, stage):
            calls.append(("stage", stage))

    monkeypatch.setattr(rp, "ensure_manifest", ensure)
    args = rp.parse_args([
        "--tng-dir", "/atlas",
        "--tng-properties", "/atlas/properties.csv",
        "--tng-radius-manifest", "/atlas/radii.json",
    ])

    result = rp._ensure_generation_radius_manifest(
        args, workers=20, reporter=ReporterStub(),
    )

    assert result["valid"]
    assert calls[0] == ("stage", "prepare TNG radius manifest")
    assert calls[1] == ("/atlas", {
        "properties_path": "/atlas/properties.csv",
        "manifest_path_value": "/atlas/radii.json",
        "workers": 20,
        "tng": TNGSettings.from_environment(),          # the switches the scenes are rendered with
    })


def test_generation_manifest_preflight_precedes_force_cleanup(
    tmp_path, monkeypatch,
):
    args = rp.parse_args([
        "--records-dir", str(tmp_path), "--force", "--galaxy-density-arcmin2", "0",
        "--ntrain", "1", "--nvalid", "0", "--ntest", "0",
    ])
    old = [tmp_path / "clean_train.tfrecord", tmp_path / "clean_train.part0000.tfrecord"]
    for path in old:
        path.write_bytes(b"old")

    def fail_preflight(*args, **kwargs):
        raise ValueError("manifest repair failed")

    monkeypatch.setattr(rp, "_ensure_generation_radius_manifest", fail_preflight)

    with pytest.raises(ValueError, match="manifest repair failed"):
        rp.step_generate_and_convolve_parallel(args)
    assert [path.read_bytes() for path in old] == [b"old"] * 2


def test_a_prior_that_cannot_be_drawn_from_stops_the_run_before_its_workers(tmp_path, monkeypatch):
    """A fitted candidate that nobody activated, or a star file that is not a prior: each worker would fail."""
    for name in ("make_records", "_sync_tng_atlas_from_store"):
        monkeypatch.setattr(rp, name, lambda *args, **options: pytest.fail("the run went on"))
    options = ["--records-dir", str(tmp_path), "--gen-workers", "2", "--ntrain", "1", "--nvalid", "0",
               "--ntest", "0"]
    args = rp.parse_args([*options, "--galaxy-density-arcmin2", "10"])
    args.joint_galaxy_population_json = json.dumps(
        {"kind": JOINT_EUCLID_GALAXY_KIND, "version": JOINT_EUCLID_GALAXY_VERSION, "valid": True, "active": False})
    with pytest.raises(ValueError, match="joint galaxy population is not active and valid"):
        rp.step_generate_and_convolve_parallel(args)
    stars = rp.parse_args([*options, "--galaxy-density-arcmin2", "0", "--star-prior-json", '{"population": {}}'])
    with pytest.raises(ValueError, match="stellar prior requires a straight magnitude-count law"):
        rp.step_generate_and_convolve_parallel(stars)


def test_generation_warp_cli_configures_shared_forward_for_all_splits():
    """One forward config is constructed before the train/validate/test loop,
    so these defaults enable the warp for every generated dirty split."""
    defaults = rp._observation_config_from_args(rp.parse_args([]))
    assert defaults.psf_warp_prob == Config.TRAIN_PSF_WARP_PROB
    assert defaults.psf_warp_alpha_max == Config.TRAIN_PSF_WARP_ALPHA_MAX
    assert defaults.psf_warp_sigma == Config.TRAIN_PSF_WARP_SIGMA
    assert defaults.saturation_mask_prob == Config.TRAIN_SATURATION_MASK_PROB

    configured = rp._observation_config_from_args(rp.parse_args([
        "--psf-warp-prob", "0.4",
        "--psf-warp-alpha-max", "12",
        "--psf-warp-sigma", "5",
        "--saturation-mask-prob", "0.35",
    ]))
    assert configured.psf_warp_prob == 0.4
    assert configured.psf_warp_alpha_max == 12.0
    assert configured.psf_warp_sigma == 5.0
    assert configured.saturation_mask_prob == 0.35

    with pytest.raises(ValueError, match="saturation_mask_prob"):
        rp._observation_config_from_args(rp.parse_args([
            "--saturation-mask-prob", "0.51",
        ]))


@pytest.mark.parametrize("flags, settings", [
    ([], {}),
    (["--blank-pixels", "off"], {"blank_pixels": None}),
    (["--psf-warp-prob", "0.4", "--psf-warp-alpha-max", "12", "--psf-warp-sigma", "5",
      "--saturation-mask-prob", "0.35", "--blank-pixels", "q1"],
     {"psf_warp_prob": 0.4, "psf_warp_alpha_max": 12.0, "psf_warp_sigma": 5.0,
      "saturation_mask_prob": 0.35, "blank_pixels": "q1"}),
    (["--bright-stars", "on"],
     {"bright_star_far_field": True, "nisp_psf_taper": True, "off_field_stars": True,
      "bright_star_trails": True}),
])
def test_observation_config_is_the_training_recipe_with_the_flags(flags, settings):
    expected = ObservationSimulatorConfig(**{
        "psf_warp_prob": Config.TRAIN_PSF_WARP_PROB,
        "psf_warp_alpha_max": Config.TRAIN_PSF_WARP_ALPHA_MAX,
        "psf_warp_sigma": Config.TRAIN_PSF_WARP_SIGMA,
        "saturation_mask_prob": Config.TRAIN_SATURATION_MASK_PROB,
        "blank_pixels": Config.TRAIN_BLANK_PIXELS,
        **settings})
    assert rp._observation_config_from_args(rp.parse_args(flags)) == expected


def test_the_corrections_of_the_simulation_are_options_that_are_off():
    off = rp._record_run(rp.parse_args(["--galaxy-density-arcmin2", "0"])).models
    assert (off.scenes.vis_aperture, off.scenes.tng.halflight_radius, off.observation.star_positions,
            off.test_sources) == ("gaussian_in_stamp", "from_first_ring", "nearest_pixel", "shared")
    on = rp._record_run(rp.parse_args([
        "--galaxy-density-arcmin2", "0", "--vis-aperture", "star_growth", "--tng-halflight-radius", "from_center",
        "--star-positions", "exact", "--test-sources", "held_out"])).models
    assert (on.scenes.vis_aperture, on.scenes.tng.halflight_radius, on.observation.star_positions,
            on.test_sources) == ("star_growth", "from_center", "exact", "held_out")


def test_generation_provenance_records_the_noise_model():
    models = rp._record_run(rp.parse_args(["--galaxy-density-arcmin2", "0"])).models
    snapshot = ConfigSnapshot.from_dataclass(
        GenerateAndConvolveProvenanceConfig(generation=models.scenes, observation=models.observation))
    assert snapshot.config_type == "GenerateAndConvolveProvenanceConfig"
    assert snapshot.fields["observation"]["noise_model"] == Config.NOISE_MODEL


def test_targeted_regeneration_cli_selects_and_forces_only_named_splits():
    args = rp.parse_args(["--regenerate-splits", "validate,test,validate", "--galaxy-density-arcmin2", "0"])
    assert args.regenerate_splits == ("validate", "test")
    splits = rp._record_run(args).splits
    assert [split for split in SPLITS if splits.selected(split)] == ["validate", "test"]
    assert [split for split in SPLITS if splits.is_anew(split)] == ["validate", "test"]


def test_targeted_regeneration_cli_rejects_invalid_or_global_force_mix():
    import pytest

    with pytest.raises(SystemExit):
        rp.parse_args(["--regenerate-splits", "validate,holdout"])
    with pytest.raises(SystemExit):
        rp.parse_args(["--force", "--regenerate-splits", "test"])


def test_shard_bounds_partition_is_contiguous():
    b = shard_bounds(10, 3)
    assert b[0][0] == 0 and b[-1][1] == 10
    for (_s0, e0), (s1, _e1) in zip(b, b[1:], strict=False):
        assert e0 == s1                     # no gaps / overlaps
    assert sum(e - s for s, e in b) == 10   # full coverage


def test_concat_tfrecords_skips_missing(tmp_path):
    out = str(tmp_path / "out.tfrecord")
    concatenate([str(tmp_path / "nope.tfrecord")], out)
    assert os.path.exists(out) and os.path.getsize(out) == 0


def test_worker_emits_progress_events(tmp_path, monkeypatch):
    """Each worker reports its shard progress to the shared events file, so
    the job-status consumer can fold a cumulative count + active workers."""
    from euclid_polish_lab.web.job_status import fold_events
    sim, fwd = small_models()
    events = tmp_path / "ev.jsonl"
    monkeypatch.setenv("EUCLID_POLISH_EVENTS_PATH", str(events))
    make_shard(sim, fwd, str(tmp_path), "train", 0, 2, 3,
                                seed=(1, 1, 3))
    text = events.read_text()
    assert '"kind":"worker"' in text
    # Prepend the parent's parallel announcement and fold: the shard wrote 2.
    s = fold_events(
        '{"ts":1,"kind":"parallel","value":{"total":2,"workers":1}}\n' + text
    )
    assert s.parallel is not None
    assert s.parallel.current == 2 and s.parallel.total == 2


def test_parallel_shards_merge_into_paired_records(tmp_path):
    sim, fwd = small_models()
    rdir = str(tmp_path)
    # Two shards covering [0,2) and [2,4) of the train subset — exactly what
    # two pool workers would produce.
    make_shard(sim, fwd, rdir, "train", 0, 2, 0, seed=(1, 1, 0))
    make_shard(sim, fwd, rdir, "train", 2, 2, 1, seed=(1, 1, 1))

    for kind in ("clean", "hr", "dirty"):
        parts = [tfrecord_path(rdir, f"{kind}_train.part{sid:04d}") for sid in (0, 1)]
        # Each shard wrote its 2 records.
        assert all(_count(p) == 2 for p in parts)
        concatenate(parts, tfrecord_path(rdir, f"{kind}_train"))
        # Merged file has all 4, in shard order.
        assert _count(tfrecord_path(rdir, f"{kind}_train")) == 4

    # The merged records are readable and stayed aligned across the shard boundary.
    lr_imgs = list(ImageSet.read(tfrecord_path(rdir, "dirty_train")))
    hr_imgs = list(ImageSet.read(tfrecord_path(rdir, "clean_train")))
    assert len(lr_imgs) == 4
    assert lr_imgs[0].data.shape[-1] == Config.NUM_LR_CHANNELS
    assert hr_imgs[0].data.shape[-1] == Config.NUM_HR_CHANNELS


def test_worker_stamps_records_when_plan_given(tmp_path):
    """A pre-minted ShardStampPlan stamps clean/hr/dirty in the worker; hr+dirty
    parent on the clean file id."""
    from euclid_polish.provenance.ids import ProvId
    sim, fwd = small_models()
    rdir = str(tmp_path)
    make_shard(sim, fwd, rdir, "train", 0, 2, 0, seed=(1, 1, 0), stamps=STAMPS)

    def _one(kind):
        return read_images(
            tfrecord_path(rdir, f"{kind}_train.part0000"), num_images=1)[0]

    clean, hr, dirty = _one("clean"), _one("hr"), _one("dirty")
    assert clean.prov_stamp().id == ProvId("4b1e7a90")
    assert hr.prov_stamp().id == ProvId("2b8e44d1")
    assert dirty.prov_stamp().id == ProvId("9c1f0a7d")
    assert hr.prov_stamp().parents == (ProvId("4b1e7a90"),)
    assert dirty.prov_stamp().parents == (ProvId("4b1e7a90"),)
    assert clean.prov_stamp().produced_by == ProvId("7f3a9c21")


# ---------------------------------------------------------------------------
# on-the-fly training: the train split generates clean ONLY (no hr, no dirty)
# ---------------------------------------------------------------------------

def test_onthefly_shard_writes_clean_only(tmp_path):
    """clean_only=True: only the clean part is written — no hr, no dirty,
    and the forward model never runs. On-the-fly training reads clean_train
    and builds the LR + target live, so hr/dirty would be dead weight."""

    sim, _fwd = small_models()

    class _Boom:                              # forward must NEVER run
        def process(self, *a, **k):
            raise AssertionError("forward model ran despite clean_only=True")

    rdir = str(tmp_path)
    make_shard(sim, _Boom(), rdir, "train", 0, 2, 0,
                                seed=(1, 1, 0), clean_only=True)
    assert not os.path.exists(tfrecord_path(rdir, "dirty_train.part0000"))
    assert not os.path.exists(tfrecord_path(rdir, "hr_train.part0000"))
    clean = read_images(tfrecord_path(rdir, "clean_train.part0000"), 2)
    assert len(clean) == 2
    # sources sidecar still written (empty stars for the train split)
    src = tfrecord_path(rdir, "sources_train.part0000").replace(".tfrecord", ".csv")
    assert os.path.isfile(src)


# ---------------------------------------------------------------------------
# Starless scenes + stars re-injected in the forward (stars-as-artifacts)
# ---------------------------------------------------------------------------

def _sim_fwd_dense_stars():
    law = StraightMagnitudeLaw(
        slope=0.15, intercept=-3.5,
        mag_bright=12.0, mag_faint=25.0,
        fit_bright=15.0, fit_faint=22.0,
        covariance=((1e-4, 0.0), (0.0, 1e-3)),
        r_squared=1.0, rms_log10_density=0.0, source="fixture",
    )
    star_prior = {
        "population": {"magnitude_distribution": law.to_payload()},
        "color_model": fixture_star_color_model(),
    }
    sim = SkySimulator(
        None,
        SkySimulatorConfig(
            image_size=96,
            pixel_scale=Config.DEFAULT_PIXEL_SCALE,
            galaxy_density_arcmin2=0.0,
            lens_density_arcmin2=0.0,
            star_density_arcmin2=5000.0,
            star_prior_payload=star_prior,
        ))       # guarantee stars
    fwd = ObservationSimulator(
        psfs_by_band=load_all_band_psfs(psf_dir="/nonexistent_dir_for_test"),
        config=ObservationSimulatorConfig(add_noise=False))
    return sim, fwd


def test_forward_with_stars_puts_stars_in_lr_and_hr():
    """The shared helper re-deposits the fixed stars, then forwards → BOTH lr
    and hr are STARFULL (the pair generated second). The starless scene is the
    separate ``clean`` record, not this hr."""
    _sim, fwd = _sim_fwd_dense_stars()
    field = np.abs(np.random.default_rng(0).normal(
        10, 2, (96, 96, 4))).astype(np.float32)
    sky = Image(data=field, pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
                band_names=Config.LR_INPUT_BAND_NAMES, is_clean=True,
                index=0, subset="validate")
    star = [{
        "x_pix": 48.0,
        "y_pix": 48.0,
        "mag_vis": 17.0,
        "mag_y_e": 17.2,
        "mag_j_e": 17.3,
        "mag_h_e": 17.4,
    }]
    lr_s, hr_s = observe_with_stars(fwd, sky, star, np.random.default_rng(1))
    lr_0, hr_0 = observe_with_stars(fwd, sky, None, np.random.default_rng(1))
    # the star lifts BOTH the LR and the (starfull) HR target vs the star-free
    # forward of the same scene.
    assert lr_s.data.sum() > lr_0.data.sum()
    assert hr_s.data.sum() > hr_0.data.sum()
    assert hr_s.data.sum() > field.sum()                # hr carries the star


def test_validate_shard_clean_is_starless_hr_is_starfull(tmp_path):
    """Validate split: fixed stars land in the CSV. ``clean`` (generated first)
    is the starless target; ``hr`` (generated second, with lr) is starfull."""
    sim, fwd = _sim_fwd_dense_stars()
    rdir = str(tmp_path)
    make_shard(sim, fwd, rdir, "validate", 0, 2, 0,
                                seed=(1, 1, 0))
    src = tfrecord_path(rdir, "sources_validate.part0000").replace(
        ".tfrecord", ".csv")
    stars = [r for rows in read_sources(src).values()
             for r in rows if r["type"] == "star"]
    assert len(stars) > 0                                   # fixed stars recorded
    clean = read_images(tfrecord_path(rdir, "clean_validate.part0000"), 2)
    hr = read_images(tfrecord_path(rdir, "hr_validate.part0000"), 2)
    # hr (starfull) carries strictly more flux than the starless clean target.
    assert sum(float(h.data.sum()) for h in hr) > \
        sum(float(c.data.sum()) for c in clean)


def test_train_shard_draws_no_fixed_stars(tmp_path):
    """Train split draws NO fixed stars — the on-the-fly forward injects a
    fresh realization per visit, so none are baked into the records/CSV."""
    sim, fwd = _sim_fwd_dense_stars()
    rdir = str(tmp_path)
    make_shard(sim, fwd, rdir, "train", 0, 2, 0,
                                seed=(1, 1, 0), clean_only=True)
    src = tfrecord_path(rdir, "sources_train.part0000").replace(
        ".tfrecord", ".csv")
    stars = [r for rows in read_sources(src).values()
             for r in rows if r["type"] == "star"]
    assert stars == []


def test_merge_subset_kinds_clean_only(tmp_path):
    sim, fwd = small_models()
    rdir = str(tmp_path)
    make_shard(sim, fwd, rdir, "train", 0, 2, 0,
                                seed=(1, 1, 0), clean_only=True)
    merge_shards(rdir, "train", kinds=("clean",))
    assert _count(tfrecord_path(rdir, "clean_train")) == 2
    # no hr, no dirty output — not even empty files
    assert not os.path.exists(tfrecord_path(rdir, "hr_train"))
    assert not os.path.exists(tfrecord_path(rdir, "dirty_train"))


def test_salvage_with_kinds_clean_only(tmp_path):
    sim, fwd = small_models()
    rdir = str(tmp_path)
    make_shard(sim, fwd, rdir, "train", 0, 2, 0,
                                seed=(1, 1, 0), clean_only=True)
    kept = keep_split(rdir, "train", 4, kinds=("clean",))
    assert kept == KeptFields((0, 1), next_shard=1)


def test_remove_subset_finals_dirty_only(tmp_path):
    import json as _json
    rdir = str(tmp_path)
    dirty = tfrecord_path(rdir, "dirty_train")
    open(dirty, "w").write("stale")
    keep = tfrecord_path(rdir, "dirty_validate")
    open(keep, "w").write("keep")
    for name, kind, subset in (("aa11.skytfrecordartifact.json", "dirty", "train"),
                               ("bb22.skytfrecordartifact.json", "clean", "train"),
                               ("cc33.skytfrecordartifact.json", "dirty", "validate")):
        with open(os.path.join(rdir, name), "w") as f:
            _json.dump({"descriptors": {"kind": kind, "subset": subset}}, f)
    remove_files(rdir, "train", ("dirty",), log=print)
    assert not os.path.exists(dirty)
    assert os.path.exists(keep)                       # other subsets untouched
    assert not os.path.exists(os.path.join(rdir, "aa11.skytfrecordartifact.json"))
    assert os.path.exists(os.path.join(rdir, "bb22.skytfrecordartifact.json"))
    assert os.path.exists(os.path.join(rdir, "cc33.skytfrecordartifact.json"))


def test_remove_subset_finals_all_kinds_scoped_to_subset(tmp_path):
    rdir = str(tmp_path)
    for kind in ("clean", "hr", "dirty"):
        open(tfrecord_path(rdir, f"{kind}_train"), "w").write("stale")
        open(tfrecord_path(rdir, f"{kind}_validate"), "w").write("keep")
    src_tr = tfrecord_path(rdir, "sources_train").replace(".tfrecord", ".csv")
    src_va = tfrecord_path(rdir, "sources_validate").replace(".tfrecord", ".csv")
    open(src_tr, "w").write("stale")
    open(src_va, "w").write("keep")
    remove_files(rdir, "train", log=print)
    for kind in ("clean", "hr", "dirty"):
        assert not os.path.exists(tfrecord_path(rdir, f"{kind}_train"))
        assert os.path.exists(tfrecord_path(rdir, f"{kind}_validate"))
    assert not os.path.exists(src_tr)
    assert os.path.exists(src_va)


def test_subset_incomplete_while_parts_remain(tmp_path):
    """Leftover shard parts = unfinished merge: the subset must read as
    incomplete even when every FINAL file's record count matches — otherwise
    a run killed mid-merge (new clean merged, stale hr not) resumes as
    'already complete' with mixed-calibration finals."""
    sim, fwd = small_models()
    rdir = str(tmp_path)
    make_shard(sim, fwd, rdir, "train", 0, 2, 0, seed=(1, 1, 0))
    merge_shards(rdir, "train")                   # parts deleted → complete
    assert is_complete(rdir, "train", ("clean", "hr", "dirty"), 2)
    # a lingering part from an interrupted follow-up run flips it back
    part = tfrecord_path(rdir, "hr_train.part0007")
    open(part, "w").write("x")
    assert not is_complete(rdir, "train", ("clean", "hr", "dirty"), 2)
    os.remove(part)
    assert is_complete(rdir, "train", ("clean", "hr", "dirty"), 2)


def test_synthetic_step_forwards_onthefly_flag():
    from euclid_polish_lab.web.steps.registry import REGISTRY
    step = REGISTRY.get("synthetic_generate")
    base = {"n_train": 10, "n_valid": 2, "n_test": 2, "image_size": 96,
            "galaxy_density_arcmin2": 100.0}
    assert "--onthefly-train" in step.build_command(
        {**base, "onthefly_train": "1"})
    assert "--onthefly-train" not in step.build_command(base)


def test_synthetic_steps_forward_generation_warp_knobs():
    from euclid_polish_lab.web.steps.registry import REGISTRY
    params = {
        "n_train": 10, "n_valid": 2, "n_test": 2, "image_size": 96,
        "galaxy_density_arcmin2": 100.0,
        "psf_warp_prob": "0.75", "psf_warp_alpha_max": "12",
        "psf_warp_sigma": "4", "saturation_mask_prob": "0.3",
    }
    cmd = " ".join(REGISTRY.get("synthetic_generate").build_command(params))
    assert "--psf-warp-prob 0.75" in cmd
    assert "--psf-warp-alpha-max 12" in cmd
    assert "--psf-warp-sigma 4" in cmd
    assert "--saturation-mask-prob 0.3" in cmd


def test_synthetic_step_forwards_targeted_regeneration_splits():
    import pytest

    from euclid_polish_lab.web.steps.registry import REGISTRY
    step = REGISTRY.get("synthetic_generate")
    base = {"n_train": 10, "n_valid": 2, "n_test": 2, "image_size": 96,
            "galaxy_density_arcmin2": 100.0}
    command = step.build_command({
        **base, "regenerate_splits": " validate,test,validate ",
    })
    flag_index = command.index("--regenerate-splits")
    assert command[flag_index + 1] == "validate,test"

    mirrored = step.build_command({
        **base,
        "regenerate_splits": "validate,test",
        "extra_flags": "--regenerate-splits=validate,test",
    })
    assert [token for token in mirrored
            if token.startswith("--regenerate-splits")] == [
                "--regenerate-splits=validate,test"]

    with pytest.raises(ValueError, match="invalid regeneration split"):
        step.build_command({**base, "regenerate_splits": "holdout"})
    with pytest.raises(ValueError, match="mutually exclusive"):
        step.build_command({
            **base, "force": "1", "regenerate_splits": "test",
        })


def test_synthetic_step_is_standalone_no_training_knobs():
    """Generation is decoupled from training — the command carries --skip-train
    and NONE of the training-only knobs (--batch-size / --steps)."""
    from euclid_polish_lab.web.steps.registry import REGISTRY
    step = REGISTRY.get("synthetic_generate")
    cmd = step.build_command({
        "n_train": 10, "n_valid": 2, "n_test": 2, "image_size": 96,
        "galaxy_density_arcmin2": 100.0,
    })
    assert "--skip-train" in cmd
    assert "--batch-size" not in cmd
    assert "--steps" not in cmd


def test_tng_density_with_empty_atlas_is_fatal(tmp_path, monkeypatch):
    """An empty/purged TNG atlas must ABORT generation, not silently render
    star-only fields (netscratch purge incident, 2026-07-06)."""
    import euclid_polish.sky.generation.sky_simulator as module
    from euclid_polish.sky.generation.sky_simulator import (
        SkySimulator,
        SkySimulatorConfig,
    )

    atlas = TNGAtlas(
        root=Path(tmp_path, "empty_atlas"),
        galaxies=(),
        properties=TNGPropertyCatalog({}, (None, 0, 0)),
        radii=TNGRadiusManifest({}, "test"),
    )
    monkeypatch.setattr(
        module.TNGAtlas,
        "open",
        classmethod(lambda cls, *args, **kwargs: atlas),
    )

    with pytest.raises(RuntimeError, match="ZERO usable TNG galaxies"):
        SkySimulator(StaticPrior(), SkySimulatorConfig(
            image_size=96, pixel_scale=Config.DEFAULT_PIXEL_SCALE,
            galaxy_density_arcmin2=60.0,
            tng_galaxy_dir=str(tmp_path / "empty_atlas")))


def run_parallel_generation(records_dir, monkeypatch, fork, *flags):
    """Run the parallel step here with small models; return what each worker was built from."""
    maker = shard_maker(*small_models(), str(records_dir))
    builds = []

    def start_worker(models, records_dir):
        builds.append((models, records_dir))
        parallel._maker = maker

    InlinePool.instances = []
    monkeypatch.setattr(parallel, "_maker", None)                   # restored afterwards
    monkeypatch.setattr(parallel, "_start_worker", start_worker)
    monkeypatch.setattr(parallel, "fork_context", lambda: fork)
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", InlinePool)
    rp.step_generate_and_convolve_parallel(rp.parse_args([
        "--records-dir", str(records_dir), "--force", "--seed", "7",
        "--ntrain", "2", "--nvalid", "2", "--ntest", "2", "--gen-workers", "2",
        "--image-size", "96", "--galaxy-density-arcmin2", "0",
        "--lens-density-arcmin2", "0", "--star-density-arcmin2", "0", *flags,
    ]))
    return builds


def test_forked_generation_builds_the_worker_state_once_in_the_parent(
    tmp_path, monkeypatch,
):
    """With fork, the simulator is built ONCE for all three splits in the
    parent and the pools carry no initializer: workers inherit it."""
    fork = object()
    builds = run_parallel_generation(tmp_path, monkeypatch, fork)
    assert len(builds) == 1
    assert [pool.get("mp_context") for pool in InlinePool.instances] == [fork] * 3
    assert all("initializer" not in pool for pool in InlinePool.instances)
    for subset in ("train", "validate", "test"):
        assert _count(tfrecord_path(str(tmp_path), f"dirty_{subset}")) == 2


def test_spawned_generation_builds_the_worker_state_in_each_worker(
    tmp_path, monkeypatch,
):
    """Without fork (macOS), each pool's workers build their own state from
    the same arguments; the parent builds nothing."""
    builds = run_parallel_generation(tmp_path, monkeypatch, None)
    assert len(builds) == 3                    # one per pool (one inline worker)
    assert len({tuple(map(id, b)) for b in builds}) == 1
    assert all(pool["initializer"] is not None for pool in InlinePool.instances)


def test_fork_context_only_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert parallel.fork_context() is None
    monkeypatch.setattr(sys, "platform", "linux")
    assert parallel.fork_context().get_start_method() == "fork"

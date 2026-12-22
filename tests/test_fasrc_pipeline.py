"""Tests for FASRCPipelineStep base + concrete step registry."""

from __future__ import annotations

import json

import pytest

from euclid_polish.config import Config
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish_lab.web.steps.euclid import EuclidCutoutDownloadStep
from euclid_polish_lab.web.steps.registry import REGISTRY
from euclid_polish_lab.web.steps.resources import StepResources
from euclid_polish_lab.web.steps.task_params import TaskParamError
from euclid_polish_lab.web.steps.training import EnsembleTrainStep
from scripts import run_pipeline
from scripts.fasrc_poster_cutout import _counts_for_mode, _record_ok

# ---------------------------------------------------------------------------
# StepResources
# ---------------------------------------------------------------------------


class TestStepResources:

    def test_defaults(self):
        r = StepResources()
        assert r.partition == "shared"
        assert r.n_cpus == 4
        assert r.n_gpus == 0

    def test_from_form_keeps_defaults_on_empty(self):
        defaults = StepResources(partition="shared", n_cpus=8, memory="16G")
        r = StepResources.from_form({}, defaults)
        assert r.n_cpus == 8
        assert r.memory == "16G"

    def test_from_form_coerces_ints(self):
        defaults = StepResources()
        r = StepResources.from_form({"n_cpus": "12", "n_gpus": "2"}, defaults)
        assert r.n_cpus == 12
        assert r.n_gpus == 2

    def test_from_form_rejects_garbage(self):
        with pytest.raises(ValueError, match="invalid resource"):
            StepResources.from_form({"n_cpus": "twelve"}, StepResources())

    def test_bare_number_memory_gets_gigabyte_unit(self):
        """A unitless memory value would be MEGABYTES to SLURM (16 → 16 MB,
        OOM-kill before Python imports). It must become gigabytes."""
        assert StepResources(memory="16").memory == "16G"
        r = StepResources.from_form({"memory": "16"}, StepResources())
        assert r.memory == "16G"
        r2 = StepResources.from_form_strict(
            {"partition": "shared", "n_cpus": "8", "n_gpus": "0",
             "memory": "16", "time_limit": "15"})
        assert r2.memory == "16G"

    def test_memory_with_unit_passes_through(self):
        for val in ("64G", "64GB", "512M", "16g"):
            assert StepResources(memory=val).memory == val


# ---------------------------------------------------------------------------
# Registry shape
# ---------------------------------------------------------------------------

class TestRegistry:

    def test_all_steps_present(self):
        """Registry must include the noise-model sampling steps, the Euclid
        star-cutout steps (per-page cutout download + all-band ePSF
        extraction), and the synthetic generator. The legacy
        ``run_pipeline.py`` training presets were removed."""
        ids = {s.step_id for s in REGISTRY.all()}
        assert ids == {
            "vis_noise_sample", "archive_field_sample",
            "euclid_query", "euclid_verify_photometry",
            "download_euclid_cutouts", "extract_euclid_psf",
            "psf_rotation_pool",
            "download_tng_skirt",
            "measure_tng_radii",
            "tng_grid", "tng_stack", "poster_cutout",
            "synthetic_generate",
            "ensemble_train",
        }

    def test_measure_tng_radii_can_write_parameter_summary(self):
        step = REGISTRY.get("measure_tng_radii")
        command = step.build_command({
            "tng_parameter_summary": "/data/tng_atlas_parameters.csv",
        })
        assert command == [
            "scripts/measure_tng_radii.py",
            "--summary", "/data/tng_atlas_parameters.csv",
            "--workers", "4",
        ]

    def test_ensemble_train_step_build_command(self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: [f"member_{9 + i:02d}" for i in range(k)])
        step = REGISTRY.get("ensemble_train")
        assert step.needs_gpu and step.defaults.n_gpus == 1
        assert step.fixed_gpus == 1
        argv = step.build_command({"count": 7, "steps": 150000,
                                   "base_seed": 42})
        assert "scripts/train_ensemble.py" in argv
        assert argv[argv.index("--mode") + 1] == "add"      # legacy default
        assert argv[argv.index("--count") + 1] == "7"
        assert argv[argv.index("--member-names") + 1] == \
            ",".join(f"member_{9 + i:02d}" for i in range(7))
        assert argv[argv.index("--steps") + 1] == "150000"
        assert argv[argv.index("--base-seed") + 1] == "42"

    def test_a_setting_that_is_gone_is_refused_before_the_submit(self, monkeypatch):
        """Its last value still passes, and then leaves the job: older pages and saved forms send it."""
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: ["member_09"])
        step = REGISTRY.get("ensemble_train")
        form = {"mode": "add", "count": "1", "steps": "1000"}
        for name, value in (("starless", "1"), ("noise_aug", "0.5"), ("bootstrap", "0.7"),
                            ("knee_loss", "sum"), ("loss", "l3"), ("member_spec", '[{"noise_aug": 1}]')):
            with pytest.raises(ValueError, match="no longer supported"):
                step.prepare_params({**form, name: value})
        prepared = step.prepare_params({**form, "starless": "0", "noise_aug": "0", "bootstrap": ""})
        assert not {"starless", "noise_aug", "bootstrap"} & set(prepared)

    def test_a_plain_knee_loss_is_refused_for_several_knees_only(self, monkeypatch):
        """With one knee it says nothing, as in the arguments of the training program."""
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: ["member_09"])
        step = REGISTRY.get("ensemble_train")
        form = {"mode": "add", "count": "1", "steps": "1000", "knee_loss": "plain"}
        assert "knee_loss" not in step.prepare_params(form)
        several = json.dumps([{"loss": "l2", "asinh_knees": [0.1, 10], "learn_output_knee": True}])
        for knees in ({"asinh_knees": "0.1,10", "learn_output_knee": "1"}, {"member_spec": several}):
            with pytest.raises(ValueError, match="knee_loss='plain'.*no longer supported"):
                step.prepare_params({**form, **knees})
            step.prepare_params({**form, **knees, "knee_loss": "balanced"})

    def test_ensemble_train_passes_training_geometry(self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: ["member_09"])
        argv = REGISTRY.get("ensemble_train").build_command({
            "mode": "add", "count": 1, "steps": 60000,
            "batch_size": 2, "forward_onthefly": "1",
            "crops_per_field": 1, "hr_crop_size": 510,
        })
        assert argv[argv.index("--batch-size") + 1] == "2"
        assert argv[argv.index("--crops-per-field") + 1] == "1"
        assert argv[argv.index("--hr-crop-size") + 1] == "510"

    def test_ensemble_train_passes_a_lower_peak_learning_rate(self, monkeypatch):
        """A fork fine-tune restarts the schedule; a form lr_peak (the
        /config pass-through) lowers its peak, once."""
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: ["member_09"])
        step = REGISTRY.get("ensemble_train")
        argv = step.build_command({"mode": "add", "count": 1, "steps": 1000, "lr_peak": "1e-4"})
        assert argv[argv.index("--lr-peak") + 1] == "1e-4"
        assert argv.count("--lr-peak") == 1

    def test_ensemble_onthefly_requires_active_stellar_prior(
            self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.active_star",
            lambda: None,
        )
        step = REGISTRY.get("ensemble_train")
        with pytest.raises(ValueError, match="stellar calibration"):
            step.prepare_params({
                "mode": "add",
                "count": 1,
                "forward_onthefly": "1",
            })

    def test_member_recipe_onthefly_needs_no_noise_calibration(
            self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.active_star",
            lambda: {"fingerprint": "s" * 64},
        )
        step = REGISTRY.get("ensemble_train")
        member_spec = json.dumps([{"forward_onthefly": True}])

        prepared = step.prepare_params({
            "mode": "add",
            "count": 1,
            "member_spec": member_spec,
        })

        assert not any(key.startswith("_vis_noise") for key in prepared)
        argv = step.build_command(prepared)
        assert not any("vis-noise" in part for part in argv)

    def test_ensemble_train_step_entropy_seed_omits_flag(self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: [f"member_{i:02d}" for i in range(k)])
        # Blank / -1 base seed → no --base-seed (entropy on the cluster).
        step = REGISTRY.get("ensemble_train")
        assert "--base-seed" not in step.build_command(
            {"count": 5, "base_seed": ""})
        assert "--base-seed" not in step.build_command(
            {"count": 5, "base_seed": "-1"})

    def test_ensemble_train_add_mode_passes_depth(self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: ["member_11"])
        argv = REGISTRY.get("ensemble_train").build_command(
            {"mode": "add", "count": 1, "steps": 1000, "num_res_blocks": 64})
        assert argv[argv.index("--num-res-blocks") + 1] == "64"
        # fork ignores depth (inherits its source's) — the flag is not emitted
        argv = REGISTRY.get("ensemble_train").build_command(
            {"mode": "fork", "fork_from": "member_02", "count": 1,
             "steps": 1000, "num_res_blocks": 64})
        assert "--num-res-blocks" not in argv

    def test_ensemble_train_continue_mode(self):
        # Continue never allocates names (and thus never reads the registry).
        argv = REGISTRY.get("ensemble_train").build_command(
            {"mode": "continue", "members": "member_03,member_05",
             "extra_steps": 500})
        assert argv[argv.index("--mode") + 1] == "continue"
        assert argv[argv.index("--members") + 1] == "member_03,member_05"
        assert argv[argv.index("--extra-steps") + 1] == "500"
        assert "--member-names" not in argv and "--count" not in argv

    def test_ensemble_train_continue_to_absolute_target(self):
        argv = REGISTRY.get("ensemble_train").build_command(
            {"mode": "continue", "members": "member_03,member_05",
             "continue_basis": "target", "target_steps": 120000})
        assert argv[argv.index("--members") + 1] == "member_03,member_05"
        assert argv[argv.index("--target-steps") + 1] == "120000"
        assert "--extra-steps" not in argv

    def test_ensemble_train_continue_normalizes_and_validates_members(self):
        argv = REGISTRY.get("ensemble_train").build_command(
            {"mode": "continue",
             "members": " member_03,member_05,member_03 ",
             "extra_steps": 500})
        assert argv[argv.index("--members") + 1] == "member_03,member_05"
        with pytest.raises(ValueError, match="at least one member"):
            REGISTRY.get("ensemble_train").build_command(
                {"mode": "continue", "members": " , "})
        with pytest.raises(ValueError, match="extra_steps: must be ≥ 1"):
            REGISTRY.get("ensemble_train").build_command(
                {"mode": "continue", "members": "member_03",
                 "extra_steps": -1})
        with pytest.raises(ValueError, match="target_steps"):
            REGISTRY.get("ensemble_train").build_command(
                {"mode": "continue", "members": "member_03",
                 "continue_basis": "target", "target_steps": 0})
        with pytest.raises(ValueError, match="continue_basis"):
            REGISTRY.get("ensemble_train").build_command(
                {"mode": "continue", "members": "member_03",
                 "continue_basis": "unknown"})

    def test_ensemble_train_fork_mode(self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.steps.training.next_member_names",
            lambda base, k: ["member_11"])
        argv = REGISTRY.get("ensemble_train").build_command(
            {"mode": "fork", "fork_from": "member_02", "fork_track": "loss",
             "count": 1, "steps": 2000})
        assert argv[argv.index("--fork-from") + 1] == "member_02"
        assert argv[argv.index("--fork-track") + 1] == "loss"
        assert argv[argv.index("--member-names") + 1] == "member_11"
        assert argv[argv.index("--count") + 1] == "1"

    def test_query_and_verify_steps_are_cpu_only(self):
        for sid in ("euclid_query", "euclid_verify_photometry"):
            step = REGISTRY.get(sid)
            assert step.needs_gpu is False
            assert step.defaults.n_gpus == 0

    def test_tng_skirt_step_default_command(self):
        """The atlas downloader runs the bulk script, ties --workers to the
        allocated CPU count, and (with no overrides) downloads the whole atlas
        — no --limit, no --keep-archive."""
        step = REGISTRY.get("download_tng_skirt")
        argv = step.build_command({"n_cpus": 16})
        assert argv[0] == "scripts/fasrc_download_tng_skirt_atlas.py"
        assert argv[argv.index("--workers") + 1] == "16"
        assert "--limit" not in argv
        assert "--keep-archive" not in argv

    def test_tng_skirt_step_optional_flags(self):
        """A galaxy cap and the keep-archive checkbox reach the script; a
        blank/0 limit is dropped so the default (all galaxies) holds."""
        step = REGISTRY.get("download_tng_skirt")
        argv = step.build_command(
            {"n_cpus": 8, "limit": 5, "keep_archive": "1"})
        assert argv[argv.index("--workers") + 1] == "8"
        assert argv[argv.index("--limit") + 1] == "5"
        assert "--keep-archive" in argv
        # Blank limit + unchecked box → neither flag.
        argv2 = step.build_command(
            {"n_cpus": 8, "limit": "", "keep_archive": ""})
        assert "--limit" not in argv2
        assert "--keep-archive" not in argv2

    def test_tng_skirt_step_explicit_workers_override_cpus(self):
        """A form-supplied worker count is used verbatim and is decoupled from
        the CPU allocation (downloads are I/O-bound → more threads than cores
        is fine)."""
        step = REGISTRY.get("download_tng_skirt")
        argv = step.build_command({"n_cpus": 8, "workers": 32})
        assert argv[argv.index("--workers") + 1] == "32"

    def test_tng_skirt_step_workers_fallback_to_cpus(self):
        """Blank / 0 / missing workers → fall back to the allocated CPU count."""
        step = REGISTRY.get("download_tng_skirt")
        for params in ({"n_cpus": 12, "workers": ""},
                       {"n_cpus": 12, "workers": "0"},
                       {"n_cpus": 12}):
            argv = step.build_command(params)
            assert argv[argv.index("--workers") + 1] == "12", params

    def test_tng_skirt_step_executor_default_is_process(self):
        """No executor in the form → the script runs the (true multi-core)
        process pool."""
        step = REGISTRY.get("download_tng_skirt")
        argv = step.build_command({"n_cpus": 16})
        assert argv[argv.index("--executor") + 1] == "process"

    def test_tng_skirt_step_executor_thread_passes_through(self):
        step = REGISTRY.get("download_tng_skirt")
        argv = step.build_command({"n_cpus": 16, "executor": "thread"})
        assert argv[argv.index("--executor") + 1] == "thread"

    @pytest.mark.parametrize(("step_id", "params"), [
        ("download_tng_skirt", {"executor": "magic"}),
        ("tng_grid", {"band": "ZZ"}),
        ("tng_grid", {"downsample": "9"}),
        ("tng_grid", {"mode": "bogus"}),
        ("tng_stack", {"band": "RGB"}),
        ("poster_cutout", {"mode": "bogus"}),
    ])
    def test_an_unknown_choice_is_refused(self, monkeypatch, step_id, params):
        """A job never runs with another value than the one that was asked for."""
        monkeypatch.setattr(self._PICK, lambda *a, **k: [])
        with pytest.raises(TaskParamError, match=next(iter(params))):
            REGISTRY.get(step_id).build_command(params)

    def test_tng_skirt_step_is_cpu_only(self):
        step = REGISTRY.get("download_tng_skirt")
        assert step.needs_gpu is False
        assert step.defaults.n_gpus == 0
        assert step.fixed_cpus is None      # CPU count is user-editable

    _PICK = "euclid_polish_lab.tng.selection.pick_by_mode"

    def test_tng_infographic_steps_run_the_script_and_save(self, monkeypatch):
        """The image-infographic jobs invoke the render script with --save (so
        they write the standard artifact path Synthetic › Galaxies fetches). The
        histogram is NOT a job — it renders locally."""
        monkeypatch.setattr(self._PICK, lambda *a, **k: [])
        assert "tng_histograms" not in REGISTRY.by_id
        for sid, mode in (("tng_grid", "grid"), ("tng_stack", "stack")):
            step = REGISTRY.get(sid)
            argv = step.build_command({})
            assert argv[0] == "scripts/fasrc_tng_infographic.py"
            assert argv[argv.index("--mode") + 1] == mode
            assert "--save" in argv
            assert step.needs_gpu is False and step.defaults.n_gpus == 0

    def test_tng_grid_step_band_and_downsample(self, monkeypatch):
        monkeypatch.setattr(self._PICK, lambda *a, **k: [])   # no cache
        step = REGISTRY.get("tng_grid")
        argv = step.build_command({"band": "RGB", "downsample": "4"})
        assert argv[argv.index("--band") + 1] == "RGB"
        assert argv[argv.index("--downsample") + 1] == "4"
        assert argv[argv.index("--seed") + 1] == "-1"         # random fallback
        argv2 = step.build_command({})
        assert argv2[argv2.index("--band") + 1] == "VIS"
        assert argv2[argv2.index("--downsample") + 1] == "1"

    def test_tng_grid_step_mode_selects_ids_with_temperature(self, monkeypatch):
        """The grid picks galaxies locally by mode+temperature and passes them
        as --ids (plus a human note) — no --seed."""
        seen = {}

        def fake(mode, n, *, temperature=0.3, rng=None):
            seen.update(mode=mode, n=n, temperature=temperature)
            return ["167396", "504560", "275546", "1", "2"]
        monkeypatch.setattr(self._PICK, fake)
        argv = REGISTRY.get("tng_grid").build_command(
            {"band": "VIS", "mode": "most_massive", "temperature": "0.5"})
        assert seen == {"mode": "most_massive", "n": 5, "temperature": 0.5}
        assert argv[argv.index("--ids") + 1] == "167396,504560,275546,1,2"
        assert "most massive" in argv[argv.index("--note") + 1]
        assert "--seed" not in argv

    def test_tng_stack_step_explicit_id_wins(self):
        argv = REGISTRY.get("tng_stack").build_command(
            {"band": "H", "galaxy_id": "167396"})
        assert argv[argv.index("--band") + 1] == "H"
        assert argv[argv.index("--id") + 1] == "167396"
        assert "--seed" not in argv

    def test_tng_stack_step_mode_picks_one(self, monkeypatch):
        monkeypatch.setattr(self._PICK, lambda *a, **k: ["999"])
        argv = REGISTRY.get("tng_stack").build_command(
            {"band": "VIS", "mode": "biggest_radius"})
        assert argv[argv.index("--id") + 1] == "999"

    def test_tng_stack_step_no_cache_falls_back_to_random(self, monkeypatch):
        monkeypatch.setattr(self._PICK, lambda *a, **k: [])
        argv = REGISTRY.get("tng_stack").build_command({"band": "VIS"})
        assert "--id" not in argv
        assert argv[argv.index("--seed") + 1] == "-1"

    def test_poster_cutout_modes(self):
        step = REGISTRY.get("poster_cutout")
        for mode in ("star", "lens", "tng", "field"):
            argv = step.build_command({"mode": mode})
            assert argv[argv.index("--mode") + 1] == mode
        argv = step.build_command({})
        assert argv[argv.index("--mode") + 1] == "tng"

    def test_poster_star_freezes_active_stellar_prior(self, monkeypatch):
        stars = {"version": 6, "fingerprint": "s" * 64}
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.active_star",
            lambda: stars,
        )
        step = REGISTRY.get("poster_cutout")
        prepared = step.prepare_params({"mode": "star"})
        argv = step.build_command(prepared)
        assert json.loads(argv[argv.index("--star-prior-json") + 1]) == stars

    def test_poster_field_mode_helpers(self):
        """`field` overrides no counts and accepts any non-empty scene."""
        assert _counts_for_mode("field") == {}
        assert _counts_for_mode("tng")["n_galaxies"] == 1
        meta = {"n_galaxies": 3, "n_stars": 0, "n_lenses": 1}
        assert _record_ok("field", meta)
        assert not _record_ok("field",
                              {"n_galaxies": 0, "n_stars": 0, "n_lenses": 0})

    def test_synthetic_generate_galaxy_density_flag(self):
        """Generation has one TNG galaxy population (one density flag, no Sérsic density)."""
        step = REGISTRY.get("synthetic_generate")
        base = {"n_train": 10, "n_valid": 2, "image_size": 252,
                "batch_size": 4, "steps": 100,
                "galaxy_density_arcmin2": Config.GALAXY_DENSITY_ARCMIN2}
        argv = step.build_command(base)
        assert (argv[argv.index("--galaxy-density-arcmin2") + 1]
                == f"{Config.GALAXY_DENSITY_ARCMIN2:.17g}")
        custom = step.build_command({
            **base, "galaxy_density_arcmin2": "175",
        })
        assert custom[
            custom.index("--galaxy-density-arcmin2") + 1
        ] == "175"
        assert "--sersic-density-arcmin2" not in argv

    def test_synthetic_generate_can_make_the_records_that_the_recipe_needs(self):
        """Left blank, the script decides. The recipe reads other blank pixels, which the help names."""
        step = REGISTRY.get("synthetic_generate")
        [param] = [param for param in step.task_params if param.name == "blank_pixels"]
        needed = TrainingRecipe.euclid_polish().observation.blank_pixels
        assert param.default is None and needed in param.choices and f"{needed!r}" in param.help
        base = {"galaxy_density_arcmin2": "175"}
        assert "--blank-pixels" not in step.build_command(step.fill_task_params(base))
        argv = step.build_command(step.fill_task_params({**base, "blank_pixels": needed}))
        assert argv[argv.index("--blank-pixels") + 1] == needed
        assert run_pipeline.parse_args(argv[1:]).blank_pixels == needed

    def test_synthetic_generate_preserves_galaxy_density_precision(self):
        """The CLI density must not round above its embedded prior limit."""
        density = 372.83171874532775
        step = REGISTRY.get("synthetic_generate")

        argv = step.build_command({"galaxy_density_arcmin2": density})
        serialized = argv[argv.index("--galaxy-density-arcmin2") + 1]

        assert serialized == "372.83171874532775"
        assert float(serialized) == density

    def test_synthetic_generate_embeds_active_euclid_joint_population(
        self, monkeypatch, tmp_path,
    ):
        """FASRC jobs embed the activated Euclid brightness-radius law."""
        del tmp_path
        joint = {
            "version": 6,
            "kind": "euclid_vis2fwhm_sersic_re_joint",
            "valid": True,
            "active": True,
            "fingerprint": "a" * 64,
            "generation": {"surface_density_arcmin2": 100.0},
            "radius_law": {},
        }
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
            lambda: {"active": joint, "candidate": joint, "is_active": True},
        )
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.star_state",
            lambda: {"active": {
                "population": {
                    "density_arcmin2": 10.0,
                    "magnitude_slope": 0.3,
                    "mag_bright": 14.0,
                    "mag_faint": 28.0,
                },
            }, "is_active": True},
        )
        step = REGISTRY.get("synthetic_generate")
        prepared = step.prepare_params({
            "n_train": 10,
            "n_valid": 2,
            "image_size": 252,
            "batch_size": 4,
            "steps": 100,
        })
        argv = step.build_command(prepared)

        assert argv[argv.index("--galaxy-density-arcmin2") + 1] == "100"
        embedded = json.loads(
            argv[argv.index("--joint-galaxy-population-json") + 1]
        )
        assert embedded["fingerprint"] == "a" * 64

    def test_synthetic_generate_requires_active_euclid_joint_fit(self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
            lambda: {"active": None, "candidate": None, "is_active": False},
        )

        with pytest.raises(ValueError, match="activate the Euclid VIS 2FWHM"):
            REGISTRY.get("synthetic_generate").prepare_params({})

    def test_synthetic_generate_serializes_euclid_joint_contract(
        self, monkeypatch,
    ):
        joint = {
            "version": 6,
            "kind": "euclid_vis2fwhm_sersic_re_joint",
            "valid": True,
            "validated": False,
            "active": True,
            "fingerprint": "b" * 64,
            "generation": {"surface_density_arcmin2": 100.0},
            "provenance": {
                "brightness": "Q1 VIS 2FWHM",
                "radius": "MER morphology VIS Sérsic radius",
                "cosmos_used": False,
            },
        }
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
            lambda: {"active": joint, "candidate": joint, "is_active": True},
        )
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.star_state",
            lambda: {"active": {"population": {}}, "is_active": True},
        )

        prepared = REGISTRY.get("synthetic_generate").prepare_params({})
        argv = REGISTRY.get("synthetic_generate").build_command(prepared)
        embedded = json.loads(
            argv[argv.index("--joint-galaxy-population-json") + 1]
        )

        assert embedded["kind"] == "euclid_vis2fwhm_sersic_re_joint"
        assert embedded["provenance"]["cosmos_used"] is False

    def test_synthetic_generate_requires_active_stellar_fit(self, monkeypatch):
        joint = {
            "generation": {"surface_density_arcmin2": 207.0},
        }
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
            lambda: {"active": joint, "candidate": joint, "is_active": True},
        )
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.star_state",
            lambda: {"active": None, "is_active": False},
        )

        with pytest.raises(ValueError, match=r"valid Euclid stellar"):
            REGISTRY.get("synthetic_generate").prepare_params({})

    def test_synthetic_generate_needs_no_vis_noise_calibration(self, monkeypatch):
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
            lambda: {
                "active": {"generation": {"surface_density_arcmin2": 100.0}},
                "is_active": True,
            },
        )
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.star_state",
            lambda: {"active": {"population": {}}, "is_active": True},
        )

        step = REGISTRY.get("synthetic_generate")
        prepared = step.prepare_params({})

        assert not any(key.startswith("_vis_noise") for key in prepared)
        assert not any("vis-noise" in part for part in step.build_command(prepared))

    def test_synthetic_generate_force_flag(self):
        """The "Override existing data" checkbox adds --force (regenerate from
        scratch); absent / falsey → resume (no --force)."""
        step = REGISTRY.get("synthetic_generate")
        base = {"n_train": 10, "n_valid": 2, "image_size": 252,
                "batch_size": 4, "steps": 100,
                "galaxy_density_arcmin2": 207.0}
        assert "--force" not in step.build_command(base)
        assert "--force" in step.build_command({**base, "force": "1"})
        assert "--force" in step.build_command({**base, "force": True})
        assert "--force" not in step.build_command({**base, "force": "0"})
        assert "--force" not in step.build_command({**base, "force": ""})

    def test_synthetic_generate_star_field_flags(self):
        """Star density (taken from the active stellar prior) reaches
        run_pipeline; absent is omitted."""
        step = REGISTRY.get("synthetic_generate")
        base = {"n_train": 10, "n_valid": 2, "image_size": 252,
                "batch_size": 4, "steps": 100,
                "galaxy_density_arcmin2": 207.0}
        argv = step.build_command({**base, "star_density_arcmin2": "3"})
        assert argv[argv.index("--star-density-arcmin2") + 1] == "3"
        # absent → no flags
        plain = step.build_command(base)
        assert "--star-density-arcmin2" not in plain

    def test_synthetic_generate_lens_field_flags(self):
        """Lens density + σ_v range from System › Config reach run_pipeline."""
        step = REGISTRY.get("synthetic_generate")
        base = {"n_train": 10, "n_valid": 2, "image_size": 252,
                "batch_size": 4, "steps": 100,
                "galaxy_density_arcmin2": 207.0}
        argv = step.build_command({
            **base, "lens_density_arcmin2": "8", "lens_sigma_v_min_kms": "180",
            "lens_sigma_v_max_kms": "400"})
        assert argv[argv.index("--lens-density-arcmin2") + 1] == "8"
        assert argv[argv.index("--lens-sigma-v-min-kms") + 1] == "180"
        assert argv[argv.index("--lens-sigma-v-max-kms") + 1] == "400"
        plain = step.build_command(base)
        for flag in ("--lens-density-arcmin2", "--lens-sigma-v-min-kms",
                     "--lens-sigma-v-max-kms"):
            assert flag not in plain

    def test_lookup_by_id(self):
        assert isinstance(REGISTRY.get("download_euclid_cutouts"),
                          EuclidCutoutDownloadStep)
        assert isinstance(REGISTRY.get("ensemble_train"), EnsembleTrainStep)

    def test_unknown_step_raises(self):
        with pytest.raises(KeyError, match="unknown"):
            REGISTRY.get("nonexistent")

    def test_gpu_steps_are_the_expected_set(self):
        """Only model inference/training/evaluation steps request GPUs."""
        gpu_steps = {s.step_id for s in REGISTRY.all() if s.needs_gpu}
        assert gpu_steps == {"ensemble_train"}

    def test_euclid_psf_extract_uses_chosen_cpu_count(self):
        """The all-band Euclid ePSF step no longer locks CPUs (the user picks
        the count in the form); it builds cluster PSFs in parallel across all
        allocated CPUs, passed through as ``--max-procs``."""
        step = REGISTRY.get("extract_euclid_psf")
        assert step.fixed_cpus is None              # CPU field is editable
        argv = step.build_command({"n_cpus": 16})
        assert argv[argv.index("--max-procs") + 1] == "16"

    def test_euclid_psf_extract_clustering_params(self):
        """Average + minimum stars per cluster come from the step form and are
        forwarded to the extraction script (they live on the Synthetic › PSF
        step card now, not the universal Config tab)."""
        step = REGISTRY.get("extract_euclid_psf")
        argv = step.build_command({
            "stars_per_psf": "120", "min_stars_per_psf": "30", "n_cpus": "8",
        })
        assert argv[argv.index("--stars-per-psf") + 1] == "120"
        assert argv[argv.index("--min-stars-per-psf") + 1] == "30"
        # The extraction defaults pool 4× more stars than the former 100/50
        # regime, producing ~1/4 as many lower-noise regional kernels.
        argv2 = step.build_command({"n_cpus": "8"})
        assert argv2[argv2.index("--stars-per-psf") + 1] == "400"
        assert argv2[argv2.index("--min-stars-per-psf") + 1] == "200"

    def test_no_step_locks_cpus(self):
        """No registered step pins its CPU count — the user picks it in
        the form (the submit route still enforces ``fixed_cpus`` when a
        step declares one)."""
        locked = {s.step_id for s in REGISTRY.all() if s.fixed_cpus is not None}
        assert locked == set()

    def test_every_step_has_label(self):
        for s in REGISTRY.all():
            assert s.label
            assert s.step_id


# ---------------------------------------------------------------------------
# Sanity: every concrete subclass builds a non-empty command
# ---------------------------------------------------------------------------

class TestConcreteSteps:

    @pytest.mark.parametrize("step_cls", [EuclidCutoutDownloadStep])
    def test_builds_nonempty_command(self, step_cls):
        step = step_cls()
        argv = step.build_command({})    # defaults only
        assert argv
        assert argv[0].startswith("scripts/")
        assert all(isinstance(a, str) for a in argv)

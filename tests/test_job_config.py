"""Universal job-config persistence + the /config save endpoint."""

from __future__ import annotations

import pytest

from euclid_polish.config import Config
from euclid_polish.training.settings import setting_default
from euclid_polish_lab.training.setting_text import write_setting
from euclid_polish_lab.web import job_config
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.helpers.realism_overview import saturation_item
from euclid_polish_lab.web.steps.training import EnsembleTrainStep


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture
def cfg_path(tmp_path, monkeypatch):
    p = tmp_path / "job_config.json"
    monkeypatch.setattr(job_config, "CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(job_config, "CONFIG_PATH", str(p))
    return p


def test_defaults_and_odd_vis_pixels(cfg_path):
    c = job_config.load()
    assert c.vis_pixels % 2 == 1            # default must be odd


def test_update_persists_and_forces_odd(cfg_path):
    c = job_config.update({"vis_pixels": "512", "n_train": "1234", "lens_density_arcmin2": "2.5"})
    assert c.vis_pixels == 513              # even → bumped to odd
    assert c.n_train == 1234
    assert c.lens_density_arcmin2 == 2.5
    # survives a reload (persisted to disk)
    again = job_config.load()
    assert again.vis_pixels == 513
    assert again.n_train == 1234


def test_a_setting_of_an_older_version_is_ignored(client, cfg_path):
    cfg_path.write_text('{"asinh_scale": 250, "n_train": 1234}')
    assert client.get("/api/config").get_json()["config"] == {**job_config.defaults(), "n_train": 1234}
    assert client.post("/api/config/save", data={"asinh_scale": "5", "n_valid": "7"}).status_code == 200
    assert job_config.load().n_valid == 7


def test_blank_fields_are_ignored(cfg_path):
    job_config.update({"n_valid": "42"})
    c = job_config.update({"n_valid": "", "n_train": "77"})
    assert c.n_valid == 42                  # blank didn't wipe it
    assert c.n_train == 77


@pytest.mark.parametrize("text", ['{"n_train": 9000, "n_test": 77,', "[1, 2]"])
def test_a_damaged_file_is_reported_and_kept(client, cfg_path, text):
    cfg_path.write_text(text)
    with pytest.raises(ValueError, match="job_config.json cannot be read"):
        job_config.load()
    for answer in (client.get("/api/config"), client.post("/api/config/save", data={"n_valid": "50"})):
        assert answer.status_code == 500
        assert "job_config.json cannot be read" in answer.get_json()["error"]
    item = saturation_item()
    assert item["state"] == "bad" and "job_config.json" in item["detail"]
    assert cfg_path.read_text() == text


def test_save_endpoint_round_trips(client, cfg_path):
    r = client.post("/api/config/save", data={
        "vis_pixels": "300",               # even → coerced
        "n_train": "8000", "n_valid": "200",
        "hr_image_size": "510",
    })
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert d["config"]["vis_pixels"] == 301
    assert d["config"]["n_train"] == 8000
    assert d["note"] and "odd" in d["note"]


def test_config_page_renders(client, cfg_path):
    r = client.get("/system/config")
    assert r.status_code == 200
    assert b'id="root"' in r.data


def test_lens_field_defaults_update_and_mapping(cfg_path):
    c = job_config.load()
    assert c.lens_density_arcmin2 == Config.LENS_DENSITY_ARCMIN2
    assert c.lens_sigma_v_min_kms == Config.LENS_SIGMA_V_MIN_KMS
    c = job_config.update({"lens_density_arcmin2": "8", "lens_sigma_v_min_kms": "180",
                           "lens_sigma_v_max_kms": "400"})
    assert c.lens_density_arcmin2 == 8.0 and c.lens_sigma_v_min_kms == 180.0
    assert c.lens_sigma_v_max_kms == 400.0
    assert job_config.load().lens_density_arcmin2 == 8.0      # persisted
    m = job_config.FASRC_STEP_PARAMS["synthetic_generate"]
    for k in ("lens_density_arcmin2", "lens_sigma_v_min_kms", "lens_sigma_v_max_kms"):
        assert m[k] == k


def test_star_field_defaults_and_update(cfg_path):
    c = job_config.load()
    assert c.star_density_arcmin2 == Config.DEFAULT_STAR_DENSITY_ARCMIN2
    c = job_config.update({"star_density_arcmin2": "4.2"})
    assert c.star_density_arcmin2 == 4.2
    assert job_config.load().star_density_arcmin2 == 4.2


def test_star_field_mapped_for_synthetic_generate():
    m = job_config.FASRC_STEP_PARAMS["synthetic_generate"]
    assert m["star_density_arcmin2"] == "star_density_arcmin2"


def test_galaxy_density_defaults_updates_and_maps_to_generators(cfg_path):
    c = job_config.load()
    assert c.galaxy_density_arcmin2 == 100.0
    c = job_config.update({"galaxy_density_arcmin2": "175"})
    assert c.galaxy_density_arcmin2 == 175.0
    assert job_config.load().galaxy_density_arcmin2 == 175.0
    assert (
        job_config.FASRC_STEP_PARAMS["synthetic_generate"]["galaxy_density_arcmin2"]
        == "galaxy_density_arcmin2"
    )


def test_psf_warp_mapped_for_all_generation_and_training_steps():
    keys = ("psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma",
            "saturation_mask_prob")
    for step_id in ("synthetic_generate", "ensemble_train"):
        mapping = job_config.FASRC_STEP_PARAMS[step_id]
        for key in keys:
            assert mapping[key] == key


def test_config_page_renders_training_section(client, cfg_path):
    r = client.get("/system/config")
    assert r.status_code == 200
    assert b'id="root"' in r.data


# -- WDSR LR schedule + plateau guard knobs -------------------------------- #

def test_lr_and_plateau_defaults_from_config(cfg_path):
    c = job_config.load()
    assert c.lr_peak == Config.LR_PEAK
    assert c.lr_final == Config.LR_FINAL
    assert c.lr_warmup_steps == Config.LR_WARMUP_STEPS
    assert c.plateau_lr_enabled == int(Config.PLATEAU_LR_ENABLED)
    assert c.plateau_lr_metric == Config.PLATEAU_LR_METRIC
    assert c.psf_warp_prob == Config.TRAIN_PSF_WARP_PROB
    assert c.psf_warp_alpha_max == Config.TRAIN_PSF_WARP_ALPHA_MAX
    assert c.psf_warp_sigma == Config.TRAIN_PSF_WARP_SIGMA
    assert c.saturation_mask_prob == Config.TRAIN_SATURATION_MASK_PROB


def test_lr_and_plateau_update_and_persist(cfg_path):
    c = job_config.update({
        "lr_peak": "3e-4", "lr_final": "1e-5", "lr_warmup_steps": "1500",
        "plateau_lr_enabled": "0", "plateau_lr_factor": "0.3",
        "plateau_lr_patience": "8000", "plateau_lr_min_delta": "0.05",
        "plateau_lr_cooldown": "3000", "plateau_lr_min_lr": "1e-7",
        "plateau_lr_metric": "psnr_stretched",
    })
    assert c.lr_peak == 3e-4 and c.lr_final == 1e-5 and c.lr_warmup_steps == 1500
    assert c.plateau_lr_enabled == 0                    # "off" coerced to int 0
    assert c.plateau_lr_factor == 0.3 and c.plateau_lr_patience == 8000
    assert c.plateau_lr_min_delta == 0.05 and c.plateau_lr_cooldown == 3000
    assert c.plateau_lr_min_lr == 1e-7
    assert c.plateau_lr_metric == "psnr_stretched"     # string kept verbatim
    again = job_config.load()
    assert again.lr_peak == 3e-4 and again.plateau_lr_enabled == 0
    assert again.plateau_lr_metric == "psnr_stretched"


def test_lr_plateau_mapped_for_ensemble_train():
    m = job_config.FASRC_STEP_PARAMS["ensemble_train"]
    for k in ("lr_peak", "lr_final", "lr_warmup_steps", "plateau_lr_enabled",
              "plateau_lr_factor", "plateau_lr_patience", "plateau_lr_min_delta",
              "plateau_lr_cooldown", "plateau_lr_min_lr", "plateau_lr_metric"):
        assert m[k] == k                               # identity mapping
    for k in ("psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma",
              "saturation_mask_prob"):
        assert m[k] == k


def test_saturation_mask_probability_is_capped_at_half(cfg_path):
    cfg_path.write_text('{"saturation_mask_prob": 0.9}')
    assert job_config.load().saturation_mask_prob == 0.5


def test_a_bad_training_value_is_refused_in_the_words_of_the_recipe(client, cfg_path):
    job_config.update({"lr_peak": "3e-4", "plateau_lr_enabled": "true", "n_train": "10"})
    for name, value, message in (
            ("lr_peak", "fast", "lr_peak must be a number, got 'fast'"),
            ("lr_peak", "0", "lr_peak must be greater than 0, got 0.0"),
            ("saturation_mask_prob", "0.9", "saturation_mask_prob must be in [0, 0.5], got 0.9"),
            ("lr_warmup_steps", "2.5", "lr_warmup_steps must be a whole number of at least 0, got 2.5"),
            ("plateau_lr_enabled", "maybe", "plateau_lr_enabled must be true or false, got 'maybe'"),
            ("plateau_lr_metric", "loss", "plateau_lr_metric must be one of")):
        answer = client.post("/api/config/save", data={"n_train": "20", name: value})
        assert answer.status_code == 400
        assert message in answer.get_json()["error"]
    saved = job_config.load()
    assert (saved.lr_peak, saved.plateau_lr_enabled, saved.n_train) == (3e-4, 1, 10)


@pytest.mark.parametrize(("name", "value", "message"), [
    ("n_train", "12x", "n_train must be a whole number, got '12x'"),
    ("n_test", "2.5", "n_test must be a whole number, got '2.5'"),
    ("lens_density_arcmin2", "nan", "lens_density_arcmin2 must be a number, got 'nan'"),
])
def test_a_number_that_cannot_be_read_is_refused_and_nothing_is_saved(client, cfg_path, name, value, message):
    answer = client.post("/api/config/save", data={"n_valid": "20", name: value})
    assert answer.status_code == 400 and message in answer.get_json()["error"]
    assert not cfg_path.exists()


def test_the_training_fields_take_their_defaults_from_the_recipe():
    defaults = job_config.defaults()
    assert {name: defaults[name] for name in job_config.FASRC_STEP_PARAMS["ensemble_train"]} == {
        name: setting_default(name) for name in job_config.FASRC_STEP_PARAMS["ensemble_train"]}


def test_config_page_renders_lr_plateau_section(client, cfg_path):
    r = client.get("/system/config")
    assert r.status_code == 200
    assert b'id="root"' in r.data


def test_ensemble_train_build_command_injects_lr_plateau_flags(monkeypatch):
    monkeypatch.setattr(
        "euclid_polish_lab.web.steps.training.next_member_names",
        lambda base, k: [f"member_{i:02d}" for i in range(k)])
    params = {
        "n_members": "5", "steps": "100000",
        "lr_peak": "3e-4", "lr_warmup_steps": "1500",
        "plateau_lr_enabled": "0", "plateau_lr_metric": "psnr_stretched",
    }
    cmd = EnsembleTrainStep().build_command(params)
    assert "--lr-peak" in cmd and cmd[cmd.index("--lr-peak") + 1] == "3e-4"
    assert "--lr-warmup-steps" in cmd
    assert cmd[cmd.index("--plateau-lr-enabled") + 1] == "0"
    assert cmd[cmd.index("--plateau-lr-metric") + 1] == "psnr_stretched"
    # A blank knob writes its default, so the job script shows every setting of the run.
    assert cmd[cmd.index("--lr-final") + 1] == write_setting(setting_default("lr_final"))


def test_with_fasrc_params_merges_config_like_a_submit(cfg_path):
    """The submit route and the resource advisor's recommend POST complete a
    form the same way: /config overrides the form, except on ensemble_train,
    whose page may submit its own value."""
    job_config.update({"n_valid": "300", "lr_peak": "3e-4"})
    form = {"regenerate_splits": "validate", "n_valid": "5"}
    merged = job_config.with_fasrc_params("synthetic_generate", form)
    assert merged["n_valid"] == "300" and merged["n_train"] == "6400"
    assert merged["image_size"] == "510" and merged["regenerate_splits"] == "validate"
    assert form == {"regenerate_splits": "validate", "n_valid": "5"}    # not mutated
    train = job_config.with_fasrc_params("ensemble_train", {"lr_peak": "1e-3"})
    assert train["lr_peak"] == "1e-3" and train["lr_final"] == str(job_config.load().lr_final)
    assert job_config.with_fasrc_params("tng_grid", {"a": "1"}) == {"a": "1"}

"""TrainingRecipe: checks, conversions and named recipes; the files of a checkpoint folder."""

from __future__ import annotations

import dataclasses
import inspect
import json
import subprocess
import sys

import pytest

from euclid_polish.inference.checkpoint import read_model_spec
from euclid_polish.instrument import EUCLID
from euclid_polish.model import Model
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.training import isotropy, recipe
from euclid_polish.training.members import _KEPT, NETWORK_SETTINGS, MemberTrainSpec
from euclid_polish.training.models import output_knee
from euclid_polish.training.origin import read_origin, write_model_spec, write_origin
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.run_setup import TrainSettings
from euclid_polish.training.trainer import Trainer

KNEES = (0.1, 1.0, 10.0)
LEARNED = {"asinh_knees": KNEES, "learn_output_knee": True, "knee_loss": "balanced", "forward_onthefly": True}

#: Settings of ``Model.train`` and their defaults.
TRAIN_DEFAULTS = {item.name: item.default for item in dataclasses.fields(TrainSettings)}

#: Recipes that together use every setting that a run can record.
RECIPES = {
    "defaults": {},
    "one knee": {"asinh_knee": 30.0, "icnr": True, "starless": True, "loss": "l3", "bootstrap": 0.5,
                 "target_psf_fwhm_arcsec": 0.0, "noise_aug": 0.5, "seed": 3},
    "one image per knee": {"asinh_knees": KNEES, "knee_loss": "balanced", "knee_tilt": -0.5},
    "fixed output knee": {"asinh_knees": KNEES, "output_knee": 1.0, "knee_loss": "balanced",
                          "loss_knees": (1.0, 10.0), "loss_knee_weights": (2.0, 1.0)},
    "lupton": {**LEARNED, "lupton_loss": True, "brightness_consistency": True},
    "live": {"forward_onthefly": True, "psf_subset": 8, "noise_texture_jitter": True, "galaxy_blur_prob": 0.5,
             "galaxy_blur_fwhm_max": 0.3, "galaxy_flux_scale_prob": 0.1, "smooth_light_prob": 0.2,
             "nisp_artefacts": "real", "blank_pixels": "q1", "bright_stars": "far,trails", "crops_per_field": 2,
             "hr_crop_size": 64, "psf_warp_prob": 0.5, "saturation_mask_prob": 0.1},
    "penalties": {**LEARNED, "output_knee": 1.0, "loss_floor": 1.0, "isotropy_penalty": 0.5, "isotropy_knee": 0.1,
                  "isotropy_scales": ((64.0, 3.0, 21.0, 1.0),), "isotropy_per_batch": True,
                  "isotropy_tolerance": 0.0, "real_equivariance": 0.3, "real_equivariance_tiles": "tiles.npy",
                  "real_equivariance_batch": 2, "real_equivariance_ramp": (0.1, 0.2),
                  "real_equivariance_mask": (0, 0), "xla": True, "bf16": True},
}


def test_the_defaults_behind_none_are_those_of_the_training_modules():
    assert recipe.DEFAULT_ISOTROPY_KNEE_E == isotropy.DEFAULT_KNEE_E
    assert isotropy.canonical_scales(isotropy.DEFAULT_SCALES) == recipe.DEFAULT_ISOTROPY_SCALES
    assert recipe.DEFAULT_ISOTROPY_TOLERANCE == isotropy.DEFAULT_TOLERANCE
    assert isotropy.canonical_scales(isotropy.LEGACY_SCALES) == recipe.LEGACY_ISOTROPY_SCALES
    assert recipe.LEARNED_KNEE_BOUNDS_E == (output_knee.KNEE_MIN_E, output_knee.KNEE_MAX_E)


@pytest.mark.parametrize("changes", RECIPES.values(), ids=RECIPES)
def test_the_keywords_exist_and_hold_every_setting(changes):
    chosen = TrainingRecipe().replace(**changes)
    trains = {*inspect.signature(Trainer.train).parameters, *TRAIN_DEFAULTS}
    makes = inspect.signature(Model.__init__).parameters
    assert set(chosen.model_kwargs()) <= set(makes)
    assert set(chosen.train_kwargs()) <= trains
    given = {**chosen.model_kwargs(), **chosen.train_kwargs()}
    for name, value in changes.items():
        assert given[recipe.TRAIN_KEYWORDS.get(name, name)] == value, name


def test_a_setting_that_is_left_out_has_the_default_of_model_train():
    given, settings = TrainingRecipe().train_kwargs(), TrainingRecipe().settings()
    left_out = {name for name in settings if recipe.TRAIN_KEYWORDS.get(name, name) in TRAIN_DEFAULTS
                and recipe.TRAIN_KEYWORDS.get(name, name) not in given}
    assert "isotropy_penalty" in left_out
    for name in left_out:
        assert TRAIN_DEFAULTS[recipe.TRAIN_KEYWORDS.get(name, name)] == settings[name], name


@pytest.mark.parametrize("changes", RECIPES.values(), ids=RECIPES)
def test_conversions_lose_nothing(changes):
    chosen = TrainingRecipe().replace(steps=100, lr_peak=1e-3, batch_size=2, **changes)
    assert TrainingRecipe.from_dict(json.loads(json.dumps(chosen.to_dict()))) == chosen

    entry = json.loads(json.dumps(chosen.to_member_spec()))
    assert TrainingRecipe.from_member_spec(entry, base=chosen.replace(loss="mse", bootstrap=None)) == chosen

    origin = json.loads(json.dumps(chosen.to_origin()))
    read = TrainingRecipe.from_origin(origin)
    assert read.to_origin() == chosen.to_origin()
    unused = {name for name in chosen.settings() if not chosen._used(name)}
    for name, value in chosen.settings().items():
        if name not in recipe.UNRECORDED and name not in unused:
            assert read.settings()[name] == value, name


def test_every_setting_is_recorded_or_listed_as_unrecorded():
    lists = [*recipe._ORIGIN_ALWAYS, *recipe._ORIGIN_KNEES, *recipe._ORIGIN_IF_USED,
             "output_knee", "learn_output_knee", *recipe.UNRECORDED]
    assert sorted(lists) == sorted(TrainingRecipe.SETTINGS)


def test_a_continued_member_keeps_every_recorded_setting_but_these():
    """A new recorded setting has to be added to ``members._KEPT``, or here if a run may change it."""
    the_run_decides = {"seed", "steps", "noise_aug", "bootstrap", "forward_onthefly", "batch_size", "psf_subset",
                       "crops_per_field", "hr_crop_size", "psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma",
                       "saturation_mask_prob"}
    recorded = set(TrainingRecipe.SETTINGS) - set(recipe.UNRECORDED)
    assert recorded == {*_KEPT, *NETWORK_SETTINGS, *the_run_decides}
    assert not the_run_decides & set(_KEPT)


def test_the_keywords_of_model_train_have_two_defaults_of_their_own():
    settings = TrainingRecipe().settings()
    names = {recipe.TRAIN_KEYWORDS.get(name, name): name for name in settings}
    other = {name: value for name, value in TRAIN_DEFAULTS.items()
             if name in names and value != settings[names[name]]}
    assert other == {"steps": 300_000, "batch_size": 16}


def test_the_crop_of_a_recipe_matters_only_for_the_live_forward_model():
    """Otherwise the data decides the crop, and ``run_setup.check_crop`` checks the penalties against it."""
    changes = {"asinh_knees": KNEES, "learn_output_knee": True, "output_knee": 10.0, "isotropy_penalty": 0.5,
               "real_equivariance": 0.3, "real_equivariance_tiles": "tiles.npy", "real_equivariance_mask": (64, 0)}
    chosen = TrainingRecipe.small(2).replace(**changes)
    assert chosen.scene.hr_crop_size == 96
    with pytest.raises(ValueError, match="must fit hr_crop_size=96"):
        chosen.replace(forward_onthefly=True)


def test_origin_names_what_only_the_mode_knows():
    origin = TrainingRecipe().replace(**RECIPES["penalties"]).to_origin(
        op="fork", forked_from="member_01·psnr", learned_knee_bounds=(0.1, 1e4))
    assert list(origin)[:3] == ["op", "forked_from", "seed"]
    assert (origin["op"], origin["forked_from"]) == ("fork", "member_01·psnr")
    assert origin["learned_output_knee"] == {"init_e": 1.0, "min_e": 0.1, "max_e": 1e4}
    assert "output_knee" not in origin


def test_an_old_origin_says_by_silence_what_was_off():
    old = {"op": "add", "commit": "abc", "seed": 1, "asinh_knees": list(KNEES), "forward_onthefly": True,
           "learned_output_knee": {"init_e": 10.0, "min_e": 0.1, "max_e": 1e4}, "isotropy_penalty": 0.5,
           "real_equivariance": 0.1, "real_equivariance_tiles": "tiles.npy"}
    read = TrainingRecipe.from_origin(old)
    assert (read.observation.blank_pixels, read.observation.bright_stars) == ("off", "off")
    assert read.penalties.isotropy_scales == recipe.LEGACY_ISOTROPY_SCALES
    assert read.penalties.real_equivariance_mask == (0, 0)
    assert TrainingRecipe().observation.blank_pixels != "off"


@pytest.mark.parametrize(("changes", "words"), [
    ({"loss": "berhu"}, ("loss", "berhu", "l1")),
    ({"steps": 0}, ("steps", "0", "1")),
    ({"steps": 10.5}, ("steps", "10.5")),
    ({"lr_peak": "fast"}, ("lr_peak", "fast", "number")),
    ({"lr_peak": float("nan")}, ("lr_peak", "nan")),
    ({"noise_aug": True}, ("noise_aug", "True")),
    ({"xla": 1}, ("xla", "true or false", "1")),
    ({"psf_warp_prob": 1.5}, ("psf_warp_prob", "1.5", "[0, 1]")),
    ({"saturation_mask_prob": 0.7}, ("saturation_mask_prob", "0.7", "0.5")),
    ({"target_psf_fwhm_arcsec": -1}, ("target_psf_fwhm_arcsec", "-1", "arcsec")),
    ({"asinh_knees": [1.0]}, ("asinh_knees", "two distinct")),
    ({"blank_pixels": "dr9"}, ("blank_pixels", "dr9", "off")),
    ({"hr_crop_size": 65}, ("hr_crop_size", "65", "2")),
    ({"milestones": (150,), "evaluate_every": 100}, ("milestones", "150", "evaluate_every=100")),
    ({"asinh_knee": 1.0, "asinh_knees": KNEES}, ("asinh_knee", "asinh_knees", "not both")),
    ({"output_knee": 1.0}, ("output_knee", "asinh_knees")),
    ({**LEARNED, "output_knee": 1e6}, ("learned output knee", "0.01", "1000000.0")),
    ({"asinh_knees": KNEES, "knee_tilt": 1.0}, ("knee_tilt", "balanced")),
    ({"asinh_knees": KNEES, "loss_floor": 1.0}, ("loss_floor", "learn_output_knee")),
    ({**LEARNED, "loss_knees": (2.0, 3.0)}, ("loss_knees", "2.0", "10.0")),
    ({**LEARNED, "loss_knee_weights": (1.0,)}, ("loss_knee_weights", "(3)", "got 1")),
    ({**LEARNED, "lupton_loss": True, "loss_floor": 1.0}, ("lupton_loss", "excludes loss_floor")),
    ({"isotropy_knee": 0.1}, ("isotropy_knee=0.1", "positive isotropy_penalty")),
    ({"isotropy_tolerance": 0.0}, ("isotropy_tolerance=0.0", "positive isotropy_penalty")),
    ({"isotropy_penalty": 0.5}, ("isotropy_penalty=0.5", "learn_output_knee")),
    ({**LEARNED, "forward_onthefly": False, "brightness_consistency": True},
     ("brightness_consistency", "forward_onthefly")),
    ({**LEARNED, "isotropy_penalty": 0.5, "hr_crop_size": 64}, ("isotropy_scales", "128", "hr_crop_size=64")),
    ({**LEARNED, "isotropy_penalty": 0.5, "isotropy_scales": [[64, 1, 21]]}, ("isotropy_scales", "[64, 1, 21]")),
    ({**LEARNED, "real_equivariance": 0.5}, ("real_equivariance", "real_equivariance_tiles")),
    ({**LEARNED, "real_equivariance": 0.5, "real_equivariance_tiles": "t", "real_equivariance_mask": (64, 0)},
     ("real_equivariance_mask", "64", "128-px")),
    ({"galaxy_blur_prob": 0.5}, ("galaxy_blur_prob=0.5", "forward_onthefly")),
    ({"forward_onthefly": True, "bright_stars": "trails", "blank_pixels": "off"}, ("trails", "blank_pixels")),
])
def test_a_wrong_setting_is_named_with_its_value_and_the_valid_ones(changes, words):
    with pytest.raises(ValueError) as error:
        TrainingRecipe().replace(**changes)
    for word in words:
        assert word in str(error.value)


def test_unknown_names_suggest_the_near_ones():
    with pytest.raises(ValueError, match="'galaxy_blur_prob'"):
        TrainingRecipe().replace(galaxy_blur_probability=0.5)
    with pytest.raises(ValueError, match="'asinh_knees'"):
        TrainingRecipe.from_dict({"network": {"asin_knees": None}})
    with pytest.raises(ValueError, match="'network'"):
        TrainingRecipe.from_dict({"networks": {}})
    with pytest.raises(ValueError, match="'steps' is not a member-spec key"):
        TrainingRecipe.from_member_spec({"steps": 5})


def test_replace_takes_groups_and_leaves_the_original_alone():
    start = TrainingRecipe()
    changed = start.replace(network=recipe.NetworkSettings(num_res_blocks=2), loss="l2", icnr=True)
    assert (changed.network.num_res_blocks, changed.network.icnr, changed.loss.loss) == (2, True, "l2")
    assert start == TrainingRecipe()
    with pytest.raises(dataclasses.FrozenInstanceError):
        start.network = changed.network


def test_the_recipe_needs_no_tensorflow():
    code = ("import sys; from euclid_polish.training import origin, recipe; recipe.TrainingRecipe.production();"
            "sys.exit('tensorflow' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_a_member_spec_holds_every_setting_of_the_recipe():
    """The job of a member and the recipe cannot drift apart: each field is a setting, and back."""
    fields = {item.name for item in dataclasses.fields(MemberTrainSpec)}
    job = {"name", "target_steps", "op", "run_steps", "init_from", "forked_from"}
    settings = {*recipe.MEMBER_SPEC_KEYS, "target_psf_fwhm_arcsec"}
    assert fields - job == {recipe.TRAIN_KEYWORDS.get(name, name) for name in settings}
    for changes in RECIPES.values():
        chosen = TrainingRecipe().replace(**{"seed": 5, **changes})
        values = {recipe.TRAIN_KEYWORDS.get(name, name): chosen.settings()[name] for name in settings}
        assert MemberTrainSpec(name="m", target_steps=chosen.schedule.steps, **values).recipe() == chosen


def test_production_is_learned_live_and_complete():
    chosen = TrainingRecipe.production()
    assert chosen.network.learn_output_knee
    assert chosen.observation.forward_onthefly
    assert chosen.penalties.real_equivariance == 0
    with_tiles = TrainingRecipe.production("tiles.npy")
    assert with_tiles.penalties.real_equivariance > 0
    assert with_tiles.replace(penalties=chosen.penalties) == chosen


def test_small_follows_the_number_of_steps():
    for steps in (1, 30, 5000):
        chosen = TrainingRecipe.small(steps)
        assert chosen.schedule.steps == steps
        assert chosen.schedule.evaluate_every <= steps
        assert chosen.schedule.lr_warmup_steps < steps
    with pytest.raises(ValueError, match="steps"):
        TrainingRecipe.small(0)


# -- origin.json and polish.json -- #

def test_origin_is_stamped_in_place_and_read_back(tmp_path):
    path = write_origin(tmp_path, TrainingRecipe().to_origin())
    found = read_origin(tmp_path)
    assert list(found) == list(TrainingRecipe().to_origin())
    assert found["created_at"].endswith("+00:00")
    assert path.read_text().startswith("{\n  \"op\"")
    write_origin(tmp_path, {"commit": "abc", "created_at": "then"})
    assert read_origin(tmp_path) == {"commit": "abc", "created_at": "then"}


def test_reading_a_missing_or_broken_origin(tmp_path):
    assert read_origin(tmp_path) == {}
    for text in ("[1]", "{"):
        (tmp_path / "origin.json").write_text(text)
        with pytest.raises(ValueError, match="origin.json"):
            read_origin(tmp_path)


def test_a_value_json_cannot_hold_leaves_the_old_origin(tmp_path):
    write_origin(tmp_path, {"seed": 1})
    with pytest.raises(TypeError):
        write_origin(tmp_path, {"seed": object()})
    assert read_origin(tmp_path)["seed"] == 1


@pytest.mark.parametrize(("changes", "output", "knee"), [
    ({}, "stretched", 100.0),
    ({"asinh_knee": 30.0}, "stretched", 30.0),
    ({"asinh_knees": KNEES}, "heads", 10.0),
    ({"asinh_knees": KNEES, "output_knee": 1.0}, "stretched", 1.0),
    ({"asinh_knees": KNEES, "learn_output_knee": True}, "electrons", None),
])
def test_the_model_spec_follows_the_network(tmp_path, changes, output, knee):
    write_model_spec(tmp_path, TrainingRecipe().replace(num_res_blocks=3, **changes))
    spec = read_model_spec(tmp_path)
    assert (spec.output, spec.output_knee_e) == (output, knee)
    assert (spec.num_res_blocks, spec.scale, spec.zeropoints_assumed) == (3, EUCLID.rebin, False)
    assert spec.bands_in == EUCLID.band_names
    assert spec.artifact_mask is None


def test_the_model_spec_records_the_mask_the_bounds_and_the_instrument(tmp_path):
    one_band = dataclasses.replace(EUCLID, bands=EUCLID.bands[:1])
    chosen = TrainingRecipe().replace(**LEARNED, nisp_artefacts="mask")
    write_model_spec(tmp_path, chosen, instrument=one_band, learned_knee_bounds=(0.1, 1e4))
    spec = read_model_spec(tmp_path)
    assert spec.bands_out == EUCLID.band_names[:1]
    assert spec.artifact_mask == nisp_artefacts.INPUT_VERSION
    assert spec.learned_knee_bounds_e == (0.1, 1e4)


def test_the_model_spec_takes_the_smoothing_of_the_targets_from_the_caller(tmp_path):
    chosen = TrainingRecipe().replace(target_psf_fwhm_arcsec=0.05)
    for given, recorded in (({}, 0.05), ({"target_fwhm_arcsec": 0.1}, 0.1), ({"target_fwhm_arcsec": None}, None)):
        write_model_spec(tmp_path, chosen, **given)
        assert read_model_spec(tmp_path).target_fwhm_arcsec == recorded

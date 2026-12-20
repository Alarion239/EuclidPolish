"""ModelSpec: validation, JSON, and recovery from checkpoints that have no polish.json."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from euclid_polish.config import Config
from euclid_polish.inference import ModelSpec, read_model_spec
from euclid_polish.model import Model
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.training.inference import infer_checkpoint_asinh_knee
from tests._inference_fixtures import BLOCKS, CONTRACTS, KNEES, LEARNED, save_checkpoint, save_member

EUCLID_BANDS = ("VIS", "Y_E", "J_E", "H_E")
LEARNED_SPEC = ModelSpec(bands_in=EUCLID_BANDS, bands_out=EUCLID_BANDS, num_res_blocks=16, knees_e=KNEES,
                         output="electrons", output_knee_e=None, learned_knee_bounds_e=(0.01, 1.0e4),
                         zeropoints_ab=(34.3, 31.4, 31.6, 31.6), target_fwhm_arcsec=0.066)


def test_json_round_trip_keeps_every_field():
    assert ModelSpec.from_json(LEARNED_SPEC.to_json()) == LEARNED_SPEC
    assert ModelSpec.from_dict(LEARNED_SPEC.to_dict()) == LEARNED_SPEC
    assert json.loads(LEARNED_SPEC.to_json())["schema_version"] == 1


def test_margin_and_output_scale():
    assert LEARNED_SPEC.margin == 18
    assert LEARNED_SPEC.output_scale_arcsec == pytest.approx(0.05)


@pytest.mark.parametrize(("change", "message"), [
    ({"bands_in": ("VIS", "VIS")}, "bands_in"),
    ({"bands_in": "VIS"}, "bands_in"),
    ({"num_res_blocks": 0}, "num_res_blocks"),
    ({"knees_e": (0.0, 1.0)}, "knees_e"),
    ({"output": "counts"}, "counts"),
    ({"output_knee_e": 10.0}, "output_knee_e"),
    ({"output": "heads"}, "heads"),
    ({"zeropoints_ab": (34.3,)}, "zeropoints_ab"),
    ({"pixel_scale_arcsec": -0.1}, "pixel_scale_arcsec"),
    ({"schema_version": 2}, "schema_version 2"),
    ({"colour": "red"}, "colour"),
])
def test_bad_values_are_named(change, message):
    with pytest.raises(ValueError, match=message):
        ModelSpec.from_dict({**LEARNED_SPEC.to_dict(), **change})


def test_missing_required_key_is_named():
    with pytest.raises(ValueError, match="num_res_blocks"):
        ModelSpec.from_dict({"bands_in": ["VIS"], "bands_out": ["VIS"]})


def test_reading_a_spec_does_not_import_tensorflow():
    code = ("import sys; from euclid_polish.inference import ModelSpec; "
            "ModelSpec(bands_in=('a',), bands_out=('a',), num_res_blocks=1).to_json(); "
            "sys.exit('tensorflow' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.mark.parametrize(("contract", "expected"), [
    ("default knee", {"knees_e": (100.0,), "output": "stretched", "output_knee_e": 100.0}),
    ("custom knee", {"knees_e": (30.0,), "output": "stretched", "output_knee_e": 30.0}),
    ("learned output knee", {"knees_e": KNEES, "output": "electrons", "output_knee_e": None,
                             "learned_knee_bounds_e": (0.01, 1.0e4)}),
    ("one band", {"bands_in": ("VIS",), "bands_out": ("VIS",), "knees_e": (100.0,)}),
    ("four bands to VIS", {"bands_in": EUCLID_BANDS, "bands_out": ("VIS",)}),
])
def test_recovered_spec(tmp_path, contract, expected):
    spec = read_model_spec(save_member(tmp_path / "m", contract))
    bands = {"bands_in": EUCLID_BANDS, "bands_out": EUCLID_BANDS}
    for name, value in {**bands, **expected}.items():
        assert getattr(spec, name) == value, name
    assert (spec.scale, spec.num_res_blocks, spec.num_filters, spec.expansion) == (2, BLOCKS, 32, 6)
    assert spec.zeropoints_assumed
    assert spec.zeropoints_ab == tuple(Config.get_band(b).sim_zeropoint_e for b in spec.bands_in)


def test_recovers_width_expansion_and_scale(tmp_path):
    save_checkpoint(tmp_path / "m", nchan_in=4, num_filters=8, res_block_expansion=3, scale=3)
    spec = read_model_spec(tmp_path / "m")
    assert (spec.num_filters, spec.expansion, spec.scale) == (8, 3, 3)


def test_recovers_the_training_record(tmp_path):
    folder = save_member(tmp_path / "m", "default knee")
    origin = {"target_psf_fwhm_arcsec": 0.066, "nisp_artefacts_input_version": nisp_artefacts.INPUT_VERSION}
    (folder / "origin.json").write_text(json.dumps(origin))
    spec = read_model_spec(folder)
    assert spec.target_fwhm_arcsec == 0.066
    assert spec.artifact_mask == nisp_artefacts.INPUT_VERSION


@pytest.mark.parametrize("below", ["loss_best", "final", "milestones/step_000100000"])
def test_checkpoints_below_a_member_find_its_origin(tmp_path, below):
    """``Model`` finds the knees as well: it loads milestones with the same search."""
    member = save_member(tmp_path / "m", "learned output knee")
    save_checkpoint(member / below, seed=2, **CONTRACTS["learned output knee"][0])
    assert read_model_spec(member / below).knees_e == KNEES
    assert Model(str(member / below)).network_settings.asinh_knees == KNEES


def test_the_search_does_not_climb_past_the_member(tmp_path):
    """A stray origin.json two levels above an ordinary folder belongs to something else."""
    (tmp_path / "origin.json").write_text(json.dumps({"asinh_knee": 7.0}))
    folder = save_member(tmp_path / "runs" / "m", "one band")
    assert read_model_spec(folder).knees_e == (100.0,)


def test_several_knees_without_a_record_name_origin_json(tmp_path):
    folder = save_member(tmp_path / "m", "learned output knee")
    (folder / "origin.json").unlink()
    with pytest.raises(ValueError, match=r"origin\.json.*asinh_knees"):
        read_model_spec(folder)


def test_damaged_origin_is_an_error_not_a_default(tmp_path):
    folder = save_member(tmp_path / "m", "custom knee")
    (folder / "origin.json").write_text('{"asinh_knee": 30')
    with pytest.raises(ValueError, match=r"origin\.json is not valid JSON"):
        read_model_spec(folder)


def test_the_settings_of_a_damaged_origin_are_an_error_not_a_default(tmp_path):
    """At another knee than its own, a network returns other pixels everywhere."""
    folder = save_member(tmp_path / "m", "custom knee")
    (folder / "origin.json").write_text('{"asinh_knee": 30')
    with pytest.raises(ValueError, match=r"origin\.json is not valid JSON"):
        infer_checkpoint_asinh_knee(str(folder))
    (folder / "origin.json").write_text('{"asinh_knee": "thirty"}')
    with pytest.raises(ValueError, match=r"m/origin\.json records asinh_knee='thirty', which is no value"):
        infer_checkpoint_asinh_knee(str(folder))
    (folder / "origin.json").unlink()
    assert infer_checkpoint_asinh_knee(str(folder)) is None


def test_polish_json_wins_and_covers_the_folders_below(tmp_path):
    save_checkpoint(tmp_path / "m" / "loss_best", nchan_in=12, nchan_out=4, input_knees=3, **LEARNED)
    spec = ModelSpec(bands_in=("g", "r", "i", "z"), bands_out=("g", "r", "i", "z"), num_res_blocks=BLOCKS,
                     knees_e=KNEES, output="electrons", output_knee_e=None,
                     learned_knee_bounds_e=(0.01, 1.0e4), pixel_scale_arcsec=0.2)
    spec.save(tmp_path / "m")
    assert read_model_spec(tmp_path / "m" / "loss_best") == spec


def test_spec_of_a_missing_folder(tmp_path):
    LEARNED_SPEC.save(tmp_path)
    with pytest.raises(FileNotFoundError, match="typo"):
        read_model_spec(tmp_path / "typo")

"""What a model folder tells about itself: where it is, how large it is and how it was trained."""

from __future__ import annotations

import json

import pytest

from euclid_polish.inference import SuperResolver, find_model, training_record
from euclid_polish.training.recipe import TrainingRecipe
from tests._inference_fixtures import save_member


def test_find_model_takes_what_load_model_takes(tmp_path, monkeypatch):
    member = tmp_path / "ensemble" / "member_001"
    member.mkdir(parents=True)
    (tmp_path / "ensemble_registry.json").write_text(json.dumps({"production": {"name": "member_001"}}))
    monkeypatch.chdir(tmp_path)
    assert find_model("production", root=tmp_path) == find_model("member_001", root=tmp_path) == member
    assert find_model(member) == member
    with pytest.raises(FileNotFoundError, match="no model 'member_002'"):
        find_model("member_002", root=tmp_path)


def test_num_parameters_counts_the_stored_weights(tmp_path):
    model = SuperResolver.from_pretrained(save_member(tmp_path / "m", "learned output knee"))
    blocks = 2
    # Directions, gains and biases of the entry, the blocks, the main convolution and one skip per band.
    entry = 3 * 3 * 12 * 32 + 2 * 32
    block = (32 * 192 + 2 * 192) + (192 * 25 + 2 * 25) + (3 * 3 * 25 * 32 + 2 * 32)
    main = 3 * 3 * 32 * 16 + 2 * 16
    skips = 4 * (5 * 5 * 3 * 4 + 2 * 4)
    knees = 4       # their bounds are stored too, but not trained
    assert model.num_parameters == entry + blocks * block + main + skips + knees


def test_training_record_is_found_from_the_folders_of_a_run(tmp_path):
    folder = save_member(tmp_path / "m", "custom knee")
    (folder / "milestones" / "step_100").mkdir(parents=True)
    assert training_record(folder) == training_record(folder / "milestones" / "step_100") == {"asinh_knee": 30.0}
    (tmp_path / "bare" / "exported").mkdir(parents=True)
    assert training_record(tmp_path / "bare" / "exported") == {}


def test_a_run_on_a_data_object_does_not_claim_that_effects_were_off():
    assert TrainingRecipe().observation.blank_pixels != "off"
    assert TrainingRecipe.from_origin({}).observation.blank_pixels == "off"
    # A file without the checkpoint metric is of a run from before the full loss.
    assert (TrainingRecipe.from_origin({"data": {"source": "ArrayPairs"}})
            == TrainingRecipe().replace(checkpoint_metric="psnr"))


@pytest.mark.parametrize("part", ["index", "data"])
def test_a_damaged_checkpoint_is_named(part, tmp_path):
    folder = save_member(tmp_path / "m", "default knee")
    for path in folder.glob(f"ckpt-1.{part}*"):
        path.write_bytes(path.read_bytes()[:40])
    with pytest.raises(ValueError, match="m: the files of the checkpoint are damaged"):
        SuperResolver.from_pretrained(folder)

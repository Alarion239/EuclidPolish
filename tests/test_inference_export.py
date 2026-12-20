"""The portable folder: same results, no training state, and damage is noticed."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from euclid_polish.inference import ModelSpec, SuperResolver, load_model, read_model_spec
from euclid_polish.io.damaged import DamagedFileError
from scripts.export_model import main
from tests._inference_fixtures import CONTRACTS, field, save_member


@pytest.fixture
def exported(tmp_path):
    return SuperResolver.from_pretrained(save_member(tmp_path / "m", "learned output knee")).save_pretrained(
        tmp_path / "out")


def rewrite(folder, change) -> None:
    """Change the weights and record the matching checksum, as a faulty writer would."""
    with np.load(folder / "weights.npz") as arrays:
        weights = change({name: arrays[name] for name in arrays.files})
    np.savez(folder / "weights.npz", **weights)
    description = json.loads((folder / "polish.json").read_text())
    description["weights"]["sha256"] = hashlib.sha256((folder / "weights.npz").read_bytes()).hexdigest()
    (folder / "polish.json").write_text(json.dumps(description))


@pytest.mark.parametrize("contract", CONTRACTS)
def test_round_trip_is_bit_identical(tmp_path, contract):
    model = SuperResolver.from_pretrained(save_member(tmp_path / "m", contract))
    folder = model.save_pretrained(tmp_path / "a" / "out")
    assert sorted(p.name for p in folder.iterdir()) == ["polish.json", "weights.npz"]
    again = load_model(folder)
    assert again.spec == model.spec == read_model_spec(folder)
    cube = field(15, 22, bands=len(model.bands))
    np.testing.assert_array_equal(again(cube), model(cube))
    second = again.save_pretrained(tmp_path / "second")
    assert (second / "weights.npz").read_bytes() == (folder / "weights.npz").read_bytes()
    assert (second / "polish.json").read_text() == (folder / "polish.json").read_text()


def test_polish_json_reads_as_a_spec(exported):
    spec = ModelSpec.from_json((exported / "polish.json").read_text())
    assert spec.learned_knee_bounds_e == (0.01, 1.0e4)


def test_weight_names(exported):
    with np.load(exported / "weights.npz") as arrays:
        names = set(arrays.files)
    convs = ["entry", "main", *(f"block{b:02d}/{c}" for b in (0, 1) for c in ("expand", "project", "conv")),
             *(f"skip/band{k}" for k in range(4))]
    assert names == {f"{c}/{w}" for c in convs for w in ("direction", "gain", "bias")} | {
        "output_knee/logit", "output_knee/bounds_e"}


def test_changed_weights_are_noticed(exported):
    data = bytearray((exported / "weights.npz").read_bytes())
    data[len(data) // 2] ^= 1
    (exported / "weights.npz").write_bytes(data)
    with pytest.raises(DamagedFileError, match="SHA-256"):
        load_model(exported)


def test_damaged_polish_json_is_named(exported):
    (exported / "polish.json").write_text('{"bands_in": ')
    with pytest.raises(DamagedFileError, match=r"polish\.json is not valid JSON"):
        load_model(exported)


def test_missing_weights_file(exported):
    (exported / "weights.npz").unlink()
    with pytest.raises(FileNotFoundError, match=r"weights\.npz"):
        load_model(exported)


def test_missing_variable_is_named(exported):
    rewrite(exported, lambda w: {k: v for k, v in w.items() if k != "block01/conv/gain"})
    with pytest.raises(ValueError, match="missing block01/conv/gain"):
        load_model(exported)


def test_unexpected_and_misshapen_variables_are_named(exported):
    rewrite(exported, lambda w: {**w, "extra": np.zeros(1), "entry/bias": np.zeros(3, np.float32)})
    with pytest.raises(ValueError, match=r"unexpected extra.*entry/bias has shape \(3,\)"):
        load_model(exported)


def test_export_does_not_mix_with_a_training_folder(tmp_path):
    member = save_member(tmp_path / "m", "default knee")
    before = sorted(p.name for p in member.iterdir())
    with pytest.raises(FileExistsError, match="training checkpoint"):
        SuperResolver.from_pretrained(member).save_pretrained(member)
    assert sorted(p.name for p in member.iterdir()) == before


def test_script(tmp_path, capsys):
    member = save_member(tmp_path / "m", "learned output knee")
    assert main([str(member), str(tmp_path / "out")]) == 0
    assert "wrote" in capsys.readouterr().out
    cube = field(8, 8)
    np.testing.assert_array_equal(load_model(tmp_path / "out")(cube), load_model(member)(cube))
    assert main([str(tmp_path / "typo"), str(tmp_path / "out2")]) == 1
    assert "typo" in capsys.readouterr().err
    assert not (tmp_path / "out2").exists()

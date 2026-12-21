"""The network that the evaluations load: the one that the registry names production."""
from __future__ import annotations

import os

import numpy as np
import pytest

from euclid_polish.image import Image, Role
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval import ensemble_infer
from euclid_polish_lab.eval.model_identity import current_eval_identity
from euclid_polish_lab.eval.production_model import load_production_model
from euclid_polish_lab.eval.stored_models import networks

BANDS = ("VIS", "Y_E", "J_E", "H_E")


class _Network:
    """The TensorFlow side of a network: the SR repeats every LR pixel and adds the band number."""

    built: list[dict] = []

    def __init__(self, folder, **kwargs):
        self.built.append({"folder": folder, **kwargs})

    def upsample_array(self, lr):
        assert lr.dtype == np.float32
        up = np.repeat(np.repeat(lr, 2, 0), 2, 1) / 3.0
        return up + np.arange(lr.shape[-1], dtype=np.float32)


@pytest.fixture
def base(tmp_path, monkeypatch):
    """A folder of networks whose registry names member_238 production."""
    folder = tmp_path / "ensemble"
    ensemble_registry.add_universal_entry(str(folder), "238")
    member = folder / "member_238"
    member.mkdir(parents=True)
    (member / "checkpoint").write_text('model_checkpoint_path: "ckpt-5"\n')
    (member / "ckpt-5.index").write_bytes(b"index")
    ensemble_registry.set_production(str(folder), "238")
    (member / "origin.json").write_text("{}")
    _Network.built.clear()
    monkeypatch.setattr(networks, "Model", _Network)
    return str(folder)


def test_the_network_of_the_registry_is_loaded_and_named(base):
    log: list[str] = []
    model = load_production_model(base, 16, log=log.append)
    folder = os.path.join(base, "member_238")
    assert _Network.built == [{"folder": folder, "scale": 2, "num_res_blocks": 16}]
    assert model.folder == folder
    assert model.label == "universal model 238 (production)"
    assert log == ["using universal model 238 (production)"]
    assert model.identity == current_eval_identity(base) == {
        "member_labels": ["238·psnr"], "combiner_kind": "universal",
        "combiner_fingerprint": ensemble_registry.member_fingerprint(os.path.join(base, "member_238"))}


def test_the_sr_is_the_output_of_the_network(base):
    model = load_production_model(base)
    lr = np.random.default_rng(1).normal(size=(5, 4, 4))
    sr = model.super_resolve(lr)
    assert sr.dtype == np.float32 and sr.shape == (10, 8, 4)
    np.testing.assert_array_equal(sr, _Network(base).upsample_array(lr.astype(np.float32)))


def test_a_batch_keeps_the_index_and_the_bands(base):
    model = load_production_model(base)
    lrs = [Image(data=np.full((4, 4, 4), i, np.float32), pixel_scale_arcsec=0.1, band_names=BANDS,
                 is_clean=False, index=i, subset="test") for i in (3, 7)]
    ticks: list[tuple] = []
    log: list[str] = []
    out = model.upsample_batch(lrs, on_progress=lambda *a: ticks.append(a), log=log.append)
    assert [(sr.index, sr.subset, sr.role, sr.band_names) for sr in out] == [
        (3, "test", Role.SR, BANDS), (7, "test", Role.SR, BANDS)]
    np.testing.assert_array_equal(out[1].data, model.super_resolve(lrs[1].data))
    assert ticks == [(1, 2, "field 3"), (2, 2, "field 7")]
    assert log[0] == "field 3: universal model 238 (production)\n"


def test_an_image_with_other_bands_than_the_network_returns_is_an_error(base, monkeypatch):
    model = load_production_model(base)
    monkeypatch.setattr(_Network, "upsample_array", lambda _self, lr: np.zeros((8, 8, 4), np.float32))
    one_band = Image(data=np.ones((4, 4, 1), np.float32), pixel_scale_arcsec=0.1, band_names=("VIS",),
                     is_clean=False, index=0, subset="test")
    with pytest.raises(ValueError, match=r"returned 4 band\(s\) for an image of 1 \(VIS\)"):
        model.upsample_batch([one_band])


def test_a_registry_without_a_production_model_is_an_error(base):
    ensemble_registry.set_production(base, None)
    with pytest.raises(RuntimeError, match="names no production model.*Models › Universal"):
        load_production_model(base)
    assert current_eval_identity(base) is None


def test_a_production_model_that_does_not_load_is_an_error(base, monkeypatch):
    def failing(*_args, **_kwargs):
        raise ValueError("no checkpoint")

    monkeypatch.setattr(networks, "Model", failing)
    with pytest.raises(RuntimeError, match="member_238 does not load: no checkpoint"):
        load_production_model(base)


def test_the_names_of_the_scripts_outside_the_library_still_work(base):
    model = ensemble_infer.load_eval_ensemble(base, log=None)
    lr = np.ones((4, 4, 4), np.float32)
    vis, sr, rest = ensemble_infer.sr_from_model(model, lr)
    np.testing.assert_array_equal(vis, lr[..., 0])
    np.testing.assert_array_equal(sr, model.super_resolve(lr))
    assert rest is None

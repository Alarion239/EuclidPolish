"""euclid_polish.model.Model: loading, the bands it feeds its network, and the images it returns."""

from __future__ import annotations

import dataclasses
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.image import Image, Role
from euclid_polish.image.wcs import FitsWCS
from euclid_polish.model import Model
from euclid_polish.provenance.checkpoint import write_checkpoint_provenance
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp
from euclid_polish.provenance.store import ProvStore
from euclid_polish.training.trainer import Trainer

BANDS = ("VIS", "Y_E", "J_E", "H_E")


def _lr_image(h: int = 4, w: int = 4) -> Image:
    rng = np.random.default_rng(1)
    return Image(
        data=rng.normal(size=(h, w, 4)).astype(np.float32),
        pixel_scale_arcsec=0.10, band_names=BANDS, is_clean=False,
    )


def _stamped_lr(store, h: int = 4, w: int = 4) -> Image:
    """An LR Image carrying a freshly-minted provenance stamp (so it has an id)."""
    return _lr_image(h, w).with_stamp(Stamp(id=store.mint(), schema_version=3))


def _untrained(model_id=None) -> Model:
    """A small network with random weights that counts as trained."""
    model = Model("no_such_folder", num_res_blocks=1)
    model._random_weights = False
    model.id = model_id
    return model


def test_a_checkpoint_without_a_record_has_no_id(tmp_path):
    _save(_untrained(), tmp_path)
    assert Model(str(tmp_path)).id is None


def test_model_id_read_from_provenance_json(tmp_path):
    folder = tmp_path / "ckpt"
    _save(_untrained(), folder)
    expected_id = ProvStore(str(tmp_path / "prov")).mint()
    write_checkpoint_provenance(str(folder), Stamp(id=expected_id))
    assert Model(str(folder)).id == expected_id


def test_upsample_array_returns_an_image_of_twice_the_size():
    result = _untrained().upsample_array(np.zeros((4, 4, 4), dtype=np.float32))
    assert isinstance(result, np.ndarray)
    assert result.shape == (8, 8, 4)


def test_upsample_returns_sr_image(tmp_path):
    store = ProvStore(str(tmp_path))
    m = _untrained(model_id=store.mint())
    sr = m.upsample(_stamped_lr(store), store=store)
    assert isinstance(sr, Image)
    assert sr.role is Role.SR


def test_upsample_sr_pixel_scale_is_hr(tmp_path):
    store = ProvStore(str(tmp_path))
    m = _untrained()
    sr = m.upsample(_stamped_lr(store), store=store)
    assert abs(sr.pixel_scale_arcsec - Config.DEFAULT_PIXEL_SCALE) < 1e-6


def test_upsample_parents_are_model_id_and_lr_id(tmp_path):
    store = ProvStore(str(tmp_path))
    model_id = store.mint()
    m = _untrained(model_id=model_id)
    lr_id = store.mint()
    lr = _lr_image().with_stamp(Stamp(id=lr_id, schema_version=3))
    sr = m.upsample(lr, store=store)
    assert set(sr.stamp.parents) == {model_id, lr_id}


def test_upsample_none_model_id_excludes_none(tmp_path):
    store = ProvStore(str(tmp_path))
    m = _untrained(model_id=None)
    lr_id = store.mint()
    lr = _lr_image().with_stamp(Stamp(id=lr_id, schema_version=3))
    sr = m.upsample(lr, store=store)
    assert lr_id in sr.stamp.parents
    assert None not in sr.stamp.parents


def test_upsample_implicit_store(tmp_path):
    import unittest.mock as mock
    store = ProvStore(str(tmp_path))
    m = _untrained()
    lr = _stamped_lr(store)
    with mock.patch("euclid_polish.provenance.defaults.default_store",
                    return_value=store):
        sr = m.upsample(lr)
    assert isinstance(sr, Image)


@pytest.fixture
def seen(monkeypatch) -> list[np.ndarray]:
    """The arrays that networks are given."""
    arrays: list[np.ndarray] = []

    def record(_network, data, **_knees):
        arrays.append(np.array(data))
        return data[..., 0], np.zeros((8, 8, 4), np.float32)

    monkeypatch.setattr("euclid_polish.model.reconstruct", record)
    return arrays


def test_upsample_passes_matching_bands_unchanged(tmp_path, seen):
    lr = _lr_image()
    m = _untrained()
    m.upsample(lr, store=ProvStore(str(tmp_path)))
    np.testing.assert_array_equal(seen[0], lr.data)


def test_upsample_finds_the_bands_by_name(tmp_path, seen):
    lr = _lr_image()
    shuffled = Image(
        data=np.concatenate([lr.data[..., ::-1], np.ones((4, 4, 1), np.float32)], axis=-1),
        pixel_scale_arcsec=0.1, band_names=(*BANDS[::-1], "EXTRA"), is_clean=False)
    m = _untrained()
    sr = m.upsample(shuffled, store=ProvStore(str(tmp_path)))
    np.testing.assert_array_equal(seen[0], lr.data)
    assert sr.band_names == BANDS


def test_upsample_feeds_a_vis_network_vis_alone(tmp_path, seen):
    lr = _lr_image()
    m = _untrained()
    m._tf_model = SimpleNamespace(input_shape=(None, None, None, 1))
    m.upsample(lr, store=ProvStore(str(tmp_path)))
    np.testing.assert_array_equal(seen[0], lr.data[..., :1])


def test_upsample_names_a_missing_band(tmp_path):
    lr = Image(data=np.zeros((4, 4, 3), np.float32), pixel_scale_arcsec=0.1, band_names=BANDS[:3],
               is_clean=False)
    with pytest.raises(ValueError, match="without H_E"):
        _untrained().upsample(lr, store=ProvStore(str(tmp_path)))


def test_upsample_rejects_another_pixel_scale(tmp_path):
    lr = Image(data=np.zeros((4, 4, 4), np.float32), pixel_scale_arcsec=0.3, band_names=BANDS,
               is_clean=False)
    with pytest.raises(ValueError, match="0.1 arcsec/pixel, got 0.3"):
        _untrained().upsample(lr, store=ProvStore(str(tmp_path)))


def test_upsample_keeps_the_place_on_the_sky(tmp_path):
    wcs = FitsWCS(crval1=10.0, crval2=-5.0, crpix1=2.5, crpix2=2.5, ctype1="RA---TAN", ctype2="DEC--TAN",
                  cdelt1=-0.1 / 3600, cdelt2=0.1 / 3600)
    lr = dataclasses.replace(_lr_image(), fits_wcs=wcs, index=7, subset="validate")
    sr = _untrained().upsample(lr, store=ProvStore(str(tmp_path)))
    assert (sr.index, sr.subset, sr.stamp.subset) == (7, "validate", "validate")
    assert sr.fits_wcs.crval1 == 10.0
    assert sr.fits_wcs.crpix1 == 4.5            # the center of 4 pixels, then of 8
    assert sr.fits_wcs.cdelt2 == pytest.approx(0.05 / 3600)


def test_load_needs_a_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        Model.load(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError):
        Model.load(tmp_path)


def _save(model: Model, folder) -> None:
    Trainer(model._tf_model, checkpoint_dir=str(folder)).checkpoint_manager.save()


def test_load_returns_the_saved_network(tmp_path):
    built = Model(str(tmp_path), num_res_blocks=1, seed=3)
    _save(built, tmp_path)
    x = np.random.default_rng(0).normal(0, 5, (8, 8, 4)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = Model.load(tmp_path).upsample_array(x)
    assert out.shape == (16, 16, 4)
    with pytest.warns(UserWarning, match="random weights"):     # the model that was never trained
        np.testing.assert_array_equal(out, built.upsample_array(x))


def test_random_weights_warn_once_when_used(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m = Model(str(tmp_path), num_res_blocks=1)      # a model to be trained: nothing to warn about
    x = np.zeros((8, 8, 4), np.float32)
    with pytest.warns(UserWarning, match="random weights"):
        m.upsample_array(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m.upsample_array(x)


def test_fresh_model_builds_multiband_net(tmp_path):
    m = Model(str(tmp_path / "fresh_ckpt"), scale=2, num_res_blocks=2)
    assert int(m._tf_model.inputs[0].shape[-1]) == Config.NUM_LR_CHANNELS
    assert int(m._tf_model.outputs[0].shape[-1]) == Config.NUM_HR_CHANNELS

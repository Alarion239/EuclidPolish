"""SuperResolver and load_model: same numbers as Model, and no surprises for the caller."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import pickle

import numpy as np
import pytest
import tensorflow as tf
from astropy import units
from astropy.nddata import CCDData
from astropy.wcs import WCS

from euclid_polish.image import FitsWCS, Image, Role
from euclid_polish.inference import ModelSpec, SuperResolver, load_model, predictor
from euclid_polish.model import Model
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.training.models.output_knee import LearnedOutputKnee
from euclid_polish.training.models.wdsr import wdsr
from euclid_polish_lab import ensemble_registry
from tests._inference_fixtures import BLOCKS, CONTRACTS, field, save_checkpoint, save_member

BANDS = ("VIS", "Y_E", "J_E", "H_E")


@pytest.fixture(scope="module")
def member(tmp_path_factory):
    return save_member(tmp_path_factory.mktemp("member") / "m", "learned output knee")


@pytest.fixture(scope="module")
def model(member) -> SuperResolver:
    return SuperResolver.from_pretrained(member)


def lr_image(cube, bands=BANDS, **kwargs) -> Image:
    return Image(cube, 0.10, bands, is_clean=False, role=Role.LR, **kwargs)


@pytest.mark.parametrize("contract", CONTRACTS)
def test_bit_identical_to_model(tmp_path, contract):
    folder = save_member(tmp_path / "m", contract)
    cube = field(21, 34, bands=CONTRACTS[contract][0]["nchan_in"] if contract == "one band" else 4)
    sr = SuperResolver.from_pretrained(folder)(cube)
    expected = Model(str(folder)).upsample_array(cube)
    assert sr.ndim == 3
    assert sr.dtype == np.float32
    np.testing.assert_array_equal(sr, expected.reshape(sr.shape))


def test_checkpoint_saved_before_the_first_call(tmp_path):
    """Weight norm starts from the norm of the kernel then, not from the stored ones."""
    net = wdsr(scale=2, num_res_blocks=1, nchan_in=4)
    tf.train.Checkpoint(model=net).save(str(tmp_path / "ckpt"))
    cube = field(9, 9)
    np.testing.assert_array_equal(SuperResolver.from_pretrained(tmp_path)(cube),
                                  Model(str(tmp_path)).upsample_array(cube))


def test_head_saved_without_its_bounds(tmp_path, monkeypatch):
    """Older learned heads did not store their bounds; those were 0.1 to 1e4 electrons."""
    folder = tmp_path / "m"
    with monkeypatch.context() as patch:
        build = LearnedOutputKnee.build

        def build_without_bounds(self, shape):
            build(self, shape)
            del self.output_knee_bounds_e

        patch.setattr(LearnedOutputKnee, "build", build_without_bounds)
        save_checkpoint(folder, nchan_in=12, nchan_out=4, input_knees=3, learned_output_knee=10.0,
                        learned_knee_bounds=(0.1, 1.0e4))
    (folder / "origin.json").write_text(json.dumps({"asinh_knees": [0.1, 10.0, 100.0]}))
    old = SuperResolver.from_pretrained(folder)
    assert old.spec.learned_knee_bounds_e == (0.1, 1.0e4)
    cube = field(9, 9)
    np.testing.assert_array_equal(old(cube), Model(str(folder)).upsample_array(cube))


def test_image_bands_are_matched_by_name(model):
    cube = field(20, 16)
    expected = model(cube)
    shuffled = lr_image(cube[..., ::-1], BANDS[::-1])
    extra = lr_image(np.concatenate([np.zeros((20, 16, 1), np.float32), cube], axis=-1), ("u", *BANDS))
    for image in (lr_image(cube), shuffled, extra):
        sr = model(image)
        np.testing.assert_array_equal(sr.data, expected)
        assert sr.band_names == BANDS


def test_image_metadata(model):
    sr = model(lr_image(field(10, 12), index=7, subset="test"))
    assert (sr.role, sr.index, sr.subset, sr.is_clean) == (Role.SR, 7, "test", True)
    assert sr.pixel_scale_arcsec == pytest.approx(0.05)
    assert sr.shape == (20, 24, 4)
    assert sr.stamp is None
    assert sr.fits_wcs is None


def test_image_wcs_is_scaled(model):
    """The corners of the image stay where they are on the sky, also for a rotated field."""
    angle, size = np.deg2rad(30.0), 0.1 / 3600
    wcs = FitsWCS(crpix1=6.0, crpix2=5.0, crval1=150.0, crval2=2.0, ctype1="RA---TAN", ctype2="DEC--TAN",
                  cunit1="deg", cunit2="deg", cd1_1=-size * np.cos(angle), cd1_2=size * np.sin(angle),
                  cd2_1=size * np.sin(angle), cd2_2=size * np.cos(angle))
    sr = model(lr_image(field(10, 12), fits_wcs=wcs))
    before, after = WCS(wcs.to_header()), WCS(sr.fits_wcs.to_header())
    corners_lr = np.array([[-0.5, -0.5], [11.5, 9.5]])
    corners_sr = np.array([[-0.5, -0.5], [23.5, 19.5]])
    np.testing.assert_allclose(after.all_pix2world(corners_sr, 0), before.all_pix2world(corners_lr, 0),
                               atol=1e-9)


def test_image_without_a_needed_band(model):
    with pytest.raises(ValueError, match="without H_E"):
        model(lr_image(field(8, 8, bands=3), BANDS[:3]))


def test_image_with_another_pixel_scale(model):
    with pytest.raises(ValueError, match=r"0\.1 arcsec/pixel, got 0\.3"):
        model(Image(field(8, 8), 0.3, BANDS, is_clean=False))


@pytest.mark.parametrize("shape", [(8, 8, 3), (8, 8), (4, 8, 8), (1, 8, 8, 4), (0, 8, 4)])
def test_array_of_the_wrong_shape(model, shape):
    with pytest.raises(ValueError, match=r"\(H, W, 4\)"):
        model(np.zeros(shape, np.float32))


@pytest.mark.parametrize(("options", "message"), [
    ({"tile": 47}, "at least 48 pixels"), ({"tile": "big"}, "'big'"), ({"tile": 64.0}, "64.0"),
    ({"tta": "d8"}, "'d8'"),
])
def test_bad_options_are_named(model, options, message):
    with pytest.raises(ValueError, match=message):
        model(field(8, 8), **options)


def test_auto_tiles_large_images_only(model, monkeypatch):
    monkeypatch.setattr(predictor, "AUTO_WHOLE_PIXELS", 60)
    monkeypatch.setattr(predictor, "AUTO_TILE_PIXELS", 48)
    sides = []
    forward = model._forward
    monkeypatch.setattr(model, "_forward", lambda cube: sides.append(max(cube.shape[:2])) or forward(cube))
    model(field(60, 60))
    assert sides == [60]
    model(field(61, 60))
    assert max(sides[1:]) == 48


def test_flat_array_for_a_one_band_model(tmp_path):
    one = SuperResolver.from_pretrained(save_member(tmp_path / "m", "one band"))
    cube = field(9, 11, bands=1)
    sr = one(cube[..., 0])
    assert sr.shape == (18, 22)
    np.testing.assert_array_equal(sr, one(cube)[..., 0])


def test_missing_pixels_enter_as_zero(model):
    cube = field(20, 20)
    cube[4, 5, 1], cube[6, 7, 0], cube[8, 9, 2] = np.nan, np.inf, -np.inf
    zeros = np.where(np.isfinite(cube), cube, 0)
    original = cube.copy()
    sr = model(cube)
    assert np.isfinite(sr).all()
    np.testing.assert_array_equal(sr, model(zeros))
    np.testing.assert_array_equal(cube, original)
    masked = np.ma.masked_array(np.nan_to_num(cube, nan=9e9, posinf=9e9, neginf=9e9), ~np.isfinite(cube))
    np.testing.assert_array_equal(model(masked), sr)


def test_quantity_is_converted_to_electrons(model):
    cube = field(8, 8)
    np.testing.assert_array_equal(model(cube * units.electron), model(cube))
    with pytest.raises(units.UnitConversionError):
        model(cube * units.adu)


def test_ccddata_has_its_unit_and_mask_read(tmp_path):
    one = SuperResolver.from_pretrained(save_member(tmp_path / "m", "one band"))
    plane = field(8, 8, bands=1)[..., 0]
    mask = np.zeros(plane.shape, bool)
    mask[2, 3] = True
    sr = one(CCDData(plane, unit="electron", mask=mask))
    assert type(sr) is np.ndarray
    np.testing.assert_array_equal(sr, one(np.where(mask, np.float32(0), plane)))
    with pytest.raises(units.UnitConversionError, match="image: the pixel unit 'adu'"):
        one(CCDData(plane, unit="adu"))


def test_float64_input_gives_the_same_pixels(model):
    cube = field(8, 8)
    sr = model(cube.astype(np.float64))
    assert sr.dtype == np.float32
    np.testing.assert_array_equal(sr, model(cube))


@pytest.mark.parametrize("copy_of", [lambda model: pickle.loads(pickle.dumps(model)), copy.deepcopy],
                         ids=["pickle", "deepcopy"])
def test_a_copy_gives_the_same_pixels(model, copy_of):
    twin = copy_of(model)
    assert type(twin) is SuperResolver and twin.spec == model.spec
    cube = field(9, 12)
    np.testing.assert_array_equal(twin(cube), model(cube))


def test_artifact_mask_is_applied_when_the_model_was_trained_with_it(tmp_path):
    folder = save_member(tmp_path / "m", "default knee")
    plain = SuperResolver.from_pretrained(folder)
    (folder / "origin.json").write_text(json.dumps({
        "nisp_artefacts": "real", "nisp_artefacts_input_version": nisp_artefacts.INPUT_VERSION}))
    masking = SuperResolver.from_pretrained(folder)
    cube = np.random.default_rng(3).normal(0, 10, (32, 32, 4)).astype(np.float32)
    cube[10, 10, 2] = 3000.0             # a hit in J_E alone
    masked, mask = nisp_artefacts.mask_field(cube)
    assert mask[10, 10, 2]
    np.testing.assert_array_equal(masking(cube), plain(masked))
    assert not np.array_equal(masking(cube), plain(cube))


def test_unknown_artifact_mask_is_refused(tmp_path):
    folder = save_member(tmp_path / "m", "default knee")
    (folder / "origin.json").write_text(json.dumps({"nisp_artefacts_input_version": "input:artefact-mask-1"}))
    with pytest.raises(ValueError, match="artefact-mask-1"):
        SuperResolver.from_pretrained(folder)


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="typo"):
        SuperResolver.from_pretrained(tmp_path / "typo")
    with pytest.raises(FileNotFoundError, match=r"polish\.json.*checkpoint"):
        SuperResolver.from_pretrained(tmp_path)


def test_spec_that_does_not_fit_the_weights(tmp_path):
    folder = save_member(tmp_path / "m", "default knee")
    ModelSpec(bands_in=BANDS, bands_out=BANDS, num_res_blocks=BLOCKS + 1).save(folder)
    with pytest.raises(ValueError, match="does not fit its model spec"):
        SuperResolver.from_pretrained(folder)


def test_network_wider_than_the_default(tmp_path):
    tf.keras.utils.set_random_seed(1)
    net = wdsr(scale=2, num_res_blocks=1, nchan_in=4, num_filters=8, res_block_expansion=3)
    cube = field(9, 9)
    expected = 100 * np.sinh(net(np.arcsinh(cube[None] / 100)).numpy()[0])
    tf.train.Checkpoint(model=net).save(str(tmp_path / "ckpt"))
    np.testing.assert_allclose(SuperResolver.from_pretrained(tmp_path)(cube), expected, rtol=1e-3, atol=1e-2)


def test_inference_writes_and_prints_nothing(member, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    before = sorted((str(p), p.stat().st_mtime_ns) for p in member.parent.rglob("*"))
    os.chmod(member, 0o555)
    try:
        load_model(member)(lr_image(field(10, 10)))
    finally:
        os.chmod(member, 0o755)
    assert sorted((str(p), p.stat().st_mtime_ns) for p in member.parent.rglob("*")) == before
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""


def test_repr_names_bands_and_scales(model):
    assert repr(model) == "SuperResolver(VIS,Y_E,J_E,H_E, x2, 0.1 -> 0.05 arcsec/pixel, 2 blocks)"
    assert (model.bands, model.scale) == (BANDS, 2)


# load_model ---------------------------------------------------------------------------------------------


@pytest.fixture
def lab_root(tmp_path):
    save_member(tmp_path / "ensemble" / "member_300", "default knee")
    save_member(tmp_path / "ensemble" / "member_301", "custom knee", seed=2)
    (tmp_path / "ensemble_registry.json").write_text(json.dumps(
        {"active": [], "archived": [], "universal": ["member_301"], "production": {"name": "member_301"}}))
    return tmp_path


def test_load_by_folder_name_and_production(lab_root):
    registry = (lab_root / "ensemble_registry.json").read_bytes()
    assert load_model(str(lab_root / "ensemble" / "member_300")).spec.knees_e == (100.0,)
    assert load_model("member_300", root=lab_root).spec.knees_e == (100.0,)
    assert load_model(root=lab_root).spec.knees_e == (30.0,)
    assert load_model("production", root=lab_root).spec.knees_e == (30.0,)
    # The registry's own reader would add the unlisted member_300 to the file.
    assert (lab_root / "ensemble_registry.json").read_bytes() == registry


def test_registry_layout_is_the_one_the_lab_uses(lab_root):
    assert ensemble_registry.registry_path(str(lab_root / predictor.MEMBERS_FOLDER)) == str(
        lab_root / predictor.REGISTRY_FILENAME)
    assert ensemble_registry.PRODUCTION_KEY == predictor.PRODUCTION


def test_production_without_a_registry(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"no model registry.*load_model\('path/to/model'\)"):
        load_model(root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_registry_without_a_production_model(tmp_path):
    (tmp_path / "ensemble_registry.json").write_text('{"active": []}')
    with pytest.raises(FileNotFoundError, match="names no production model"):
        load_model(root=tmp_path)


def test_unknown_name_lists_the_places_searched(lab_root):
    with pytest.raises(FileNotFoundError, match=r"member_999.*ensemble/member_999"):
        load_model("member_999", root=lab_root)


def test_model_spec_is_frozen(model):
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.spec.scale = 4

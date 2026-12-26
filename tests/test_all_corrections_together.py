"""Every correction of the simulation on at once: records and live training stay the same observation."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.forward.record_sets import description, observation, provenance, request, serial
from euclid_polish.forward.record_sets.description import INFIELD_SETTINGS, describe_scenes
from euclid_polish.forward.record_sets.starfull import observe_with_stars
from euclid_polish.image import Image
from euclid_polish.instrument import EUCLID
from euclid_polish.io.holdout import HELD_OUT, TRAINING
from euclid_polish.provenance.store import ProvStore
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.psf_library import PSF_FALLBACK_ENV
from euclid_polish.psf.rotpool import build_rotation_pool, rotpool_path
from euclid_polish.psf.wings import radius_map
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.sky.generation.scene_stars import MAGNITUDE_COLUMNS, deposit_star_record
from euclid_polish.sky.generation.stellar_sed import stellar_prior_density_arcmin2
from euclid_polish.sky.observation.far_field import load_far_field_params
from euclid_polish.sky.observation.observation_config import OBSERVATION_CORRECTIONS
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator
from euclid_polish.training import forward_onthefly, run_setup
from euclid_polish.training.forward_onthefly import (
    describe_live_observation,
    live_infield_stars,
    member_psf_sets,
)
from euclid_polish.training.settings import FACTS
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab.training import members
from scripts import run_pipeline, train_ensemble
from tests.test_forward_onthefly import _stellar_prior_payload

#: The switches that records and live training share, all on.
SHARED_SWITCHES = {
    "lr_pixels": "center", "source_noise": "smooth_light", "defect_rates": "measured", "psf_warp_center": "core",
    "psf_negative_pixels": "keep", "psf_wings": "halo_matched", "star_positions": "exact",
    "test_sources": "held_out", "bright_stars": "far,nisp_taper,off_field,trails,infield=11",
}
#: The switches of the clean scenes, which live training reads from the records.
SCENE_SWITCHES = {"vis_aperture": "star_growth", "tng_halflight_radius": "from_center"}

SIDE = 126
CLUSTERS = 16                        # the split keeps cluster 15 for the test
POSITIONS = [(60.0 + index, -47.0) for index in range(CLUSTERS)]


def flags(settings: dict[str, str]) -> list[str]:
    return [part for name, value in settings.items() for part in ("--" + name.replace("_", "-"), value)]


@pytest.fixture(scope="module")
def psf_dir(tmp_path_factory) -> str:
    """Placed clusters whose kernels have the halo of real stars, a flat pedestal and noise of both signs."""
    folder, side, scale = tmp_path_factory.mktemp("psf"), 261, 0.1
    r = radius_map((side, side), scale)
    rng = np.random.default_rng(4)
    for band in EUCLID.bands:
        halo = load_far_field_params().bands[band.name].halo_at(np.maximum(r, 3.0)) * (r >= 3.0)
        kernels = []
        for index in range(CLUSTERS):
            core = np.exp(-0.5 * (r / (0.08 + 0.002 * index)) ** 2)
            data = core / core.sum() + halo + 3e-7 + rng.normal(0.0, 1e-7, r.shape)
            kernels.append(PSF((data / data.sum()).astype(np.float32), scale, oversampling=2))
        PSFSet.from_psfs(kernels, n_stars=list(range(1, CLUSTERS + 1)), centroids=POSITIONS).save(
            str(folder), band.psf_fits_filename)
    return str(folder)


@pytest.fixture
def store(tmp_path, monkeypatch) -> ProvStore:
    store = ProvStore(str(tmp_path / "prov"))
    for module in (observation, description, provenance):
        monkeypatch.setattr(module, "default_store", lambda: store)
    monkeypatch.setattr(request, "make_generation_context",
                        lambda config, seed=None: begin_generation_run(store, config, seed=seed))
    return store


def record_run(records_dir, psf_dir: str, **changes) -> request.RecordRun:
    """The run of ``scripts/run_pipeline.py`` with these flags, without galaxies."""
    args = run_pipeline.parse_args([
        "--records-dir", str(records_dir), "--psf-dir", psf_dir, "--ntrain", "1", "--nvalid", "1", "--ntest", "0",
        "--image-size", str(SIDE), "--galaxy-density-arcmin2", "0", "--lens-density-arcmin2", "0",
        "--star-density-arcmin2", str(stellar_prior_density_arcmin2(_stellar_prior_payload())), "--star-prior-json", json.dumps(_stellar_prior_payload()),
        "--onthefly-train", "--seed", "3", *flags({**SHARED_SWITCHES, **SCENE_SWITCHES, **changes})])
    return run_pipeline._record_run(args)


def training_args(records_dir, psf_dir: str, **changes):
    return train_ensemble.parse_args([
        "--count", "1", "--steps", "10", "--forward-onthefly", "1", "--records-dir", str(records_dir),
        "--psf-dir", psf_dir, *flags({**SHARED_SWITCHES, **changes})])


def member(records_dir, psf_dir: str, **changes) -> members.MemberTrainSpec:
    return train_ensemble.build_specs(training_args(records_dir, psf_dir, **changes), str(records_dir))[0]


def live_forward(spec: members.MemberTrainSpec, sets, *, stars_per_arcmin2: float):
    """The forward model that a run of this member builds, with one crop as large as the field."""
    recipe = spec.recipe().settings()
    settings = run_setup.TrainSettings(**{
        **{name: value for name, value in recipe.items() if name in run_setup.TrainSettings.__dataclass_fields__},
        "star_prior_payload": _stellar_prior_payload(), "crops_per_field": 1, "hr_crop_size": SIDE})
    forward = run_setup.live_forward(settings, sets, "clusters", seed=5, scale=2)
    forward.star_density_arcmin2 = stars_per_arcmin2
    return forward


def scene(pixels: np.ndarray) -> Image:
    return Image(pixels, EUCLID.hr_scale_arcsec, EUCLID.band_names, is_clean=True)


def galaxies() -> np.ndarray:
    y, x = np.indices((SIDE, SIDE), dtype=np.float64)
    field = np.zeros((SIDE, SIDE, 4), np.float32)
    for row, column, width, light in ((40, 60, 4.0, 3e5), (90, 30, 8.0, 1e6), (70, 100, 2.0, 5e4)):
        blob = np.exp(-0.5 * ((y - row) ** 2 + (x - column) ** 2) / width**2)
        field += (light * blob / blob.sum())[..., None].astype(np.float32) * np.float32([1.0, 1.5, 1.8, 2.0])
    return field


# -- the settings -- #

def test_records_and_live_training_have_the_same_configuration(tmp_path, psf_dir):
    run, spec = record_run(tmp_path, psf_dir), member(tmp_path, psf_dir)
    recorded, live = run.models.described_observation(), describe_live_observation(spec)
    assert recorded.keys() == live.keys() == observation.ABSENT_SETTINGS.keys()
    for name, value in recorded.items():
        assert live[name] == value, name
    for name in OBSERVATION_CORRECTIONS:
        assert recorded[name] == SHARED_SWITCHES[name] != observation.ABSENT_SETTINGS[name], name
    assert recorded["nisp_psf_taper"] is True
    assert run.models.test_sources == spec.test_sources == HELD_OUT
    scenes = describe_scenes(run.models.scenes, run.models.population)
    assert {name: scenes[name] for name in INFIELD_SETTINGS} == live_infield_stars(spec)
    assert scenes["infield_bright_stars"] is True
    assert scenes["vis_aperture"] == "star_growth"
    assert run.models.scenes.tng.halflight_radius == "from_center"


def test_the_off_value_of_every_shared_switch_is_what_a_missing_one_means():
    for name in SHARED_SWITCHES:
        assert SHARED_SWITCHES[name] != FACTS[name].absent, name


# -- one field through both paths -- #

@pytest.fixture(scope="module")
def drawn(tmp_path_factory, psf_dir):
    """One visit of live training, with the stars it drew and the generator as the observation got it."""
    folder = tmp_path_factory.mktemp("records")
    run, spec = record_run(folder, psf_dir), member(folder, psf_dir)
    stars: list[dict] = []
    with pytest.MonkeyPatch.context() as patched:
        # Without a pool the live kernels are the clusters of the records, so both can draw the same one.
        patched.setenv(PSF_FALLBACK_ENV, "1")
        live_sets, note = member_psf_sets(
            seed=spec.seed, psf_dir=psf_dir, psf_wings=spec.psf_wings, test_sources=spec.test_sources,
            keep_negative_pixels=spec.keeps_negative_pixels)
        assert "without those of the test" in note
        for name in ("inject_random_stars", "inject_bright_stars"):
            def inject(*args, _inject=getattr(forward_onthefly, name), **options) -> list[dict]:
                records = _inject(*args, **options)
                stars.extend(records)
                return records

            patched.setattr(forward_onthefly, name, inject)
        forward = live_forward(spec, live_sets, stars_per_arcmin2=800.0)
        process, state = forward._sim.process, {}

        def observe(image, rng, **options):
            state["rng"] = copy.deepcopy(rng)
            return process(image, rng, **options)

        patched.setattr(forward._sim, "process", observe)
        lr, hr = forward.crops(galaxies())
    assert len(stars) > 3
    kernels = {name: whole.of_part(TRAINING) for name, whole in run.models.psf_sets().items()}
    return SimpleNamespace(run=run, live_sets=live_sets, kernels=kernels, lr=lr[0], hr=hr[0], rng=state["rng"],
                           stars=json.loads(json.dumps(stars)))


def test_both_paths_load_the_same_kernels(drawn):
    for name, kernels in drawn.kernels.items():
        assert kernels.n == drawn.live_sets[name].n == CLUSTERS - 1
        assert kernels.signed and drawn.live_sets[name].signed
        for ours, theirs in zip(kernels.psfs, drawn.live_sets[name].psfs, strict=True):
            np.testing.assert_array_equal(ours.data, theirs.data)


def test_one_field_agrees_in_records_and_live_training(drawn):
    simulator = drawn.run.models.observation_simulators(drawn.run.models.psf_sets())[TRAINING]
    lr, hr = observe_with_stars(simulator, scene(galaxies()), drawn.stars, copy.deepcopy(drawn.rng))
    np.testing.assert_array_equal(np.asarray(lr.data), drawn.lr)
    np.testing.assert_array_equal(
        blur_target_array(np.asarray(hr.data, np.float32), pixel_scale_arcsec=EUCLID.hr_scale_arcsec), drawn.hr)


@pytest.mark.parametrize("name", [name for name in OBSERVATION_CORRECTIONS
                                  if name not in ("psf_wings", "psf_negative_pixels")])
def test_every_switch_still_acts_with_the_others_on(drawn, name):
    config = replace(drawn.run.models.observation, **{name: observation.ABSENT_SETTINGS[name]})
    simulator = ObservationSimulator(psf_sets_by_band=drawn.kernels, config=config)
    lr, _ = observe_with_stars(simulator, scene(galaxies()), drawn.stars, copy.deepcopy(drawn.rng))
    assert not np.array_equal(np.asarray(lr.data), drawn.lr)


# -- stars between the pixels -- #

@pytest.fixture(scope="module")
def noiseless(drawn) -> ObservationSimulator:
    """All corrections of the optics, with the strongest warp that keeps the core in place."""
    config = replace(drawn.run.models.observation, add_noise=False, add_artifacts=False, add_saturation=False,
                     add_distant_star_wings=False, blank_pixels=None, psf_warp_alpha_max=20.0,
                     bright_star_far_field=False, off_field_stars=False, bright_star_trails=False)
    return ObservationSimulator(psf_sets_by_band=drawn.kernels, config=config)


def _star(x: float, y: float) -> np.ndarray:
    plane = np.zeros((SIDE, SIDE, 4), np.float32)
    magnitudes = {MAGNITUDE_COLUMNS[name]: 18.0 for name in EUCLID.band_names}
    deposit_star_record(plane, {"type": "star", "x_pix": x, "y_pix": y, **magnitudes}, positions="exact")
    return plane


def test_an_exact_star_goes_through_the_operator_of_the_scene(noiseless):
    """The light of a star gives the same LR pixels on its own plane and as a part of the scene."""
    plane, empty = _star(60.3, 65.7), np.zeros((SIDE, SIDE, 4), np.float32)
    as_star, _ = noiseless.process(scene(empty), np.random.default_rng(2), star_hr_4ch=plane,
                                   star_positions="exact")
    as_scene, _ = noiseless.process(scene(plane), np.random.default_rng(2))
    as_star, as_scene = np.asarray(as_star.data), np.asarray(as_scene.data)
    assert as_star.max() > 0
    np.testing.assert_allclose(as_star, as_scene, rtol=0, atol=2e-5 * as_scene.max())


@pytest.mark.parametrize(("x", "y"), [(60.0, 66.0), (60.5, 65.5), (60.3, 65.7), (61.2, 66.9)])
def test_input_and_target_show_an_exact_star_at_its_position(noiseless, x, y):
    lr, hr = noiseless.process(scene(np.zeros((SIDE, SIDE, 4), np.float32)), np.random.default_rng(6),
                               star_hr_4ch=_star(x, y), star_positions="exact")
    target = blur_target_array(np.asarray(hr.data, np.float32), pixel_scale_arcsec=EUCLID.hr_scale_arcsec)

    def center(image: np.ndarray, middle: tuple[int, int], reach: int) -> np.ndarray:
        row, column = middle
        part = image[row - reach:row + reach + 1, column - reach:column + reach + 1].astype(np.float64)
        rows, columns = np.indices(part.shape)
        weights = part * np.exp(-0.5 * ((rows - reach) ** 2 + (columns - reach) ** 2) / (reach / 2) ** 2)
        for _ in range(20):                                  # the window follows the star
            mean = np.array([(rows * weights).sum(), (columns * weights).sum()]) / weights.sum()
            weights = part * np.exp(-0.5 * ((rows - mean[0]) ** 2 + (columns - mean[1]) ** 2) / (reach / 2) ** 2)
        return mean + (row - reach, column - reach)

    np.testing.assert_allclose(center(target[..., 0], (round(y), round(x)), 6), (y, x), atol=0.01)
    seen = center(np.asarray(lr.data)[..., 0], (round((y - 0.5) / 2), round((x - 0.5) / 2)), 4)
    # An LR pixel starts at an even HR pixel, so its center is half an HR pixel further.
    np.testing.assert_allclose(seen * 2 + 0.5, (y, x), atol=0.05)


# -- the files -- #

def test_a_rotation_pool_carries_wings_signs_and_places(tmp_path, psf_dir, drawn):
    kernels = drawn.run.models.psf_sets()
    build_rotation_pool({name: PSFSet.from_psfs(whole.psfs, n_stars=whole.n_stars, centroids=whole.centroids)
                         for name, whole in kernels.items()},
                        psf_dir=str(tmp_path), rotations=1, seed=0, workers=1, wings="halo_matched")
    for band in EUCLID.bands:
        with fits.open(rotpool_path(band, str(tmp_path))) as hdul:
            assert hdul[0].header["WINGS"] == "halo_matched"
            assert all(hdu.header["SIGNED"] for hdu in hdul)
            assert {(hdu.header["RA"], hdu.header["DEC"]) for hdu in hdul[1:]} == set(POSITIONS)
    spec = member(tmp_path, psf_dir)
    sets, _ = member_psf_sets(seed=1, psf_subset=8, psf_dir=str(tmp_path), psf_wings=spec.psf_wings,
                              test_sources=spec.test_sources, keep_negative_pixels=spec.keeps_negative_pixels)
    for pool in sets.values():
        assert pool.signed and min(float(psf.data.min()) for psf in pool.psfs) < 0
        assert pool.n_stars is not None and CLUSTERS not in pool.n_stars
    assert np.isfinite(live_forward(spec, sets, stars_per_arcmin2=500.0).crops(galaxies())[0]).all()


def test_training_accepts_records_with_the_same_switches_and_names_every_other(tmp_path, psf_dir, store):
    run = record_run(tmp_path, psf_dir)
    kernels = run.models.psf_sets()
    serial.generate_scenes(run, run.models.scene_simulator(kernels, None))
    serial.observe_scenes(run)

    def check(specs: list[members.MemberTrainSpec]) -> None:
        train_ensemble._check_observations(training_args(tmp_path, psf_dir), specs, _stellar_prior_payload())

    check([member(tmp_path, psf_dir)])
    for name in OBSERVATION_CORRECTIONS:
        if name == "psf_negative_pixels":                    # matched wings turn it on
            continue
        changed = {name: observation.ABSENT_SETTINGS[name]}
        with pytest.raises(ValueError, match=f"{name}: '{SHARED_SWITCHES[name]}' in the records, "
                                             f"'{changed[name]}' in training"):
            check([member(tmp_path, psf_dir, **changed)])
    with pytest.raises(ValueError, match="nisp_psf_taper"):
        check([member(tmp_path, psf_dir, bright_stars="infield=11")])
    with pytest.raises(ValueError, match="trains with test_sources='shared'"):
        check([member(tmp_path, psf_dir, test_sources="shared")])

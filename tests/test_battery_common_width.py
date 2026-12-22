"""Networks with different training targets, compared at one resolution (euclid_polish_lab/eval/battery:
common_width, star_injection), on small synthetic fields and made-up networks."""
from __future__ import annotations

import json
from functools import cache

import numpy as np
import pytest

from euclid_polish.image import Image, Role
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab.eval.battery import common_width, matched_blur, report, run, star_injection
from euclid_polish_lab.eval.battery.common import BANDS, Battery, Limits, ModelInfo, SRCache, Store
from euclid_polish_lab.eval.battery.records import SyntheticRecords

WIDTHS = (0.0, 0.066, 0.10)
COMMON = 0.10
SIDE = 220


def _origin(folder, **fields) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "origin.json").write_text(json.dumps(fields), encoding="utf-8")
    return str(folder)


# --------------------------------------------------------------------------- #
# networks that are functions, fields in memory
# --------------------------------------------------------------------------- #

def _network(tmp_path, number: int, trained: float) -> ModelInfo:
    member = f"member_{number:03d}"
    folder = _origin(tmp_path / member, target_psf_fwhm_arcsec=trained)
    spec = f"universal:{member}"
    return ModelInfo(spec, spec.replace(":", "-"), str(number), "universal", member, member, None, folder,
                     f"ckpt-{number}:1:2")


class _Records(SyntheticRecords):
    """Test fields in memory."""

    def fields(self, limit=None):
        for index in range(limit or 4):
            scene, lr = _field(index)
            yield index, lr, Image(data=scene, pixel_scale_arcsec=0.05, role=Role.HR, index=index,
                                   band_names=list(BANDS), is_clean=True)


STARS = ((60, 70, 24.5), (150, 60, 23.0), (100, 160, 20.5))
COLOR = (1.0, 1.2, 1.3)


def _star(field: int, x: float, y: float, mag: float) -> dict:
    return {"field_index": field, "type": "star", "x_pix": x, "y_pix": y, "mag_vis": mag,
            **{name: mag - c for name, c in zip(("mag_y_e", "mag_j_e", "mag_h_e"), COLOR, strict=True)}}


@cache
def _field(index: int) -> tuple[np.ndarray, np.ndarray]:
    scene = np.zeros((SIDE, SIDE, 4), np.float32)
    for x, y, mag in STARS:
        scene[y, x] += common_width._electrons(
            common_width.star_band_magnitudes_from_record(_star(index, x, y, mag))).astype(np.float32)
    y, x = np.mgrid[:SIDE, :SIDE]
    galaxy = np.exp(-0.5 * ((x - 160) ** 2 + (y - 120) ** 2) / 3.0 ** 2)
    scene += (GALAXY_E * galaxy / galaxy.sum())[..., None].astype(np.float32)
    lr = star_injection.observe(scene, KERNELS)
    noise = np.random.default_rng(index).normal(0.0, [20.0, 2.0, 2.0, 2.0], lr.shape)
    return scene, (lr + noise).astype(np.float32)


GALAXY_E = 20000.0
_yy, _xx = np.mgrid[-20:21, -20:21]
_psf = np.exp(-0.5 * (_xx ** 2 + _yy ** 2) / 1.5 ** 2)
KERNELS = [_psf / _psf.sum()] * 4


def _battery(tmp_path, networks: dict, *, common: float = COMMON, limits=Limits()) -> Battery:
    """``networks``: spec -> function of the test field and the scene of added stars."""
    def runner(info, lr):
        lr = np.asarray(lr)
        for index in range(4):
            scene, plain = _field(index)
            if np.array_equal(plain, lr):
                return networks[info.spec](scene)
            colors = np.array([[0.0, *(-c for c in COLOR)]])
            stars = star_injection.draw_stars(index, plain, colors)
            if np.array_equal(star_injection.add_stars(index, plain, stars, KERNELS), lr):
                return networks[info.spec](scene + stars.scene(scene.shape))
        raise AssertionError("an input that is no test field")

    cache = SRCache(str(tmp_path / "cache"), runner)
    return Battery(store=Store(str(tmp_path / "out"), limits.tag, "records"), cache=cache, runner=None,
                   limits=limits, log=lambda msg: None, records=_Records(str(tmp_path), {}), common_fwhm=common)


@pytest.fixture
def fields(monkeypatch):
    galaxy = {"type": "galaxy", "x_pix": 160.0, "y_pix": 120.0, "re_arcsec": 0.18, "off_field": False,
              **dict.fromkeys(common_width.FLUX_COLUMNS, GALAXY_E)}
    sources = {i: [*(_star(i, *star) for star in STARS), {**galaxy, "field_index": i}] for i in range(4)}
    monkeypatch.setattr(common_width, "read_sources", lambda path: sources)
    monkeypatch.setattr(common_width, "_kernels", lambda: KERNELS)


def _summary(tmp_path, networks: dict[float, object]) -> tuple[Battery, list[ModelInfo], dict]:
    infos = [_network(tmp_path, i, trained) for i, trained in enumerate(networks)]
    bt = _battery(tmp_path, {info.spec: f for info, f in zip(infos, networks.values(), strict=True)})
    for info in infos:
        common_width.run(bt, info)
    return bt, infos, common_width.summary(bt, infos)


# --------------------------------------------------------------------------- #
# what is refused
# --------------------------------------------------------------------------- #
def test_records_with_stars_at_exact_positions_need_the_default_target(tmp_path, monkeypatch):
    class Recorded:
        settings = {"star_positions": "exact"}

    bt = _battery(tmp_path, {}, common=0.05)
    info = _network(tmp_path, 1, 0.0)
    monkeypatch.setattr(matched_blur, "read_recorded_observation", lambda path: None)
    common_width.check(bt, [info])
    monkeypatch.setattr(matched_blur, "read_recorded_observation", lambda path: Recorded())
    with pytest.raises(ValueError, match="exact positions"):
        common_width.check(bt, [info])


def test_check_names_the_network_whose_target_is_too_wide(tmp_path):
    bt = _battery(tmp_path, {}, common=0.08)
    with pytest.raises(ValueError, match="universal:member_002.*0.1"):
        common_width.check(bt, [_network(tmp_path, 1, 0.066), _network(tmp_path, 2, 0.10)])


# --------------------------------------------------------------------------- #
# the whole test
# --------------------------------------------------------------------------- #

def test_networks_that_reproduce_their_own_targets_get_the_same_score(tmp_path, fields):
    _bt, infos, result = _summary(tmp_path, {
        w: (lambda scene, w=w: blur_target_array(scene, w)) for w in WIDTHS})
    for info in infos:
        m = result["models"][info.spec]
        assert m["psnr_db"]["integrated"]["VIS"][0] > 110
        for section in ("stars_light", "added_stars_light", "galaxies_light"):
            assert m[section]
            for cell in m[section].values():
                assert cell["VIS"][0] == pytest.approx(1.0, abs=1e-4)
                assert cell["NISP"][0] == pytest.approx(1.0, abs=1e-4)
        for section in ("stars_width", "added_stars_width"):
            for cell in m[section].values():
                assert cell["VIS"][0] == pytest.approx(COMMON, abs=2e-4)
                assert cell["VIS"][0] == pytest.approx(cell["truth"][0], abs=1e-5)
        assert abs(m["empty_sky"]["mean_e"]["VIS"][0]) < 1e-3
        assert m["empty_sky"]["share_above_noise"]["VIS"][0] == 0


def test_the_same_defect_costs_the_same_at_every_target_width(tmp_path, fields):
    """Networks that lose 10% of the light and add the same speckle, each on its own target."""
    speckle = 8 * np.random.default_rng(5).normal(size=(SIDE, SIDE, 4)).clip(0)

    def flawed(width):
        return lambda scene: blur_target_array(0.9 * scene + speckle.astype(np.float32), width)

    _bt, infos, result = _summary(tmp_path, {w: flawed(w) for w in WIDTHS})
    first = result["models"][infos[0].spec]
    assert first["stars_light"]["19-22"]["VIS"][0] == pytest.approx(0.9, abs=0.01)
    assert first["empty_sky"]["mean_e"]["VIS"][0] > 1
    assert 0 < first["empty_sky"]["share_above_noise"]["VIS"][0] < 1
    for info in infos[1:]:
        for section, rows in result["vs_baseline"][info.spec].items():
            tolerance = 1e-3 if section != "psnr_db" else 2e-3
            for name, cells in rows.items():
                assert cells["VIS"][0] == pytest.approx(0.0, abs=tolerance), (section, name)


def test_a_network_that_smears_and_loses_faint_stars_is_seen(tmp_path, fields):
    def smeared(scene):
        return 0.5 * blur_target_array(scene, 0.15)

    bt, infos, result = _summary(tmp_path, {
        0.066: lambda scene: blur_target_array(scene, 0.066), 0.10: smeared})
    worse = result["vs_baseline"][infos[1].spec]
    assert worse["psnr_db"]["integrated"]["VIS"][0] < -10
    assert result["models"][infos[1].spec]["added_stars_width"]["28-28.5"]["VIS"][0] == pytest.approx(0.15,
                                                                                                   abs=0.003)
    assert all(cell["VIS"][0] == pytest.approx(-0.5, abs=0.02) for cell in worse["added_stars_light"].values())
    text = "\n".join(report.common_width_markdown({"common_width": result}, infos))
    assert "At a common resolution of 0.1 arcsec" in text and "S/N" in text
    assert "target 0.066 arcsec, smoothed by a further 0.075; 4 fields" in text
    assert "Differences to 0, field by field:" in text


def test_the_added_stars_are_counted_and_near_the_detection_limit(tmp_path, fields):
    _bt, infos, result = _summary(tmp_path, {0.066: lambda scene: blur_target_array(scene, 0.066)})
    light = result["models"][infos[0].spec]["added_stars_light"]
    assert sum(cell["n"] for cell in light.values()) >= 10
    ratios = [cell["snr"][0] for cell in light.values()]
    assert ratios == sorted(ratios, reverse=True)
    assert ratios[-1] < 5 < ratios[0]


def test_without_psfs_the_other_measurements_remain_and_the_report_says_so(tmp_path, fields, monkeypatch):
    monkeypatch.setattr(common_width, "_kernels", lambda: None)
    _bt, infos, result = _summary(tmp_path, {0.066: lambda scene: blur_target_array(scene, 0.066)})
    m = result["models"][infos[0].spec]
    assert "added_stars_light" not in m and m["stars_light"]
    assert "no faint stars added, no training ePSFs" in "\n".join(
        report.common_width_markdown({"common_width": result}, infos))


def test_a_result_belongs_to_its_records_and_to_both_widths(tmp_path, fields):
    bt, infos, _result = _summary(tmp_path, {0.0: lambda scene: scene})
    name = common_width.stage_name(infos[0], COMMON)
    assert bt.store.read(infos[0], name) is not None
    assert Store(bt.store.root, "", "others").read(infos[0], name) is None
    assert common_width.stage_name(infos[0], 0.12) != name
    _origin(tmp_path / infos[0].member, target_psf_fwhm_arcsec=0.05)
    assert common_width.stage_name(infos[0], COMMON) != name


# --------------------------------------------------------------------------- #
# the added stars, the command
# --------------------------------------------------------------------------- #

def test_added_stars_keep_their_light_and_place_and_stay_off_blank_pixels():
    lr = _field(0)[1].copy()
    lr[40:60, 20:40] = 0.0
    stars = star_injection.draw_stars(0, lr, np.array([[0.0, -1.0, -1.2, -1.3]]))
    assert not ((stars.x // 2 < 40 + 8) & (stars.x // 2 >= 20 - 8)
                & (stars.y // 2 < 60 + 8) & (stars.y // 2 >= 40 - 8)).any()
    scene = stars.scene((SIDE, SIDE, 4))
    np.testing.assert_allclose(scene.sum((0, 1)), stars.flux_e.sum(0), rtol=1e-5)
    np.testing.assert_allclose(star_injection.observe(scene, KERNELS).sum((0, 1)), stars.flux_e.sum(0), rtol=1e-4)
    with_stars = star_injection.add_stars(0, lr, stars, KERNELS)
    assert (with_stars[40:60, 20:40] == 0).all()
    np.testing.assert_array_equal(with_stars, star_injection.add_stars(0, lr, stars, KERNELS))
    point = np.zeros((60, 60, 4))
    point[31, 24] = 1.0                     # HR pixel 31 is in the middle of LR 15.25
    seen = star_injection.observe(point, KERNELS)[..., 0]
    y, x = np.mgrid[:30, :30]
    assert (seen * y).sum() == pytest.approx(15.25, abs=1e-3)
    assert (seen * x).sum() == pytest.approx(11.75, abs=1e-3)


def test_the_command_takes_networks_and_a_records_folder(tmp_path, fields, monkeypatch):
    infos = {f"universal:member_{i:03d}": _network(tmp_path, i, w) for i, w in enumerate(WIDTHS)}

    class Runner:
        def sr(self, info, lr):
            return _battery(tmp_path, {s: (lambda scene, w=w: blur_target_array(scene, w))
                                       for s, w in zip(infos, WIDTHS, strict=True)}).cache.runner(info, lr)

        def release(self) -> None: ...

    monkeypatch.setattr(run, "resolve", infos.__getitem__)
    monkeypatch.setattr(run, "ModelRunner", Runner)
    monkeypatch.setattr(run.SyntheticRecords, "at", classmethod(
        lambda cls, folder: _Records(folder, {"records_fp": "records"})))
    out = tmp_path / "battery"
    run.run(list(infos), str(out), tests=["common_width"], records_dir=str(tmp_path),
            limits=Limits(fields=2), log=lambda msg: None)
    written = json.loads((out / "battery.json").read_text(encoding="utf-8"))
    assert set(written["common_width"]["models"]) == set(infos)
    assert written["meta"]["limits"] == "fields=2"
    assert "At a common resolution of 0.1 arcsec" in (out / "battery.md").read_text(encoding="utf-8")
    assert "common_width" not in run.TESTS
    with pytest.raises(ValueError, match="at least 0.1"):
        run.run(list(infos), str(out), tests=["common_width"], common_fwhm=0.08, log=lambda msg: None)



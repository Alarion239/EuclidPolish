"""The PSF folder and the records folder are read when a loader or a writer is called, not when it is imported.

A call without ``psf_dir`` or ``records_dir`` uses the folder of the settings now, so both a
:func:`settings_context` and a write to ``Config`` reach it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.image.collection import ImageSet
from euclid_polish.image.core import Image, Role
from euclid_polish.image.tfio import open_writer, write_images
from euclid_polish.psf.core import PSF
from euclid_polish.psf.psf_library import load_band_psf, psf_inventory, psf_kinds
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.rotpool import build_rotation_pool, load_all_band_rotpools
from euclid_polish.settings import SettingValues, settings_context

HR_SCALE = 0.05

#: A way to set a data path for the length of a block.
Pointer = Callable[[pytest.MonkeyPatch, SettingValues], AbstractContextManager[object]]


@contextmanager
def _in_context(monkeypatch: pytest.MonkeyPatch, values: SettingValues) -> Iterator[None]:
    with settings_context(**values):
        yield


@contextmanager
def _written_to_config(monkeypatch: pytest.MonkeyPatch, values: SettingValues) -> Iterator[None]:
    with monkeypatch.context() as patch:
        for setting, folder in values.items():
            patch.setattr(Config, setting.upper(), folder)
        yield


POINTERS = pytest.mark.parametrize("point", [_in_context, _written_to_config], ids=["context", "config"])


def _kernel(seed: int, side: int = 21) -> np.ndarray:
    y, x = np.mgrid[:side, :side] - side // 2
    data = np.exp(-(x * x / 4.0 + y * y / 9.0))
    data[side // 2, side // 2 + 2 + seed] += 0.3
    return (data / data.sum()).astype(np.float32)


@POINTERS
def test_psf_loaders_read_the_psf_folder_when_called(tmp_path, monkeypatch, point: Pointer):
    folder = str(tmp_path)
    PSF(data=_kernel(0), pixel_scale=HR_SCALE).save(folder, filename=Config.BAND_VIS.psf_fits_filename)
    vis_path = os.path.join(folder, Config.BAND_VIS.psf_fits_filename)
    with point(monkeypatch, {"euclid_psf_dir": folder}):
        assert load_band_psf(Config.BAND_VIS, require_empirical=True).data.shape == (21, 21)
        assert psf_inventory() == {"VIS": vis_path, "Y_E": None, "J_E": None, "H_E": None}
        assert psf_kinds() == {"VIS": "empirical", "Y_E": "gaussian", "J_E": "gaussian", "H_E": "gaussian"}
    assert psf_inventory()["VIS"] != vis_path


@POINTERS
def test_rotation_pools_are_built_and_loaded_in_the_psf_folder_when_called(tmp_path, monkeypatch,
                                                                            point: Pointer):
    folder = str(tmp_path)
    sets = {band.name: PSFSet.from_psfs([PSF(data=_kernel(k), pixel_scale=HR_SCALE) for k in range(2)])
            for band in Config.BANDS}
    with point(monkeypatch, {"euclid_psf_dir": folder}):
        paths = build_rotation_pool(sets, rotations=1, seed=0, workers=1)
        pools = load_all_band_rotpools()
    assert paths == {band.name: os.path.join(folder, f"euclid_psf_rotpool_{band.name}.fits")
                     for band in Config.BANDS}
    assert pools is not None
    assert {name: pool.n for name, pool in pools.items()} == {"VIS": 4, "Y_E": 4, "J_E": 4, "H_E": 4}


def _images(n: int) -> list[Image]:
    rng = np.random.default_rng(0)
    return [Image(data=rng.normal(size=(8, 8, 4)).astype(np.float32), pixel_scale_arcsec=HR_SCALE,
                  band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=True, role=Role.HR, index=i)
            for i in range(n)]


@POINTERS
def test_record_writers_write_to_the_records_folder_when_called(tmp_path, monkeypatch, point: Pointer):
    folder = str(tmp_path / "records_v2")
    with point(monkeypatch, {"records_dir_v2": folder}):
        assert write_images(_images(1), "hr_test") == os.path.join(folder, "hr_test.tfrecord")
        with open_writer("dirty_test") as writer:
            writer.write(_images(1)[0])
        assert ImageSet.from_images(_images(1)).write(name="clean_test") == os.path.join(
            folder, "clean_test.tfrecord")
    assert writer.path == os.path.join(folder, "dirty_test.tfrecord")
    assert sorted(os.listdir(folder)) == ["clean_test.tfrecord", "dirty_test.tfrecord", "hr_test.tfrecord"]

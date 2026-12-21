"""The PSF folder of live training and of the Euclid forward model is read when they are called.

A call without ``psf_dir`` uses the folder ``euclid_psf_dir`` of the settings now, so both a
:func:`settings_context` and a write to ``Config`` reach it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.forward.euclid import EuclidForwardModel
from euclid_polish.instrument import EUCLID
from euclid_polish.psf.core import PSF
from euclid_polish.psf.psf_library import PSF_FALLBACK_ENV
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.rotpool import build_rotation_pool
from euclid_polish.settings import settings_context
from euclid_polish.training.forward_onthefly import member_psf_sets

#: A way to set the PSF folder for the length of a block.
Pointer = Callable[[pytest.MonkeyPatch, str], AbstractContextManager[object]]


@contextmanager
def _in_context(monkeypatch: pytest.MonkeyPatch, folder: str) -> Iterator[None]:
    with settings_context(euclid_psf_dir=folder):
        yield


@contextmanager
def _written_to_config(monkeypatch: pytest.MonkeyPatch, folder: str) -> Iterator[None]:
    with monkeypatch.context() as patch:
        patch.setattr(Config, "EUCLID_PSF_DIR", folder)
        yield


POINTERS = pytest.mark.parametrize("point", [_in_context, _written_to_config], ids=["context", "config"])


def _kernel(seed: int, side: int = 21) -> np.ndarray:
    y, x = np.mgrid[:side, :side] - side // 2
    data = np.exp(-(x * x / 4.0 + y * y / 9.0))
    data[side // 2, side // 2 + 2 + seed] += 0.3
    return (data / data.sum()).astype(np.float32)


@POINTERS
def test_member_psf_sets_read_the_rotation_pools_of_the_psf_folder_when_called(tmp_path, monkeypatch,
                                                                                point: Pointer):
    folder = str(tmp_path)
    sets = {band.name: PSFSet.from_psfs([PSF(data=_kernel(k), pixel_scale=EUCLID.hr_scale_arcsec)
                                         for k in range(2)]) for band in EUCLID.bands}
    build_rotation_pool(sets, rotations=1, seed=0, workers=1, psf_dir=folder)
    with point(monkeypatch, folder):
        pools, note = member_psf_sets(seed=3, psf_subset=2)
    assert {name: pool.n for name, pool in pools.items()} == {"VIS": 4, "Y_E": 4, "J_E": 4, "H_E": 4}
    assert note.startswith("pre-rotated pool, bagged to 2 clusters")


@POINTERS
def test_member_psf_sets_name_the_psf_folder_of_the_call_when_it_has_no_pool(tmp_path, monkeypatch,
                                                                             point: Pointer):
    monkeypatch.delenv(PSF_FALLBACK_ENV, raising=False)
    with point(monkeypatch, str(tmp_path)), pytest.raises(FileNotFoundError, match=str(tmp_path)):
        member_psf_sets(seed=0)


@POINTERS
def test_euclid_forward_model_reads_the_psf_folder_when_made(tmp_path, monkeypatch, point: Pointer):
    with point(monkeypatch, str(tmp_path)), pytest.raises(
            FileNotFoundError, match=f"the measured Euclid PSFs are not in {tmp_path}"):
        EuclidForwardModel()

"""Stand-ins for a network and the archive, and other helpers that several test files use."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.training.origin import write_origin
from euclid_polish.training.settings import NetworkSettings
from euclid_polish_lab.web.jobs import REGISTRY


class UntrainedModel:
    """Takes the arguments of ``Model``, keeps those of ``train`` and writes ``origin.json``, without a network."""

    def __init__(self, checkpoint_dir: str, *, scale: int = 2, seed: int | None = None,
                 init_weights_from: str | None = None, **network: Any) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.network_settings = NetworkSettings(**network)
        self.trained: dict[str, Any] = {}

    def train(self, lr: str, hr: str, *, origin: dict[str, Any] | None, **kwargs: Any) -> int | None:
        """Keep the keywords; ``None`` says that the training reached its end."""
        if origin is not None:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            write_origin(self.checkpoint_dir, origin)
        self.trained = kwargs


class ArchiveJob:
    """A finished query of the archive, which returns these rows."""

    def __init__(self, rows: Any) -> None:
        self._rows = rows

    def get_results(self) -> Any:
        return self._rows


def wait_for_job(job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    """A job of the console once it no longer runs, as the jobs API sends it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = REGISTRY.get(job_id)
        if job is not None and job.status != "running":
            return job.to_dict()
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish in {timeout} s")


def write_tng_frame(path: Path, data: np.ndarray) -> None:
    """One frame of the TNG atlas, with pixels of 100 pc."""
    hdu = fits.PrimaryHDU(np.asarray(data, dtype=">f4"))
    hdu.header["BUNIT"] = "MJy/sr"
    for axis in (1, 2):
        hdu.header[f"CDELT{axis}"] = 100.0
        hdu.header[f"CUNIT{axis}"] = "pc"
    hdu.writeto(path, overwrite=True)


def active_populations(monkeypatch: Any) -> None:
    """Let the console find an active galaxy prior, an active star fit and a population comparison."""
    monkeypatch.setattr(
        "euclid_polish_lab.web.helpers.population_calibration.active_star",
        lambda: None,
    )
    joint = {
        "version": 6,
        "kind": "euclid_vis2fwhm_sersic_re_joint",
        "valid": True,
        "active": True,
        "fingerprint": "j" * 64,
        "generation": {"surface_density_arcmin2": 100.0},
    }
    monkeypatch.setattr(
        "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
        lambda: {"active": joint, "candidate": joint, "is_active": True},
    )
    monkeypatch.setattr(
        "euclid_polish_lab.web.helpers.population_calibration.star_state",
        lambda: {"active": {
            "population": {
                "density_arcmin2": 3.0,
                "magnitude_slope": 0.25,
                "mag_bright": 12.0,
                "mag_faint": 25.0,
            },
        }, "is_active": True},
    )
    monkeypatch.setattr(
        "euclid_polish_lab.web.helpers.population_comparison.read_comparison",
        lambda: {
            "fields": {"source_detection": {"real": {
                "positive": [10, 11], "negative": [1, 1],
            }}},
            "population": {
                "euclid": {"counts": {"star": 0}},
                "euclid_meta": {"area_arcmin2": 1},
            },
        },
    )

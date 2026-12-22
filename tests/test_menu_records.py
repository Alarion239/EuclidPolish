"""The menu's observation step and record sets that keep sources for the test."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.tfio import open_writer
from euclid_polish.provenance.store import ProvStore
from euclid_polish.sky.generation.gen_provenance import begin_generation_run
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish_lab.cli.menu import records
from euclid_polish_lab.cli.menu.prompts import StopAction


def _clean_scenes(folder, test_sources: str, *, described: bool = True) -> None:
    context = begin_generation_run(ProvStore(str(folder / "prov")), SkySimulatorConfig(), seed=1)
    context.descriptors["test_sources"] = test_sources
    image = Image(data=np.zeros((8, 8, 4), np.float32), pixel_scale_arcsec=0.05,
                  band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=True)
    image.stamp = context.stamp("clean", "test")
    with open_writer("clean_test", records_dir=str(folder)) as writer:
        writer.write(image, index=0)
    if described:
        context.finalize("clean", "test", writer.path)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "RECORDS_DIR_V2", str(tmp_path))
    monkeypatch.setattr(records, "_ask_psf_sets", lambda: {})
    monkeypatch.setattr(records, "confirm", lambda *_args, **_options: pytest.fail("asked to observe"))
    return tmp_path


def test_the_menu_does_not_observe_scenes_with_held_out_galaxies(folder):
    """It draws from every PSF cluster, so the test would show clusters of the training."""
    _clean_scenes(folder, "held_out")
    with pytest.raises(StopAction, match="clean_test.*held_out.*run_pipeline.py --skip-generate"):
        records.convolve()


def test_the_menu_stops_at_scenes_that_nothing_describes(folder):
    _clean_scenes(folder, "held_out", described=False)
    with pytest.raises(StopAction, match="no description"):
        records.convolve()

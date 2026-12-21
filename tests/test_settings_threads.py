"""The work that the library hands to its own worker threads sees the ``settings_context`` of the caller.

Each test runs a public function inside ``settings_context(data_dir=...)`` with the function that its pool runs
wrapped to record ``get_settings().data_dir`` in the worker thread.
"""

from __future__ import annotations

import os
import threading
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.forward.record_sets import shards
from euclid_polish.observability import resource_sampler
from euclid_polish.observability.reporter import Reporter
from euclid_polish.settings import ContextThreadPool, get_settings, settings_context
from euclid_polish.tng import _image, native_sources, radius_manifest
from euclid_polish.tng.settings import TNGSettings
from euclid_polish_lab.catalog import archives, cutout_batch
from euclid_polish_lab.catalog.catalog_object import CatalogObject
from euclid_polish_lab.catalog.client import EuclidCatalog
from euclid_polish_lab.catalog.sky_fields import four_band, vis_samples
from euclid_polish_lab.eval.battery import synthetic
from euclid_polish_lab.eval.stored_models import networks, scoring, training_time
from euclid_polish_lab.tng import atlas_store, box_light
from euclid_polish_lab.tng import properties as tng_properties
from tests.test_cutout_batch import FakeArchive
from tests.test_cutout_batch import config as cutout_config
from tests.test_tng_atlas_store import FINISHED
from tests.test_tng_atlas_store import _galaxy as stored_galaxy
from tests.test_tng_box_light import _galaxy as boxed_galaxy
from tests.test_tng_radius_manifest import _atlas, _properties

#: A variable that only these tests set.
_MARK: ContextVar[str] = ContextVar("test_settings_threads_mark", default="unset")


def _data_dir() -> str:
    return get_settings().data_dir


def _recording(work, seen: list[str]):
    """``work`` that first records the data folder that its thread sees."""
    def recorded(*args, **kwargs):
        seen.append(_data_dir())
        return work(*args, **kwargs)
    return recorded


class _Stop(Exception):
    """Ends a run once its first task has recorded what it sees."""


def _record_and_stop(seen: list[str]):
    def stop(*_args, **_kwargs):
        seen.append(_data_dir())
        raise _Stop
    return stop


@pytest.fixture
def context_dir(tmp_path) -> str:
    """The data folder that the tests set with ``settings_context``; it differs from every default."""
    folder = tmp_path / "context-data"
    folder.mkdir()
    return str(folder)


# -- the pool ------------------------------------------------------------------------------------------------


def test_a_task_runs_in_the_context_of_its_submit(tmp_path):
    with ContextThreadPool(max_workers=1) as pool:
        with settings_context(data_dir=str(tmp_path / "a")):
            first = pool.submit(_data_dir)
        with settings_context(data_dir=str(tmp_path / "b")):
            second = pool.submit(_data_dir)
            mapped = list(pool.map(lambda _: _data_dir(), range(3)))
        outside = pool.submit(_data_dir)
        assert (first.result(), second.result()) == (str(tmp_path / "a"), str(tmp_path / "b"))
        assert mapped == [str(tmp_path / "b")] * 3
        assert outside.result() == _data_dir()


def test_a_context_set_inside_a_task_stays_in_that_task():
    def mark() -> str:
        _MARK.set("set by a task")
        with settings_context(data_dir="/inside/a/task"):
            pass
        return _MARK.get()

    with ContextThreadPool(max_workers=1) as pool:       # one thread: both tasks run on it
        assert pool.submit(mark).result() == "set by a task"
        assert pool.submit(_MARK.get).result() == "unset"
    assert _MARK.get() == "unset"


def test_tasks_get_the_same_arguments_and_return_in_order():
    with ContextThreadPool(max_workers=4) as pool:
        assert list(pool.map(pow, range(20), [3] * 20)) == [n**3 for n in range(20)]
        assert pool.submit(sorted, [3, 1, 2], reverse=True).result() == [3, 2, 1]


# -- TNG -----------------------------------------------------------------------------------------------------


class _View:
    """A donor view whose reader records the data folder that each of its files was read with."""

    def __init__(self, name: str) -> None:
        self.galaxy_dir, self.subhalo_id, self.orientation = Path("."), name, 1
        self.radius_manifest_fingerprint = ""

    def fits_paths(self) -> tuple[str, ...]:
        return (f"/{self.subhalo_id}_VIS.fits", f"/{self.subhalo_id}_H.fits")

    def file_identity(self) -> tuple:
        return ()

    def load_surface_brightness(self, read, *, tng):
        # Larger than the cache, so that every load reads again.
        return SimpleNamespace(data=np.zeros(1), seen=[future.result() for future in read.primaries])


def test_the_long_lived_reader_follows_the_context_of_each_read(tmp_path, monkeypatch):
    monkeypatch.setattr(_image, "_read_primary", lambda _path: _data_dir())
    sources = native_sources.NativeSources(max_bytes=0, tng=TNGSettings())
    first, second, third = _View("1"), _View("2"), _View("3")
    with settings_context(data_dir=str(tmp_path / "a")):
        sources.prefetch(first)
    with settings_context(data_dir=str(tmp_path / "b")):
        sources.prefetch(second)
        loaded = sources.load(third)                     # not prefetched: read now
    assert sources.load(first).image.seen == [str(tmp_path / "a")] * 2
    assert sources.load(second).image.seen == [str(tmp_path / "b")] * 2
    assert loaded.image.seen == [str(tmp_path / "b")] * 2


def test_view_frames_are_read_in_the_context_of_the_caller(context_dir, monkeypatch):
    monkeypatch.setattr(_image, "_read_primary", lambda _path: _data_dir())
    monkeypatch.setattr(_image, "finish_view_read", lambda read, _bands: [f.result() for f in read.primaries])
    with settings_context(data_dir=context_dir):
        seen = _image.load_view_frames(["/a.fits", "/b.fits"], ("VIS", "H"), star_mask=False)
    assert seen == [context_dir] * 2


def test_the_radius_manifest_measures_and_lists_in_the_context_of_the_caller(tmp_path, context_dir,
                                                                                monkeypatch):
    atlas, table = tmp_path / "atlas", tmp_path / "properties.csv"
    _atlas(atlas, "42")
    _properties(table, "42")
    measured: list[str] = []
    listed: list[str] = []
    monkeypatch.setattr(radius_manifest, "_measure_orientation",
                        _recording(radius_manifest._measure_orientation, measured))
    monkeypatch.setattr(radius_manifest, "_galaxy_inventory",
                        _recording(radius_manifest._galaxy_inventory, listed))
    with settings_context(data_dir=context_dir):
        radius_manifest.build_manifest(str(atlas), properties_path=str(table), workers=2)
    assert measured == [context_dir] * radius_manifest.N_ORIENTATIONS
    assert listed == [context_dir]


def test_the_atlas_store_archives_and_restores_in_the_context_of_the_caller(tmp_path, context_dir,
                                                                             monkeypatch):
    work, store, fresh = tmp_path / "work", tmp_path / "store", tmp_path / "fresh"
    stored_galaxy(work, "11", twins=True, marker=FINISHED)
    archived: list[str] = []
    restored: list[str] = []
    monkeypatch.setattr(atlas_store, "_archive_galaxy", _recording(atlas_store._archive_galaxy, archived))
    monkeypatch.setattr(atlas_store, "_restore_galaxy", _recording(atlas_store._restore_galaxy, restored))
    with settings_context(data_dir=context_dir):
        atlas_store.archive_to_store(work, store, workers=2)
        atlas_store.sync_working_copy(store, fresh, workers=2)
    assert archived == restored == [context_dir]


def test_the_box_light_table_is_measured_in_the_context_of_the_caller(tmp_path, context_dir, monkeypatch):
    boxed_galaxy(tmp_path, "1", box=0.0)
    listed: list[str] = []
    measured: list[str] = []
    monkeypatch.setattr(box_light, "_identity", _recording(box_light._identity, listed))
    monkeypatch.setattr(box_light, "outside_star_fractions",
                        _recording(box_light.outside_star_fractions, measured))
    with settings_context(data_dir=context_dir):
        box_light.refresh(tmp_path, workers=2)
    assert listed == measured == [context_dir]


def test_galaxy_properties_are_fetched_in_the_context_of_the_caller(tmp_path, context_dir, monkeypatch):
    seen: list[str] = []
    answer = {"sfr": 2.0, "mass_stars": 1.0, "halfmassrad_stars": 1.0, "mass": 3.0}
    monkeypatch.setattr(tng_properties, "_get_json", _recording(lambda *_args, **_kwargs: answer, seen))
    with settings_context(data_dir=context_dir):
        tng_properties.gather_properties(str(tmp_path), ["1", "2"], "key", max_workers=2)
    assert seen == [context_dir] * 2


# -- the archive ---------------------------------------------------------------------------------------------


def test_a_cutout_batch_downloads_in_the_context_of_the_caller(tmp_path, context_dir, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(archives, "euclid", FakeArchive)
    monkeypatch.setattr(cutout_batch, "download_one_cutout", _recording(lambda *_args: False, seen))
    objects = [CatalogObject(ra=150.0 + i / 1000, dec=2.0, id=i, magnitude=18.0) for i in range(2)]
    with settings_context(data_dir=context_dir):
        EuclidCatalog.anonymous().download_cutouts(objects, str(tmp_path), cutout_config(),
                                                   show_progress=False)
    assert seen == [context_dir] * 4                      # two tries per rejected cutout


def test_four_band_fields_download_in_the_context_of_the_caller(tmp_path, context_dir, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(four_band, "download_position", _recording(lambda *_args: ("written", ""), seen))
    positions = [SimpleNamespace(id=n) for n in range(3)]
    with settings_context(data_dir=context_dir):
        four_band.download_four_band(positions, vis_pixels=8, output_dir=str(tmp_path), workers=2,
                                     reporter=Reporter())
    assert seen == [context_dir] * 3


def test_vis_samples_download_in_the_context_of_the_caller(tmp_path, context_dir, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(vis_samples, "download_sample",
                        _recording(lambda *_args, **_kwargs: vis_samples.SampleResult("failed", "test"), seen))
    sample = {"sample_id": 1, "ra": 150.0, "dec": 2.0, "field": "f", "anchor_id": "a", "parent_id": "p",
              "parent": {"tile_index": 7}, "status": "planned"}
    manifest = {"plan": {"cutout_size_vis_pixels": 8}, "samples": [sample]}
    with settings_context(data_dir=context_dir):
        vis_samples.download_samples(manifest, tmp_path / "manifest.json", output_dir=str(tmp_path / "out"),
                                     workers=2, reporter=Reporter())
    assert seen == [context_dir]


# -- records and scores --------------------------------------------------------------------------------------


def test_record_files_are_joined_in_the_context_of_the_caller(tmp_path, context_dir, monkeypatch):
    seen: list[str] = []

    def concatenate(_parts: list[str], path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Path(path).write_bytes(b"")

    monkeypatch.setattr(shards, "concatenate", _recording(concatenate, seen))
    with settings_context(data_dir=context_dir):
        shards.merge_shards(str(tmp_path), "train", kinds=("clean", "hr"))
    assert seen == [context_dir] * 2


class _Network:
    fingerprint = "f"

    def __init__(self, _label: str, _folder: str) -> None:
        pass

    def super_resolve(self, lr: np.ndarray) -> np.ndarray:
        return lr


def test_a_score_measures_fields_in_the_context_of_the_caller(tmp_path, context_dir, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(networks, "network_folder", lambda _label: str(tmp_path))
    monkeypatch.setattr(networks, "StoredNetwork", _Network)
    monkeypatch.setattr(training_time, "train_time", lambda _folder: {"steps": 1, "hours": 0.0})
    monkeypatch.setattr(scoring, "field_pairs", lambda _records, _indices: iter([(0, np.zeros(1), None)]))
    monkeypatch.setattr(scoring, "_field_measures", _record_and_stop(seen))
    identity = {"target_psf_fwhm_arcsec": 0.2, "indices": [0]}
    with settings_context(data_dir=context_dir), pytest.raises(_Stop):
        scoring.score_model(SimpleNamespace(tick=lambda *_args: None), "member_1", identity, str(tmp_path),
                            done=0, total=1)
    assert seen == [context_dir]


def test_a_battery_score_measures_fields_in_the_context_of_the_caller(context_dir, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(scoring, "_field_measures", _record_and_stop(seen))
    battery = SimpleNamespace(
        records=SimpleNamespace(target_fwhm=0.2, fields=lambda _limit: iter([(0, np.zeros(1), None)])),
        limits=SimpleNamespace(fields=1),
        cache=SimpleNamespace(get=lambda _info, _key, lr: lr),
    )
    with settings_context(data_dir=context_dir), pytest.raises(_Stop):
        synthetic.measure_score(battery, SimpleNamespace())
    assert seen == [context_dir]


# -- the resource sampler ------------------------------------------------------------------------------------


def test_the_resource_sampler_runs_in_the_context_that_started_it(context_dir, monkeypatch):
    seen: list[str] = []
    sampled = threading.Event()

    def sample() -> dict:
        seen.append(_data_dir())
        sampled.set()
        return {}

    monkeypatch.setattr(resource_sampler, "read_cpu_percent", lambda: 0.0)
    monkeypatch.setattr(resource_sampler, "sample_once", sample)
    sampler = resource_sampler.ResourceSampler(Reporter(), interval_s=0.01)
    with settings_context(data_dir=context_dir):
        sampler.start()
    try:
        assert sampled.wait(timeout=10.0)
    finally:
        sampler.stop()
    assert set(seen) == {context_dir}

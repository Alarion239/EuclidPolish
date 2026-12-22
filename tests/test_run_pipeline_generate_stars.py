"""Scenes made in one process: which splits get recorded stars, and the banner of the step.

The simulator, the writers, the PSFs and the provenance are stand-ins, so nothing is rendered or written.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from euclid_polish.forward.record_sets import request, serial
from scripts import run_pipeline as rp


class _FakeSim:
    """Tags each field with the ``n_stars`` it was drawn with."""

    def __init__(self, cat, cfg, vis_psf_set=None):
        pass

    def reset_donor_balance(self, part):
        pass

    def simulate_field(self, rng, n_stars=None):
        return SimpleNamespace(n_stars=n_stars), {"stars": []}


class _FakeSources:
    def __init__(self, path):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def add_field(self, i, meta):
        pass


@pytest.fixture
def n_stars_by_subset(monkeypatch):
    """``{subset: [n_stars of each written clean field]}``."""
    written: dict[str, list] = {}

    @contextlib.contextmanager
    def fake_open_writer(name, records_dir=None):
        fields = written.setdefault(name.removeprefix("clean_"), [])
        yield SimpleNamespace(path=name, count=0,
                              write=lambda sky, index=None: fields.append(sky.n_stars))

    monkeypatch.setattr(request, "SkySimulator", _FakeSim)
    monkeypatch.setattr(serial, "open_writer", fake_open_writer)
    monkeypatch.setattr(serial, "SourceCatalogWriter", _FakeSources)
    monkeypatch.setattr(request, "load_all_band_psf_sets", lambda **kw: {"VIS": None})
    monkeypatch.setattr(request, "make_generation_context", lambda cfg, seed=None: None)
    monkeypatch.setattr(serial, "ResourceSampler",
                        lambda reporter: SimpleNamespace(start=lambda: None))
    return written


def _args(tmp_path, *flags):
    return rp.parse_args(["--records-dir", str(tmp_path), "--ntrain", "2", "--nvalid", "1", "--ntest", "1",
                          "--image-size", "64", "--galaxy-density-arcmin2", "0", "--lens-density-arcmin2", "0",
                          "--seed", "7", *flags])


def test_record_mode_train_draws_fixed_stars(tmp_path, n_stars_by_subset):
    """Record mode forward-models train from the sources CSV, so its fields
    carry fixed stars exactly as on the parallel path."""
    rp.step_generate(_args(tmp_path))
    assert n_stars_by_subset == {"train": [None, None], "validate": [None], "test": [None]}


def test_onthefly_train_is_starless_eval_splits_keep_stars(tmp_path, n_stars_by_subset):
    rp.step_generate(_args(tmp_path, "--onthefly-train"))
    assert n_stars_by_subset == {"train": [0, 0], "validate": [None], "test": [None]}


def test_step1_banner_counts_every_split(tmp_path, n_stars_by_subset, capsys):
    rp.step_generate(_args(tmp_path))
    banner = next(line for line in capsys.readouterr().out.splitlines() if "STEP 1" in line)
    assert "2 train + 1 valid + 1 test" in banner


def test_each_split_starts_from_a_fresh_donor_balance(
    tmp_path, n_stars_by_subset, monkeypatch,
):
    """A split's donors never depend on the splits generated before it."""
    events = []
    original = _FakeSim.simulate_field

    def simulate_field(self, rng, n_stars=None):
        events.append("field")
        return original(self, rng, n_stars=n_stars)

    monkeypatch.setattr(_FakeSim, "simulate_field", simulate_field)
    monkeypatch.setattr(
        _FakeSim, "reset_donor_balance", lambda self, part: events.append("reset"),
    )
    rp.step_generate(_args(tmp_path))
    assert events == [
        "reset", "field", "field", "reset", "field", "reset", "field",
    ]

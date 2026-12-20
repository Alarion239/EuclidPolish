"""EnsembleModel: which networks it loads and which of them it runs.

``Model`` is stubbed so nothing loads TensorFlow checkpoints."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from euclid_polish import ensemble as ens
from euclid_polish.ensemble import EnsembleModel


class _FakeModel:
    def __init__(self, directory, **_kwargs):
        self.directory = directory
        self.id = None

    def upsample_array(self, arr):
        return np.asarray(arr, np.float32)


def _mk(base, i, *, starless=False):
    d = os.path.join(base, f"member_{i:02d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "checkpoint"), "w") as f:
        f.write("x")
    with open(os.path.join(d, "origin.json"), "w") as f:
        json.dump({"starless": starless}, f)


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(ens, "Model", _FakeModel)
    b = str(tmp_path / "ensemble")
    for i in (1, 2, 3):
        _mk(b, i)
    _mk(b, 7, starless=True)
    return b


def test_labels_select_exactly_those_members_in_the_given_order(base):
    e = EnsembleModel(base, labels=["03·psnr", "member_01", "2"])
    assert e.member_labels == ["03·psnr", "01·psnr", "02·psnr"]
    assert [os.path.basename(m.directory) for m in e.members] == [
        "member_03", "member_01", "member_02"]


def test_labels_refuse_inactive_duplicate_or_other_regime_members(base):
    with pytest.raises(ValueError, match="member_09"):
        EnsembleModel(base, labels=["09·psnr"])
    with pytest.raises(ValueError, match="twice"):
        EnsembleModel(base, labels=["01·psnr", "member_01"])
    with pytest.raises(ValueError, match="starless"):
        EnsembleModel(base, labels=["07·psnr"], starless=False)
    # without a regime filter a starless member is a valid explicit pick
    assert EnsembleModel(base, labels=["07·psnr"]).member_labels == ["07·psnr"]


def test_no_labels_keeps_the_registry_order_and_regime_filter(base):
    assert EnsembleModel(base, starless=False).member_labels == [
        "01·psnr", "02·psnr", "03·psnr"]


class _Constant:
    def __init__(self, value):
        self.value = value

    def upsample_array(self, lr):
        return np.full((2, 2, 1), self.value, np.float32)


def test_member_arrays_runs_the_asked_networks_in_order():
    networks = EnsembleModel("x", _models=[_Constant(v) for v in (1.0, 2.0, 3.0)])
    lr = np.zeros((1, 1, 1))
    assert networks.member_arrays(lr)[:, 0, 0, 0].tolist() == [1.0, 2.0, 3.0]
    assert networks.member_arrays(lr, indices=[2, 0])[:, 0, 0, 0].tolist() == [3.0, 1.0]


def test_member_arrays_needs_a_network():
    with pytest.raises(RuntimeError, match="no model is loaded from 'x'"):
        EnsembleModel("x", _models=[]).member_arrays(np.zeros((1, 1, 1)))

"""The test fields of a score: which ones it used, and what it says when some are missing."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from euclid_polish.image import Image, Role
from euclid_polish.image.tfio import write_images
from euclid_polish_lab.eval.stored_models import score_store, scoring


def _records(folder: Path, name: str, role: Role, indices: range) -> None:
    scale = {Role.LR: 0.1, Role.HR: 0.05}[role]
    images = [Image(data=np.full((4, 4, 4), index, np.float32), pixel_scale_arcsec=scale,
                    band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=role is Role.HR, role=role, index=index)
              for index in indices]
    write_images(images, name, records_dir=str(folder))


def test_every_wanted_field_is_read_without_a_word(tmp_path):
    _records(tmp_path, "dirty_test", Role.LR, range(4))
    _records(tmp_path, "hr_test", Role.HR, range(4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pairs = list(scoring.field_pairs(str(tmp_path), [2, 0]))
    assert [index for index, _lr, _truth in pairs] == [0, 2]
    assert float(pairs[1][1][0, 0, 0]) == 2.0


def test_a_score_over_fewer_fields_than_asked_names_the_missing_ones(tmp_path):
    _records(tmp_path, "dirty_test", Role.LR, range(6))
    _records(tmp_path, "hr_test", Role.HR, range(3))               # a truth file copied in part
    with pytest.warns(UserWarning, match=r"hold only 3 of the 6 test fields asked for \(missing: 3, 4, 5\)"):
        pairs = list(scoring.field_pairs(str(tmp_path), range(6)))
    assert [index for index, _lr, _truth in pairs] == [0, 1, 2]


def test_the_log_of_a_score_says_how_many_fields_it_used(tmp_path, monkeypatch):
    identity = {"indices": list(range(100)), "records_fp": "fp", "target_psf_fwhm_arcsec": 0.066}
    entry = {"mean": 60.0, "integrated": [60.0] * 4, "n_fields": 37, "seconds": 1.0}
    monkeypatch.setattr(score_store, "scores_dir", lambda: str(tmp_path))
    monkeypatch.setattr(score_store, "score_identity", lambda: identity)
    monkeypatch.setattr(scoring, "universal_folders", lambda: {"member_257": str(tmp_path / "member_257")})
    monkeypatch.setattr(scoring, "score_model", lambda *_args, **_kwargs: scoring.ModelScore(
        entry, np.zeros((37, 21, 4)), list(range(37)), {"available": True}))
    lines: list[str] = []
    scoring.score_universal_models(Mock(), log=lines.append)
    assert "on 37 of 100 fields" in lines[-1]

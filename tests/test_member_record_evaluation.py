"""The scores of a network on records use the target with stars."""

from __future__ import annotations

import os

import euclid_polish_lab.ensemble as ensemble_module


def test_member_record_evaluation_reads_the_target_with_stars(tmp_path, monkeypatch):
    member = tmp_path / "member_00"
    member.mkdir()
    read_paths: list[str] = []

    def fake_read(path, num_images=None):
        del num_images
        read_paths.append(os.path.basename(path))
        return []

    monkeypatch.setattr(ensemble_module, "Model", lambda *a, **k: object())
    monkeypatch.setattr(ensemble_module.ImageSet, "read", fake_read)

    out = ensemble_module.evaluate_member_on_records(
        str(member), str(tmp_path), subset="test",
    )

    assert out["n_scored"] == 0
    assert [p.split(".")[0] for p in read_paths] == ["dirty_test", "hr_test"]

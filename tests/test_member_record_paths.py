"""The target records of training and validation hold the scene with its stars."""

from __future__ import annotations

import pytest

from euclid_polish.model import member_record_paths


def test_recorded_training_trains_and_validates_on_hr():
    assert member_record_paths(
        "/r/dirty_train.tfrecord", "/r/clean_train.tfrecord",
        forward_onthefly=False,
    ) == (
        "/r/hr_train.tfrecord",
        "/r/dirty_validate.tfrecord",
        "/r/hr_validate.tfrecord",
    )


def test_live_training_reads_the_scene_without_stars_but_validates_on_hr():
    assert member_record_paths(
        "/r/dirty_train.tfrecord", "/r/clean_train.tfrecord",
        forward_onthefly=True,
    ) == (
        "/r/clean_train.tfrecord",
        "/r/dirty_validate.tfrecord",
        "/r/hr_validate.tfrecord",
    )


def test_validation_path_requires_train_split_name():
    with pytest.raises(ValueError, match="_train"):
        member_record_paths(
            "/r/dirty.tfrecord", "/r/clean.tfrecord",
            forward_onthefly=False,
        )

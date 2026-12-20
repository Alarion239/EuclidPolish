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


@pytest.mark.parametrize(("lr", "hr", "wrong"), [
    ("dirty.tfrecord", "clean_train.tfrecord", "dirty"), ("dirty_train.tfrecord", "my_truth.tfrecord", "my_truth")])
def test_both_names_have_to_say_train(lr, hr, wrong):
    """Validation would otherwise read the training targets."""
    with pytest.raises(ValueError, match=f"validation file of '{wrong}.*_train"):
        member_record_paths(f"/r/{lr}", f"/r/{hr}", forward_onthefly=False)


def test_the_split_stands_in_the_name_of_the_file_not_of_its_folder():
    assert member_record_paths("/run_train.1/dirty_train.tfrecord", "/run_train.1/clean_train.tfrecord",
                               forward_onthefly=True) == (
        "/run_train.1/clean_train.tfrecord",
        "/run_train.1/dirty_validate.tfrecord",
        "/run_train.1/hr_validate.tfrecord",
    )

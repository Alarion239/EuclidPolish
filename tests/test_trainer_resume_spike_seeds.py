"""Spike-guard baseline on resume: seeded from the member's training log."""
import csv

from euclid_polish.training.spike_guard import (
    SPIKE_LIMITS,
    SpikeLimits,
    resume_peak_seeds,
    spike_threshold,
)


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "gnorm_max", "is_baseline"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_seeds_last_windows_up_to_start_step(tmp_path):
    p = tmp_path / "training_log.csv"
    _write(p, [
        {"step": 660000, "gnorm_max": 300.0, "is_baseline": ""},
        {"step": 665000, "gnorm_max": 400.0, "is_baseline": ""},
        {"step": 670000, "gnorm_max": 500.0, "is_baseline": ""},
        {"step": 675000, "gnorm_max": 600.0, "is_baseline": ""},
        # trained past the restored checkpoint by a killed job: ignored
        {"step": 700000, "gnorm_max": 9999.0, "is_baseline": ""},
        # the resume's own baseline row: no peak, ignored
        {"step": 675000, "gnorm_max": "", "is_baseline": "1"},
    ])
    seeds = resume_peak_seeds(str(p), 675000, SpikeLimits(baseline_windows=3))
    assert seeds == [400.0, 500.0, 600.0]
    assert spike_threshold(seeds) == 5000.0


def test_repeated_step_keeps_last_row(tmp_path):
    p = tmp_path / "training_log.csv"
    _write(p, [
        {"step": 10000, "gnorm_max": 80.0, "is_baseline": ""},
        {"step": 10000, "gnorm_max": 90.0, "is_baseline": ""},
    ])
    assert resume_peak_seeds(str(p), 10000) == [90.0]


def test_fresh_or_missing_log_gives_no_seeds(tmp_path):
    assert resume_peak_seeds(str(tmp_path / "missing.csv"), 5000) == []
    p = tmp_path / "training_log.csv"
    _write(p, [{"step": 5000, "gnorm_max": 70.0, "is_baseline": ""}])
    assert resume_peak_seeds(str(p), 0) == []
    # with no seeds the bar is the absolute one
    assert spike_threshold([]) == SPIKE_LIMITS.skip_norm

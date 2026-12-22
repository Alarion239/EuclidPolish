"""The validation curve of a training run, read from the log on the cluster."""

from __future__ import annotations

import json

import pytest

from euclid_polish.training.validation import TRAINING_LOG_COLUMNS
from euclid_polish_lab.web.cluster import training_curve
from euclid_polish_lab.web.fasrc_config import FasrcConfig


class _LogSSH:
    """Answers every command with one log."""

    def __init__(self, text: str) -> None:
        self.text = text

    def is_connected(self) -> bool:
        return True

    def run(self, _command: str, *, timeout: float = 10) -> tuple[int, str, str]:
        return 0, self.text, ""


def _records(text: str) -> list[dict]:
    return training_curve.curve(_LogSSH(text), FasrcConfig(), started_at=0.0, ended_at=2e9)["records"]


def test_the_psnr_of_each_band_is_in_the_curve():
    row = dict.fromkeys(TRAINING_LOG_COLUMNS, "") | {
        "step": 1000, "wall_time": 1.7e9, "loss": 4.2, "psnr_stretched": 22.0, "psnr_raw": 19.5,
        "psnr_vis": 23.0, "psnr_y_e": 21.0}
    text = ",".join(TRAINING_LOG_COLUMNS) + "\n" + ",".join(str(row[name]) for name in TRAINING_LOG_COLUMNS) + "\n"
    assert _records(text) == [{"step": 1000, "loss": 4.2, "psnr_stretched": 22.0, "psnr_raw": 19.5,
                               "psnr_vis": 23.0, "psnr_y_e": 21.0, "psnr_j_e": None, "psnr_h_e": None}]


def test_the_full_loss_is_in_the_curve_of_a_run_that_has_one():
    text = "step,wall_time,loss,psnr_stretched,psnr_raw,full_loss\n1000,1,4.2,22,19,0.0197\n2000,2,4.1,23,20,\n"
    assert [record["full_loss"] for record in _records(text)] == [0.0197, None]


def test_only_the_evaluations_of_the_run_are_in_the_curve():
    text = "step,wall_time,loss,psnr_stretched,psnr_raw\n1000,100,4.2,22,19\n2000,300,3.6,23,20\n"
    ssh = _LogSSH(text)
    curve = training_curve.curve(ssh, FasrcConfig(), started_at=200.0, ended_at=400.0)
    assert [record["step"] for record in curve["records"]] == [2000]


@pytest.mark.parametrize("cell", ["", "nan?"])
def test_a_missing_value_is_empty_for_a_band_and_zero_for_the_whole_image(cell):
    record, = _records(f"step,wall_time,loss,psnr_stretched,psnr_vis\n1000,1,4.2,{cell},{cell}\n")
    assert record["psnr_stretched"] == 0.0 and record["psnr_raw"] == 0.0
    assert record["psnr_vis"] is None


def test_logs_with_one_json_object_per_line_are_read():
    rows = [{"step": step, "wall_time": 1.0, "loss": 4.2, "psnr_stretched": 22.0, "psnr_raw": 19.5}
            for step in (1000, 2000)]
    text = "\n".join(["not json", json.dumps(rows[0]), "[also not an object]", json.dumps(rows[1])])
    assert [record["step"] for record in _records(text)] == [1000, 2000]

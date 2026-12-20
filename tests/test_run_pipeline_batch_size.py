"""The training step of the pipeline trains with the batch size that ``--batch-size`` asks for."""
from __future__ import annotations

from typing import Any

import pytest

import euclid_polish.model
from euclid_polish.config import Config
from scripts import run_pipeline


class _Recorder:
    calls: list[dict[str, Any]] = []

    def __init__(self, *_args: Any, **_keywords: Any) -> None:
        pass

    def train(self, *_paths: str, **keywords: Any) -> None:
        _Recorder.calls.append(keywords)


@pytest.mark.parametrize("flags, expected", [([], Config.DEFAULT_BATCH_SIZE), (["--batch-size", "8"], 8)])
def test_the_training_step_uses_the_batch_size_of_the_flag(monkeypatch, tmp_path, flags, expected):
    monkeypatch.setattr(euclid_polish.model, "Model", _Recorder)
    _Recorder.calls = []
    args = run_pipeline.parse_args(["--records-dir", str(tmp_path), "--checkpoint-dir", str(tmp_path / "ckpt"),
                                    "--seed", "1", *flags])
    run_pipeline.step_train(args)
    assert [call.get("batch_size", Config.DEFAULT_BATCH_SIZE) for call in _Recorder.calls] == [expected]

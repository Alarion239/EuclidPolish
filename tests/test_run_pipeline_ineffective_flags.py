"""The lens velocity-dispersion flags parse, and say that they change nothing."""
from __future__ import annotations

import pytest

from euclid_polish.config import Config
from scripts import run_pipeline


def test_default_lens_sigma_v_flags_are_silent():
    assert run_pipeline._ineffective_flag_warnings(run_pipeline.parse_args([])) == []
    same = run_pipeline.parse_args(
        ["--lens-sigma-v-min-kms", str(Config.LENS_SIGMA_V_MIN_KMS)])
    assert run_pipeline._ineffective_flag_warnings(same) == []


def test_main_warns_about_a_changed_lens_sigma_v_flag(monkeypatch, capsys):
    class _Stop(Exception):
        pass

    def stop(_args):
        raise _Stop

    monkeypatch.setattr("sys.argv", ["run_pipeline.py", "--lens-sigma-v-max-kms", "300"])
    monkeypatch.setattr(run_pipeline, "_resolve_population_payload_files", stop)
    with pytest.raises(_Stop):
        run_pipeline.main()
    out = capsys.readouterr().out
    assert "--lens-sigma-v-max-kms 300 has no effect" in out
    assert "--lens-sigma-v-min-kms" not in out


def test_help_says_the_flags_have_no_effect(capsys):
    with pytest.raises(SystemExit):
        run_pipeline.parse_args(["--help"])
    assert capsys.readouterr().out.count("No effect") == 2

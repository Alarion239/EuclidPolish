"""The command line of ``scripts/train_ensemble.py``: every flag and what it parses to."""

from __future__ import annotations

import json

import pytest

from euclid_polish.training.settings import setting_default
from tests.golden.added import without_added
from tests.golden.make_train_ensemble_cli_golden import COMMAND_LINES, REFERENCE, describe
from tests.golden.old_defaults import OLD_DEFAULTS
from tests.golden.retired import without_retired

#: Flags whose help names the two networks, and those that the reference predates: ``(action, default, choices)``.
OTHER_FLAGS = {
    "loss": ("_StoreAction", "l1", ["l1", "l2"]),
    "asinh_knees": ("_StoreAction", "", None),
    "output_knee": ("_StoreAction", None, None),
    "learn_output_knee": ("_StoreTrueAction", False, None),
    "loss_floor": ("_StoreAction", None, None),
    "scored_knees": ("_StoreAction", None, ["one_below_floor"]),
    "isotropy_penalty": ("_StoreAction", 0.0, None),
    "real_equivariance": ("_StoreAction", 0.0, None),
    "member_spec": ("_StoreAction", "", None),
    "plateau_lr_enabled": ("_StoreAction", 0, None),
    "checkpoint_metric": ("_StoreAction", "full_loss", ["full_loss", "psnr"]),
}
#: Flags that the program has gained: ``(action, default, choices)``.
NEW_FLAGS = {
    "psf_dir": ("_StoreAction", None, None),
    "real_equivariance_every": ("_StoreAction", None, None),
    "real_equivariance_target": ("_StoreAction", None, ["turned", "teacher"]),
    "real_equivariance_artefacts": ("_StoreAction", None, ["pasted"]),
    "real_grid": ("_StoreAction", 0.0, None),
    "optimizer": ("_StoreAction", None, ["muon"]),
    "lr_pixels": ("_StoreAction", "sum", ["sum", "center"]),
    "source_noise": ("_StoreAction", "photon", ["photon", "mer_rms", "smooth_light"]),
    "defect_rates": ("_StoreAction", "nominal", ["nominal", "measured"]),
    "psf_warp_center": ("_StoreAction", "free", ["free", "core"]),
    "psf_negative_pixels": ("_StoreAction", "clip", ["clip", "keep"]),
    "psf_wings": ("_StoreAction", "as_measured", ["as_measured", "halo_matched"]),
}


#: What the help says about the changed defaults, then and now.
HELP = {"psf_warp_alpha_max": ("Default 20, matching polish-pub.", "Default 5; the original POLISH took 20."),
        "saturation_mask_prob": ("Default 0.2;", "Default 0.5;")}


def _with_todays_defaults(reference: dict) -> dict:
    """The reference with today's default of a flag, also where a command line does not name the flag."""
    for name, old in OLD_DEFAULTS.items():
        flag, = (flag for flag in reference["flags"] if flag["name"] == name)
        assert flag["default"] == old
        flag["default"] = setting_default(name)
        then, now = HELP[name]
        assert then in flag["help"]
        flag["help"] = flag["help"].replace(then, now)
        for line, values in reference["parsed"].items():
            if name in values and flag["flags"][0] not in line:
                assert values[name] == old
                values[name] = setting_default(name)
    return reference


@pytest.fixture(scope="module")
def both() -> tuple[dict, dict]:
    return describe(), _with_todays_defaults(json.loads(REFERENCE.read_text(encoding="utf-8")))


def test_the_flags_and_their_help_are_unchanged(both: tuple[dict, dict]) -> None:
    """The flags that the reference does not hold are checked below."""
    now, reference = ({flag["name"]: flag for flag in side["flags"]} for side in both)
    assert [name for name in now if name in reference] == list(reference)
    assert {name: now[name] for name in reference} == reference
    assert now.keys() - reference.keys() == OTHER_FLAGS.keys() | NEW_FLAGS.keys()


@pytest.mark.parametrize(("name", "expected"), (OTHER_FLAGS | NEW_FLAGS).items())
def test_a_flag_keeps_its_type_and_default(name: str, expected: tuple, both: tuple[dict, dict]) -> None:
    flag, = (flag for flag in both[0]["flags"] if flag["name"] == name)
    assert (flag["action"], flag["default"], flag["choices"]) == expected


@pytest.mark.parametrize("line", COMMAND_LINES)
def test_a_command_line_parses_as_before(line: str, both: tuple[dict, dict]) -> None:
    now, reference = both
    parsed = without_added(now["parsed"][line])
    assert parsed.pop("psf_dir", None) is None
    assert parsed.pop("real_equivariance_every", None) is None
    assert parsed.pop("real_equivariance_target", None) is None
    assert parsed.pop("real_equivariance_artefacts", None) is None
    assert parsed == without_retired(reference["parsed"][line])

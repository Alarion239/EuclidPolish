"""The defaults that the references were recorded with and that a new network no longer has.

The recorded runs name neither setting, so their cases do: a reference tells whether the code still does the
same with the same settings, and no default moves it. ``new_defaults.json`` holds what a run that names neither
does today.
"""

from __future__ import annotations

OLD_DEFAULTS = {"psf_warp_alpha_max": 20.0, "saturation_mask_prob": 0.2}


def with_old_flags(argv: list[str]) -> list[str]:
    """``argv`` of ``scripts/train_ensemble.py`` with a flag for each of these settings that it does not name."""
    flags = {"--" + name.replace("_", "-"): f"{value:g}" for name, value in OLD_DEFAULTS.items()}
    return [*argv, *(word for flag, value in flags.items() if flag not in argv for word in (flag, value))]


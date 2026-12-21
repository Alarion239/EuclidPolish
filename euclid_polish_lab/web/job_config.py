"""Universal job configuration shared across the web UI.

The settings that several steps share (VIS cutout size, scene counts, HR
image size, learning rate). They are edited in System › Config
(``/system/config``), stored in ``~/.euclid_polish/job_config.json`` and
added to the form of a step when it is submitted.

Kept separate from :mod:`euclid_polish_lab.web.fasrc_config` (SSH + sbatch +
remote paths) — this file is purely the *scientific* per-job parameters a
user tweaks between runs.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

from euclid_polish.forward.recipes import TRAIN_SATURATION_MASK_PROB_MAX
from euclid_polish.io.checksums import json_sha256
from euclid_polish.io.tolerant import as_flag
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.training.settings import FACTS, Recorded, setting_default, setting_limits, setting_type
from euclid_polish_lab.io.settings_file import read_settings, write_settings
from euclid_polish_lab.training.setting_text import read_setting

CONFIG_DIR = os.path.expanduser("~/.euclid_polish")
CONFIG_PATH = os.path.join(CONFIG_DIR, "job_config.json")


def _ensure_odd(n: int) -> int:
    """VIS cutout side must be odd (so the stamp has a true center pixel)."""
    return n if n % 2 == 1 else n + 1


@dataclass
class JobConfig:
    # VIS cutout side in 0.10″/pix pixels. Shared by the Euclid cutout
    # download and the ePSF extraction (so they always match). Must be odd.
    vis_pixels:    int = 511
    # (stars_per_psf / min_stars_per_psf are PSF-extraction-specific and live
    #  on the Synthetic › PSF extract step card, not here.)
    # Synthetic scene counts for generation (Synthetic › Records).
    n_train:       int = 6400
    n_valid:       int = 100
    # Held-out test scenes — the eval set (train/save-best never touch it).
    n_test:        int = 100
    # HR scene side in 0.05″/pix pixels — feeds synthetic generation.
    # Kept a multiple of 6 (the NISP rebin factor).
    hr_image_size: int = 510
    # Generated TNG-galaxy density. The activated Q1 continuous
    # bright/main/flat count law owns the exact value.
    galaxy_density_arcmin2: float = SkySimulatorConfig.galaxy_density_arcmin2
    # The learning rate of a training: warmup, then cosine decay, and a guard
    # that lowers it when the validation metric stalls. plateau_lr_enabled is
    # 0 or 1, because the form sends a number.
    lr_peak:              float = setting_default("lr_peak")
    lr_final:             float = setting_default("lr_final")
    lr_warmup_steps:      int   = setting_default("lr_warmup_steps")
    # PSF-distribution augmentation shared by synthetic generation and live
    # training. Generated train/validate/test dirty exposures receive seeded,
    # reproducible draws; clean/HR targets are never deformed. In clean-only
    # on-the-fly training, train instead draws a fresh warp on every visit.
    psf_warp_prob:        float = setting_default("psf_warp_prob")
    psf_warp_alpha_max:   float = setting_default("psf_warp_alpha_max")
    psf_warp_sigma:       float = setting_default("psf_warp_sigma")
    saturation_mask_prob: float = setting_default("saturation_mask_prob")
    plateau_lr_enabled:   int   = int(setting_default("plateau_lr_enabled"))
    plateau_lr_factor:    float = setting_default("plateau_lr_factor")
    plateau_lr_patience:  int   = setting_default("plateau_lr_patience")
    plateau_lr_min_delta: float = setting_default("plateau_lr_min_delta")
    plateau_lr_cooldown:  int   = setting_default("plateau_lr_cooldown")
    plateau_lr_min_lr:    float = setting_default("plateau_lr_min_lr")
    plateau_lr_metric:    str   = setting_default("plateau_lr_metric")
    # Star field surface density; the activated calibration owns magnitudes.
    star_density_arcmin2: float = SkySimulatorConfig.star_density_arcmin2
    # Strong lenses: surface density + velocity-dispersion range (σ_v² sets the
    # Einstein radius θ_E via the SIS law).
    lens_density_arcmin2: float = SkySimulatorConfig.lens_density_arcmin2
    lens_sigma_v_min_kms: float = SkySimulatorConfig.lens_sigma_v_min_kms
    lens_sigma_v_max_kms: float = SkySimulatorConfig.lens_sigma_v_max_kms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: Which JobConfig field feeds which param of which FASRC step, as step id →
#: {param name: field}. The submit route puts them into the form, so the step
#: cards do not show them.
FASRC_STEP_PARAMS: dict[str, dict[str, str]] = {
    "download_euclid_cutouts": {"vis_pixels": "vis_pixels"},
    "extract_euclid_psf":      {"vis_pixels": "vis_pixels"},
    "synthetic_generate":      {"n_train": "n_train",
                                "n_valid": "n_valid",
                                "n_test": "n_test",
                                "image_size": "hr_image_size",
                                "galaxy_density_arcmin2": "galaxy_density_arcmin2",
                                "star_density_arcmin2": "star_density_arcmin2",
                                "lens_density_arcmin2": "lens_density_arcmin2",
                                "lens_sigma_v_min_kms": "lens_sigma_v_min_kms",
                                "lens_sigma_v_max_kms": "lens_sigma_v_max_kms",
                                "psf_warp_prob": "psf_warp_prob",
                                "psf_warp_alpha_max": "psf_warp_alpha_max",
                                "psf_warp_sigma": "psf_warp_sigma",
                                "saturation_mask_prob": "saturation_mask_prob"},
    "ensemble_train":          {field.name: field.name for field in fields(JobConfig)
                                if field.name in FACTS},
}


def used_by() -> dict[str, list[str]]:
    """JobConfig field → the FASRC step ids its value is injected into
    (the inverse of :data:`FASRC_STEP_PARAMS`, in step order). A field that
    no step reads is absent."""
    out: dict[str, list[str]] = {}
    for step_id, mapping in FASRC_STEP_PARAMS.items():
        for attr in mapping.values():
            steps = out.setdefault(attr, [])
            if step_id not in steps:
                steps.append(step_id)
    return out


def fasrc_params_for(step_id: str) -> dict[str, str]:
    """All job-config-derived params to inject into a FASRC step's form.

    Includes the direct ``FASRC_STEP_PARAMS`` mappings plus any *computed*
    params (currently the locked ePSF output size).
    """
    cfg = load()
    out = {param: str(getattr(cfg, attr))
           for param, attr in FASRC_STEP_PARAMS.get(step_id, {}).items()}
    if step_id == "extract_euclid_psf":
        # Output ePSF side (oversampled px) is locked to 2·(VIS cutout) + 1 —
        # the photutils convention ``cutout_size × oversampling + 1`` (with
        # oversampling = 2). The ``+1`` keeps it odd so the kernel has a true
        # center sample.
        out["output_size"] = str(2 * int(cfg.vis_pixels) + 1)
    return out


#: Steps whose form may hold its own value of a /config knob, for one run:
#: /config only fills what the form left out. Every other step always
#: inherits /config.
FORM_WINS_STEPS = frozenset({"ensemble_train"})


def _left_to_the_model(step_id: str, form: Mapping[str, Any], param_name: str) -> bool:
    """Whether a continued model takes this /config param from its own
    ``origin.json``: a setting of its whole run (the learning rate and the
    plateau guard), unless the form gives it."""
    return (step_id == "ensemble_train" and form.get("mode") == "continue"
            and param_name in FACTS and FACTS[param_name].recorded is Recorded.RUN_WIDE)


def with_fasrc_params(step_id: str, form: Mapping[str, Any]) -> dict[str, Any]:
    """``form`` with the step's /config params merged in, exactly as the
    submit route hands a job off (and so as the job ledger records it):
    :func:`fasrc_params_for` overrides the form, except on
    :data:`FORM_WINS_STEPS`, where a submitted value is kept and a continued
    model keeps the settings of its own run that the form leaves out."""
    out = dict(form)
    for param_name, value in fasrc_params_for(step_id).items():
        if _left_to_the_model(step_id, form, param_name):
            continue
        if step_id in FORM_WINS_STEPS:
            out.setdefault(param_name, value)
        else:
            out[param_name] = value
    return out


def _field_type(name: str) -> type | None:
    """The declared type of a :class:`JobConfig` field (its default's type)."""
    for field in fields(JobConfig):
        if field.name == name:
            return type(field.default)
    return None


def defaults() -> dict[str, Any]:
    """Every field's default (what a reset writes back)."""
    return JobConfig().to_dict()


def field_types() -> dict[str, str]:
    """Every field's declared type name (``int`` / ``float`` / ``str``)."""
    return {f.name: type(f.default).__name__ for f in fields(JobConfig)}


def limits() -> dict[str, dict[str, Any]]:
    """The range and the choices of the fields that are training settings (:func:`setting_limits`)."""
    return {name: limit for name, limit in setting_limits().items() if _field_type(name) is not None}


def coerce_field(name: str, raw: Any) -> Any:
    """``raw`` (a form string or a JSON value) as field ``name``'s declared
    type, or ``None`` when it is not a field or does not convert to a finite
    number.

    ``str`` fields are kept verbatim; ``int`` fields accept whole numbers
    (``"5"``, ``"5.0"``) and flag words / bools as 0/1 (``plateau_lr_enabled``);
    ``float`` fields accept numbers.
    """
    kind = _field_type(name)
    if kind is None or raw is None:
        return None
    if kind is str:
        return str(raw)
    if kind is bool:
        return as_flag(raw)
    if isinstance(raw, bool):
        return kind(raw)
    try:
        number = float(str(raw).strip())
    except ValueError:
        flag = as_flag(raw) if kind is int else None
        return None if flag is None else int(flag)
    if not math.isfinite(number):
        return None
    if kind is float:
        return number
    return int(number) if number.is_integer() else None


def load() -> JobConfig:
    """Read the persisted config, defaulting any missing key.

    Values are coerced to each field's declared type (a flag saved as a JSON
    ``true`` loads as ``1``); an unconvertible value keeps the default. A
    damaged file raises a :class:`~euclid_polish.io.damaged.DamagedFileError`.
    """
    cfg = JobConfig()
    for k, v in read_settings(CONFIG_PATH).items():
        value = coerce_field(k, v)
        if value is not None:
            setattr(cfg, k, value)
    cfg.vis_pixels = _ensure_odd(int(cfg.vis_pixels))
    cfg.saturation_mask_prob = min(
        max(float(cfg.saturation_mask_prob), 0.0),
        TRAIN_SATURATION_MASK_PROB_MAX,
    )
    return cfg


def save(cfg: JobConfig) -> None:
    cfg.vis_pixels = _ensure_odd(int(cfg.vis_pixels))
    cfg.saturation_mask_prob = min(
        max(float(cfg.saturation_mask_prob), 0.0),
        TRAIN_SATURATION_MASK_PROB_MAX,
    )
    write_settings(CONFIG_PATH, cfg.to_dict())


def version_of(values: dict[str, Any]) -> str:
    """Stable content hash of an effective config dict (``/api/config``'s
    ``version``): two loads of the same persisted values hash the same."""
    return json_sha256(values)[:16]


def update(patch: dict[str, Any]) -> JobConfig:
    """Merge ``patch`` into the on-disk config and return the new state.

    Values are coerced to each field's declared type (:func:`coerce_field`).
    Blank values and names that are no field are ignored, so a partial form
    never wipes a value. VIS cutout is forced odd. A value that cannot be read
    raises a ``ValueError``, that of a training setting in the words of the
    training recipe, and nothing is saved.
    """
    cfg = load()
    for k, v in patch.items():
        kind = _field_type(k)
        if kind is None or v is None or v == "":
            continue
        value = coerce_field(k, v)
        if k in FACTS:
            typed = as_flag(v) if setting_type(k) is bool else value
            read_setting(k, v if typed is None else typed)
        elif value is None:
            raise ValueError(f"{k} must be a {'whole ' if kind is int else ''}number, got {v!r}")
        setattr(cfg, k, value)
    save(cfg)
    return cfg

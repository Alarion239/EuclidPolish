"""Versioned calibration artifacts for galaxy density and stellar priors."""

from __future__ import annotations

from typing import Any

from euclid_polish.population.active_calibration import (
    active_star,  # noqa: F401 - forward_model_steps_figure.py of the user imports it from here
    active_star_path,
    is_current_star_calibration,
    read_calibration,
)
from euclid_polish.population.archive import write_artifact
from euclid_polish.population.calibration.artifacts import active_joint_galaxy_path, star_candidate_path
from euclid_polish.population.calibration.galaxy_candidate import joint_galaxy_candidate
from euclid_polish.web import job_config


def joint_galaxy_state() -> dict[str, Any]:
    candidate = joint_galaxy_candidate()
    active = read_calibration(active_joint_galaxy_path())
    return {
        "candidate": candidate,
        "active": active,
        "is_active": bool(
            candidate and active and candidate.get("valid")
            and candidate.get("fingerprint") == active.get("fingerprint")
        ),
    }


def joint_galaxy_payload_summary(
    payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The candidate/active payload without the packed forest arrays.

    Everything the dashboard renders (laws, plots, provenance, colour-model
    metadata) survives; only the encoded row table and trees are dropped —
    they are megabytes of base64 the browser never uses.
    """
    if not payload:
        return payload
    slim = dict(payload)
    model = payload.get("color_sfr_model")
    if isinstance(model, dict):
        slim["color_sfr_model"] = {
            key: value for key, value in model.items()
            if key not in ("rows", "trees")
        }
    return slim


def joint_galaxy_state_summary() -> dict[str, Any]:
    """``joint_galaxy_state`` with browser-sized payloads."""
    state = joint_galaxy_state()
    return {
        **state,
        "candidate": joint_galaxy_payload_summary(state.get("candidate")),
        "active": joint_galaxy_payload_summary(state.get("active")),
    }


def activate_joint_galaxy_candidate() -> dict[str, Any]:
    """Atomically activate the Euclid-only joint draw model."""
    candidate = joint_galaxy_candidate()
    if not candidate or not candidate.get("valid"):
        raise ValueError("No structurally valid joint galaxy fit is available")
    payload = {**candidate, "active": True}
    write_artifact(active_joint_galaxy_path(), payload)
    job_config.update({
        "galaxy_density_arcmin2": float(
            payload["generation"]["surface_density_arcmin2"]
        )
    })
    return payload


def star_state() -> dict[str, Any]:
    candidate = read_calibration(star_candidate_path())
    active = read_calibration(active_star_path())
    candidate_current = is_current_star_calibration(candidate)
    active_current = is_current_star_calibration(active)
    if candidate and not candidate_current:
        candidate = {
            **candidate,
            "valid": False,
            "warnings": list(candidate.get("warnings") or []) + [
                "refit required: stellar counts must come from Q1 "
                "PHZ_STAR_PROB and colours from Euclid point sources alone"
            ],
        }
    is_active = False
    if (candidate is not None and active is not None
            and candidate_current and active_current):
        is_active = bool(
            candidate.get("valid")
            and candidate.get("fingerprint") == active.get("fingerprint")
        )
    return {
        "candidate": candidate,
        "active": active if active_current else None,
        "is_active": is_active,
    }


def activate_star_candidate() -> dict[str, Any]:
    candidate = read_calibration(star_candidate_path())
    if (candidate is None or not is_current_star_calibration(candidate)
            or not candidate.get("valid")):
        raise ValueError("No valid fitted stellar population is available")
    payload = {**candidate, "active": True}
    write_artifact(active_star_path(), payload)
    return payload


def write_star_candidate(payload: dict[str, Any]) -> None:
    write_artifact(star_candidate_path(), payload)

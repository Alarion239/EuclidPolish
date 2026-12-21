"""The corner plot of the galaxies as the console stores and serves it."""

from __future__ import annotations

from typing import Any


def split_joint_pairs(
    corner: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate the explorer grids from the page-sized corner payload."""
    slim = {
        key: value for key, value in corner.items()
        if key not in ("pairs", "explorer_contour_mass_fractions")
    }
    sidecar = {
        "available": bool(corner.get("available")) and "pairs" in corner,
        "detail": corner.get("detail"),
        "variables": corner.get("variables", []),
        "diagonal": corner.get("diagonal", []),
        "pairs": corner.get("pairs", []),
        "contour_mass_fractions": corner.get(
            "explorer_contour_mass_fractions", [],
        ),
        "q1_rows": corner.get("q1_rows"),
        "model_draws": corner.get("model_draws"),
        "model_noise": corner.get("model_noise"),
        "vis_range": corner.get("vis_range"),
    }
    return slim, sidecar


def _transposed(layer: dict[str, Any]) -> dict[str, Any]:
    return {
        "rows": layer["rows"],
        "density": [
            list(column) for column in zip(*layer["density"], strict=True)
        ],
        "contours": [
            {
                "mass_fraction": contour["mass_fraction"],
                "paths": [
                    {"x": path["y"], "y": path["x"]}
                    for path in contour["paths"]
                ],
            }
            for contour in layer["contours"]
        ],
    }


def orient_joint_pair(
    sidecar: dict[str, Any], x_key: str, y_key: str,
) -> dict[str, Any]:
    """One explorer view with ``x_key`` on x and ``y_key`` on y.

    Pairs are stored once (lower variable index on x); the reverse view is
    the transpose. Choosing the same variable twice returns its 1-D
    distributions. Unknown keys raise ``ValueError``.
    """
    if not sidecar.get("available"):
        return {
            "available": False,
            "detail": sidecar.get("detail")
            or "Rebuild cached plots to draw the joint distributions.",
        }
    variables = sidecar["variables"]
    keys = [variable["key"] for variable in variables]
    if x_key not in keys or y_key not in keys:
        raise ValueError(
            f"unknown variable; choose from {', '.join(keys)}"
        )
    x_index, y_index = keys.index(x_key), keys.index(y_key)
    view = {
        "available": True,
        "x": variables[x_index],
        "y": variables[y_index],
        "contour_mass_fractions": sidecar["contour_mass_fractions"],
        "q1_rows": sidecar["q1_rows"],
        "model_draws": sidecar["model_draws"],
        "model_noise": sidecar.get("model_noise"),
        "vis_range": sidecar["vis_range"],
    }
    if x_index == y_index:
        return {
            **view, "kind": "marginal",
            "diagonal": sidecar["diagonal"][x_index],
        }
    low, high = sorted((x_index, y_index))
    pair = next(
        (
            candidate for candidate in sidecar["pairs"]
            if candidate["x"] == keys[low] and candidate["y"] == keys[high]
        ),
        None,
    )
    if pair is None:
        raise ValueError(f"no stored pair for {keys[low]} × {keys[high]}")
    if x_index == low:
        return {
            **view, "kind": "joint",
            "x_edges": pair["x_edges"], "y_edges": pair["y_edges"],
            "q1": pair["q1"], "model": pair["model"],
        }
    return {
        **view, "kind": "joint",
        "x_edges": pair["y_edges"], "y_edges": pair["x_edges"],
        "q1": _transposed(pair["q1"]), "model": _transposed(pair["model"]),
    }

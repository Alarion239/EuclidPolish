"""COSMOS2025 galaxies whose F814W brightness maps to VIS through the fitted observation transfer.

The interactive menu draws from :class:`CosmosTngPrior`; scene generation uses the priors of
:mod:`euclid_polish.sky.generation.cosmos_tng_prior`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.tolerant import read_json
from euclid_polish.photometry import ab_mag_to_electrons
from euclid_polish.settings import get_settings
from euclid_polish.sky.generation.cosmos_tng_prior import (
    CosmosTngDraw,
    GalaxyPrior,
    conditional_mass_quantiles,
    conditional_ssfr_quantiles,
)
from euclid_polish.sky.generation.priors.conditional_color_sfr import QUENCHED_BELOW_LOGSSFR


@dataclass(frozen=True)
class F814WToVisTransfer:
    offset_mag: float = 0.0
    magnitude_slope: float = 1.0
    scatter_mag: float = 0.0
    source: str = "embedded_fit"
    fingerprint: str = ""

    def sample_vis_mag(
        self, mag_hst_f814w: float, rng: np.random.Generator,
    ) -> float:
        pivot = 24.0
        mean = (
            pivot
            + self.magnitude_slope * (float(mag_hst_f814w) - pivot)
            + self.offset_mag
        )
        return float(mean + rng.normal(0.0, self.scatter_mag))


def _transfer_fingerprint(payload: dict, fit: dict) -> str:
    """Stable identity for coefficients plus the Euclid cone selection."""
    inputs = payload.get("inputs") or {}
    identity = {
        "version": 3,
        "fit_kind": "fixed_normalization",
        "fit": {
            key: fit.get(key)
            for key in (
                "vis_minus_f814w_mag", "magnitude_slope", "scatter_mag",
                "completeness_m50", "completeness_width_mag",
                "poisson_deviance", "dof",
            )
        },
        "euclid_cones": inputs.get("euclid_cones"),
        "euclid_cone_count": inputs.get("euclid_cone_count"),
        "euclid_area_arcmin2": inputs.get("euclid_area_arcmin2"),
        "classification_weighting": inputs.get("classification_weighting"),
    }
    encoded = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def brightness_transfer_payload(path: str | Path) -> dict | None:
    """Return the fixed-normalization transfer candidate and quality flags."""
    payload = read_json(path)
    if payload is None:
        return None
    fit = payload.get("fit") or {}
    try:
        coefficients = {
            "offset_mag": float(fit["vis_minus_f814w_mag"]),
            "magnitude_slope": float(fit["magnitude_slope"]),
            "scatter_mag": max(0.0, float(fit["scatter_mag"])),
        }
    except (KeyError, TypeError, ValueError):
        return None
    warnings: list[str] = []
    if coefficients["scatter_mag"] >= 0.999:
        warnings.append("scatter reached the observation-fit upper bound")
    dof = max(1, int(fit.get("dof", 1)))
    reduced_deviance = float(fit.get("poisson_deviance", 0.0)) / dof
    if reduced_deviance > 5.0:
        warnings.append("fixed-normalization fit has high Poisson deviance")
    fingerprint = _transfer_fingerprint(payload, fit)
    return {
        "version": 3,
        "kind": "fixed_normalization",
        "valid": not warnings,
        "fingerprint": fingerprint,
        "coefficients": coefficients,
        "fit_quality": {
            "poisson_deviance": float(fit.get("poisson_deviance", 0.0)),
            "dof": dof,
            "reduced_poisson_deviance": reduced_deviance,
            "warnings": warnings,
            "valid": not warnings,
        },
        "observation_model": {
            "completeness_m50": float(fit.get("completeness_m50", 0.0)),
            "completeness_width_mag": float(
                fit.get("completeness_width_mag", 0.0)
            ),
        },
        "inputs": {
            key: (payload.get("inputs") or {}).get(key)
            for key in (
                "euclid_cone_count", "euclid_area_arcmin2", "euclid_cones",
                "classification_weighting",
            )
        },
        "source_fit": str(Path(path)),
    }


def load_brightness_transfer(path: str | Path) -> F814WToVisTransfer:
    """Read the preferred fitted F814W→VIS transfer from an analysis artifact.

    The returned object is self-contained so callers submitting work to a
    different machine can serialize its coefficients instead of relying on
    the artifact being present at the same path remotely.
    """
    transfer = brightness_transfer_payload(path)
    if transfer is None:
        raise ValueError(
            f"missing or malformed fitted F814W→VIS transfer: {path}"
        )
    coefficients = transfer["coefficients"]
    try:
        return F814WToVisTransfer(
            offset_mag=float(coefficients["offset_mag"]),
            magnitude_slope=float(coefficients["magnitude_slope"]),
            scatter_mag=float(coefficients["scatter_mag"]),
            source=(
                "fixed_normalization_fit:"
                f"{transfer['fingerprint']}:{Path(path)}"
            ),
            fingerprint=str(transfer["fingerprint"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid fitted F814W→VIS transfer: {path}") from exc


#: :attr:`GalaxyPrior.morphology_mode` of a population whose galaxies may take any TNG donor of their size.


class CosmosTngPrior(GalaxyPrior):
    """Memory-resident COSMOS physical/brightness sampler.

    Without ``photometric_transfer``, the F814W→VIS transfer is read from ``photometric_fit_path``, by
    default the data path ``joint_galaxy_population_fit_path`` of the settings when the prior is made.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        photometric_fit_path: str | Path | None = None,
        photometric_transfer: F814WToVisTransfer | None = None,
        mag_min: float | None = None,
        mag_max: float | None = None,
    ):
        if photometric_fit_path is None:
            photometric_fit_path = get_settings().path("joint_galaxy_population_fit_path")
        self.path = str(path)
        with np.load(self.path, allow_pickle=False) as data:
            keys = set(data.files)
            required = {
                "catalog_id", "mag_hst_f814w", "z_phot",
                "logmass_lephare", "logssfr_lephare",
                "re_combined_arcsec", "generator_ready",
            }
            missing = sorted(required - keys)
            if missing:
                raise ValueError(
                    f"{self.path} is missing current schema fields: {missing}"
                )
            catalog_id = np.asarray(data["catalog_id"])
            f814w = np.asarray(data["mag_hst_f814w"])
            z = np.asarray(data["z_phot"])
            mass = np.asarray(data["logmass_lephare"])
            logssfr = np.asarray(data["logssfr_lephare"])
            re = np.asarray(data["re_combined_arcsec"])
            generator_ready = np.asarray(data["generator_ready"], dtype=bool)

        valid = (
            np.isfinite(f814w)
            & np.isfinite(z) & (z > 0.01) & (z < 6.0)
            & np.isfinite(mass) & (mass > 4.0) & (mass < 13.0)
            & np.isfinite(logssfr)
            & generator_ready
            & np.isfinite(re) & (re > 0.01) & (re < 20.0)
        )
        if mag_min is not None:
            valid &= f814w >= float(mag_min)
        if mag_max is not None:
            valid &= f814w < float(mag_max)
        if not np.any(valid):
            raise ValueError(f"No usable COSMOS physical rows in {self.path}")
        self.catalog_id = catalog_id[valid].astype(str)
        self.f814w = f814w[valid].astype(np.float32)
        self.z = z[valid].astype(np.float32)
        self.mass = mass[valid].astype(np.float32)
        self.logssfr = logssfr[valid].astype(np.float32)
        self.re = re[valid].astype(np.float32)
        if not len(self.re):
            raise ValueError(f"COSMOS prior lacks valid generator-ready sizes: {self.path}")
        self.brightness_transfer = (
            photometric_transfer
            if photometric_transfer is not None
            else load_brightness_transfer(photometric_fit_path)
        )
        self.activity_class = np.where(
            self.logssfr < QUENCHED_BELOW_LOGSSFR,
            "quenched", "star_forming",
        )
        self.mass_quantile = conditional_mass_quantiles(
            self.mass, self.activity_class,
        )
        self.ssfr_quantile = conditional_ssfr_quantiles(
            self.logssfr, self.activity_class,
        )

    def __len__(self) -> int:
        return len(self.f814w)

    def sample(
        self,
        rng: np.random.Generator,
        *,
        eligible_indices: np.ndarray | None = None,
    ) -> CosmosTngDraw:
        if eligible_indices is None:
            i = int(rng.integers(0, len(self)))
        else:
            eligible = np.asarray(eligible_indices, dtype=np.int64)
            if eligible.ndim != 1 or not eligible.size:
                raise ValueError("COSMOS eligible-index pool is empty")
            i = int(eligible[int(rng.integers(0, eligible.size))])
            if i < 0 or i >= len(self):
                raise ValueError("COSMOS eligible-index pool is out of bounds")
        re = float(self.re[i])
        mag_hst_f814w = float(self.f814w[i])
        target_vis_mag = self.brightness_transfer.sample_vis_mag(
            mag_hst_f814w, rng
        )
        return CosmosTngDraw(
            catalog_id=str(self.catalog_id[i]),
            mag_hst_f814w=mag_hst_f814w,
            target_vis_mag=target_vis_mag,
            target_vis_flux_e=float(ab_mag_to_electrons(
                target_vis_mag, Config.get_band("VIS")
            )),
            z=float(self.z[i]),
            logmass=float(self.mass[i]),
            re_arcsec=re,
            imputed_size=False,
            brightness_transfer=self.brightness_transfer.source,
            mass_quantile=float(self.mass_quantile[i]),
            ssfr_quantile=float(self.ssfr_quantile[i]),
            activity_class=str(self.activity_class[i]),
            logssfr=float(self.logssfr[i]),
        )

    def proxy_logmass(self, quantile: float, activity_class: str) -> float:
        """Map a donor rank onto the corresponding COSMOS conditional mass."""
        values = self.mass[self.activity_class == str(activity_class)]
        if not values.size:
            raise ValueError(
                f"COSMOS prior has no {activity_class!r} morphology population"
            )
        return float(np.quantile(values.astype(np.float64), float(quantile)))

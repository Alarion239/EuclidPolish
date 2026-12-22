"""Which TNG galaxy lends its shape to a drawn galaxy.

A donor may only be shrunk: at least one of its views must be as large as the drawn galaxy. Among those,
:class:`TNGDonors` picks by the drawn star-formation rate, by the drawn mass and activity, or at random, and
makes every further pick of the same donor less likely.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from euclid_polish.io.holdout import EVERY, TNG_GALAXY, in_part
from euclid_polish.sky.generation.cosmos_tng_prior import (
    MORPHOLOGY_BALANCE_POWER,
    conditional_mass_quantiles,
    conditional_ssfr_quantiles,
    cross_validated_mass_bandwidth,
    rank_transport_weights,
)
from euclid_polish.sky.generation.priors.conditional_color_sfr import QUENCHED_BELOW_LOGSSFR
from euclid_polish.tng import TNGAtlas, TNGGalaxy
from euclid_polish.tng.atlas import canonical_id

_NAN = float("nan")


class NoRenderableTNGDonorError(ValueError):
    """No donor is large enough for a drawn galaxy."""


class UnusableStampError(ValueError):
    """The light of a rendered donor cannot be scaled to the drawn flux or colors."""


@dataclass(frozen=True)
class DonorProperties:
    """Mass and star formation of every galaxy of an atlas, and its ranks among the others.

    The arrays follow the order of the atlas. Masses are log10 of solar masses, rates solar masses per year,
    specific rates log10 per year. The mass and sSFR quantiles are ranks within the activity class; the SFR
    rank is among all galaxies, and those without star formation share the lowest one. The bandwidths are
    kernel widths in units of these ranks.
    """

    log_mass: np.ndarray
    sfr: np.ndarray
    log_ssfr: np.ndarray
    zero_sfr: np.ndarray
    activity_class: np.ndarray
    mass_quantile: np.ndarray
    ssfr_quantile: np.ndarray
    sfr_rank: np.ndarray
    sfr_bandwidth: float
    mass_bandwidth: dict[str, float]
    ssfr_bandwidth: dict[str, float]

    @classmethod
    def of(cls, atlas: TNGAtlas, *, strict: bool = False) -> DonorProperties | None:
        """Rank the galaxies of ``atlas``.

        Returns None if a galaxy lacks its mass or its rate. With ``strict`` that is a ValueError, and so is
        a negative rate.
        """
        rows = [atlas.properties.get(galaxy.subhalo_id) for galaxy in atlas.galaxies]
        log_mass = np.asarray([_NAN if row is None else row.log_stellar_mass for row in rows], np.float64)
        sfr = np.asarray([_NAN if row is None else row.sfr_msun_yr for row in rows], np.float64)
        complete = bool(np.isfinite(log_mass).all() and np.isfinite(sfr).all())
        if strict and (not atlas.properties or not complete or np.any(sfr < 0.0)):
            raise ValueError(
                "strict population generation requires finite mass_stars "
                "and non-negative SFR properties for every TNG galaxy"
            )
        if not rows or not complete:
            return None
        log_ssfr = np.asarray([_NAN if row is None else row.log_ssfr for row in rows], np.float64)
        zero_sfr = np.asarray([False if row is None else row.zero_sfr for row in rows], bool)
        activity = np.where(
            zero_sfr | (log_ssfr < QUENCHED_BELOW_LOGSSFR), "quenched", "star_forming")
        mass_quantile = conditional_mass_quantiles(log_mass, activity)
        ssfr_quantile = conditional_ssfr_quantiles(log_ssfr, activity, zero_sfr=zero_sfr)
        # The rate has the same meaning in TNG and in the Euclid catalog, so its rank ignores the class.
        with np.errstate(invalid="ignore"):
            log_sfr = np.log10(np.where(sfr > 0.0, sfr, np.nan))
        sfr_rank = conditional_ssfr_quantiles(
            log_sfr, np.full(sfr.shape, "all"), zero_sfr=zero_sfr | (sfr <= 0.0))
        members = {str(label): activity == label for label in np.unique(activity)}
        return cls(
            log_mass=log_mass, sfr=sfr, log_ssfr=log_ssfr, zero_sfr=zero_sfr, activity_class=activity,
            mass_quantile=mass_quantile, ssfr_quantile=ssfr_quantile, sfr_rank=sfr_rank,
            sfr_bandwidth=float(cross_validated_mass_bandwidth(sfr_rank)),
            mass_bandwidth={label: float(cross_validated_mass_bandwidth(mass_quantile[inside]))
                            for label, inside in members.items()},
            ssfr_bandwidth={label: float(cross_validated_mass_bandwidth(ssfr_quantile[inside]))
                            for label, inside in members.items()},
        )


@dataclass(frozen=True)
class DonorPick:
    """The donor of one drawn galaxy, and how it was picked. NaN marks what the way of picking does not use.

    Parameters
    ----------
    galaxy : TNGGalaxy
        The donor. The ``tng_*`` and ``native_tng_*`` fields are its properties.
    selection_probability, effective_donors : float
        Probability of this pick, and the effective number of donors it was picked from.
    use_count : int
        Picks of this donor since the balance was reset, this one included.
    target_mass_quantile, target_ssfr_quantile, target_sfr_rank : float
        The drawn ranks that the donor should match.
    mass_bandwidth, ssfr_bandwidth, sfr_bandwidth : float
        Width of the kernel in each rank.
    proxy_logmass : float
        Mass of the donor's rank on the mass scale of the population.
    """

    galaxy: TNGGalaxy
    activity_class: str
    tng_mass_quantile: float
    tng_ssfr_quantile: float
    native_tng_logmass: float
    native_tng_sfr: float
    native_tng_logssfr: float
    native_tng_zero_sfr: bool
    tng_sfr_rank: float
    selection_probability: float
    effective_donors: float
    use_count: int
    target_mass_quantile: float = _NAN
    target_ssfr_quantile: float = _NAN
    mass_bandwidth: float = _NAN
    ssfr_bandwidth: float = _NAN
    target_sfr_rank: float = _NAN
    sfr_bandwidth: float = _NAN
    proxy_logmass: float = _NAN


class TNGDonors:
    """Picks donors from an atlas and keeps count of them.

    Parameters
    ----------
    atlas : TNGAtlas
        The galaxies.
    pixel_scale : float
        Pixel scale of the scene in arcsec.
    strict : bool, optional
        Raise ValueError if a galaxy has no mass or no star-formation rate.

    Attributes
    ----------
    use_counts : ndarray of int
        Picks of every donor since :meth:`reset_balance`. A donor with ``n`` picks counts
        ``(1 + n)**-0.5`` as much in the next one. Besides the part that :meth:`reset_balance` sets, nothing
        else that is kept between galaxies changes what is drawn.
    """

    def __init__(self, atlas: TNGAtlas, pixel_scale: float, *, strict: bool = False) -> None:
        self.atlas = atlas
        self.use_counts = np.zeros(len(atlas), dtype=np.int64)
        self._pixel_scale = pixel_scale
        # Ranks are among all galaxies in every part, so that a rank means the same rate or mass everywhere.
        self._properties = DonorProperties.of(atlas, strict=strict)
        self._in_part = np.ones(len(atlas), dtype=bool)

    def reset_balance(self, part: str = EVERY) -> None:
        """Forget every pick, and draw from now on from one part of :mod:`euclid_polish.io.holdout`.

        Raises
        ------
        ValueError
            If the atlas has no galaxy in the part.
        """
        inside = np.asarray([in_part(TNG_GALAXY, canonical_id(galaxy.subhalo_id), part)
                               for galaxy in self.atlas.galaxies], dtype=bool)
        if len(self.atlas) and not inside.any():
            raise ValueError(f"none of the {len(self.atlas)} TNG galaxies belongs to the {part} part")
        self._in_part = inside
        self.use_counts.fill(0)

    def random_galaxy(self, rng: np.random.Generator) -> TNGGalaxy:
        """Any galaxy of the part, all with the same probability; neither size nor earlier picks count."""
        galaxies = np.flatnonzero(self._in_part)
        return self.atlas.galaxies[int(galaxies[int(rng.integers(0, galaxies.size))])]

    def eligible_indices(self, target_re_arcsec: float) -> np.ndarray:
        """Donors with a view that only has to shrink to ``target_re_arcsec``, in atlas order.

        Raises
        ------
        NoRenderableTNGDonorError
            If there is none.
        """
        atlas = self.atlas
        if not atlas or not np.isfinite(target_re_arcsec) or target_re_arcsec <= 0.0:
            raise ValueError("TNG shrink-only donor selection is unavailable")
        eligible = atlas.eligible_indices(target_re_arcsec, self._pixel_scale).astype(np.int64, copy=False)
        eligible = eligible[self._in_part[eligible]]
        if not eligible.size:
            maximum_arcsec = float(
                max(atlas.max_native_re_px(galaxy)
                    for galaxy, inside in zip(atlas, self._in_part, strict=True) if inside)
                * self._pixel_scale)
            raise NoRenderableTNGDonorError(
                f"no TNG donor can render R_e={target_re_arcsec:g} arcsec "
                f"without enlargement; atlas maximum is {maximum_arcsec:g} "
                "arcsec"
            )
        return eligible

    def pick_by_quantiles(self, rng: np.random.Generator, *, mass_quantile: float, ssfr_quantile: float,
                          activity_class: str, target_re_arcsec: float) -> DonorPick:
        """Pick a donor of the same activity class with similar ranks in mass and sSFR."""
        properties = self._properties_for("TNG morphology quantile transport requires mass and SFR")
        mass_quantile = _checked_rank(mass_quantile, "COSMOS morphology target mass quantile")
        ssfr_quantile = _checked_rank(ssfr_quantile, "COSMOS morphology target sSFR quantile")
        label = str(activity_class)
        candidates = np.intersect1d(
            np.flatnonzero(properties.activity_class == label),
            self.eligible_indices(target_re_arcsec),
            assume_unique=True,
        )
        if not candidates.size:
            raise NoRenderableTNGDonorError(
                f"TNG atlas has no shrink-only {label!r} morphology donor "
                f"for R_e={target_re_arcsec:g} arcsec"
            )
        weights = rank_transport_weights(
            (properties.mass_quantile[candidates], properties.ssfr_quantile[candidates]),
            (mass_quantile, ssfr_quantile),
            bandwidths=(properties.mass_bandwidth[label], properties.ssfr_bandwidth[label]),
            balance_weights=self._balance(candidates),
        )
        mass_bandwidth, ssfr_bandwidth = weights.bandwidths
        return self._pick(
            rng, properties, candidates, weights.probabilities, weights.effective_donors,
            target_mass_quantile=mass_quantile, target_ssfr_quantile=ssfr_quantile,
            mass_bandwidth=mass_bandwidth, ssfr_bandwidth=ssfr_bandwidth)

    def pick_any(self, rng: np.random.Generator, *, target_re_arcsec: float) -> DonorPick:
        """Pick a donor whatever its properties."""
        properties = self._properties_for(
            "random TNG morphology assignment requires complete mass and SFR")
        candidates = self.eligible_indices(target_re_arcsec)
        balance = self._balance(candidates)
        probabilities = balance / np.sum(balance)
        return self._pick(rng, properties, candidates, probabilities,
                          1.0 / np.sum(probabilities * probabilities))

    def pick_by_sfr_rank(self, rng: np.random.Generator, *, sfr_rank: float, target_re_arcsec: float,
                         commit: bool = True) -> DonorPick:
        """Pick a donor with a similar rank in star-formation rate.

        ``commit=False`` does not count the pick: it is a look ahead.
        """
        properties = self._properties_for(
            "SFR-matched TNG donor selection requires complete mass and SFR")
        sfr_rank = _checked_rank(sfr_rank, "target SFR rank")
        candidates = self.eligible_indices(target_re_arcsec)
        weights = rank_transport_weights(
            (properties.sfr_rank[candidates],), (sfr_rank,),
            bandwidths=(properties.sfr_bandwidth,), balance_weights=self._balance(candidates))
        return self._pick(rng, properties, candidates, weights.probabilities, weights.effective_donors,
                          commit=commit, target_sfr_rank=sfr_rank, sfr_bandwidth=weights.bandwidths[0])

    def _properties_for(self, requirement: str) -> DonorProperties:
        if self._properties is None:
            raise ValueError(f"{requirement} properties for every donor")
        return self._properties

    def _balance(self, candidates: np.ndarray) -> np.ndarray:
        return np.power(1.0 + self.use_counts[candidates].astype(np.float64), -MORPHOLOGY_BALANCE_POWER)

    def _pick(self, rng: np.random.Generator, properties: DonorProperties, candidates: np.ndarray,
              probabilities: np.ndarray, effective_donors: float, *, commit: bool = True,
              **how: float) -> DonorPick:
        """Draw one of ``candidates``. ``how`` goes into the record as it is."""
        place = int(rng.choice(candidates.size, p=probabilities))
        index = int(candidates[place])
        use_count = int(self.use_counts[index]) + 1
        if commit:
            self.use_counts[index] = use_count
        return DonorPick(
            galaxy=self.atlas.galaxies[index],
            activity_class=str(properties.activity_class[index]),
            tng_mass_quantile=float(properties.mass_quantile[index]),
            tng_ssfr_quantile=float(properties.ssfr_quantile[index]),
            native_tng_logmass=float(properties.log_mass[index]),
            native_tng_sfr=float(properties.sfr[index]),
            native_tng_logssfr=float(properties.log_ssfr[index]),
            native_tng_zero_sfr=bool(properties.zero_sfr[index]),
            tng_sfr_rank=float(properties.sfr_rank[index]),
            selection_probability=float(probabilities[place]),
            effective_donors=float(effective_donors),
            use_count=use_count,
            **how,
        )


def _checked_rank(value: float, what: str) -> float:
    rank = float(value)
    if not np.isfinite(rank) or not 0.0 <= rank <= 1.0:
        raise ValueError(f"{what} is invalid")
    return rank

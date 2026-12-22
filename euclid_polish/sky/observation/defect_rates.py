"""How often cosmic rays, hot pixels and dead pixels survive in real mosaics.

:class:`~euclid_polish.sky.observation.artifacts.ArtifactConfig` holds nominal rates. Real mosaics have fewer
leftovers, and fewer the more exposures were combined, because the median rejects what one exposure saw.
:func:`measured_rates` corrects a configuration to the counts of :data:`MEASURED_DEFECTS`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from euclid_polish.sky.observation.artifacts import ArtifactConfig

#: How often detector defects occur: the rates of the configuration, or those measured on DR1.
DEFECT_RATES = ("nominal", "measured")

#: Largest number of exposures of each class of :data:`MEASURED_DEFECTS`; the last class has no limit.
EXPOSURE_CLASSES = (2, 4)


@dataclass(frozen=True)
class DefectCounts:
    """Defects of one band in mosaics of up to 2, of 3 or 4, and of 5 or more exposures.

    A spike is a pixel more than 15 noise sigmas above the median of its eight neighbors, where that median is
    below 3 sigmas. A dead pixel is below 2 sigmas where the median of its neighbors is above 15.

    Parameters
    ----------
    spikes_per_mpx : tuple of float
        Spikes per million sky pixels. In NISP only those more than 4 pixels away from pixels without data,
        because the blank-pixel model puts light next to them there. It puts none into VIS, so VIS counts all.
    dead_fraction : tuple of float
        Share of the bright pixels that are dead.
    nominal_spikes_per_mpx : tuple of float
        Spikes that the same search finds in simulated sky with the default rates of ``ArtifactConfig``. Fewer
        pass 15 sigmas in a shallow mosaic.
    """

    spikes_per_mpx: tuple[float, float, float]
    dead_fraction: tuple[float, float, float]
    nominal_spikes_per_mpx: tuple[float, float, float]


#: Counts in 28 Mpx of DR1 mosaics, random and deep windows together. The class of VIS is that of H, because
#: VIS has no coverage map. A class holds 0 to 61 spikes: the VIS rates are good to 25%, and a rate of 0
#: means below 0.25 per Mpx. Two thirds of the VIS spikes lie beside pixels without data; the simulation
#: spreads them evenly.
MEASURED_DEFECTS = {
    "VIS": DefectCounts((5.53, 1.64, 0.0), (3.3e-4, 0.0, 0.0), (32.7, 41.1, 47.9)),
    "Y_E": DefectCounts((13.3, 4.82, 0.0), (2.9e-3, 3.0e-4, 0.0), (15.0, 16.4, 16.4)),
    "J_E": DefectCounts((6.75, 4.16, 0.0), (1.2e-3, 2.4e-4, 0.0), (14.3, 15.2, 17.5)),
    "H_E": DefectCounts((4.36, 2.97, 0.08), (7.0e-4, 9.4e-5, 0.0), (15.2, 13.8, 16.0)),
}


def check_defect_rates(defect_rates: str) -> None:
    """Raise ValueError unless ``defect_rates`` is one of :data:`DEFECT_RATES`."""
    if defect_rates not in DEFECT_RATES:
        raise ValueError(f"defect_rates must be one of {', '.join(DEFECT_RATES)}; got {defect_rates!r}")


def measured_rates(config: ArtifactConfig, band_name: str, n_exposures: int) -> ArtifactConfig:
    """``config`` with the rates at which defects occur in real mosaics.

    Cosmic rays and hot pixels both look like spikes, so one factor scales both: measured over nominal spikes.
    Charges, track lengths, streaks and the ``add_*`` flags stay as they are.

    Parameters
    ----------
    config : ArtifactConfig
        The nominal rates.
    band_name : str
        One of the bands of :data:`MEASURED_DEFECTS`.
    n_exposures : int
        Exposures behind the mosaic.

    Returns
    -------
    ArtifactConfig

    Raises
    ------
    ValueError
        If the defects of the band were not measured.
    """
    if band_name not in MEASURED_DEFECTS:
        raise ValueError(f"defect_rates='measured' knows only {', '.join(MEASURED_DEFECTS)}, not {band_name}")
    counts = MEASURED_DEFECTS[band_name]
    which = sum(n_exposures > limit for limit in EXPOSURE_CLASSES)
    share = counts.spikes_per_mpx[which] / counts.nominal_spikes_per_mpx[which]
    return replace(
        config,
        cr_rate_per_s_per_cm2=config.cr_rate_per_s_per_cm2 * share,
        hot_pixel_fraction=config.hot_pixel_fraction * share,
        dead_pixel_fraction=counts.dead_fraction[which],
    )

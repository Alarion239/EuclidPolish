"""Imaging bands and the pixel grids they share.

:class:`Band` holds the optics, detector and photometry of one filter. :class:`Instrument` groups
bands that are delivered on one low-resolution (LR) grid and modeled on one finer high-resolution (HR)
grid. :data:`EUCLID` is the instrument the calibrated models are built for.

This module imports nothing from the package, because ``euclid_polish.config`` is built on it.

Examples
--------
Another instrument needs only the numbers that describe it:

>>> camera = Instrument(
...     name="MyCam",
...     bands=(Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1, exposure_time_s=300.0),),
...     lr_scale_arcsec=0.2,
...     hr_scale_arcsec=0.1,
... )
>>> camera.rebin
2
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

_SCALE_RTOL = 1e-6

#: Relative difference of a stated pixel scale that a trained network accepts. Headers round the scale, and
#: one measured from a WCS varies over the field; a network does not notice one percent.
NETWORK_SCALE_RTOL = 0.01
#: The same for the scenes of the forward model and for training data. They are made on the grid of the
#: instrument, so a difference beyond rounding means another grid.
GRID_SCALE_RTOL = 1e-3


@dataclass(frozen=True)
class Band:
    """Optics, detector and photometry of one imaging band.

    Electron counts are sums over the whole exposure stack, the unit the forward model and the network
    work in. Use :meth:`simple` to describe a band without the fields that only Euclid needs.

    Parameters
    ----------
    name : str
        Name of the band, unique within an instrument. Files join the names with commas, so it must not
        contain one.
    pixel_scale_lr_arcsec : float
        Pixel scale in arcsec of the delivered image, which is the network input. The Euclid MER
        pipeline delivers VIS and NISP alike at 0.10 arcsec.
    psf_fwhm_arcsec : float
        Nominal FWHM of the PSF in arcsec. Sets the width of a Gaussian stand-in and the size of the
        kernel stamp.
    psf_fits_filename : str
        File name of the empirical PSF of this band inside a PSF directory.
    zeropoint_ab_e_per_s : float
        AB magnitude of a source that gives 1 electron per second through the full optical chain.
    sky_mag_ab_arcsec2 : float
        Sky surface brightness in AB mag per square arcsec. ``math.inf`` means no sky.
    exposure_time_s : float
        Light-collecting time of one exposure in seconds.
    n_exposures : int
        Number of exposures in the stack.
    read_noise_e : float
        Read noise of one exposure in electrons per detector pixel.
    dark_e_per_s_per_pix : float
        Dark current in electrons per second per detector pixel.
    asinh_stretch_scale_e : float
        Electrons at which the asinh stretch turns from linear to logarithmic.
    archive_instrument : str
        Instrument name in the Euclid archive, used to download cutouts.
    archive_filter : str
        Filter name in the Euclid archive. Empty for VIS, which has no filter qualifier.
    native_detector_scale_arcsec : float
        Pixel pitch of the detector on the sky in arcsec. Detector noise is made at this scale and then
        resampled onto the delivered grid; it also converts cosmic-ray rates to the area of the field.
        The optical signal stays on the delivered grid, because an empirical PSF already contains the
        detector sampling.
    epsf_oversampling : int
        Oversampling of the empirical PSF relative to the delivered pixel. 2 puts the PSF of a 0.10
        arcsec band on the 0.05 arcsec HR grid.
    detector_pixel_um : float
        Physical pixel size of the detector in micrometers, used for cosmic-ray rates.
    cr_rate_factor : float
        Fraction of detector cosmic-ray hits that survive into the delivered image. Ramp fitting, masks
        and dither combination remove nearly all of them.
    mer_rms_e : float
        Sky noise of the delivered mosaic in stack electrons per LR pixel, as quoted by the MER RMS
        maps. The maps quote the noise per pixel as if pixels were independent, which is the noise that
        adds up over an aperture. Mosaic interpolation shares that noise between neighbors, so the
        scatter of single pixels is lower: about 2/3 of it in VIS and 1/4 in NISP. 0 means "not set".
    """

    name: str
    pixel_scale_lr_arcsec: float
    psf_fwhm_arcsec: float
    psf_fits_filename: str
    zeropoint_ab_e_per_s: float
    sky_mag_ab_arcsec2: float
    exposure_time_s: float
    n_exposures: int
    read_noise_e: float
    dark_e_per_s_per_pix: float
    asinh_stretch_scale_e: float
    archive_instrument: str = "VIS"
    archive_filter: str = ""
    native_detector_scale_arcsec: float = 0.10
    epsf_oversampling: int = 2
    detector_pixel_um: float = 12.0
    cr_rate_factor: float = 1.0
    mer_rms_e: float = 0.0

    def __post_init__(self) -> None:
        if "," in self.name:
            raise ValueError(f"a band name must not contain a comma, got {self.name!r}")

    @classmethod
    def simple(
        cls,
        name: str,
        pixel_scale_arcsec: float,
        psf_fwhm_arcsec: float,
        zeropoint_ab: float,
        exposure_time_s: float,
        *,
        n_exposures: int = 1,
        sky_mag_ab_arcsec2: float = math.inf,
        read_noise_e: float = 0.0,
        dark_e_per_s: float = 0.0,
        stretch_scale_e: float = 100.0,
    ) -> Band:
        """Describe a band of any instrument by its basic numbers.

        The defaults describe a noiseless detector under a dark sky. The detector pixel is taken to be
        the delivered pixel, and the Euclid archive fields stay empty. Set anything else with
        :func:`dataclasses.replace`.

        Parameters
        ----------
        name : str
            Name of the band.
        pixel_scale_arcsec : float
            Pixel scale of the delivered image in arcsec.
        psf_fwhm_arcsec : float
            FWHM of the PSF in arcsec.
        zeropoint_ab : float
            AB magnitude of a source that gives 1 electron per second.
        exposure_time_s : float
            Time of one exposure in seconds.
        n_exposures : int, optional
            Number of exposures in the stack.
        sky_mag_ab_arcsec2 : float, optional
            Sky surface brightness in AB mag per square arcsec. The default, infinity, means no sky.
        read_noise_e : float, optional
            Read noise of one exposure in electrons per pixel.
        dark_e_per_s : float, optional
            Dark current in electrons per second per pixel.
        stretch_scale_e : float, optional
            Electrons at which the asinh stretch turns logarithmic.

        Returns
        -------
        Band
        """
        return cls(
            name=name,
            pixel_scale_lr_arcsec=pixel_scale_arcsec,
            psf_fwhm_arcsec=psf_fwhm_arcsec,
            psf_fits_filename=f"psf_{name}.fits",
            zeropoint_ab_e_per_s=zeropoint_ab,
            sky_mag_ab_arcsec2=sky_mag_ab_arcsec2,
            exposure_time_s=exposure_time_s,
            n_exposures=n_exposures,
            read_noise_e=read_noise_e,
            dark_e_per_s_per_pix=dark_e_per_s,
            asinh_stretch_scale_e=stretch_scale_e,
            archive_instrument="",
            native_detector_scale_arcsec=pixel_scale_arcsec,
        )

    @property
    def epsf_pixel_scale_arcsec(self) -> float:
        """Pixel scale of the saved oversampled PSF in arcsec."""
        return self.pixel_scale_lr_arcsec / self.epsf_oversampling

    def cutout_size_for_arcsec(self, arcsec_side: float) -> int:
        """Number of delivered pixels that cover ``arcsec_side`` arcsec.

        Rounded to the nearest integer and at least 1, so the side is right to half a pixel.
        """
        return max(1, int(round(float(arcsec_side) / self.pixel_scale_lr_arcsec)))

    @property
    def t_total_s(self) -> float:
        """Total exposure time of the stack in seconds."""
        return self.exposure_time_s * self.n_exposures

    @property
    def sim_zeropoint_e(self) -> float:
        """AB magnitude of a source that gives 1 electron over the whole stack."""
        return self.zeropoint_ab_e_per_s + 2.5 * math.log10(self.t_total_s)

    @property
    def sky_e_per_s_per_arcsec2(self) -> float:
        """Sky surface brightness in electrons per second per square arcsec."""
        return 10.0 ** (-0.4 * (self.sky_mag_ab_arcsec2 - self.zeropoint_ab_e_per_s))


@dataclass(frozen=True, repr=False)
class Instrument:
    """A set of bands on one LR grid, with the HR grid the sky is modeled on.

    The order of ``bands`` is the channel order of every ``(H, W, C)`` image of this instrument.

    Parameters
    ----------
    name : str
        Name of the instrument.
    bands : tuple of Band
        The bands in channel order. Names must be unique, and every band must be delivered at
        ``lr_scale_arcsec``.
    lr_scale_arcsec : float
        Pixel scale of the delivered images in arcsec.
    hr_scale_arcsec : float
        Pixel scale of the model sky and of the PSF kernels in arcsec. ``lr_scale_arcsec`` must be a
        whole multiple of it, because HR pixels are summed into LR pixels.

    Raises
    ------
    ValueError
        If any of these conditions does not hold.
    """

    name: str
    bands: tuple[Band, ...]
    lr_scale_arcsec: float
    hr_scale_arcsec: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "bands", tuple(self.bands))
        if not self.bands:
            raise ValueError(f"instrument {self.name!r} needs at least one band")
        names = self.band_names
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"band names must be unique, {repeated} appear more than once in {names}")
        for label, scale in (("lr_scale_arcsec", self.lr_scale_arcsec),
                             ("hr_scale_arcsec", self.hr_scale_arcsec)):
            if not (math.isfinite(scale) and scale > 0):
                raise ValueError(f"{label} must be positive and finite, got {scale!r}")
        ratio = self.lr_scale_arcsec / self.hr_scale_arcsec
        if round(ratio) < 1 or not math.isclose(ratio, round(ratio), rel_tol=_SCALE_RTOL):
            raise ValueError(
                f"lr_scale_arcsec must be a whole multiple of hr_scale_arcsec, got "
                f"{self.lr_scale_arcsec} / {self.hr_scale_arcsec} = {ratio:.6g}")
        for band in self.bands:
            if not math.isclose(band.pixel_scale_lr_arcsec, self.lr_scale_arcsec, rel_tol=_SCALE_RTOL):
                raise ValueError(
                    f"band {band.name!r} has pixel_scale_lr_arcsec={band.pixel_scale_lr_arcsec}, but "
                    f"the instrument delivers every band at {self.lr_scale_arcsec}")

    def __repr__(self) -> str:
        return (f"Instrument({self.name!r}, bands={self.band_names}, "
                f"lr={self.lr_scale_arcsec:g} arcsec, hr={self.hr_scale_arcsec:g} arcsec)")

    @property
    def band_names(self) -> tuple[str, ...]:
        """Names of the bands in channel order."""
        return tuple(band.name for band in self.bands)

    @property
    def rebin(self) -> int:
        """Number of HR pixels along the side of one LR pixel."""
        return round(self.lr_scale_arcsec / self.hr_scale_arcsec)

    def index(self, name: str) -> int:
        """Channel number of band ``name``. Raises ValueError for an unknown name."""
        try:
            return self.band_names.index(name)
        except ValueError:
            raise ValueError(
                f"unknown band {name!r}; {self.name} has {', '.join(self.band_names)}") from None

    def __getitem__(self, name: str) -> Band:
        """The band called ``name``. Raises ValueError for an unknown name."""
        return self.bands[self.index(name)]

    def replace(self, **changes: Any) -> Instrument:
        """Return a copy with the given fields changed, validated again."""
        return replace(self, **changes)


# ---------------------------------------------------------------------------
# Euclid
# ---------------------------------------------------------------------------
#
# The archive serves every band resampled to 0.10 arcsec mosaics, so all four share one LR grid.
#
# VIS: in-flight values from Cropper+ 2024 (Euclid II, arXiv:2405.13492) and McCracken+ 2025 (Q1 VIS,
# arXiv:2503.15303).
#   - zeropoint = 24.57 (1 ADU/s) + 2.5 log10(3.48 e-/ADU) = 25.92;
#   - exposure_time_s is the effective integration of a nominal 566 s exposure (the EXPTIME keyword).
#     The two short exposures of the survey sequence are not modeled; they would change the depth by 0.04 mag;
#   - read noise: the flight chains measure 2.17 to 4.06 e-.
# ``Config`` computes its scalars (VIS_AB_ZP_E_PER_S, EXPOSURE_TIME_S, ...) from these bands.
#
# NISP: zeropoints from Schirmer+ 2022 (arXiv:2203.01650); detector values from Jahnke+ 2024 (Euclid III,
# arXiv:2405.13493).
#   - exposure_time_s is the light-collecting time of the MACC(4,16,4) readout (Table 4). The 112 s that
#     is sometimes quoted is the planning duration and includes the reset frame;
#   - read noise: flight median after slope fitting, 5.6 to 6.7 e- over the 16 detectors (Table 3);
#   - dark current about 0.02 e-/s/pixel (Sect. 4.1.2).
#
# mer_rms_e: medians of the Q1 sky levels in ``sky/observation/mer_noise_levels.json``, which
# ``scripts/download_mer_noise_levels.py`` reads from the MER noise maps. Each level is the median over a
# scene-sized 25.6 arcsec cutout at one observed position per extragalactic Q1 tile. Generated scenes draw
# a whole row of that table; the medians are the fallback.
#
# cr_rate_factor: calibrated on compact outliers that appear in a single band of real MER tiles.

#: The Euclid Wide Survey as delivered by the MER pipeline: VIS, Y_E, J_E and H_E.
EUCLID = Instrument(
    name="Euclid",
    bands=(
        Band(
            name="VIS",
            pixel_scale_lr_arcsec=0.10,
            psf_fwhm_arcsec=0.16,
            psf_fits_filename="euclid_psf_VIS.fits",
            zeropoint_ab_e_per_s=25.92,
            sky_mag_ab_arcsec2=22.35,
            exposure_time_s=560.52,
            n_exposures=4,
            read_noise_e=3.6,
            dark_e_per_s_per_pix=0.001,
            asinh_stretch_scale_e=100.0,
            cr_rate_factor=0.002,
            mer_rms_e=29.81,
        ),
        Band(
            name="Y_E",
            pixel_scale_lr_arcsec=0.10,
            psf_fwhm_arcsec=0.40,
            psf_fits_filename="euclid_psf_Y.fits",
            zeropoint_ab_e_per_s=25.04,
            sky_mag_ab_arcsec2=22.3,
            exposure_time_s=87.2,
            n_exposures=4,
            read_noise_e=6.1,
            dark_e_per_s_per_pix=0.02,
            asinh_stretch_scale_e=100.0,
            archive_instrument="NISP",
            archive_filter="NIR_Y",
            native_detector_scale_arcsec=0.30,
            detector_pixel_um=18.0,
            cr_rate_factor=0.015,
            mer_rms_e=9.40,
        ),
        Band(
            name="J_E",
            pixel_scale_lr_arcsec=0.10,
            psf_fwhm_arcsec=0.45,
            psf_fits_filename="euclid_psf_J.fits",
            zeropoint_ab_e_per_s=25.26,
            sky_mag_ab_arcsec2=22.1,
            exposure_time_s=87.2,
            n_exposures=4,
            read_noise_e=6.1,
            dark_e_per_s_per_pix=0.02,
            asinh_stretch_scale_e=100.0,
            archive_instrument="NISP",
            archive_filter="NIR_J",
            native_detector_scale_arcsec=0.30,
            detector_pixel_um=18.0,
            cr_rate_factor=0.015,
            mer_rms_e=9.90,
        ),
        Band(
            name="H_E",
            pixel_scale_lr_arcsec=0.10,
            psf_fwhm_arcsec=0.48,
            psf_fits_filename="euclid_psf_H.fits",
            zeropoint_ab_e_per_s=25.21,
            sky_mag_ab_arcsec2=22.4,
            exposure_time_s=87.2,
            n_exposures=4,
            read_noise_e=6.1,
            dark_e_per_s_per_pix=0.02,
            asinh_stretch_scale_e=100.0,
            archive_instrument="NISP",
            archive_filter="NIR_H",
            native_detector_scale_arcsec=0.30,
            detector_pixel_um=18.0,
            cr_rate_factor=0.015,
            mer_rms_e=9.69,
        ),
    ),
    lr_scale_arcsec=0.10,
    hr_scale_arcsec=0.05,
)

# ---------------------------------------------------------------------------
# Euclid facts beside the bands
# ---------------------------------------------------------------------------
#
# These facts are named constants, not Band fields, because ``tests/config_snapshot.json`` pins the fields of
# Band.

#: AB zeropoint of fluxes in microJansky, the unit of the MER catalog: 8.90 + 2.5·log10(1e6).
AB_ZP_UJY = 23.90

#: Nearest JWST/NIRCam bandpass of each band: the resolution metric and the NEXUS panels use it.
JWST_PARTNER_FILTER = {"VIS": "F090W", "Y_E": "F115W", "J_E": "F150W", "H_E": "F200W"}

#: COSMOS2025 bandpasses that stand in for the Euclid bands: HST F814W and UltraVISTA Y/J/H.
COSMOS2025_BAND_TO_CATALOG_COLUMN = {
    "VIS": "hst-f814w",
    "Y_E": "uvista-y",
    "J_E": "uvista-j",
    "H_E": "uvista-h",
}

#: Resampling of NISP onto the 0.10" grid, one of "bilinear" and "cubic". MER mosaics use SWarp's bilinear
#: kernel.
NISP_RESAMPLE_KERNEL = "bilinear"

#: Variance that source light adds to a mosaic pixel, over the electrons of the light, in a stack whose sky
#: noise is ``Band.mer_rms_e``. Photon noise of a plain sum of the exposures would give 1.
#:
#: ``"mer_rms"`` is the slope of MER's own RMS maps against the light, for all light in 67 random DR1 Wide
#: windows of 23 tiles, with an error of 0.07 in VIS and 0.2 in NISP.
#:
#: ``"smooth_light"`` is the scatter of the pixels themselves, over that of sky pixels in the same window,
#: where galaxies are smooth enough to tell noise from structure (docs/decisions/forward_model.md). The 16 to
#: 84% ranges over tiles are 1.0 to 1.6, 1.7 to 2.3, 1.5 to 2.0 and 1.5 to 1.9. The RMS maps have slopes of
#: 1.6, 2.0, 1.8 and 2.0 for the same smooth light, and steeper ones in compact sources, where pixels cannot
#: test them.
SOURCE_NOISE_SLOPES = {
    "mer_rms": {"VIS": 1.94, "Y_E": 3.14, "J_E": 2.89, "H_E": 2.94},
    "smooth_light": {"VIS": 1.36, "Y_E": 1.95, "J_E": 1.75, "H_E": 1.69},
}

# Saturation wells. Pixels at or above the well are masked to ~0 with blocky patches, for stars and galaxy
# nuclei alike. A well is in electrons of the whole LR stack, because the model thresholds the stack:
#   VIS   bleeding starts at 40-61 kADU per readout, mean 51 kADU (McCracken+ 2025). Each exposure
#         saturates on its own, so the well is n_exposures x 51 kADU x gain ≈ 710 ke⁻, which gives
#         the known VIS saturation magnitude of about 17.8 AB.
#   NISP  clip levels of the 4 x 87.2 s stack, measured by scripts/measure_star_saturation.py
#         with stars of Y 17.0, J 17.5 and H 16.5 AB. The physical H2RG well is larger.
#: VIS gain in e⁻/ADU (McCracken+ 2025). The VIS zeropoint uses the same gain.
VIS_SATURATION_GAIN_E_PER_ADU = 3.48
#: VIS bleeding level in ADU per readout.
VIS_SATURATION_BLOOMING_ADU = 51_000.0
#: Saturation well of each band in electrons of the whole LR stack.
STAR_SATURATION_WELL_E = {
    "VIS": (EUCLID["VIS"].n_exposures * VIS_SATURATION_BLOOMING_ADU
            * VIS_SATURATION_GAIN_E_PER_ADU),
    "Y_E": 7798.0, "J_E": 4571.0, "H_E": 9550.0,
}

#: Magnitude of the star that sets the peak of the PSNR, AB mag.
PSNR_PEAK_MAG = 17.0
#: Peak of the PSNR: the VIS electrons of that star over the stack.
PSNR_PEAK_E = 10 ** (-0.4 * (PSNR_PEAK_MAG - EUCLID["VIS"].sim_zeropoint_e))
#: The same peak through the VIS asinh stretch.
PSNR_PEAK_STRETCHED = math.asinh(PSNR_PEAK_E / EUCLID["VIS"].asinh_stretch_scale_e)

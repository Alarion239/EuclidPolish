"""Render validated TNG atlas views onto the Euclid clean-sky grid.

:class:`TNGView` identifies one native atlas orientation, :class:`TNGRenderer` turns it into a stamp, and
every render is a :class:`RenderedTNG`. Raw arrays stay inside the package, so native MJy/sr pixels on a
physical grid cannot be confused with rendered electrons/pixel on an angular grid.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.image import Image, Role
from euclid_polish.instrument import EUCLID
from euclid_polish.photometry import (
    ab_mag_to_electrons,
    mjy_per_sr_to_electrons_factor,
)
from euclid_polish.tng._checks import four_floats, positive_finite
from euclid_polish.tng._image import (
    GLOW_FADE_REACH,
    SOFT_WINDOW_DECADES,
    SOFT_WINDOW_INNER_FRACTION,
    SOFT_WINDOW_RIM_MARGIN_PX,
    block_mean,
    centered_rotation_crop_slices,
    compile_glow_kernels,
    downsample_surface_brightness,
    radius_int_grid,
    soft_circular_window,
    soft_circular_window_array,
    stochastic_round_factor,
)
from euclid_polish.tng.image import TNGSurfaceBrightnessImage
from euclid_polish.tng.native_sources import ROTATION_CROP_PADDING, NativeSources
from euclid_polish.tng.redshift import (
    band_drift_factors,
    compactness_factor,
    physical_pc_to_arcsec,
    rebin_factor_for_redshift,
    tolman_dimming_factor,
)
from euclid_polish.tng.settings import FROM_FIRST_RING, TNGSettings
from euclid_polish.tng.types import (
    TNG_MODEL_BANDS,
    TNG_NATIVE_PC_PER_PIXEL,
    EmpiricalColorTransform,
    NativePhotometry,
    NominalRadiusGeometry,
    PhysicalRedshiftGeometry,
    RenderedTNG,
    TNGRedshiftTransform,
    TNGRenderTrace,
    TNGRotation,
    TNGView,
    VIS2FWHMNormalization,
)
from euclid_polish.tng.vis_aperture import VISApertures

ARBITRARY_ROTATION_MIN_REBIN = 4
TNG_ROTATION_CROP_ENCLOSED_FRACTION = 0.99
TNG_MAX_REBIN_FACTOR = 64
# Light of a redshifted stamp fainter than this is cut, with a soft edge, in all bands by one VIS-driven
# weight; otherwise each stamp would fill its whole 160 kpc box in the target. 28.0 is about the VIS stack's
# 1 sigma per arcsec² (deep stacks reach ~29.5, Borlaff+ 2022). <= 0 disables.
TNG_SB_TRUNCATE_MAG_ARCSEC2 = 28.0  # AB mag/arcsec²


def rendering_name(star_mask: bool) -> str:
    """v6: exponential stamp edge, periodic-box donors out, glow ends at
    zero (the star mask); v7: the same on whole dusty frames."""
    return "euclid_sersic_shrink_only_v6" if star_mask else "euclid_sersic_shrink_only_v7"


def renderer_fingerprint(star_mask: bool, halflight_radius: str = FROM_FIRST_RING) -> str:
    """The renderer's cache identity, with or without the star mask (with
    it, the v6 identity unchanged). ``halflight_radius`` is that of
    :class:`TNGSettings`; its first value leaves the identity as it was."""
    frames = (f"dust_free_star_mask|scatter_glow_{Config.Tng.SCATTER_GLOW_BLUR_PC:g}_"
              f"{Config.Tng.SCATTER_GLOW_FADE_PC:g}_{Config.Tng.STAR_BODY_SMOOTH_PC:g}|"
              if star_mask else "whole_dusty_frames|")
    glow = f"glow_fade_reach_{GLOW_FADE_REACH:g}|" if star_mask else ""
    radius = "" if halflight_radius == FROM_FIRST_RING else f"halflight_radius_{halflight_radius}|"
    return hashlib.sha256(
        (
            f"{rendering_name(star_mask)}|"
            f"typed_cube_boundary|shrink_only|eligible_orientation|{frames}"
            f"box_galaxies_out_{Config.Tng.MAX_OUTSIDE_STAR_FRACTION:g}|"
            f"box_face_galaxies_out_{Config.Tng.MIN_BOX_FACE_DISTANCE_KPC:g}kpc|{glow}{radius}"
            "one_area_resample|no_output_remeasurement|bounded_support|"
            "mer_photometric_fwhm_adjoint_2fwhm|"
            f"exponential_circular_window_{SOFT_WINDOW_INNER_FRACTION:g}_{SOFT_WINDOW_DECADES:g}|vis_log_sb_rolloff"
        ).encode("ascii")
    ).hexdigest()


#: Names of the renderer's identity under the switches of the environment when the name is read, for scripts
#: that import them. The library takes the identity from the TNGSettings of each renderer.
_IDENTITY_NAMES = {"TNG_RADIUS_RENDERING": rendering_name,
                   "TNG_RADIUS_RENDERER_FINGERPRINT": renderer_fingerprint}
#: Half-width (dex) of the smooth roll-off around a surface-brightness cut: the weight is 0 at cut − this and
#: 1 at cut + this.
SB_CUT_ROLLOFF_DEX = 0.2

_SOURCE_CACHE_MAX_BYTES = 256 * 1024 * 1024
_APERTURE_CACHE_MAX_BYTES = 16 * 1024 * 1024
_CIRCULAR_PSF_CACHE_MAX_BYTES = 16 * 1024 * 1024


def _bounded_crop_slices(
    shape: tuple[int, int],
    max_side: int,
) -> tuple[slice, slice]:
    """Center-crop without moving an integer or half-integer image center."""

    def bounded_side(current: int, limit: int) -> int:
        side = min(current, max(1, limit))
        if side < current and side % 2 != current % 2:
            side = max(1, side - 1)
        return side

    height, width = shape
    out_height = bounded_side(height, max_side)
    out_width = bounded_side(width, max_side)
    row0 = (height - out_height) // 2
    col0 = (width - out_width) // 2
    return (
        slice(row0, row0 + out_height),
        slice(col0, col0 + out_width),
    )


def _redshift_transform(
    factors: np.ndarray, metadata: dict[str, Any], redshift: float
) -> TNGRedshiftTransform:
    return TNGRedshiftTransform(
        redshift=redshift,
        band_factors=four_floats(factors),
        drift_mode=metadata["drift_mode"],
        drift_epsilon=float(metadata["drift_eps"]),
        dimming_factor=float(metadata["dimming"]),
    )


def _drift_transform(
    sed_fnu: tuple[float, float, float, float], redshift: float, rng: np.random.Generator | None
) -> TNGRedshiftTransform:
    """Band factors of the stamp's own spectrum seen at ``redshift``."""
    return _redshift_transform(*band_drift_factors(sed_fnu, redshift, rng), redshift)


def _achromatic_transform(redshift: float) -> TNGRedshiftTransform:
    """Tolman dimming alone, the same factor in every band."""
    dimming = tolman_dimming_factor(redshift)
    metadata = {"drift_mode": "achromatic", "drift_eps": 0.0, "dimming": dimming}
    return _redshift_transform(np.full(4, dimming, dtype=np.float64), metadata, redshift)


class TNGRenderer:
    """Render TNG views and own all process-local image and PSF caches.

    ``tng`` says which light of a view is used; :meth:`TNGSettings.from_environment` when not given. It sets
    the renderer's identity, :attr:`radius_rendering` and :attr:`radius_renderer_fingerprint`.
    """

    def __init__(
        self,
        *,
        pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec,
        max_output_side: int | None = None,
        source_cache_max_bytes: int = _SOURCE_CACHE_MAX_BYTES,
        aperture_cache_max_bytes: int = _APERTURE_CACHE_MAX_BYTES,
        circular_psf_cache_max_bytes: int = _CIRCULAR_PSF_CACHE_MAX_BYTES,
        tng: TNGSettings | None = None,
    ) -> None:
        self.tng = TNGSettings.from_environment() if tng is None else tng
        self.radius_rendering = rendering_name(self.tng.star_mask)
        self.radius_renderer_fingerprint = renderer_fingerprint(
            self.tng.star_mask, self.tng.halflight_radius)
        self.pixel_scale_arcsec = positive_finite(
            pixel_scale_arcsec, "pixel_scale_arcsec"
        )
        if max_output_side is not None and int(max_output_side) < 1:
            raise ValueError("max_output_side must be positive")
        self.max_output_side = (
            None if max_output_side is None else int(max_output_side)
        )
        self.sources = NativeSources(source_cache_max_bytes, self.tng)
        self.apertures = VISApertures(
            self.pixel_scale_arcsec,
            response_cache_max_bytes=aperture_cache_max_bytes,
            psf_cache_max_bytes=circular_psf_cache_max_bytes,
        )

    @staticmethod
    def warm_up() -> None:
        """Compile the donor loader's numba kernels (a generation parent does
        this once, before forking its workers)."""
        compile_glow_kernels()

    def prefetch(self, view: TNGView) -> None:
        """Start reading ``view``'s files in the background, for a render that will probably need them next.

        Only a hint: the render that asks for this view takes the files already read; any other render
        reads its own.
        """
        self.sources.prefetch(view)

    def cache_info(self) -> dict[str, int]:
        """Return compact cache counts and resident-byte totals."""
        sources, apertures = self.sources, self.apertures
        return {
            "source_entries": len(sources.images),
            "source_bytes": sources.images.nbytes,
            "native_photometry_entries": len(sources.photometries),
            "aperture_entries": len(apertures.responses),
            "aperture_bytes": apertures.responses.nbytes,
            "circular_psf_entries": len(apertures.circular_psfs),
            "circular_psf_bytes": apertures.circular_psfs.nbytes,
            "prefetch_hits": sources.prefetch_hits,
            "prefetch_misses": sources.prefetch_misses,
        }

    def render_observed_radius(
        self,
        view: TNGView,
        target_re_arcsec: float,
        *,
        rng: np.random.Generator | None = None,
        target_vis_flux_e: float | None = None,
    ) -> RenderedTNG:
        """Shrink one donor to a nominal Euclid radius on the angular grid."""
        rendered = self._render_observed_geometry(view, target_re_arcsec, rng)
        if target_vis_flux_e is not None:
            rendered = rendered.normalised_to_total_vis(target_vis_flux_e)
        return rendered

    def render_observed_radius_at_redshift(
        self,
        view: TNGView,
        target_re_arcsec: float,
        redshift: float,
        *,
        rng: np.random.Generator | None = None,
        target_vis_flux_e: float | None = None,
    ) -> RenderedTNG:
        """Render nominal radius geometry and then apply redshift photometry.

        For galaxies that a prior draws with a redshift. The joint prior draws
        none and gives a stamp its colors with :meth:`apply_empirical_colors`.
        """
        rendered = self._render_observed_geometry(view, target_re_arcsec, rng)
        rendered = self.apply_redshift_photometry(
            rendered, redshift, rng=rng,
        )
        if target_vis_flux_e is not None:
            rendered = rendered.normalised_to_total_vis(target_vis_flux_e)
        return rendered

    def apply_redshift_photometry(
        self,
        rendered: RenderedTNG,
        redshift: float,
        *,
        rng: np.random.Generator | None = None,
    ) -> RenderedTNG:
        """Apply the observed-radius renderer's transform to an existing stamp.

        Only for priors without measured colors and for lenses with
        ``chromatic=True``. The joint prior never drifts bands with redshift.
        """
        transform = _drift_transform(
            self._vis_to_h_surface_brightness(rendered.image), float(redshift), rng
        )
        return rendered.transformed_at_redshift(transform)

    def render_physical_at_redshift(
        self,
        view: TNGView,
        redshift: float,
        *,
        rng: np.random.Generator | None = None,
        surface_brightness_cut_mag_arcsec2: float = TNG_SB_TRUNCATE_MAG_ARCSEC2,
        chromatic: bool = True,
    ) -> RenderedTNG:
        """Place the native 100 pc grid at redshift using integer rebinning.

        With ``chromatic=False`` only the achromatic Tolman ``(1+z)^-3``
        dimming is applied — the caller supplies band ratios afterwards from
        the empirical color model (``apply_empirical_colors``). Priors
        without measured colors take the drift of the SED instead.
        """
        redshift_value = float(redshift)
        compactness = compactness_factor(redshift_value)
        geometric_rebin = rebin_factor_for_redshift(
            redshift_value,
            pixel_scale_arcsec=self.pixel_scale_arcsec,
        )
        continuous_rebin = min(
            float(TNG_MAX_REBIN_FACTOR), geometric_rebin * compactness
        )
        rebin = stochastic_round_factor(continuous_rebin, rng)
        rotation = self._draw_physical_rotation(rng, rebin)

        electron_image = self._surface_brightness_to_electrons(
            self._rebinned_source(view, rotation, rebin)
        )
        if chromatic:
            transform = _drift_transform(
                self._vis_to_h_surface_brightness(electron_image), redshift_value, rng
            )
        else:
            transform = _achromatic_transform(redshift_value)
        geometry = PhysicalRedshiftGeometry(
            rebin_factor=rebin,
            continuous_rebin_factor=continuous_rebin,
            compactness=compactness,
            apparent_re_arcsec=(
                physical_pc_to_arcsec(
                    view.native_re_px * TNG_NATIVE_PC_PER_PIXEL,
                    redshift_value,
                )
                / compactness
            ),
            surface_brightness_cut_mag_arcsec2=max(
                0.0, float(surface_brightness_cut_mag_arcsec2)
            ),
        )
        trace = TNGRenderTrace(
            view=view,
            rotation=rotation,
            geometry=geometry,
            redshift=transform,
        )
        combined = np.asarray(transform.band_factors, dtype=np.float32)
        combined *= np.float32((rebin / geometric_rebin) ** 2)
        rendered = RenderedTNG(
            image=replace(
                electron_image,
                data=electron_image.data * combined[None, None, :],
            ),
            trace=trace,
        )
        return self._truncate_surface_brightness(
            rendered, float(surface_brightness_cut_mag_arcsec2)
        )

    def _rebinned_source(
        self, view: TNGView, rotation: TNGRotation, rebin: int
    ) -> TNGSurfaceBrightnessImage:
        """The native image, rotated and averaged over ``rebin`` x ``rebin`` blocks.

        The soft circular window comes first: no light reaches a straight edge, and its rim is clear of the
        cubic kernel and of one block. Quarter turns are exact on either grid, so they act on the small one.
        """
        native = self.sources.load(view).image
        margin = SOFT_WINDOW_RIM_MARGIN_PX + rebin
        if not rotation.is_arbitrary:
            return rotation.apply(block_mean(soft_circular_window(native, margin), rebin))
        rows, columns = centered_rotation_crop_slices(
            native,
            rebin,
            band="VIS",
            enclosed_fraction=TNG_ROTATION_CROP_ENCLOSED_FRACTION,
            padding=ROTATION_CROP_PADDING,
        )
        source = soft_circular_window(native.cropped(rows, columns), margin)
        return block_mean(rotation.apply(source), rebin)

    def normalize_vis_2fwhm(
        self,
        rendered: RenderedTNG,
        *,
        target_flux_e: float,
        psf_kernel: np.ndarray,
        psf_fwhm_arcsec: float,
        psf_identity: str = "",
        cut_at_stamp: bool = True,
    ) -> RenderedTNG:
        """Apply one shared scalar fixing the centered VIS two-FWHM flux.

        ``cut_at_stamp``: see :meth:`~euclid_polish.tng.vis_aperture.VISApertures.flux`.
        """
        if not np.isclose(
            rendered.pixel_scale_arcsec,
            self.pixel_scale_arcsec,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("rendered stamp and renderer use different grids")
        target = positive_finite(target_flux_e, "target_flux_e")
        fwhm = positive_finite(psf_fwhm_arcsec, "psf_fwhm_arcsec")
        circular_psf, fingerprint = self.apertures.circularized_psf(
            psf_kernel, psf_identity=psf_identity
        )
        measured = self.apertures.flux(
            rendered.plane("VIS"),
            circular_psf=circular_psf,
            psf_fwhm_arcsec=fwhm,
            psf_identity=psf_identity or fingerprint,
            cut_at_stamp=cut_at_stamp,
        )
        if not np.isfinite(measured) or measured <= 0.0:
            raise ValueError("resized TNG has no positive VIS 2FWHM flux")
        brightness_scale = target / measured
        normalization = VIS2FWHMNormalization(
            target_flux_e=target,
            achieved_flux_e=measured * brightness_scale,
            brightness_scale=brightness_scale,
            psf_fwhm_arcsec=fwhm,
            psf_source=str(psf_identity),
            psf_fingerprint=fingerprint,
        )
        return rendered.normalised(normalization)

    def apply_empirical_colors(
        self,
        rendered: RenderedTNG,
        *,
        target_ratios: tuple[float, float, float],
        color_pooling: str = "",
        neighborhood_rows: int = 0,
        calibration_fingerprint: str = "",
    ) -> RenderedTNG:
        """Scale the NISP planes so the stamp realizes drawn flux ratios.

        ``target_ratios`` are the empirical, deconvolved NISP/VIS 2FWHM flux
        ratios in the AB (µJy) system. Because the four bands share the
        electron scale only through their AB zeropoints, the target electron
        ratio for band ``b`` is ``r_b · 10^(0.4·(zp_b − zp_VIS))``; the VIS
        plane is untouched (factor exactly one), so a preceding VIS
        normalization anchor is preserved bitwise.
        """
        ratios = tuple(float(value) for value in target_ratios)
        if len(ratios) != 3 or not all(
            np.isfinite(value) and value > 0.0 for value in ratios
        ):
            raise ValueError(
                "empirical colour scaling requires three positive flux ratios"
            )
        vis_band = Config.get_band("VIS")
        vis_flux = rendered.flux_e("VIS")
        if not np.isfinite(vis_flux) or vis_flux <= 0.0:
            raise ValueError("cannot colour a stamp with no VIS flux")
        factors = [1.0]
        for band_name, ratio in zip(rendered.bands[1:], ratios, strict=True):
            band = Config.get_band(band_name)
            electron_ratio = ratio * 10.0 ** (
                0.4 * (band.sim_zeropoint_e - vis_band.sim_zeropoint_e)
            )
            band_flux = rendered.flux_e(band_name)
            if not np.isfinite(band_flux) or band_flux <= 0.0:
                raise ValueError(
                    f"cannot colour a stamp with no {band_name} flux"
                )
            factors.append(electron_ratio * vis_flux / band_flux)
        transform = EmpiricalColorTransform(
            target_ratios=ratios,
            band_factors=four_floats(factors),
            color_pooling=color_pooling,
            neighborhood_rows=int(neighborhood_rows),
            calibration_fingerprint=calibration_fingerprint,
        )
        return rendered.colored(transform)

    def native_photometry(self, view: TNGView) -> NativePhotometry:
        """Return cached native VIS radial profile and four-band sums."""
        return self.sources.photometry(view)

    def predict_visible_radius_arcsec(
        self,
        view: TNGView,
        redshift: float,
        *,
        surface_brightness_cut_mag_arcsec2: float = TNG_SB_TRUNCATE_MAG_ARCSEC2,
        chromatic: bool = True,
    ) -> float:
        """Predict the detectable VIS radius without rendering a stamp."""
        photometry = self.native_photometry(view)
        if chromatic:
            factors, _ = band_drift_factors(
                photometry.band_sums_mjy_sr, redshift, None
            )
        else:
            factors = np.full(4, tolman_dimming_factor(redshift))
        compactness = compactness_factor(redshift)
        vis_band = Config.get_band("VIS")
        conversion = mjy_per_sr_to_electrons_factor(
            vis_band, self.pixel_scale_arcsec
        )
        surface_brightness = (
            photometry.vis_mean_profile_mjy_sr
            * conversion
            * factors[0]
            * compactness**2
        )
        threshold = (
            ab_mag_to_electrons(
                surface_brightness_cut_mag_arcsec2, vis_band
            )
            * self.pixel_scale_arcsec**2
        )
        above = np.nonzero(surface_brightness >= threshold)[0]
        if above.size == 0:
            return 0.0
        return (
            physical_pc_to_arcsec(
                float(above.max()) * TNG_NATIVE_PC_PER_PIXEL,
                redshift,
            )
            / compactness
        )

    def predict_vis_flux_e(
        self, view: TNGView, redshift: float, *, chromatic: bool = True,
    ) -> float:
        """Predict total VIS electrons at redshift, ignoring truncation."""
        photometry = self.native_photometry(view)
        if chromatic:
            factors, _ = band_drift_factors(
                photometry.band_sums_mjy_sr, redshift, None
            )
        else:
            factors = np.full(4, tolman_dimming_factor(redshift))
        geometric_rebin = rebin_factor_for_redshift(
            redshift, pixel_scale_arcsec=self.pixel_scale_arcsec
        )
        conversion = mjy_per_sr_to_electrons_factor(
            Config.get_band("VIS"), self.pixel_scale_arcsec
        )
        return float(
            photometry.band_sum("VIS")
            * conversion
            * factors[0]
            / geometric_rebin**2
        )

    def _render_observed_geometry(
        self,
        view: TNGView,
        target_re_arcsec: float,
        rng: np.random.Generator | None,
    ) -> RenderedTNG:
        target = positive_finite(target_re_arcsec, "target_re_arcsec")
        if not view.can_render(target, self.pixel_scale_arcsec):
            scale = target / view.native_re_arcsec(self.pixel_scale_arcsec)
            raise ValueError(
                f"TNG donors cannot be enlarged (scale={scale!r}); choose an "
                "orientation with a larger native half-light radius"
            )
        scale = target / view.native_re_arcsec(self.pixel_scale_arcsec)
        rotation = self._draw_nominal_rotation(rng)
        native = self.sources.load(view)
        rows, columns = self.sources.rotation_crop(native)
        # Soft circular window first: no light reaches a straight edge of the
        # frame or the crop square (which rotation would turn into an octagon).
        # Its rim clears the cubic kernel and the 1/scale native pixels the
        # area shrink averages into each output pixel. Cropped and windowed in
        # one pass: the window's product is the new array.
        source = native.image.adopting(soft_circular_window_array(
            native.image.data[rows, columns], SOFT_WINDOW_RIM_MARGIN_PX + 1.0 / scale
        ))
        source = rotation.apply(source)
        surface_brightness = downsample_surface_brightness(source, scale)
        support_clipped = False
        if self.max_output_side is not None and (
            surface_brightness.shape[0] > self.max_output_side
            or surface_brightness.shape[1] > self.max_output_side
        ):
            crop_rows, crop_columns = _bounded_crop_slices(
                surface_brightness.spatial_shape, self.max_output_side
            )
            surface_brightness = surface_brightness.cropped(
                crop_rows, crop_columns
            )
            # The clip is a straight cut through light: end it softly too.
            surface_brightness = soft_circular_window(surface_brightness)
            support_clipped = True
        geometry = NominalRadiusGeometry(
            target_re_arcsec=target,
            scale_factor=scale,
            radius_rendering=self.radius_rendering,
            radius_renderer_fingerprint=self.radius_renderer_fingerprint,
        )
        trace = TNGRenderTrace(
            view=view,
            rotation=rotation,
            geometry=geometry,
            render_support_clipped=support_clipped,
            max_output_side=self.max_output_side,
        )
        return RenderedTNG(
            image=self._surface_brightness_to_electrons(surface_brightness),
            trace=trace,
        )

    def _surface_brightness_to_electrons(
        self,
        source: TNGSurfaceBrightnessImage,
    ) -> Image:
        if not isinstance(source, TNGSurfaceBrightnessImage):
            raise TypeError("TNG source must be a TNGSurfaceBrightnessImage")
        if source.bands != TNG_MODEL_BANDS:
            raise ValueError(
                f"TNG source bands must be {TNG_MODEL_BANDS!r}, "
                f"got {source.bands!r}"
            )
        factors = np.asarray(
            [
                mjy_per_sr_to_electrons_factor(
                    Config.get_band(band), self.pixel_scale_arcsec
                )
                for band in source.bands
            ],
            dtype=np.float32,
        )
        return Image(
            data=source.data * factors[None, None, :],
            pixel_scale_arcsec=self.pixel_scale_arcsec,
            band_names=source.bands,
            is_clean=True,
            role=Role.CLEAN,
        )

    def _vis_to_h_surface_brightness(self, image: Image) -> tuple[float, float, float, float]:
        """Summed surface brightness of each band in MJy/sr: the spectrum that a redshift drifts."""
        return four_floats(
            float(np.sum(image.data[..., index], dtype=np.float64))
            / mjy_per_sr_to_electrons_factor(Config.get_band(band), self.pixel_scale_arcsec)
            for index, band in enumerate(image.band_names)
        )

    @staticmethod
    def _draw_nominal_rotation(
        rng: np.random.Generator | None,
    ) -> TNGRotation:
        if rng is None:
            return TNGRotation()
        return TNGRotation(angle_deg=float(rng.uniform(0.0, 360.0)))

    @staticmethod
    def _draw_physical_rotation(
        rng: np.random.Generator | None,
        rebin: int,
    ) -> TNGRotation:
        if rng is None:
            return TNGRotation()
        if rebin >= ARBITRARY_ROTATION_MIN_REBIN:
            return TNGRotation(angle_deg=float(rng.uniform(0.0, 360.0)))
        return TNGRotation(quarter_turns=int(rng.integers(0, 4)))

    def _truncate_surface_brightness(
        self,
        rendered: RenderedTNG,
        cutoff_mag_arcsec2: float,
    ) -> RenderedTNG:
        if cutoff_mag_arcsec2 <= 0.0:
            return rendered
        data = rendered.as_array(copy=True)
        # One VIS-driven weight for every band, rolling off smoothly in log
        # surface brightness around the cut. A hard per-band cut leaves a hard
        # isophote edge and supports that differ between bands.
        vis = data[..., rendered.bands.index("VIS")]
        threshold = (
            ab_mag_to_electrons(cutoff_mag_arcsec2, Config.get_band("VIS"))
            * self.pixel_scale_arcsec**2
        )
        log_ratio = np.log10(np.maximum(vis, 1e-30) / threshold)
        position = np.clip(
            (log_ratio + SB_CUT_ROLLOFF_DEX) / (2.0 * SB_CUT_ROLLOFF_DEX), 0.0, 1.0
        )
        weight = (np.sin(0.5 * np.pi * position) ** 2).astype(np.float32)
        data *= weight[..., None]
        keep = weight > 0.0
        if not keep.any():
            return RenderedTNG(
                image=replace(rendered.image, data=data),
                trace=rendered.trace,
            )
        total = data.sum(axis=2, dtype=np.float64)
        radii = radius_int_grid(total.shape)
        profile = np.bincount(radii.ravel(), weights=total.ravel())
        cumulative = np.cumsum(profile)
        # The stamp keeps r(99.5%) + 4 px untouched, inside a soft circular
        # window that ends before the crop square (a bare crop there cut
        # through light at full weight — a hard square edge).
        kept = int(np.searchsorted(cumulative, 0.995 * cumulative[-1])) + 4
        radius = int(np.ceil(kept / SOFT_WINDOW_INNER_FRACTION + SOFT_WINDOW_RIM_MARGIN_PX))
        height, width = total.shape
        centre_y = int(round((height - 1) / 2.0))
        centre_x = int(round((width - 1) / 2.0))
        row0, row1 = max(0, centre_y - radius), min(
            height, centre_y + radius + 1
        )
        col0, col1 = max(0, centre_x - radius), min(
            width, centre_x + radius + 1
        )
        image = replace(
            rendered.image,
            data=soft_circular_window_array(data[row0:row1, col0:col1, :]),
        )
        return RenderedTNG(image=image, trace=rendered.trace)


if TYPE_CHECKING:
    TNG_RADIUS_RENDERING: str
    TNG_RADIUS_RENDERER_FINGERPRINT: str
else:
    # The type checker sees the two names above instead of this hook, so it still flags a misspelled name.
    def __getattr__(name: str) -> str:
        """``TNG_RADIUS_RENDERING`` or ``TNG_RADIUS_RENDERER_FINGERPRINT`` under the star-mask switch now.

        Raises
        ------
        ValueError
            If the variable holds a word that is not a flag.
        """
        identity = _IDENTITY_NAMES.get(name)
        if identity is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        return identity(TNGSettings.from_environment().star_mask)

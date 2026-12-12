"""On-the-fly forward model for training: clean field → dirty LR, per visit.

Instead of training on the noise/PSF realization baked into the dirty
TFRecords, each visit of a clean field runs the FULL generation forward model
live — PSF draw (from the member's bagged pre-rotated pool), per-band
convolution, 2× sum-rebin, Poisson + read noise, cosmic-ray/hot-pixel
artifacts and bright-star saturation — then cuts ``crops_per_field`` aligned
LR/HR training crops from the one forward-modelled field.

Design points (why full-field, why multiple crops):

* The forward model runs on the WHOLE field, never on a padded crop — a
  bright star OUTSIDE the crop scatters PSF-wing flux INTO it, which the
  FASRC benchmark measured at up to ~50–84% of the read noise for truncated
  crop-local convolution. Full-field pays the wings exactly.
* One full-field forward (~350 ms CPU) is amortised over K crops. The default
  K=8 returns eight random 256² HR crops from each 510² field; the downstream
  shuffle spreads those siblings across batches.
  Crops from one field share that visit's PSF draw + noise realization
  (they are one exposure — physically consistent), while every EPOCH
  re-draws both; the pipeline's crop-level shuffle spreads the siblings
  across batches.

PSFs come from :func:`member_psf_sets`: the member's seeded random subset of
the pre-rotated kernel pools (PSF bagging — each ensemble member trains
against its own instrument-response sub-population), falling back to the
plain unrotated cluster sets when no pool has been built.

Thread-safety: tf.data invokes the numpy hook from several threads;
per-call RNGs are spawned from one lock-guarded ``SeedSequence`` so draws
are never shared and the heavy work runs lock-free.
"""

from __future__ import annotations

import os
import threading

import numpy as np

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.psf.psf_library import (
    PSF_FALLBACK_ENV,
    load_all_band_psf_sets,
    psf_fallback_allowed,
)
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.rotpool import load_all_band_rotpools, rotpool_path
from euclid_polish.sky.generation.sky_simulator import inject_bright_stars, inject_random_stars
from euclid_polish.sky.generation.stellar_sed import (
    EmpiricalStellarPrior,
    stellar_prior_density_arcmin2,
)
from euclid_polish.sky.observation.bright_stars import (
    load_off_field_prior,
    parse_bright_star_recipe,
)
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.training.smooth_light import field_colour, smooth_light
from euclid_polish.training.target_blur import (
    blur_target_array,
    validate_target_fwhm_arcsec,
)

#: Default PSF-bagging subset (source clusters per member) when a rotation
#: pool is available. Bounded so a member never loads the whole multi-GB
#: pool; ~64 clusters × (rolls+1) kernels is plenty of diversity.
DEFAULT_PSF_SUBSET = 64

#: Training defaults for the on-the-fly forward. A 256px HR crop is the nearest
#: scale-aligned half-side crop of a 510px field (255 is not divisible by 2).
#: Eight random positions reuse each expensive field forward while the crop
#: shuffle still mixes exposures before batching.
DEFAULT_CROPS_PER_FIELD = 8
DEFAULT_ONTHEFLY_HR_CROP_SIZE = 256


def validate_galaxy_blur(prob: float, fwhm_max_arcsec: float) -> tuple[float, float]:
    """Validate the galaxy pre-blur knobs: ``prob`` in [0, 1], the FWHM cap
    in (0, Config.TARGET_PSF_FWHM_MAX_ARCSEC] arcsec."""
    p, fwhm = float(prob), float(fwhm_max_arcsec)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"galaxy_blur_prob must be in [0, 1], got {prob!r}")
    if not 0.0 < fwhm <= Config.TARGET_PSF_FWHM_MAX_ARCSEC:
        raise ValueError("galaxy_blur_fwhm_max must be in (0, "
                         f"{Config.TARGET_PSF_FWHM_MAX_ARCSEC:g}] arcsec, got {fwhm_max_arcsec!r}")
    return p, fwhm


def validate_galaxy_flux_scale(prob: float) -> float:
    """Validate the galaxy flux-scale probability (in [0, 1])."""
    p = float(prob)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"galaxy_flux_scale_prob must be in [0, 1], got {prob!r}")
    return p


def validate_smooth_light(prob: float) -> float:
    """``smooth_light_prob`` as a float in [0, 1]."""
    prob = float(prob)
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"smooth_light_prob must be in [0, 1], got {prob!r}")
    return prob


def bright_star_kwargs(recipe: str | None) -> dict:
    """:class:`OnTheFlyForward` keyword arguments of a ``bright_stars``
    recipe (``sky.observation.bright_stars.parse_bright_star_recipe``), the
    in-field cap defaulting to ``Config.TRAIN_INFIELD_BRIGHT_MAG_MIN``."""
    kw = parse_bright_star_recipe(recipe)
    if kw["infield_bright_mag_min"] is None:
        kw["infield_bright_mag_min"] = Config.TRAIN_INFIELD_BRIGHT_MAG_MIN
    return kw


def member_psf_sets(*, seed: int | None, psf_subset: int | None = None,
                    psf_dir: str = Config.EUCLID_PSF_DIR,
                    ) -> tuple[dict[str, PSFSet], str]:
    """The PSF sets a member's on-the-fly forward should draw from.

    Prefers the pre-rotated pools with a seeded cluster-subset bag
    (``psf_subset`` clusters, default :data:`DEFAULT_PSF_SUBSET`; the seed is
    the member's training seed, so the bag is reproducible and differs across
    members). A missing pool raises :class:`FileNotFoundError`: training on
    the plain unrotated cluster sets changes the recipe, so it is only
    allowed with ``EUCLID_POLISH_ALLOW_PSF_FALLBACK=1`` (the test suite sets
    it). Returns ``(sets, note)`` where ``note`` describes the choice for the
    training log.
    """
    subset = int(psf_subset) if psf_subset else DEFAULT_PSF_SUBSET
    pools = load_all_band_rotpools(psf_dir=psf_dir, subset_clusters=subset,
                                   subset_seed=seed)
    if pools is not None:
        n = pools[Config.BAND_VIS.name].n
        return pools, (f"pre-rotated pool, bagged to {subset} clusters "
                       f"({n} kernels/band, seed={seed})")
    if not psf_fallback_allowed():
        missing = [rotpool_path(band, psf_dir) for band in Config.BANDS
                   if not os.path.isfile(rotpool_path(band, psf_dir))]
        raise FileNotFoundError(
            f"no rotation pool for {len(missing)} band(s): {', '.join(missing)}. "
            "Build them with scripts/pregenerate_psf_rotations.py (seed 0, "
            f"12 rolls reproduces the production pools); {PSF_FALLBACK_ENV}=1 "
            "allows training on the unrotated cluster sets.")
    sets = load_all_band_psf_sets(psf_dir=psf_dir,
                                  target_pixel_scale=Config.DEFAULT_PIXEL_SCALE)
    return sets, ("no rotation pool on disk — full unrotated cluster sets "
                  "(build one with scripts/pregenerate_psf_rotations.py "
                  "for roll diversity + PSF bagging)")


class OnTheFlyForward:
    """Callable forward-model hook for the training input pipeline.

    ``crops(field)`` forward-models one clean HR field (``(H, W, 4)``
    electrons, 0.05″ grid) and returns ``crops_per_field`` aligned crops:
    ``(lr_crops, hr_crops)`` with shapes ``(K, c/2, c/2, 4)`` /
    ``(K, c, c, 4)`` where ``c`` is the HR crop size — raw electrons, the
    caller applies the asinh stretch (and any further augmentation).
    """

    def __init__(
        self,
        psf_sets: dict[str, PSFSet],
        *,
        seed: int | None = None,
        crops_per_field: int = DEFAULT_CROPS_PER_FIELD,
        hr_crop_size: int = DEFAULT_ONTHEFLY_HR_CROP_SIZE,
        scale: int = Config.DEFAULT_REBIN_FACTOR,
        add_noise: bool = True,
        add_artifacts: bool = True,
        add_saturation: bool = True,
        starless: bool = False,
        inject_stars: bool = True,
        star_density_arcmin2: float | None = None,
        star_prior_payload: dict | None = None,
        pixel_scale_arcsec: float = Config.DEFAULT_PIXEL_SCALE,
        psf_warp_prob: float = Config.TRAIN_PSF_WARP_PROB,
        psf_warp_alpha_max: float = Config.TRAIN_PSF_WARP_ALPHA_MAX,
        psf_warp_sigma: float = Config.TRAIN_PSF_WARP_SIGMA,
        saturation_mask_prob: float = Config.TRAIN_SATURATION_MASK_PROB,
        target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
        noise_texture_jitter: bool = False,
        galaxy_blur_prob: float = Config.TRAIN_GALAXY_BLUR_PROB,
        galaxy_blur_fwhm_max_arcsec: float = Config.TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC,
        galaxy_flux_scale_prob: float = Config.TRAIN_GALAXY_FLUX_SCALE_PROB,
        smooth_light_prob: float = Config.TRAIN_SMOOTH_LIGHT_PROB,
        nisp_artefacts_mode: str = Config.TRAIN_NISP_ARTEFACTS,
        blank_pixels: str | None = Config.TRAIN_BLANK_PIXELS,
        bright_star_far_field: bool = Config.TRAIN_BRIGHT_STAR_FAR_FIELD,
        nisp_psf_taper: bool = Config.TRAIN_NISP_PSF_TAPER,
        off_field_stars: bool = Config.TRAIN_OFF_FIELD_STARS,
        infield_bright_stars: bool = Config.TRAIN_INFIELD_BRIGHT_STARS,
        infield_bright_mag_min: float = Config.TRAIN_INFIELD_BRIGHT_MAG_MIN,
        bright_star_trails: bool = Config.TRAIN_BRIGHT_STAR_TRAILS,
    ) -> None:
        self.crops_per_field = int(crops_per_field)
        # Blank pixels where every exposure of the stack is invalid, bright
        # star cores included, at this release's rates ("dr1" or "q1");
        # None or "off" keeps the legacy rectangular saturation blackout.
        self.blank_pixels = str(blank_pixels) if blank_pixels and blank_pixels != "off" else None
        # Galaxy pre-blur: smoother galaxies in the truth (stars untouched).
        self.galaxy_blur_prob, self.galaxy_blur_fwhm_max_arcsec = validate_galaxy_blur(
            galaxy_blur_prob, galaxy_blur_fwhm_max_arcsec)
        # Galaxy flux scaling: bright extended cores (stars untouched).
        self.galaxy_flux_scale_prob = validate_galaxy_flux_scale(galaxy_flux_scale_prob)
        # Smooth extended light: a piece of a large smooth Sersic galaxy in
        # truth and input (training/smooth_light.py).
        self.smooth_light_prob = validate_smooth_light(smooth_light_prob)
        # Single-band NISP artefacts in the LR input ("real": real DR1 stamps
        # pasted, then the viewer's mask; "mask": the mask only), so the model
        # is trained on the input the viewer gives it.
        self.nisp_artefacts = nisp_artefacts.validate_mode(nisp_artefacts_mode)
        self._artefact_library = (nisp_artefacts.load_library()
                                  if self.nisp_artefacts == "real" else None)
        # Randomised noise texture (exposure count + white share per scene and
        # band, Config.NOISE_TEXTURE_JITTER_*): a member cannot fit one
        # texture, so real Euclid noise is not out of distribution.
        self.noise_texture_jitter = bool(noise_texture_jitter)
        self.hr_crop_size = int(hr_crop_size)
        self.scale = int(scale)
        # Stars-as-artifacts: a FRESH star realization is drawn and deposited
        # (HR deltas, before the PSF) on every visit in BOTH regimes. ``starless``
        # picks the TARGET — the starless scene (erase the injected stars) vs the
        # with-stars scene (reconstruct them). The activated stellar prior owns
        # the magnitude law and colour locus and, unless a density is passed,
        # the star density too: generation places the fixed validate/test stars
        # at that density, so training sees the same star population.
        self.starless = bool(starless)
        # Stars brighter than the stellar law (cap .. its bright end), DR1 counts.
        self.infield_bright_stars = bool(infield_bright_stars)
        self.infield_bright_mag_min = float(infield_bright_mag_min)
        self._bright_prior = load_off_field_prior() if self.infield_bright_stars else None
        self.inject_stars = bool(inject_stars)
        self.stellar_prior = (
            EmpiricalStellarPrior.from_payload(star_prior_payload)
            if star_prior_payload else None
        )
        if star_density_arcmin2 is None:
            star_density_arcmin2 = (
                stellar_prior_density_arcmin2(star_prior_payload)
                if star_prior_payload else Config.DEFAULT_STAR_DENSITY_ARCMIN2
            )
        self.star_density_arcmin2 = float(star_density_arcmin2)
        if (
            self.inject_stars
            and self.star_density_arcmin2 > 0.0
            and self.stellar_prior is None
        ):
            raise ValueError(
                "star injection requires an active empirical stellar prior"
            )
        self.pixel_scale_arcsec = float(pixel_scale_arcsec)
        self.target_fwhm_arcsec = validate_target_fwhm_arcsec(
            target_fwhm_arcsec)
        if self.crops_per_field < 1:
            raise ValueError("crops_per_field must be >= 1")
        if self.hr_crop_size < self.scale:
            raise ValueError("hr_crop_size must be positive and >= scale")
        if self.hr_crop_size % self.scale:
            raise ValueError("hr_crop_size must be divisible by the scale")
        if not 0.0 <= float(saturation_mask_prob) <= \
                Config.TRAIN_SATURATION_MASK_PROB_MAX:
            raise ValueError(
                "saturation_mask_prob must be in [0, "
                f"{Config.TRAIN_SATURATION_MASK_PROB_MAX:g}] for training"
            )
        self._sim = ObservationSimulator(
            psf_sets_by_band=psf_sets,
            config=ObservationSimulatorConfig(
                add_noise=add_noise, add_artifacts=add_artifacts,
                add_saturation=add_saturation,
                # Pool members are PRE-rotated: pick one at random per scene
                # (star-count weighted), never rotate at train time.
                randomize_psf=True, psf_unrotated_prob=1.0,
                # Learn a PSF distribution (polish-pub-style elastic warp).
                # Training gets a fresh draw per visit; generated validation
                # and test records use their own fixed, seeded draws.
                psf_warp_prob=float(psf_warp_prob),
                psf_warp_alpha_max=float(psf_warp_alpha_max),
                psf_warp_sigma=float(psf_warp_sigma),
                saturation_mask_prob=float(saturation_mask_prob),
                noise_texture_exposures=(
                    tuple(Config.NOISE_TEXTURE_JITTER_EXPOSURES)
                    if self.noise_texture_jitter else None),
                noise_texture_white_max=(
                    float(Config.NOISE_TEXTURE_JITTER_WHITE_MAX)
                    if self.noise_texture_jitter else 0.0),
                blank_pixels=self.blank_pixels,
                # Bright-star far field beyond the ePSF stamp, and the NISP
                # pedestal cut (both off by default).
                bright_star_far_field=bool(bright_star_far_field),
                nisp_psf_taper=bool(nisp_psf_taper),
                off_field_stars=bool(off_field_stars),
                bright_star_trails=bool(bright_star_trails) and self.blank_pixels is not None,
            ))
        # tf.data calls from several threads → per-call child RNGs, spawned
        # under a lock (SeedSequence.spawn is not thread-safe), used lock-free.
        self._seq = np.random.SeedSequence(seed)
        self._seq_lock = threading.Lock()

    def _rng(self) -> np.random.Generator:
        with self._seq_lock:
            child = self._seq.spawn(1)[0]
        return np.random.default_rng(child)

    def _inject_stars(self, canvas: np.ndarray, rng: np.random.Generator) -> None:
        """Deposit a fresh random star realization onto ``canvas`` in place."""
        if not self.inject_stars or self.star_density_arcmin2 <= 0.0:
            return
        side_arcmin = canvas.shape[0] * self.pixel_scale_arcsec / 60.0
        n_stars = int(rng.poisson(self.star_density_arcmin2 * side_arcmin ** 2))
        assert self.stellar_prior is not None
        inject_random_stars(
            canvas, rng, n_stars=n_stars,
            stellar_prior=self.stellar_prior)
        if self._bright_prior is not None:
            inject_bright_stars(
                canvas, rng, prior=self._bright_prior, stellar_prior=self.stellar_prior,
                mag_min=self.infield_bright_mag_min,
                pixel_scale_arcsec=self.pixel_scale_arcsec)

    def _blur_galaxies(self, field: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The clean galaxy field, smoothed on a ``galaxy_blur_prob`` share of visits.

        One Gaussian (FWHM ~ Uniform(0, max) arcsec, the same in every band)
        per visit, flux-conserving; called before the stars are drawn, so the
        stars stay sharp.
        """
        if self.galaxy_blur_prob <= 0.0 or rng.random() >= self.galaxy_blur_prob:
            return field
        fwhm = float(rng.uniform(0.0, self.galaxy_blur_fwhm_max_arcsec))
        return blur_target_array(field, fwhm, pixel_scale_arcsec=self.pixel_scale_arcsec)

    def _scale_galaxies(self, field: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The clean galaxy field, multiplied by s ~ LogUniform
        (``Config.TRAIN_GALAXY_FLUX_SCALE_RANGE``) on a ``galaxy_flux_scale_prob``
        share of visits; called before the stars are drawn, so stars keep
        their calibrated magnitudes. The random draw happens only when the
        knob is on, so a member without it sees the old RNG stream."""
        if self.galaxy_flux_scale_prob <= 0.0 or rng.random() >= self.galaxy_flux_scale_prob:
            return field
        lo, hi = Config.TRAIN_GALAXY_FLUX_SCALE_RANGE
        s = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return (field * np.float32(s)).astype(np.float32, copy=False)

    def _add_smooth_light(self, field: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The clean field plus a piece of one large smooth Sersic galaxy
        (:func:`~euclid_polish.training.smooth_light.smooth_light`, coloured
        like the scene's own light) on a ``smooth_light_prob`` share of
        visits; called before the stars are drawn. The random draw happens
        only when the knob is on, so a member without it sees the old RNG
        stream."""
        if self.smooth_light_prob <= 0.0 or rng.random() >= self.smooth_light_prob:
            return field
        extra = smooth_light(field.shape[:2], rng, pixel_scale_arcsec=self.pixel_scale_arcsec,
                             scale=self.scale, colour=field_colour(field))
        return (field + extra).astype(np.float32, copy=False)

    def _nisp_artefacts(self, lr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The LR input with real single-band NISP artefacts pasted in
        (``"real"``) and the viewer's single-band artefact mask applied
        (``"real"``, ``"mask"``), over the whole field; unchanged when off.
        Draws from ``rng`` only for ``"real"``."""
        if self.nisp_artefacts == "off":
            return lr
        if self._artefact_library is not None:
            lr = self._artefact_library.inject(lr, rng)
        return nisp_artefacts.mask_field(lr)[0]

    def crops(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        field = np.asarray(field, np.float32)
        if field.ndim != 3 or field.shape[-1] != len(Config.LR_INPUT_BAND_NAMES):
            raise ValueError(f"expected (H, W, 4) clean field, got {field.shape}")
        c, s = self.hr_crop_size, self.scale
        if field.shape[0] < c or field.shape[1] < c:
            raise ValueError(
                f"field {field.shape[:2]} smaller than the HR crop {c}")
        rng = self._rng()
        field = self._blur_galaxies(field, rng)
        field = self._scale_galaxies(field, rng)
        field = self._add_smooth_light(field, rng)

        # Keep stars on a separate sparse plane for target bookkeeping. They
        # share the scene's sampled, elastically deformed observation PSF. The
        # TARGET is what differs: starless → the ORIGINAL field; starfull →
        # field + star deltas.
        stars = np.zeros_like(field)
        self._inject_stars(stars, rng)
        hr_img = Image(data=field,
                       pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
                       band_names=Config.LR_INPUT_BAND_NAMES, is_clean=True)
        lr_img, hr_out = self._sim.process(
            hr_img, rng, star_hr_4ch=stars,
        )
        lr = np.asarray(lr_img.data, np.float32)      # (H/s, W/s, 4) w/ stars
        lr = self._nisp_artefacts(lr, rng)
        # Target, trimmed exactly as process trimmed its HR output so LR/HR stay
        # block-aligned: starless = the original field, starfull = process's
        # (with-stars) HR.
        ht, wt = hr_out.data.shape[:2]
        target = (field[:ht, :wt, :] if self.starless
                  else np.asarray(hr_out.data, np.float32))
        # Blur the complete target before selecting crops so the boundary of
        # an individual crop never becomes an artificial PSF edge.
        hr = blur_target_array(
            target, self.target_fwhm_arcsec,
            pixel_scale_arcsec=self.pixel_scale_arcsec,
        )

        lr_crops = np.empty((self.crops_per_field, c // s, c // s, lr.shape[-1]),
                            np.float32)
        hr_crops = np.empty((self.crops_per_field, c, c, hr.shape[-1]),
                            np.float32)
        max_x = (hr.shape[0] - c) // s * s
        max_y = (hr.shape[1] - c) // s * s
        for k in range(self.crops_per_field):
            # Block-aligned offsets — same alignment law as the record-mode
            # crop (_augment_multiband), so LR pixel (i,j) ↔ HR block.
            x = int(rng.integers(0, max_x + 1)) // s * s
            y = int(rng.integers(0, max_y + 1)) // s * s
            hr_crops[k] = hr[x: x + c, y: y + c, :]
            lr_crops[k] = lr[x // s: (x + c) // s, y // s: (y + c) // s, :]
        return lr_crops, hr_crops

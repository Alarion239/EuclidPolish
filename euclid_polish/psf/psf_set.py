"""The :class:`PSFSet` — an ordered ensemble of PSFs for one band.

The Euclid PSF varies across the focal plane. Rather than collapse a
band's star cutouts into one average ePSF, we cluster the stars
spatially and build **one ePSF per cluster**, giving K kernels that
sample the field's PSF variation. :class:`PSFSet` holds those K
:class:`PSF` kernels (all on the same grid, same shape, each sum=1)
and exposes:

  * :meth:`mean`   — the field-averaged PSF (a single :class:`PSF`).
  * :meth:`draw_sample` — draw what one synthetic scene sees: a cluster,
    weighted by its star count (few-star, noisier PSFs appear rarely), and
    with a configurable probability a roll of the telescope. Two clusters
    are never blended, because blended rolls have more diffraction spikes
    than a real PSF.
  * :meth:`apply_sample` — the kernel of this band for such a draw. One draw
    serves all bands, so that they share the place and the roll.
  * grid ops (:meth:`resampled_to`, :meth:`centre_cropped_to`,
    :meth:`recentred`) that map over the members and return a new set.
  * FITS I/O — a multi-extension file whose PrimaryHDU is the mean PSF, for
    programs that read one PSF, and whose ImageHDUs 1..K are the cluster
    kernels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, ClassVar, cast

import numpy as np
from astropy.io import fits

from euclid_polish.io.holdout import PSF_CLUSTER, in_part
from euclid_polish.provenance.fits import read_stamp_cards, write_stamp_cards
from euclid_polish.provenance.persistable import StampCarrier
from euclid_polish.provenance.records import Format
from euclid_polish.psf.core import (
    PSF,
    SIGNED_CARD,
    read_contains_pixel,
    resolve_pixel_scale,
    write_contains_pixel,
)
from euclid_polish.psf.wings import HaloLaw


@dataclass(frozen=True)
class PSFSample:
    """One scene's PSF draw, shared across all bands so the synthetic data is
    physically consistent (one pointing → one field position + one roll).

    ``index`` selects the cluster PSF (the band PSFSets share a common
    clustering + numbering, so the same index is the same field region in
    every band). ``angle`` is the telescope roll in degrees, or ``None`` for
    no rotation. ``warp_*`` optionally describes one replayable elastic
    deformation of the forward PSF. The same :class:`PSFSample` is applied to
    every band's set."""

    index: int
    angle: float | None = None
    # Optional elastic forward-model augmentation.  The same sample object is
    # applied across bands, so the seed couples their geometric deformation.
    warp_seed: int | None = None
    warp_alpha: float = 0.0
    warp_sigma: float = 3.0


@dataclass(eq=False, repr=False)
class PSFSet(StampCarrier):
    """An ordered ensemble of K :class:`PSF` kernels for one band.

    Parameters
    ----------
    psfs
        The K cluster PSFs. All must share ``pixel_scale`` and shape
        and be sum=1 normalized (the constructor does not enforce it;
        :meth:`from_psfs` / :meth:`from_fits` do).
    pixel_scale
        Arcsec/pixel of every member's grid (they all match).
    centroids
        Optional per-PSF ``(ra, dec)`` field centroid of the star
        cluster the kernel was built from — informational, written to
        the FITS headers for provenance.
    n_stars
        Optional per-PSF count of the stars its ePSF was built from.
        Used as the sampling weight (a PSF from few stars is noisier, so
        it should appear rarely). ``None`` → uniform sampling.
    oversampling
        Optional EPSFBuilder oversampling factor (shared by members).

    Immutability mirrors :class:`PSF`: every operation returns a NEW
    ``PSFSet``; members are never mutated in place. Two sets are equal only
    if they are the same object.
    """

    psfs: list[PSF]
    pixel_scale: float
    centroids: list[tuple[float, float]] | None = None
    n_stars: list[int] | None = None
    oversampling: int | None = None

    PROV_FORMAT: ClassVar[Format] = Format.FITS

    def __post_init__(self) -> None:
        if not self.psfs:
            raise ValueError("PSFSet needs at least one PSF")

    # Equality is identity, as for PSF.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def __repr__(self) -> str:
        count = "1 kernel" if self.n == 1 else f"{self.n} kernels"
        size = "x".join(str(n) for n in self.shape)
        return f"PSFSet({count}, {size} pixels, {self.pixel_scale:g} arcsec/pixel)"

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n(self) -> int:
        return len(self.psfs)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.psfs[0].shape

    @property
    def signed(self) -> bool:
        """Whether a member keeps the negative noise of its wings; see :class:`PSF`."""
        return any(p.signed for p in self.psfs)

    @property
    def contains_pixel(self) -> bool | None:
        """:attr:`PSF.contains_pixel` of the members, None if they do not agree."""
        values = {p.contains_pixel for p in self.psfs}
        return values.pop() if len(values) == 1 else None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_psfs(
        cls,
        psfs: list[PSF],
        *,
        centroids: list[tuple[float, float]] | None = None,
        n_stars: list[int] | None = None,
    ) -> PSFSet:
        """Build a set from a list of PSFs, normalizing each to sum=1.

        Requires all members to share pixel scale and shape — the mean
        and the sampling weights are only meaningful on a common grid.
        ``n_stars`` (per-PSF star counts) becomes the sampling weight.
        """
        if not psfs:
            raise ValueError("from_psfs needs at least one PSF")
        unit = [p.with_unit_sum() for p in psfs]
        scale = float(unit[0].pixel_scale)
        shape = unit[0].shape
        for p in unit[1:]:
            if abs(float(p.pixel_scale) - scale) > 1e-6:
                raise ValueError(
                    "all PSFs in a set must share pixel_scale "
                    f"({p.pixel_scale} != {scale})"
                )
            if p.shape != shape:
                raise ValueError(
                    f"all PSFs in a set must share shape ({p.shape} != {shape})"
                )
        return cls(
            psfs=unit,
            pixel_scale=scale,
            centroids=list(centroids) if centroids is not None else None,
            n_stars=[int(c) for c in n_stars] if n_stars is not None else None,
            oversampling=unit[0].oversampling,
        )

    # ------------------------------------------------------------------
    # Reductions / sampling
    # ------------------------------------------------------------------

    def mean(self) -> PSF:
        """Field-averaged PSF (plain mean of the members; sum=1).

        Valid because every member is sum=1 → the unweighted mean is
        also sum=1. Readers of a single kernel (inference forward op, viz)
        get it from ``HDU[0]``. Its ``fwhm_arcsec`` is measured from the averaged kernel (as the
        extractor measures each member), so it is available for a set
        loaded from any file, with or without HDU0's ``FWHM`` card.
        """
        stack = np.mean([np.asarray(p.data, dtype=np.float64)
                         for p in self.psfs], axis=0)
        mean = PSF(
            data=stack.astype(np.float32),
            pixel_scale=self.pixel_scale,
            oversampling=self.oversampling,
            signed=self.signed,
            contains_pixel=self.contains_pixel,
        ).with_unit_sum()
        return replace(mean, fwhm_arcsec=mean.measure_fwhm_arcsec())

    def _pick_weights(self) -> np.ndarray | None:
        """Per-PSF sampling probabilities ∝ star count, or ``None`` (→
        uniform) when no usable counts are present."""
        if (self.n_stars is not None and len(self.n_stars) == self.n
                and sum(self.n_stars) > 0):
            w = np.asarray(self.n_stars, dtype=np.float64)
            return w / w.sum()
        return None

    def draw_sample(
        self,
        rng: np.random.Generator,
        *,
        use_unrotated_prob: float = 0.3,
        angle_min: int = 1,
        angle_max: int = 359,
        warp_prob: float = 0.0,
        warp_alpha_max: float = 0.0,
        warp_sigma: float = 3.0,
    ) -> PSFSample:
        """Draw a :class:`PSFSample` (cluster index + roll) for one scene.

        1. Pick a cluster with probability **proportional to its star count**
           (``n_stars``); few-star, noisier PSFs appear rarely. Uniform when
           no counts are present.
        2. With probability ``use_unrotated_prob`` (default 0.3) no rotation.
        3. Otherwise a random integer roll in ``[angle_min, angle_max]``
           (default 1..359 — 0/360 is the identity, covered by step 2).
        4. Optionally draw an elastic warp with
           ``alpha ~ Uniform(0, warp_alpha_max)`` and a replay seed.

        Drawn ONCE per scene from a reference set and applied to every band
        via :meth:`apply_sample`, so all bands share the field position, roll,
        and warp realization.
        """
        warp_prob = float(warp_prob)
        warp_alpha_max = float(warp_alpha_max)
        warp_sigma = float(warp_sigma)
        if not 0.0 <= warp_prob <= 1.0:
            raise ValueError(f"warp_prob must be in [0, 1], got {warp_prob}")
        if warp_alpha_max < 0.0:
            raise ValueError(
                f"warp_alpha_max must be >= 0, got {warp_alpha_max}")
        if warp_sigma <= 0.0:
            raise ValueError(f"warp_sigma must be > 0, got {warp_sigma}")

        idx = int(rng.choice(self.n, p=self._pick_weights()))
        angle = (None if rng.random() < float(use_unrotated_prob)
                 else float(rng.integers(int(angle_min),
                                         int(angle_max) + 1)))
        warp_seed = None
        warp_alpha = 0.0
        if (warp_prob > 0.0 and warp_alpha_max > 0.0
                and rng.random() < warp_prob):
            # alpha ~ U(0, alpha_max), matching polish-pub.  Store a seed
            # rather than an array so one compact sample can be replayed by
            # all four band PSFSets.
            warp_alpha = float(rng.uniform(0.0, warp_alpha_max))
            warp_seed = int(rng.integers(0, np.iinfo(np.uint32).max,
                                         dtype=np.uint32))
        return PSFSample(index=idx, angle=angle, warp_seed=warp_seed,
                         warp_alpha=warp_alpha, warp_sigma=warp_sigma)

    def apply_sample(
        self,
        sample: PSFSample,
        *,
        rotation_order: int = 3,
        warp_displacement: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> PSF:
        """The kernel of this band for a draw: cluster ``sample.index``, rotated
        by the shared roll and optionally deformed by the shared elastic warp.

        A set with fewer members than ``sample.index`` gives its last one. With
        one member, it is the PSF of the whole field. With more, the band then
        shows another place of the focal plane than the bands that have them
        all; :class:`~euclid_polish.psf.model.EnsemblePSF` warns about such sets.
        """
        psf = self.psfs[min(int(sample.index), self.n - 1)]
        if sample.angle is not None:
            psf = psf.rotated(float(sample.angle), order=int(rotation_order))
        if sample.warp_seed is not None and sample.warp_alpha > 0.0:
            psf = psf.elastic_warp(
                sample.warp_alpha, sample.warp_sigma,
                seed=int(sample.warp_seed), order=1,
                displacement=warp_displacement,
            )
        return psf

    # ------------------------------------------------------------------
    # Grid operations — map over members, return a new PSFSet
    # ------------------------------------------------------------------

    def _with_psfs(
        self, psfs: list[PSF], pixel_scale: float | None = None
    ) -> PSFSet:
        """Return a new PSFSet with replaced ``psfs``, copying all sidecar fields.

        ``pixel_scale`` overrides the stored value (use for :meth:`resampled_to`
        where the scale changes); omit to keep the current scale.
        """
        result = PSFSet(
            psfs=psfs,
            pixel_scale=float(pixel_scale) if pixel_scale is not None
                        else self.pixel_scale,
            centroids=self.centroids,
            n_stars=self.n_stars,
            oversampling=self.oversampling,
        )
        if self.stamp is not None:
            result = result.with_stamp(self.stamp)
        return result

    def of_part(self, part: str) -> PSFSet:
        """The clusters of one part of :mod:`euclid_polish.io.holdout`, by their position in this set.

        Raises
        ------
        ValueError
            If no cluster is in the part, as for a band without measured clusters.
        """
        chosen = [index for index in range(self.n) if in_part(PSF_CLUSTER, index, part)]
        if len(chosen) == self.n:
            return self
        if not chosen:
            raise ValueError(f"none of the {self.n} PSF cluster(s) of this set belongs to the {part} part")
        result = PSFSet(
            psfs=[self.psfs[index] for index in chosen], pixel_scale=self.pixel_scale,
            centroids=None if self.centroids is None else [self.centroids[index] for index in chosen],
            n_stars=None if self.n_stars is None else [self.n_stars[index] for index in chosen],
            oversampling=self.oversampling)
        return result if self.stamp is None else result.with_stamp(self.stamp)

    def resampled_to(self, target_pixel_scale: float) -> PSFSet:
        """:meth:`PSF.resampled_to` on every member."""
        out = [p.resampled_to(target_pixel_scale) for p in self.psfs]
        return self._with_psfs(out, pixel_scale=target_pixel_scale)

    def background_cleaned(self) -> PSFSet:
        """Apply the wing-preserving radial taper of :meth:`PSF.background_cleaned` (defaults in
        ``psf.core``) to every member."""
        return self._with_psfs([p.background_cleaned() for p in self.psfs])

    def as_signed(self) -> PSFSet:
        """The set with every member marked :attr:`PSF.signed`, so that no roll or warp clips it."""
        if all(p.signed for p in self.psfs):
            return self
        return self._with_psfs([replace(p, signed=True) for p in self.psfs])

    def halo_matched(self, law: HaloLaw) -> PSFSet:
        """:meth:`PSF.halo_matched` on every member: each kernel has its own pedestal."""
        return self._with_psfs([p.halo_matched(law) for p in self.psfs])

    def radially_tapered(self, r_in_arcsec: float, r_out_arcsec: float, *,
                         crop: bool = True) -> PSFSet:
        """:meth:`PSF.radially_tapered` on every member (weights kept)."""
        return self._with_psfs([p.radially_tapered(r_in_arcsec, r_out_arcsec, crop=crop)
                                for p in self.psfs])

    def centre_cropped_to(self, side: int, *, renormalise: bool = True) -> PSFSet:
        out = [p.centre_cropped_to(side, renormalise=renormalise)
               for p in self.psfs]
        return self._with_psfs(out)

    def recentred(self, *, on: str = "peak", subpixel: bool = True) -> PSFSet:
        out = [p.recentred(on=on, subpixel=subpixel) for p in self.psfs]
        return self._with_psfs(out)

    # ------------------------------------------------------------------
    # I/O — multi-extension FITS (PrimaryHDU = mean, ImageHDUs = clusters)
    # ------------------------------------------------------------------

    def save(self, output_dir: str, filename: str) -> str:
        """Write the set as a multi-extension FITS file.

        ``HDU[0]`` (Primary) is the **mean** PSF, sum=1, with its measured
        ``FWHM`` card — so every existing reader that does
        ``PSF.from_fits`` / ``load_band_psf`` transparently gets a single
        representative PSF. ``HDU[1..K]`` are the cluster kernels (sum=1)
        with provenance headers.
        """
        os.makedirs(output_dir, exist_ok=True)
        fits_path = os.path.join(output_dir, filename)

        mean = self.mean()
        primary = fits.PrimaryHDU(data=mean.data.astype(np.float32))
        primary.header["PXSCALE"] = (
            float(self.pixel_scale), "Pixel scale (arcsec/pixel)")
        primary.header["NPSF"] = (int(self.n), "Number of cluster PSFs")
        if self.oversampling is not None:
            primary.header["OVERSAMP"] = (
                int(self.oversampling), "EPSFBuilder oversampling factor")
        if mean.fwhm_arcsec is not None:
            primary.header["FWHM"] = (
                float(mean.fwhm_arcsec), "Mean PSF FWHM (arcsec)")
        if mean.signed:
            primary.header["SIGNED"] = SIGNED_CARD
        write_contains_pixel(primary.header, mean)
        primary.header["COMMENT"] = (
            "PSFSet: HDU0=mean (sum=1), HDU1..N=cluster PSFs (sum=1).")
        if self.stamp is not None:
            write_stamp_cards(primary.header, self.stamp)

        hdus: list[fits.PrimaryHDU | fits.ImageHDU] = [primary]
        for i, psf in enumerate(self.psfs):
            unit = psf.with_unit_sum()
            hdu = fits.ImageHDU(data=unit.data.astype(np.float32),
                                name=f"PSF{i:03d}")
            hdu.header["PXSCALE"] = (
                float(unit.pixel_scale), "Pixel scale (arcsec/pixel)")
            if unit.oversampling is not None:
                hdu.header["OVERSAMP"] = (int(unit.oversampling),
                                          "EPSFBuilder oversampling factor")
            if unit.fwhm_arcsec is not None:
                hdu.header["FWHM"] = (float(unit.fwhm_arcsec),
                                      "Measured FWHM (arcsec)")
            if unit.signed:
                hdu.header["SIGNED"] = SIGNED_CARD
            write_contains_pixel(hdu.header, unit)
            if self.centroids is not None and i < len(self.centroids):
                ra, dec = self.centroids[i]
                hdu.header["RA"] = (float(ra), "Cluster centroid RA (deg)")
                hdu.header["DEC"] = (float(dec), "Cluster centroid Dec (deg)")
            if self.n_stars is not None and i < len(self.n_stars):
                hdu.header["NSTARS"] = (int(self.n_stars[i]),
                                        "Stars the ePSF was built from")
            hdus.append(hdu)

        fits.HDUList(hdus).writeto(fits_path, overwrite=True)
        return fits_path

    @classmethod
    def from_fits(
        cls,
        fits_path: str | os.PathLike[str],
        *,
        normalise: bool = True,
        pixel_scale: float | None = None,
        ext: int | str | None = None,
    ) -> PSFSet:
        """Read the kernels of a FITS file.

        Parameters
        ----------
        fits_path : path-like
            The file. The first image of a file with several is taken as their mean and skipped, as
            :meth:`save` writes it; a file with one image gives a set of one.
        normalise : bool, optional
            Scale every kernel to unit sum.
        pixel_scale : float, optional
            Pixel scale of every kernel in arcsec. It takes precedence over the header. By default it is
            read from ``PXSCALE`` or ``PIXSCALE`` of each extension, then of the primary header.
        ext : int or str, optional
            Read only this extension and return a set of one.

        Returns
        -------
        PSFSet

        Raises
        ------
        ValueError
            If the pixel scale is neither given nor in the header, or a kernel cannot be normalized.
        OSError
            If the file or the extension has no image.
        """
        members: list[PSF] = []
        centroids: list[tuple[float, float]] = []
        star_counts: list[int] = []
        have_centroids = False
        have_counts = False
        stamp = None
        with fits.open(fits_path) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0])
            stamp = read_stamp_cards(primary.header)
            image_hdus: list[fits.PrimaryHDU | fits.ImageHDU] = []
            for raw_hdu in hdul if ext is None else [hdul[ext]]:
                hdu = cast(fits.PrimaryHDU | fits.ImageHDU, raw_hdu)
                if hdu.data is not None:
                    image_hdus.append(hdu)
            if not image_hdus:
                raise OSError(f"PSF FITS has no image data: {fits_path}")
            cluster_hdus = image_hdus[1:] if len(image_hdus) > 1 else image_hdus
            for h in cluster_hdus:
                data = np.asarray(h.data, dtype=np.float32)
                scale = resolve_pixel_scale(
                    pixel_scale, f"{fits_path} [{h.name or 'PRIMARY'}]", h.header, primary.header)
                oversamp = (
                    int(cast(Any, h.header["OVERSAMP"]))
                    if "OVERSAMP" in h.header else None
                )
                fwhm = (
                    float(cast(Any, h.header["FWHM"]))
                    if "FWHM" in h.header else None
                )
                member = PSF(data=data, pixel_scale=scale, fwhm_arcsec=fwhm, oversampling=oversamp,
                             signed=bool(h.header.get("SIGNED", False)),
                             contains_pixel=read_contains_pixel(h.header))
                members.append(member.with_unit_sum(f"the PSF {h.name or 'PRIMARY'} of {fits_path}")
                               if normalise else member)
                if "RA" in h.header and "DEC" in h.header:
                    centroids.append((
                        float(cast(Any, h.header["RA"])),
                        float(cast(Any, h.header["DEC"])),
                    ))
                    have_centroids = True
                else:
                    centroids.append((float("nan"), float("nan")))
                if "NSTARS" in h.header:
                    star_counts.append(int(cast(Any, h.header["NSTARS"])))
                    have_counts = True
                else:
                    star_counts.append(0)
        result = cls(
            psfs=members,
            pixel_scale=float(members[0].pixel_scale),
            centroids=centroids if have_centroids else None,
            n_stars=star_counts if have_counts else None,
            oversampling=members[0].oversampling,
        )
        if stamp is not None:
            result = result.with_stamp(stamp)
        return result

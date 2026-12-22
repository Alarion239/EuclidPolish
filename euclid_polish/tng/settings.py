"""The TNG switches: which galaxies of the atlas count, and which of their light is used.

They change pixels, so a scene configuration records them (``SkySimulatorConfig.tng``) and passes them to the
renderer, the atlas and the radius manifest. Job scripts set the first two with environment variables, which
:meth:`TNGSettings.from_environment` reads where a configuration is made, never in a worker.
"""

from __future__ import annotations

from dataclasses import dataclass

from euclid_polish.settings import read_flag

FROM_FIRST_RING = "from_first_ring"
FROM_CENTER = "from_center"
#: The values of :attr:`TNGSettings.halflight_radius`.
HALFLIGHT_RADII = (FROM_FIRST_RING, FROM_CENTER)


@dataclass(frozen=True)
class TNGSettings:
    """How the TNG atlas is read.

    Parameters
    ----------
    star_mask : bool
        Keep the dusty light only where a dust-free twin has light, plus a smooth glow around it
        (``Config.Tng.SCATTER_GLOW_*``). Off: use the dusty frames whole. The renderer's identity and the
        version of the radius manifest follow it.
    require_dust_free : bool
        A galaxy without dust-free twins is an error and not part of the atlas (generation jobs set it). Off:
        its frames are used unmasked (local atlases, tests). The twins measure the dust box and, with
        ``star_mask``, mask the frames.
    halflight_radius : {"from_first_ring", "from_center"}
        Where the half-light radius of a donor is counted from. The radius manifest counts it from the outer
        edge of the first ring, one native pixel (100 pc) from the center, so it is that much too small: 26%
        for the smallest donor and 2.0% for the median one. A galaxy rendered with it gets larger than its
        drawn radius by the same share. ``"from_center"`` adds the pixel when the manifest is read; the
        manifest stays as it is. What remains is the error of counting in whole rings, up to 0.15 pixels.

    Raises
    ------
    ValueError
        For another ``halflight_radius``.

    Examples
    --------
    >>> TNGSettings()
    TNGSettings(star_mask=False, require_dust_free=False, halflight_radius='from_first_ring')
    """

    star_mask: bool = False
    require_dust_free: bool = False
    halflight_radius: str = FROM_FIRST_RING

    def __post_init__(self) -> None:
        if self.halflight_radius not in HALFLIGHT_RADII:
            raise ValueError(f"halflight_radius must be one of {', '.join(HALFLIGHT_RADII)}, "
                             f"got {self.halflight_radius!r}")

    @classmethod
    def from_environment(cls) -> TNGSettings:
        """The switches in ``EUCLID_POLISH_TNG_STAR_MASK`` and ``EUCLID_POLISH_TNG_REQUIRE_DUST_FREE`` now.

        A variable that is not set is off; the words are those of every flag (:func:`read_flag`).

        Raises
        ------
        ValueError
            If a variable holds a word that is not a flag.
        """
        return cls(star_mask=read_flag("EUCLID_POLISH_TNG_STAR_MASK"),
                   require_dust_free=read_flag("EUCLID_POLISH_TNG_REQUIRE_DUST_FREE"))


__all__ = ["FROM_CENTER", "FROM_FIRST_RING", "HALFLIGHT_RADII", "TNGSettings"]

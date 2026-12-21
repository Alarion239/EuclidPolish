"""The TNG switches: which galaxies of the atlas count, and which of their light is used.

Both change pixels, so a scene configuration records them (``SkySimulatorConfig.tng``) and passes them to the
renderer, the atlas and the radius manifest. Job scripts set them with environment variables, which
:meth:`TNGSettings.from_environment` reads where a configuration is made, never in a worker.
"""

from __future__ import annotations

from dataclasses import dataclass

from euclid_polish.settings import read_flag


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

    Examples
    --------
    >>> TNGSettings()
    TNGSettings(star_mask=False, require_dust_free=False)
    """

    star_mask: bool = False
    require_dust_free: bool = False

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


__all__ = ["TNGSettings"]

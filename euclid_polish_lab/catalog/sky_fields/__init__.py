"""Choosing and downloading fields of real Euclid sky that are not centered on a cataloged object.

* :mod:`.four_band`: one file with the four bands per random position of a disk.
* :mod:`.vis_samples`: one large VIS field per mosaic around the stars of the Q1 deep fields, with a manifest
  that a later run resumes. The noise of the observation is measured on them.

:mod:`.pointings` draws the positions, :mod:`.mosaics` finds the mosaic that holds a whole cutout, and
:mod:`.parent_cutout` downloads a cutout of it.
"""

"""Evaluation of the super-resolution models.

The runners (:mod:`.catalog_runner`, :mod:`.grouped_runner`, :mod:`.synthetic_runner`) reconstruct real
sources and synthetic fields with the production model (:mod:`.production_model`) and write images and
metrics per object. Other modules measure one quantity each, such as :mod:`.knee_psnr`,
:mod:`.power_spectrum`, :mod:`.flux_conservation` or :mod:`.jwst_resolution`.
"""

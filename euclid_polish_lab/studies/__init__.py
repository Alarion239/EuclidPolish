"""Model studies: frozen comparisons of models for the paper.

A study freezes what a comparison measured into an immutable record that
outlives the models (archiving a model never touches a study). A battery
study keeps the results, the report and the figures of one run of
``scripts/model_battery.py``. Studies of an ensemble, whose numbers are
per-field PSNR curves of every member, open the same way; their attached
sky fields are stored on holylabs and fetched on demand.

* :mod:`~euclid_polish_lab.studies.store` — the study store (manifest, numbers,
  sidecars, guarded delete, remote locations);
* :mod:`~euclid_polish_lab.studies.battery` — freezing a battery run;
* :mod:`~euclid_polish_lab.studies.fields` — the verified fetch of attached
  fields;
* :mod:`~euclid_polish_lab.studies.cache` — the local fetched-field cache (LRU,
  disk margin);
* :mod:`~euclid_polish_lab.studies.stats` — paired bootstrap and group bands;
* :mod:`~euclid_polish_lab.studies.render` — publication figures + their CSVs.
"""

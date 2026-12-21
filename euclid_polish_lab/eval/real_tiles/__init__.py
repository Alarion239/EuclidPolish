"""Tiles of the real sky on this machine, from every source that has some.

* :mod:`.tile_entry` — one tile: identity, position, bands and pixels;
* :mod:`.listing` — the tiles of every source, listed once and read by name;
* :mod:`.tile_source` — what every source offers; :mod:`.nexus`, :mod:`.pairs`, :mod:`.cached_tiles`,
  :mod:`.cached_fields`, :mod:`.archive_tiles`, :mod:`.catalog_targets` and :mod:`.poster` are the sources;
* :mod:`.archive_fields`, :mod:`.archive_manifest` — the collection of archive fields and its rules;
* :mod:`.tile_results` — the model outputs of a tile, :mod:`.legacy_outputs` those outside the output store;
* :mod:`.headers`, :mod:`.fits_images` — WCS headers and images of downloaded FITS files.
"""

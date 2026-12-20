"""The science image of one JWST observation from the ESA or the MAST archive."""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from astroquery.esa.jwst import Jwst
from astroquery.mast import Observations

from euclid_polish.catalog import downloaded_fits
from euclid_polish.io.archive_values import row_value, table_rows, text_of

_IMAGE_SUFFIXES = (".fits", ".fits.gz", ".fit", ".fit.gz")


def _choose_jwst_product(rows: Iterable[Mapping[str, Any]]) -> str:
    """Prefer a calibrated/resampled 2-D image over ramps and metadata."""
    names = []
    for row in rows:
        name = text_of(row_value(row, "filename", "file_name", "productFilename", "product_filename"))
        if name.lower().endswith(_IMAGE_SUFFIXES):
            names.append(name)
    if not names:
        raise RuntimeError("JWST archive returned no FITS science image product")
    def rank(name: str) -> tuple[int, int, str]:
        lower = name.lower()
        if "_i2d" in lower:
            priority = 0
        elif "_drz" in lower or "_drc" in lower:
            priority = 1
        elif "_cal" in lower:
            priority = 2
        elif "_rate" in lower or "_uncal" in lower:
            priority = 4
        else:
            priority = 3
        return priority, len(name), name
    return sorted(names, key=rank)[0]


def _download_jwst_esa(observation_id: str, destination: Path) -> str:
    products = Jwst.get_product_list(
        # Detector-level rows cannot request a synthetic level-3 product;
        # ask ESA for every level it actually associates with this observation
        # and let ``_choose_jwst_product`` prefer the best available image.
        observation_id=observation_id, cal_level="ALL", product_type="science",
    )
    if products is None:
        raise RuntimeError("ESA returned no JWST product table")
    product_name = _choose_jwst_product(
        table_rows(products),
    )
    # astroquery's ESA JWST client writes the requested filename in the
    # process working directory; copy it immediately into our transaction.
    downloaded = Jwst.get_product(file_name=product_name)
    downloaded_fits.copy_downloaded(downloaded, destination)
    with contextlib.suppress(OSError):
        Path(str(downloaded)).unlink()
    return product_name


def _download_jwst_mast(observation_id: str, destination: Path) -> str:
    products = Observations.get_product_list(  # pyright: ignore[reportAttributeAccessIssue] - made at run time
        observation_id)
    if products is None:
        raise RuntimeError("MAST returned no JWST product table")
    rows = table_rows(products)
    product_name = _choose_jwst_product(rows)
    selected = [
        row for row in products
        if text_of(row_value(row, "productFilename", "product_filename")) == product_name
    ]
    downloaded = Observations.download_products(
        selected or products[:1], download_dir=str(destination.parent), mrp_only=False,
    )
    if downloaded is None:
        raise RuntimeError("MAST returned no download manifest")
    paths = [Path(str(value)) for value in downloaded["Local Path"] if Path(str(value)).exists()]
    if not paths:
        raise RuntimeError("MAST returned no local JWST product path")
    shutil.copy2(paths[0], destination)
    return product_name


def download_jwst(archive: str, observation_id: str, destination: Path) -> str:
    if archive == "mast":
        return _download_jwst_mast(observation_id, destination)
    if archive == "esa":
        return _download_jwst_esa(observation_id, destination)
    raise ValueError(f"unsupported JWST archive {archive!r}")

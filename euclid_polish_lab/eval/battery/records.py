"""The synthetic test records that a battery run reads."""
from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.image import Image
from euclid_polish_lab.eval.stored_models import score_store, scoring
from euclid_polish_lab.io import fasrc_cache


@dataclass(frozen=True)
class SyntheticRecords:
    """The folder of the test records and what the console's score says about them."""

    folder: str                     # holds dirty_test, hr_test, clean_test and sources_test.csv
    identity: dict[str, Any]        # the score's test fields, records, target and knees

    @classmethod
    def at(cls, folder: str | None = None) -> SyntheticRecords:
        """The records in ``folder``; those of the console for ``None``.

        The identity follows the records, so that a result measured on others is never taken for theirs.
        """
        identity = score_store.score_identity()
        if folder is None:
            return cls(fasrc_cache.records_local_dir(), identity)
        if not os.path.isdir(folder):
            raise ValueError(f"no test records directory {folder!r}")
        folder = os.path.abspath(folder)
        return cls(folder, {**identity, "records_fp": score_store.test_records_fingerprint(folder)})

    @property
    def fingerprint(self) -> str | None:
        return self.identity["records_fp"]

    @property
    def target_fwhm(self) -> float:
        """FWHM (arcsec) of the target PSF."""
        return float(self.identity["target_psf_fwhm_arcsec"])

    def fields(self, limit: int | None = None) -> Iterator[tuple[int, np.ndarray, Image]]:
        """``(index, LR (255, 255, 4), HR record)`` of the score's test fields."""
        yield from scoring.field_pairs(self.folder, list(self.identity["indices"])[:limit])

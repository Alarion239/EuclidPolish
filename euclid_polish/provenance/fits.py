"""Embed a :class:`Stamp` in a FITS header, and read it back.

Four cards carry the compact identity (the full record lives in the sidecar).
Keys have at most 8 characters and values are 7-bit ASCII, as FITS requires;
8-hex ids satisfy both. The functions take any astropy ``Header``, so this
module imports no astropy of its own.
"""

from __future__ import annotations

from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp

# One FITS card holds 68 characters of text. Ids are 8 characters and a comma,
# so the card keeps the first parents that fit whole; the sidecar keeps all.
_CARD_CHARS = 68


def write_stamp_cards(header, stamp: Stamp) -> None:
    """Write a stamp's identity to ``header`` (PROVID/PRODBY/PROVPAR/PROVSCHM).

    ``PROVPAR`` keeps the first seven parent ids; the sidecar record has all
    of them.
    """
    header["PROVID"] = (str(stamp.id), "Provenance id (8-hex)")
    if stamp.produced_by is not None:
        header["PRODBY"] = (str(stamp.produced_by), "Producing run id")
    if stamp.parents:
        kept = ""
        for parent in stamp.parents:
            longer = f"{kept},{parent}" if kept else str(parent)
            if len(longer) > _CARD_CHARS:
                break
            kept = longer
        # A comment beyond the 80 columns of the card would be cut with a warning.
        header["PROVPAR"] = (kept, "Parent ids (comma-sep)" if len(kept) <= 40 else "")
    header["PROVSCHM"] = (int(stamp.schema_version), "Provenance schema version")


def read_stamp_cards(header) -> Stamp | None:
    """The stamp in ``header``, or ``None`` without a ``PROVID`` card.

    Malformed parent or producer ids are skipped: files written with a
    ``PROVPAR`` cut in the middle of an id must still open.
    """
    if "PROVID" not in header:
        return None
    parents = tuple(
        parent for parent in map(_id_or_none, str(header.get("PROVPAR", "")).split(","))
        if parent is not None)
    produced_by = _id_or_none(str(header["PRODBY"])) if "PRODBY" in header else None
    return Stamp(
        id=ProvId(str(header["PROVID"]).strip()),
        produced_by=produced_by,
        parents=parents,
        schema_version=int(header.get("PROVSCHM", 3)),
    )


def _id_or_none(text: str) -> ProvId | None:
    """The id in ``text``, or ``None`` when it is not a valid one."""
    try:
        return ProvId(text.strip())
    except ValueError:
        return None

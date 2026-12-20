"""Which Euclid bands the images of a file hold."""

from __future__ import annotations

import re
from typing import Any

from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.io.tolerant import comma_list

BAND_NAMES: tuple[str, ...] = tuple(Config.LR_INPUT_BAND_NAMES)
_BAND_SUFFIX = re.compile(r"^(?P<prefix>.*?)(?P<band>VIS|Y_E|J_E|H_E)$", re.IGNORECASE)
#: Bare NISP letters (``Y``, ``LR_J``, ``NISP_H``, ``LR_NIR_Y``): upper case
#: and the whole name or after a separator, so ``DEPTH`` is no band.
_NIR_SUFFIX = re.compile(r"^(?P<prefix>(?:.*?[_\- ])??)(?:NISP_|NIR_)?(?P<band>[YJH])$")
_FILTER_NIR = re.compile(r"^(?:NISP|NIR)?[_\- ]?(?P<band>[YJH])(?:_E)?$")


def band_list(header: fits.Header, primary: fits.Header | None, n: int) -> tuple[list[str] | None, bool]:
    """Band names of an ``n``-plane cube: the ``BANDS`` card (own, else the
    primary's), else the four Euclid bands for an unlabelled 4-plane cube
    (``assumed``); ``None`` when the planes are not bands."""
    for source in (header, primary):
        raw = (source or {}).get("BANDS")
        if raw:
            names = comma_list(raw)
            if len(names) == n and all(b in BAND_NAMES for b in names):
                return names, False
    if n == len(BAND_NAMES):
        return list(BAND_NAMES), True
    return None, False


def band_suffix(name: str) -> tuple[str, str] | None:
    """``(prefix, Euclid band)`` of an HDU name ending in a band: ``LR_VIS``,
    ``SR_J_E``, or a bare NISP letter (``Y``, ``LR_NISP_H``) → ``Y_E`` ..."""
    match = _BAND_SUFFIX.match(name or "")
    if match:
        band = match.group("band").upper()
        return (match.group("prefix"), band) if band in BAND_NAMES else None
    match = _NIR_SUFFIX.match(name or "")
    if match:
        band = f"{match.group('band')}_E"
        return (match.group("prefix"), band) if band in BAND_NAMES else None
    return None


def _band_of_filter(value: object) -> str | None:
    """A ``FILTER`` card value as a Euclid band (``VIS``, ``Y_E``, ``NISP_Y``, ``J``)."""
    filt = str(value or "").strip().upper()
    if filt in BAND_NAMES:
        return filt
    match = _FILTER_NIR.match(filt)
    if match:
        band = f"{match.group('band')}_E"
        return band if band in BAND_NAMES else None
    return None


def band_of_2d(header: fits.Header, name: str) -> str | None:
    """The Euclid band of a 2-D image HDU (``FILTER`` card or name suffix)."""
    band = _band_of_filter(header.get("FILTER"))
    if band:
        return band
    suffix = band_suffix(name)
    return suffix[1] if suffix else None


def band_groups(hdus: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sets of 2-D image HDUs named ``<prefix><band>`` (or with a ``FILTER``
    band) covering all four Euclid bands with one shape → one colour cube."""
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for hdu in hdus:
        if hdu.get("type") != "image" or hdu.get("ndim") != 2:
            continue
        suffix = band_suffix(hdu["name"])
        band = hdu.get("band")
        if not band:
            continue
        prefix = suffix[0] if suffix else ""
        groups.setdefault(prefix.upper(), {}).setdefault(band, hdu)
    out = []
    for prefix, members in groups.items():
        if set(members) != set(BAND_NAMES):
            continue
        shapes = {tuple(members[b]["shape"]) for b in BAND_NAMES}
        if len(shapes) != 1:
            continue
        first = members[BAND_NAMES[0]]
        label = prefix.rstrip("_- ") or "bands"
        out.append({
            "id": f"b:{prefix}", "prefix": prefix, "label": f"{label} · 4-band colour",
            "hdus": [members[b]["index"] for b in BAND_NAMES], "bands": list(BAND_NAMES),
            "shape": list(first["shape"]), "wcs": first.get("wcs"),
            "bunit": first.get("bunit", ""),
        })
    return out

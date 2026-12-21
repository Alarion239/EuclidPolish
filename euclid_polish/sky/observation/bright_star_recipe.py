"""The setting ``bright_stars`` of training and generation: which parts of the bright-star model are on."""

from __future__ import annotations

#: Brightest VIS magnitude (AB) of the in-field bright stars when a recipe does not give one. The target
#: shows them as huge point sources, hence VIS 9: about one brighter star per 700 fields.
TRAIN_INFIELD_BRIGHT_MAG_MIN = 9.0

#: Pieces of a ``bright_stars`` recipe, in canonical order.
RECIPE_PIECES = ("far", "nisp_taper", "off_field", "trails", "infield")

#: ``on``: far field, the NISP taper (real stars have ~1% of their NISP light
#: at 10-26", the untapered ePSFs 7-9%), off-field stars, trails, in-field
#: stars down to VIS 9. It is the most realistic recipe but not the training
#: default, because models trained with it remove more light from the cores of
#: bright galaxies; see docs/decisions/forward_model.md.
RECIPE_ON = "far,nisp_taper,off_field,trails,infield=9"


def parse_bright_star_recipe(recipe: str | None) -> dict:
    """Turn the setting ``bright_stars`` into switches of the forward model.

    Parameters
    ----------
    recipe : str or None
        ``"off"``, ``"on"`` (:data:`RECIPE_ON`), or a comma-separated list of ``far`` (the far field),
        ``nisp_taper``, ``off_field`` (needs ``far``), ``trails`` (needs blank pixels, which the caller
        checks) and ``infield`` or ``infield=<brightest VIS magnitude>``. None and the empty string mean
        ``"off"``.

    Returns
    -------
    dict
        Arguments of :class:`~euclid_polish.training.forward_onthefly.OnTheFlyForward`:
        ``bright_star_far_field``, ``nisp_psf_taper``, ``off_field_stars``, ``bright_star_trails``,
        ``infield_bright_stars`` and ``infield_bright_mag_min``, which is None if the recipe does not give it.

    Raises
    ------
    ValueError
        If a piece is unknown, the magnitude is outside [5, 12), or ``off_field`` comes without ``far``.
    """
    out = {"bright_star_far_field": False, "nisp_psf_taper": False, "off_field_stars": False,
           "bright_star_trails": False, "infield_bright_stars": False,
           "infield_bright_mag_min": None}
    text = (recipe or "off").strip().lower()
    if text in ("", "off", "none"):
        return out
    if text == "on":
        text = RECIPE_ON
    for raw in text.split(","):
        item = raw.strip()
        name, _, value = item.partition("=")
        if name not in RECIPE_PIECES or (value and name != "infield"):
            raise ValueError(f"bright_stars: unknown piece {item!r} (pieces: "
                             f"{', '.join(RECIPE_PIECES)}, infield=<VIS cap>, 'on' or 'off')")
        if name == "far":
            out["bright_star_far_field"] = True
        elif name == "nisp_taper":
            out["nisp_psf_taper"] = True
        elif name == "off_field":
            out["off_field_stars"] = True
        elif name == "trails":
            out["bright_star_trails"] = True
        else:
            out["infield_bright_stars"] = True
            if value:
                try:
                    cap = float(value)
                except ValueError as exc:
                    raise ValueError("bright_stars: infield cap must be a VIS magnitude, "
                                     f"got {value!r}") from exc
                if not 5.0 <= cap < 12.0:
                    raise ValueError(f"bright_stars: infield cap must be in [5, 12), got {cap:g}")
                out["infield_bright_mag_min"] = cap
    if out["off_field_stars"] and not out["bright_star_far_field"]:
        raise ValueError("bright_stars: off_field needs far")
    return out


def bright_star_kwargs(recipe: str | None) -> dict:
    """Return the switches of :func:`parse_bright_star_recipe` with the brightest star always set.

    Without a magnitude in the recipe it is :data:`TRAIN_INFIELD_BRIGHT_MAG_MIN`.
    """
    kw = parse_bright_star_recipe(recipe)
    if kw["infield_bright_mag_min"] is None:
        kw["infield_bright_mag_min"] = TRAIN_INFIELD_BRIGHT_MAG_MIN
    return kw


def canonical_bright_star_recipe(recipe: str | None, *, default_cap: float) -> str:
    """Write a ``bright_stars`` recipe in its one standard form, for records and comparisons.

    Parameters
    ----------
    recipe : str or None
        As for :func:`parse_bright_star_recipe`.
    default_cap : float
        Brightest VIS magnitude of ``infield`` if the recipe does not give one.

    Returns
    -------
    str
        ``"off"``, or the pieces in the order of :data:`RECIPE_PIECES`, with the magnitude written out.
    """
    kw = parse_bright_star_recipe(recipe)
    names = [("far", "bright_star_far_field"), ("nisp_taper", "nisp_psf_taper"),
             ("off_field", "off_field_stars"), ("trails", "bright_star_trails")]
    parts = [p for p, k in names if kw[k]]
    if kw["infield_bright_stars"]:
        cap = kw["infield_bright_mag_min"]
        parts.append(f"infield={default_cap if cap is None else cap:g}")
    return ",".join(parts) if parts else "off"

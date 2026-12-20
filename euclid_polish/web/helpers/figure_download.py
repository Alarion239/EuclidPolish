"""Figures that a view renders on request, in the format and resolution of the address."""

from __future__ import annotations

import io
from collections.abc import Callable

from flask import Response, abort, request, send_file

from euclid_polish.io.tolerant import truthy

_MIME_TYPES = {"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml"}


def requested_flag(name: str) -> bool:
    """Whether the address sets the argument ``name`` (``1``, ``true``, ``yes``, ``on``)."""
    return truthy(request.args.get(name, ""))


def requested_format() -> str:
    """The ``format`` of the address, png without one; another format is refused with 400."""
    image_format = (request.args.get("format") or "png").strip().lower()
    if image_format not in _MIME_TYPES:
        abort(400, description="format must be png, pdf or svg")
    return image_format


def send_figure(render: Callable[[int], bytes], image_format: str, *, name: str, what: str) -> Response:
    """Render a figure and send it as a download, or for display with ``inline=1``.

    Parameters
    ----------
    render : callable
        Returns the image file for a resolution in dpi.
    image_format : str
        The format that ``render`` writes.
    name : str
        File name of the download without its extension.
    what : str
        The figure in the words of the refusal, such as ``"the galaxy plate"``.
    """
    try:
        figure = render(int(request.args.get("dpi", "300")))
    except (TypeError, ValueError) as exc:
        abort(400, description=f"could not render {what}: {exc}")
    return send_file(
        io.BytesIO(figure), mimetype=_MIME_TYPES[image_format], as_attachment=not requested_flag("inline"),
        download_name=f"{name}.{image_format}", max_age=0)

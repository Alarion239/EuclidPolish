"""Pieces of HTML that the report is made of."""

from __future__ import annotations

import base64
import html
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

#: Style sheet of the page, one rule per line.
STYLE = (
    "body{font:16px/1.55 system-ui,sans-serif;color:#172d38;background:#f8fafb;margin:0}"
    "main{max-width:1280px;margin:auto;padding:36px}"
    "h1{font-size:36px;line-height:1.15}"
    "h2{margin-top:42px}"
    "p{max-width:1000px}"
    ".note{border-left:4px solid #b96a28;padding:14px 20px;background:#fff5e9}"
    "table{border-collapse:collapse;width:100%;font-size:14px;background:white}"
    "td,th{padding:9px 12px;border-bottom:1px solid #dde5e9;text-align:left}"
    ".table-wrap{overflow:auto}"
    "th{background:#e8f0f4}"
    "details{margin:12px 0;background:white;border:1px solid #dae4e8;border-radius:6px;padding:12px}"
    "summary{cursor:pointer;font-weight:600}"
    "img{width:100%;height:auto}"
    "pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}"
    "a{color:#126b91}"
    "code{background:#e8eff2;padding:2px 5px}"
    "li{margin:8px 0}"
    ".small{font-size:13px;color:#52636b}"
)

#: Opens the document; ``CLOSING`` ends it.
OPENING = (
    "<!doctype html><html lang='en'><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width, initial-scale=1'>",
    f"<title>Euclid Q1 · Four-band noise assessment</title><style>{STYLE}</style><main>",
)
CLOSING = "</main></html>"


def image_tag(path: str | Path, alt: str) -> str:
    """An image embedded in the page."""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<img loading="lazy" src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    return (
        "<div class='table-wrap'><table><thead><tr>"
        + "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


def listing(tag: str, sentences: Iterable[str]) -> str:
    """A list; ``tag`` is ``ul`` or ``ol``."""
    return f"<{tag}>" + "".join(f"<li>{html.escape(s)}</li>" for s in sentences) + f"</{tag}>"


def json_block(value: Any) -> str:
    return "<pre>" + html.escape(json.dumps(value, indent=2)) + "</pre>"


def details(summary: str, content: str) -> str:
    """A closed block that the reader can open."""
    return f"<details><summary>{html.escape(summary)}</summary>{content}</details>"

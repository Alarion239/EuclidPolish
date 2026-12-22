"""The console's visible text is American, server text included; keys and
stored values are not touched."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

from euclid_polish_lab.web.helpers.american import american

_LAB = Path(__file__).resolve().parents[1] / "euclid_polish_lab"

#: The server's own text: every module of the console, and the ones whose
#: words it draws or repeats.
_SOURCES = [
    *sorted((_LAB / "web").rglob("*.py")),
    *sorted((_LAB / "visualization" / "population_plates").glob("*.py")),
    _LAB / "eval" / "power_spectrum.py",
    _LAB / "eval" / "battery" / "figures.py",
    _LAB / "eval" / "real_tiles" / "catalog_targets.py",
    _LAB / "observability" / "resource_advisor" / "recommendation.py",
]

_BRITISH = re.compile(
    r"\b(catalogues?d?|colou?red|colours?|centres?|centred|neighbou?rs?|neighbourhood|behaviour|grey|"
    r"labelled|analys(?:e|ed|ing)|artefacts?|synchronised|utilisation|summarise)\b", re.IGNORECASE)


def _british(text: str) -> list[str]:
    return [w for w in _BRITISH.findall(text) if "our" in w.lower() or not w.lower().startswith(("color", "neighbor"))]


def _prose(path: Path):
    """The string literals of a module that read as text: with a space, not a docstring."""
    source = path.read_text()
    docstrings = {
        node.body[0].value.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
    }
    kinds = (tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING))
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in kinds and token.start[0] not in docstrings and " " in token.string.strip("'\""):
            yield token.start[0], token.string


def test_the_server_writes_american_spelling():
    found = [f"{path.relative_to(_LAB)}:{line}: {text[:90]}"
             for path in _SOURCES if path.name != "american.py"
             for line, text in _prose(path) if _british(text)]
    assert found == []


def test_display_strings_are_respelled_and_keys_and_identifiers_are_not():
    payload = {
        "color_j_h": {
            "label": "J − H colour",
            "note": "Euclid colours from the source catalogues.",
            "coverage_notes": ["Colour curves, neighbourhood fit"],
            "key": "colour",
            "path": "/data/catalogue/colour.json",
            "kind": "stellar-colour",
        },
        "catalogue_radius_unit": "arcsec",
        "selection": {"colour_ratio_bands": ["VIS"], "note": "catalogued rows"},
    }
    out = american(payload)
    assert out["color_j_h"]["label"] == "J − H color"
    assert out["color_j_h"]["note"] == "Euclid colors from the source catalogs."
    assert out["color_j_h"]["coverage_notes"] == ["Color curves, neighborhood fit"]
    assert out["color_j_h"]["key"] == "colour"
    assert out["color_j_h"]["path"] == "/data/catalogue/colour.json"
    assert out["color_j_h"]["kind"] == "stellar-colour"
    assert out["catalogue_radius_unit"] == "arcsec"
    assert out["selection"] == {"colour_ratio_bands": ["VIS"], "note": "cataloged rows"}
    # The stored payload is left as it was.
    assert payload["color_j_h"]["label"] == "J − H colour"

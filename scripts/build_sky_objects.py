"""Build services/cutout/static/objects.json: the viewer's built-in list of named objects.

Every Messier object plus famous NGC/IC/other objects and survey fields, with
their common names and an approximate size (arcmin, used to frame them on the
map). Positions come from Sesame (SIMBAD) at build time, so the viewer finds
these names without a network lookup; a few fields Sesame doesn't know carry
their position here. Re-run after editing the list:

    python scripts/build_sky_objects.py
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "services" / "cutout" / "static" / "objects.json"
SESAME = "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oxp/S?"   # SIMBAD only

# Messier: number → (common names, size in arcmin).
MESSIER = {
    1: (["Crab Nebula"], 7), 2: ([], 16), 3: ([], 18), 4: ([], 36), 5: ([], 23),
    6: (["Butterfly Cluster"], 25), 7: (["Ptolemy Cluster"], 80), 8: (["Lagoon Nebula"], 90), 9: ([], 12),
    10: ([], 20), 11: (["Wild Duck Cluster"], 14), 12: ([], 16),
    13: (["Hercules Globular Cluster", "Great Globular Cluster in Hercules"], 20), 14: ([], 11), 15: ([], 18),
    16: (["Eagle Nebula"], 35), 17: (["Omega Nebula", "Swan Nebula"], 40), 18: ([], 9), 19: ([], 17),
    20: (["Trifid Nebula"], 28), 21: ([], 13), 22: ([], 32), 23: ([], 27),
    24: (["Sagittarius Star Cloud"], 90), 25: ([], 32), 26: ([], 15), 27: (["Dumbbell Nebula"], 8),
    28: ([], 11), 29: ([], 7), 30: ([], 12),
    31: (["Andromeda Galaxy"], 190), 32: ([], 9), 33: (["Triangulum Galaxy"], 70), 34: ([], 35), 35: ([], 28),
    36: ([], 12), 37: ([], 24), 38: ([], 21), 39: ([], 32), 40: (["Winnecke 4"], 2), 41: ([], 38),
    42: (["Orion Nebula", "Great Orion Nebula"], 85), 43: (["De Mairan's Nebula"], 20),
    44: (["Beehive Cluster", "Praesepe"], 95), 45: (["Pleiades", "Seven Sisters"], 110), 46: ([], 27),
    47: ([], 30), 48: ([], 54), 49: ([], 10), 50: ([], 16), 51: (["Whirlpool Galaxy"], 11), 52: ([], 13),
    53: ([], 13), 54: ([], 12), 55: ([], 19), 56: ([], 9), 57: (["Ring Nebula"], 2), 58: ([], 6), 59: ([], 5),
    60: ([], 7), 61: ([], 6), 62: ([], 15), 63: (["Sunflower Galaxy"], 13), 64: (["Black Eye Galaxy"], 10),
    65: ([], 10), 66: ([], 9), 67: ([], 30), 68: ([], 11), 69: ([], 10), 70: ([], 8), 71: ([], 7),
    72: ([], 7), 73: ([], 3), 74: (["Phantom Galaxy"], 10), 75: ([], 7), 76: (["Little Dumbbell Nebula"], 3),
    77: (["Cetus A"], 7), 78: ([], 8), 79: ([], 9), 80: ([], 10), 81: (["Bode's Galaxy"], 27),
    82: (["Cigar Galaxy"], 11), 83: (["Southern Pinwheel Galaxy"], 13), 84: ([], 7), 85: ([], 7), 86: ([], 9),
    87: (["Virgo A"], 8), 88: ([], 7), 89: ([], 5), 90: ([], 10), 91: ([], 5), 92: ([], 14), 93: ([], 22),
    94: (["Croc's Eye Galaxy"], 11), 95: ([], 7), 96: ([], 8), 97: (["Owl Nebula"], 4), 98: ([], 10),
    99: (["Coma Pinwheel"], 5), 100: ([], 7), 101: (["Pinwheel Galaxy"], 29), 102: (["Spindle Galaxy"], 6),
    103: ([], 6), 104: (["Sombrero Galaxy"], 9), 105: ([], 5), 106: ([], 19), 107: ([], 13),
    108: (["Surfboard Galaxy"], 9), 109: ([], 8), 110: ([], 22),
}
# Sesame queries where "M n" is ambiguous or unknown.
MESSIER_QUERY = {102: "NGC 5866", 24: "IC 4715"}

# (label, aliases, size arcmin, Sesame query or None, (ra, dec) if Sesame can't resolve it)
OTHERS = [
    ("Large Magellanic Cloud", ["LMC"], 650, "LMC", None),
    ("Small Magellanic Cloud", ["SMC"], 320, "SMC", None),
    ("NGC 5128", ["Centaurus A", "Cen A"], 25, "NGC 5128", None),
    ("NGC 253", ["Sculptor Galaxy", "Silver Coin Galaxy", "Silver Dollar Galaxy"], 27, "NGC 253", None),
    ("NGC 4565", ["Needle Galaxy"], 16, "NGC 4565", None),
    ("NGC 891", ["Silver Sliver Galaxy"], 13, "NGC 891", None),
    ("NGC 6946", ["Fireworks Galaxy"], 11, "NGC 6946", None),
    ("NGC 1300", [], 6, "NGC 1300", None),
    ("NGC 1365", ["Great Barred Spiral Galaxy"], 12, "NGC 1365", None),
    ("NGC 4038", ["Antennae Galaxies", "NGC 4039"], 8, "NGC 4038", None),
    ("NGC 4676", ["Mice Galaxies"], 4, "NGC 4676", None),
    ("ESO 350-40", ["Cartwheel Galaxy"], 2, "ESO 350-40", None),
    ("UGC 10214", ["Tadpole Galaxy"], 4, "UGC 10214", None),
    ("Hoag's Object", ["PGC 54559"], 1, "PGC 54559", None),
    ("Stephan's Quintet", ["HCG 92"], 4, "HCG 92", None),
    ("Seyfert's Sextet", ["HCG 79"], 2, "HCG 79", None),
    ("NGC 6822", ["Barnard's Galaxy"], 16, "NGC 6822", None),
    ("IC 342", ["Hidden Galaxy"], 20, "IC 342", None),
    ("NGC 300", [], 20, "NGC 300", None),
    ("NGC 55", [], 30, "NGC 55", None),
    ("NGC 2403", [], 22, "NGC 2403", None),
    ("NGC 4631", ["Whale Galaxy"], 15, "NGC 4631", None),
    ("NGC 4656", ["Hockey Stick Galaxy"], 15, "NGC 4656", None),
    ("NGC 3628", ["Hamburger Galaxy"], 15, "NGC 3628", None),
    ("NGC 7331", [], 10, "NGC 7331", None),
    ("NGC 1316", ["Fornax A"], 12, "NGC 1316", None),
    ("NGC 2997", [], 10, "NGC 2997", None),
    ("NGC 4414", [], 4, "NGC 4414", None),
    ("NGC 1232", [], 7, "NGC 1232", None),
    ("IC 1613", [], 16, "IC 1613", None),
    ("WLM", ["Wolf-Lundmark-Melotte"], 11, "DDO 221", None),
    ("Fornax Cluster", ["NGC 1399"], 180, "NGC 1399", None),
    ("Virgo Cluster", [], 480, "M 87", None),
    ("Coma Cluster", ["Abell 1656"], 100, "ACO 1656", None),
    ("Perseus Cluster", ["Abell 426", "NGC 1275", "Perseus A"], 60, "NGC 1275", None),
    ("Bullet Cluster", ["1E 0657-56", "1E 0657-558"], 6, "1E 0657-56", None),
    ("Abell 2218", [], 6, "ACO 2218", None),
    ("Abell 1689", [], 6, "ACO 1689", None),
    ("Abell 2744", ["Pandora's Cluster"], 6, "ACO 2744", None),
    ("Abell 370", [], 6, "ACO 370", None),
    ("Abell 2390", [], 6, "ACO 2390", None),
    ("Abell 2764", [], 6, "ACO 2764", None),
    ("MACS J0416.1-2403", ["MACS 0416"], 6, "MACS J0416.1-2403", None),
    ("El Gordo", ["ACT-CL J0102-4915"], 6, "ACT-CL J0102-4915", None),
    ("Hubble Deep Field", ["HDF", "HDF-N"], 3, None, (189.2058, 62.2161)),
    ("Hubble Ultra Deep Field", ["HUDF", "UDF"], 4, None, (53.1625, -27.7914)),
    ("GOODS-North", ["GOODS-N"], 16, None, (189.2283, 62.2375)),
    ("GOODS-South", ["GOODS-S", "Chandra Deep Field South", "CDF-S"], 16, None, (53.1229, -27.8056)),
    ("COSMOS field", ["COSMOS"], 90, None, (150.1192, 2.2058)),
    ("UKIDSS Ultra Deep Survey", ["UDS"], 45, None, (34.41, -5.20)),
    ("Extended Groth Strip", ["EGS"], 60, None, (214.80, 52.80)),
    ("Euclid Deep Field North", ["EDF-N"], 180, None, (270.0791, 66.0000)),
    ("Euclid Deep Field South", ["EDF-S"], 300, None, (61.2735, -48.5000)),
    ("Euclid Deep Field Fornax", ["EDF-F"], 180, None, (52.9869, -28.0000)),
    ("LDN 1641", ["Lynds 1641"], 60, None, (85.8353, -8.5000)),
    ("NGC 7293", ["Helix Nebula"], 16, "NGC 7293", None),
    ("NGC 6543", ["Cat's Eye Nebula"], 1, "NGC 6543", None),
    ("NGC 2392", ["Eskimo Nebula", "Clown-face Nebula"], 1, "NGC 2392", None),
    ("NGC 7009", ["Saturn Nebula"], 1, "NGC 7009", None),
    ("NGC 3242", ["Ghost of Jupiter"], 2, "NGC 3242", None),
    ("NGC 6826", ["Blinking Planetary"], 1, "NGC 6826", None),
    ("Horsehead Nebula", ["Barnard 33", "B33"], 8, "Barnard 33", None),
    ("NGC 2024", ["Flame Nebula"], 30, "NGC 2024", None),
    ("NGC 2237", ["Rosette Nebula"], 80, "NGC 2237", None),
    ("NGC 3372", ["Carina Nebula", "Eta Carinae Nebula"], 120, "NGC 3372", None),
    ("NGC 2070", ["Tarantula Nebula", "30 Doradus", "30 Dor"], 40, "NGC 2070", None),
    ("NGC 6960", ["Western Veil Nebula", "Witch's Broom Nebula"], 70, "NGC 6960", None),
    ("Cygnus Loop", ["Veil Nebula"], 180, None, (312.75, 30.67)),
    ("NGC 7000", ["North America Nebula"], 120, "NGC 7000", None),
    ("IC 5070", ["Pelican Nebula"], 60, "IC 5070", None),
    ("IC 1805", ["Heart Nebula"], 60, "IC 1805", None),
    ("IC 1848", ["Soul Nebula"], 60, "IC 1848", None),
    ("NGC 1499", ["California Nebula"], 160, "NGC 1499", None),
    ("NGC 2264", ["Cone Nebula", "Christmas Tree Cluster"], 20, "NGC 2264", None),
    ("NGC 7635", ["Bubble Nebula"], 15, "NGC 7635", None),
    ("IC 5146", ["Cocoon Nebula"], 12, "IC 5146", None),
    ("NGC 7023", ["Iris Nebula"], 18, "NGC 7023", None),
    ("IC 2118", ["Witch Head Nebula"], 180, "IC 2118", None),
    ("NGC 6334", ["Cat's Paw Nebula"], 40, "NGC 6334", None),
    ("NGC 6357", ["Lobster Nebula"], 50, "NGC 6357", None),
    ("NGC 2359", ["Thor's Helmet"], 10, "NGC 2359", None),
    ("NGC 6888", ["Crescent Nebula"], 18, "NGC 6888", None),
    ("Pillars of Creation", [], 3, None, (274.70, -13.82)),
    ("Rho Ophiuchi Cloud", ["Rho Ophiuchi"], 240, "rho Oph", None),
    ("Barnard 68", ["B68"], 4, "Barnard 68", None),
    ("NGC 869", ["Double Cluster", "h Persei", "NGC 884", "h and chi Persei"], 70, "NGC 869", None),
    ("NGC 5139", ["Omega Centauri"], 36, "NGC 5139", None),
    ("NGC 104", ["47 Tucanae", "47 Tuc"], 31, "NGC 104", None),
    ("Hyades", [], 330, "Hyades", None),
    ("NGC 6397", [], 26, "NGC 6397", None),
    ("NGC 4755", ["Jewel Box"], 10, "NGC 4755", None),
    ("IC 2602", ["Southern Pleiades"], 50, "IC 2602", None),
    ("NGC 457", ["Owl Cluster", "ET Cluster"], 13, "NGC 457", None),
    ("Sagittarius A*", ["Sgr A*", "Galactic Center", "Galactic Centre"], 30, "Sgr A*", None),
    ("Draco Dwarf", [], 35, "Draco dSph", None),
    ("Sculptor Dwarf", [], 40, "Sculptor dSph", None),
    ("Fornax Dwarf", [], 20, "Fornax dSph", None),
    ("Ursa Minor Dwarf", [], 30, "UMi dSph", None),
    ("Leo I Dwarf", ["Leo I"], 10, "Leo I dSph", None),
    ("3C 273", [], 2, "3C 273", None),
    ("Einstein Cross", ["QSO 2237+0305", "Huchra's Lens"], 1, "QSO J2240+0321", None),
    ("Twin Quasar", ["Q0957+561"], 1, "QSO B0957+561A", None),
    ("Cloverleaf Quasar", ["H1413+117"], 1, "QSO B1413+117", None),
    ("Cosmic Horseshoe", [], 1, "SDSS J114833.14+193003.2", None),
    ("SDSS J1004+4112", [], 1, "SDSS J100434.91+411242.8", None),
]


def resolve(query: str) -> tuple[float, float]:
    url = SESAME + urllib.parse.quote(query)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                xml = r.read().decode("utf-8", "replace")
            ra, dec = re.search(r"<jradeg>([^<]+)</jradeg>", xml), re.search(r"<jdedeg>([^<]+)</jdedeg>", xml)
            if not (ra and dec):
                raise LookupError(f"Sesame does not know {query!r}")
            return round(float(ra.group(1)), 5), round(float(dec.group(1)), 5)
        except LookupError:
            raise
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    raise AssertionError


def main() -> None:
    entries = []
    for n, (names, size) in MESSIER.items():
        aliases = [f"M{n}", f"Messier {n}", *names]
        entries.append((f"M {n}", aliases, size, MESSIER_QUERY.get(n, f"M {n}"), None))
    entries += OTHERS    # a Messier object's NGC number goes to Sesame in the viewer
    with ThreadPoolExecutor(8) as pool:
        positions = list(pool.map(lambda e: e[4] or resolve(e[3]), entries))
    out = []
    for (label, aliases, size, _, _), (ra, dec) in zip(entries, positions, strict=True):
        out.append({"n": label, "a": aliases, "ra": ra, "dec": dec, "s": size})
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"{len(out)} objects → {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()

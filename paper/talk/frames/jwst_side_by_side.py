"""12-04 (user, slide 24: "Euclid/POLISH/JWST side by side"): each JWST-card galaxy as one wide picture, Euclid |
POLISHed | JWST, from jwst_all.py's labelled 1600 px panels (one AB stretch per galaxy, so the three are directly
comparable). White gaps like the deck's other triptychs (hero_16x9.TRI_white). Writes prezi_upload/TRI3_<name>.jpg."""
import os

from PIL import Image

T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
U = os.path.join(T, "prezi_upload")
GAL = ["01_tidal", "02_barred2", "07_interacting", "05_clumpy"]   # g1..g4, the card's order
S, G = 1200, 48                                                   # panel side, gap (px)

for g in GAL:
    n, name = g.split("_", 1)
    im = Image.new("RGB", (3 * S + 2 * G, S), "white")
    for k, label in enumerate(("Euclid", "POLISHed", "JWST")):
        p = Image.open(os.path.join(U, f"L{n}{k + 1}_{name}_{label}.jpg")).convert("RGB")
        im.paste(p.resize((S, S), Image.LANCZOS), (k * (S + G), 0))
    out = os.path.join(U, f"TRI3_{name}.jpg")
    im.save(out, quality=92)
    print(out, im.size)

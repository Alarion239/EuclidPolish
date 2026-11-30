"""11-29 white pass: one 12-page upload (order = prezi_upload/v28_manifest.json): white opening pair, title view and
finale triptych (hero_16x9.py), the 2 x 2 super-resolution cycle (superres_card.py), QR code on white, the Next
card's two pictures (DR1 lens POLISHed, JWST spiral), the sky-split pages with white margins (survey_split.py).
CARD_tile_portrait.png (card_tile.py) goes up separately as an image (Media > Image), behind the QR card."""
import json
import os

from PIL import Image

from pack_upload_v13 import T, U, pdf

Image.open(os.path.join(T, "images", "DR1L_G04_2_polished.png")).convert("RGB").resize((1600, 1600), Image.LANCZOS) \
    .save(os.path.join(U, "NEXT_dr1.jpg"), quality=92)
Image.open(os.path.join(U, "L083_multi_arm_JWST.jpg")).save(os.path.join(U, "NEXT_jwst.jpg"), quality=92)
items = [("OPEN", "OPEN_pair_white.jpg"), ("TITLE", "TITLE_white.jpg"), ("TRI", "TRI_white.jpg"),
         ("SUPERRES", "SUPERRES_diagram.jpg"), ("QR", "QR_white.jpg"), ("NEXT_dr1", "NEXT_dr1.jpg"),
         ("NEXT_jwst", "NEXT_jwst.jpg")] + [("COV_" + s, f"v24/COV_{s}.jpg") for s in ("dss", "ps1", "ls", "hst", "jwst")]
print(round(pdf(items, os.path.join(T, "prezi_pdf", "v28.pdf")) / 1e6, 2), "MB")
json.dump([k for k, _ in items], open(os.path.join(U, "v28_manifest.json"), "w"))

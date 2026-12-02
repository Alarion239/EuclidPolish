"""12-02 (user): the QR code on the first slide. One-page upload: OPEN_pair_white_qr.jpg (hero_16x9.py), which
replaces the v28 OPEN page in Prezi (same 2400 x 1350 page, same place, scale and layer; the fade-out at path step 1
retargeted to it)."""
import json
import os

from pack_upload_v13 import T, U, pdf

items = [("OPEN_qr", "OPEN_pair_white_qr.jpg")]
print(round(pdf(items, os.path.join(T, "prezi_pdf", "v30.pdf")) / 1e6, 2), "MB")
json.dump([k for k, _ in items], open(os.path.join(U, "v30_manifest.json"), "w"))

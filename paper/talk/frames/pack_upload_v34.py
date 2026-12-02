"""12-02 (user): the talk's QR codes point to the custom domain https://www.euclidpolish.app/ (viewer_url.py; were
the Railway URL). Two-page upload (order = prezi_upload/v34_manifest.json): OPEN_pair_white_qr.jpg (hero_16x9.py),
replacing the first slide (v31.pdf page 1 since the 285 picture pass; v30 before), and QR_white.jpg (qr_white.py), replacing the v28 QR page on the
tall QR card in column 1. Both go in at the same size, place, layer and click targets as the pages they replace."""
import json
import os

from pack_upload_v13 import T, U, pdf

items = [("OPEN_qr", "OPEN_pair_white_qr.jpg"), ("QR", "QR_white.jpg")]
print(round(pdf(items, os.path.join(T, "prezi_pdf", "v34.pdf")) / 1e6, 2), "MB")
json.dump({"pages": [k for k, _ in items], "replaces": {"OPEN_qr": "v31:1", "QR": "v28:5"}},
          open(os.path.join(U, "v34_manifest.json"), "w"))

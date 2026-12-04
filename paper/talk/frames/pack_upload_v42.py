"""12-04 (user, slide 14: "there are green galaxies, weird?"): the forward-model card's three pictures from
f11_forward_model.py, now field 81 of the 11-22 v8 test records with a per-channel black point. v42.pdf pages in
manifest order (prezi_upload/v42_manifest.json: [[key, file]]), each replacing the v13 page of the same key."""
import json
import os

from pack_upload_v13 import T, U, pdf

ITEMS = [("D01_forward_truth", "v13/D01_forward_truth.jpg"),
         ("D02_forward_PSF_pixels", "v13/D02_forward_PSF_pixels.jpg"),
         ("D03_forward_noise_artifacts", "v13/D03_forward_noise_artifacts.jpg")]
out = os.path.join(T, "prezi_pdf", "v42.pdf")
pdf(ITEMS, out)
json.dump(ITEMS, open(os.path.join(U, "v42_manifest.json"), "w"))
print(out, len(ITEMS), "pages", round(os.path.getsize(out) / 1e6, 2), "MB")

"""12-02 (user: "I would use Target on the slides"): the cat's truth tile and truth face close-up relabelled
"Target" (f14_cat.py, cat_face_crops.py). v40.pdf pages replace the v39 ones in place;
prezi_upload/v40_manifest.json: [[key, old ref]]. The slide texts were edited in Prezi directly."""
import json
import os
import subprocess

from PIL import Image

from pack_upload_v13 import T, U, pdf

V = os.path.join(U, "v40")
os.makedirs(V, exist_ok=True)
out = os.path.join(V, "F14_cat_1_target.jpg")
Image.open(os.path.join(T, "images", "F14_cat_1_truth.png")).convert("RGB").save(out, quality=92)
ITEMS = [("CAT_truth", os.path.relpath(out, U), "v39:1"),
         ("CATFACE_truth", "G07_catface_truth.jpg", "v39:6")]
tmp = os.path.join(T, "prezi_pdf", "v40_jpg.pdf")
pdf([(k, f) for k, f, _ in ITEMS], tmp)
pdf_out = os.path.join(T, "prezi_pdf", "v40.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=92", "-o", pdf_out, tmp], check=True)
json.dump([[k, old] for k, _, old in ITEMS], open(os.path.join(U, "v40_manifest.json"), "w"))
print(pdf_out, len(ITEMS), "pages")

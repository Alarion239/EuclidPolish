"""12-02 (user: "colours on the cat are a little wrong"): v38's six cat pages again, with J on a smooth spectrum.
Old refs are the v38 pages. Was: 12-02 (user: "the cat does not match the regime of our model"). The cat card's six pictures, remade in member_285's
regime (cat_dr1.py --scale 3 -> f14_cat.py -> cat_face_crops.py): truth tile, Euclid tile, POLISHed tile, and the
three face close-ups. v39.pdf pages in manifest order; prezi_upload/v39_manifest.json: [[key, old ref]]."""
import json
import os
import subprocess

from PIL import Image

from pack_upload_v13 import T, U, pdf

V = os.path.join(U, "v39")
os.makedirs(V, exist_ok=True)


def jpg(png, key):
    out = os.path.join(V, key + ".jpg")
    Image.open(os.path.join(T, "images", png)).convert("RGB").save(out, quality=92)
    return os.path.relpath(out, U)


ITEMS = [("CAT_truth", jpg("F14_cat_1_truth.png", "F14_cat_1_truth"), "v38:1"),
         ("CAT_euclid", jpg("F14_cat_2_euclid.png", "F14_cat_2_euclid"), "v38:2"),
         ("CAT", jpg("F14_cat_3_polished.png", "F14_cat_3_polished"), "v38:3"),
         ("CATFACE_euclid", "G05_catface_Euclid.jpg", "v38:4"),
         ("CATFACE", "G06_catface_POLISHed.jpg", "v38:5"),
         ("CATFACE_truth", "G07_catface_truth.jpg", "v38:6")]
tmp = os.path.join(T, "prezi_pdf", "v39_jpg.pdf")
pdf([(k, f) for k, f, _ in ITEMS], tmp)
out = os.path.join(T, "prezi_pdf", "v39.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=92", "-o", out, tmp], check=True)
json.dump([[k, old] for k, _, old in ITEMS], open(os.path.join(U, "v39_manifest.json"), "w"))
print(out, len(ITEMS), "pages", round(os.path.getsize(out) / 1e6, 2), "MB")

"""12-02 (user): every POLISHed picture in the talk from member_285 @3M, the model the website runs (sr285.py,
nexus_sr_285.py, prep_285.py). One upload, prezi_pdf/v31.pdf (page order = prezi_upload/v31_manifest.json, with the
Prezi page each one replaces); the HUDF ladder's POLISHed page (vector, hudf_area_ladder.py) is the last page."""
import json
import os
import subprocess

from PIL import Image

from pack_upload_v13 import T, U, pdf

I = os.path.join(T, "images")
V = os.path.join(U, "v31")
os.makedirs(V, exist_ok=True)


def jpg(png, key, px=None):
    out = os.path.join(V, key + ".jpg")
    im = Image.open(os.path.join(I, png)).convert("RGB")
    if px:
        im = im.resize((px, px), Image.LANCZOS)
    im.save(out, quality=92)
    return os.path.relpath(out, U)


# (key, image under prezi_upload, the Prezi page it replaces "pdf:page", or "img:<file>" for an uploaded image)
items = [
    ("OPEN", "OPEN_pair_white_qr.jpg", "v30:1"),
    ("TITLE", "TITLE_white.jpg", "v28:2"),
    ("TRI", "TRI_white.jpg", "v28:3"),
    ("NEXT_dr1", jpg("DR1L_G04_2_polished.png", "NEXT_dr1", 1600), "v28:6"),
    ("K01", "v13/K01_lens_ring_POLISHed.jpg", "v18_1:12"),
    ("K02", "v13/K02_NGC6505_ring_POLISHed_optional.jpg", "v18_1:13"),
    ("DR1_G2_P", "v13/DR1_G2_P.jpg", "v18_1:15"),
    ("DR1_G3_P", "v13/DR1_G3_P.jpg", "v18_1:17"),
    ("DR1_G4_P", "v13/DR1_G4_P.jpg", "v18_1:19"),
    ("DR1_G5_P", "v13/DR1_G5_P.jpg", "v18_1:21"),
    ("L012", "L012_tidal_POLISHed.jpg", "v18_1:40"),
    ("L022", "L022_barred2_POLISHed.jpg", "v18_1:43"),
    ("L072", "L072_interacting_POLISHed.jpg", "v18_1:46"),
    ("L052", "L052_clumpy_POLISHed.jpg", "v19:4"),
    ("CATFACE", "G06_catface_POLISHed.jpg", "part4_catface:2"),
    ("CAT", jpg("F14_cat_3_polished.png", "F14_cat_3_polished"), "v12_polish:8"),
    ("LIM3", jpg("LIM3_core_2_polished.png", "LIM3_polished", 1600), "v24_1:22"),
    ("QUIZ", jpg_q := os.path.relpath(os.path.join(V, "QUIZ_polished_composite.jpg"), U), "img:QUIZ_polished_composite.png"),
]
Image.open(os.path.join(U, "QUIZ_polished_composite.png")).convert("RGB").save(os.path.join(U, jpg_q), quality=92)
body = os.path.join(T, "prezi_pdf", "v31_jpg.pdf")
pdf([(k, f) for k, f, _ in items], body)
out = os.path.join(T, "prezi_pdf", "v31.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=92", "-o", out, body, os.path.join(I, "AL_polished.pdf")],
               check=True)
items.append(("AL_polished", "images/AL_polished.pdf", "v18_ladder:5"))
json.dump([[k, f, old] for k, f, old in items], open(os.path.join(U, "v31_manifest.json"), "w"), indent=0)
print(out, len(items), "pages", round(os.path.getsize(out) / 1e6, 2), "MB")

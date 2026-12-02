"""12-02 review uploads, one PDF: prezi_pdf/v32.pdf (page order = prezi_upload/v32_manifest.json, with the Prezi
pdf:page each one replaces).
- Super-resolution diagram: "Pixels" -> "Pixelation", arrow shafts end at the heads (superres_card.py).
- Quiz payoff composite flattened on WHITE (the card colour): v31 converted its transparent gaps to black.
- JWST pictures in Euclid's colour balance: NEXUS triples (ab_colour.match_to_euclid: jwst_all.py, hero_16x9.py
  triptych, NEXT_jwst = L083) and the HUDF windows (hudf_area_ladder.euclid_whites: survey_split.py WIN/RES/
  COV_nested, AL_jwst_area vector page, last).
- Limits card: the bright-star limitation (limits_star.py) replaces the poster-core hole panels."""
import json
import os
import shutil
import subprocess

from PIL import Image

from pack_upload_v13 import T, U, pdf

I = os.path.join(T, "images")
V = os.path.join(U, "v32")
os.makedirs(V, exist_ok=True)
q = Image.open(os.path.join(U, "QUIZ_polished_composite.png")).convert("RGBA")
white = Image.new("RGBA", q.size, (255, 255, 255, 255))
Image.alpha_composite(white, q).convert("RGB").save(os.path.join(V, "QUIZ_polished_white.jpg"), quality=92)
shutil.copy(os.path.join(U, "L083_multi_arm_JWST.jpg"), os.path.join(U, "NEXT_jwst.jpg"))
items = [
    ("SUPERRES", "SUPERRES_diagram.jpg", "v28:4"),
    ("QUIZ", "v32/QUIZ_polished_white.jpg", "v31:18"),
    ("TRI", "TRI_white.jpg", "v31:3"),
    ("NEXT_jwst", "NEXT_jwst.jpg", "v28:7"),
    ("L013", "L013_tidal_JWST.jpg", "v18_1:41"),
    ("L023", "L023_barred2_JWST.jpg", "v18_1:44"),
    ("L073", "L073_interacting_JWST.jpg", "v18_1:47"),
    ("L053", "L053_clumpy_JWST.jpg", "v19:5"),
    ("WIN_jwst", "v24/WIN_jwst.jpg", "v24_1:5"),
    ("RES_jwst", "v24/RES_jwst.jpg", "v27_1:1"),
    ("COV_nested", "v24/COV_nested.jpg", "v29:1"),
    ("LIM4_euclid", "LIM4_star_euclid.jpg", "v18_2:5"),
    ("LIM4_polished", "LIM4_star_polished.jpg", "v31:17"),
]
body = os.path.join(T, "prezi_pdf", "v32_jpg.pdf")
pdf([(k, f) for k, f, _ in items], body)
out = os.path.join(T, "prezi_pdf", "v32.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=92", "-o", out, body, os.path.join(I, "AL_jwst_area.pdf")],
               check=True)
items.append(("AL_jwst_area", "images/AL_jwst_area.pdf", "v27_2:4"))
json.dump([[k, f, old] for k, f, old in items], open(os.path.join(U, "v32_manifest.json"), "w"), indent=0)
print(out, len(items), "pages", round(os.path.getsize(out) / 1e6, 2), "MB")

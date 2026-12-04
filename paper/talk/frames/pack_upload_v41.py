"""12-04 slide comments. v41.pdf pages in manifest order; prezi_upload/v41_manifest.json: [[key, file]].
  1  OPEN_pair_white            slide 1: the opening pair without the QR code (hero_16x9.py, replaces OPEN_pair_white_qr)
  2  CHART_base, 3 CHART_euclid slide 2: axis arrows "larger area" / "higher resolution" (f1_survey_chart.py v9)
  4  LIM1                       slide 29: flux plot says what the ratio is and that it is real Q1 galaxies
  5  LIM4_euclid                slide 29: saturated core and diffraction spike named on the Euclid star
  6-9 TRI3_*                    slide 24 (and the other three zooms): Euclid | POLISHed | JWST side by side"""
import json
import os
import subprocess

from PIL import Image

from pack_upload_v13 import T, U, pdf

V = os.path.join(U, "v41")
os.makedirs(V, exist_ok=True)


def jpg(png, key, side=None):
    out = os.path.join(V, key + ".jpg")
    im = Image.open(os.path.join(T, "images", png)).convert("RGB")
    if side:
        im = im.resize((side, side), Image.LANCZOS)
    im.save(out, quality=92)
    return os.path.relpath(out, U)


ITEMS = [("OPEN_pair_white", "OPEN_pair_white.jpg"),
         ("CHART_base", "F1v8_wide_or_sharp_base.jpg"),
         ("CHART_euclid", "F1v8_wide_or_sharp_euclid.jpg"),
         ("LIM1", jpg("LIM1_faint_flux.png", "LIM1_faint_flux", 1600)),
         ("LIM4_euclid", "LIM4_star_euclid.jpg"),
         ("TRI3_tidal", "TRI3_tidal.jpg"),
         ("TRI3_barred2", "TRI3_barred2.jpg"),
         ("TRI3_interacting", "TRI3_interacting.jpg"),
         ("TRI3_clumpy", "TRI3_clumpy.jpg")]
tmp = os.path.join(T, "prezi_pdf", "v41_jpg.pdf")
pdf(ITEMS, tmp)
out = os.path.join(T, "prezi_pdf", "v41.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=92", "-o", out, tmp], check=True)
json.dump(ITEMS, open(os.path.join(U, "v41_manifest.json"), "w"))
print(out, len(ITEMS), "pages", round(os.path.getsize(out) / 1e6, 2), "MB")

"""11-29 restructure (option A) uploads.
v27_1.pdf (JPEG pages, order = prezi_upload/v27_manifest.json): RES_jwst/hst/ls/dss (slide-5 resolution frame,
survey_split.res_frames), SUPERRES (superres_card.py), TRI (hero_16x9 triptych, labels top-left), COV_* (commas).
v27_2.pdf (vector, gs): AL_ps1, AL_ls, AL_hst_over_ls, AL_jwst_area (area-only labels), AL_hst_res (callback copy),
then the 34 slide badges (slide_badges.py -> v26_badges.pdf)."""
import json
import os
import subprocess

from pack_upload_v13 import T, U, pdf

items = [("RES_" + s, f"v24/RES_{s}.jpg") for s in ("jwst", "hst", "ls", "dss")]
items += [("SUPERRES", "SUPERRES_diagram.jpg"), ("TRI", "HERO_3_triptych.jpg")]
items += [("COV_" + s, f"v24/COV_{s}.jpg") for s in ("dss", "ps1", "ls", "hst", "jwst")]
print(round(pdf(items, os.path.join(T, "prezi_pdf", "v27_1.pdf")) / 1e6, 2), "MB")
json.dump([k for k, _ in items], open(os.path.join(U, "v27_manifest.json"), "w"))
I = os.path.join(T, "images")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=90", "-o", os.path.join(T, "prezi_pdf", "v27_2.pdf")]
               + [os.path.join(I, f + ".pdf") for f in ("AL_ps1", "AL_ls", "AL_hst_over_ls", "AL_jwst_area", "AL_hst_res")]
               + [os.path.join(U, "v26_badges.pdf")], check=True)

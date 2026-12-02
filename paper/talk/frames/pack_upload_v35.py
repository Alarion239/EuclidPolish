"""12-02 (user, design A "one split"): the resolution/coverage section becomes one card on one patch. v35.pdf =
SPLIT_dss/ps1/ls/hst/jwst (survey_split.patch_splits), each replacing the window-return picture WIN_<s> (v24_1.pdf
pages 1-5 in Prezi; WIN_jwst was v32:9) and then scaled to fill the sky-share card (1,2)."""
import json
import os

from pack_upload_v13 import T, U, pdf

items = [(f"SPLIT_{s}", f"v24/SPLIT_{s}.jpg") for s in ("dss", "ps1", "ls", "hst", "jwst")]
out = os.path.join(T, "prezi_pdf", "v35.pdf")
print(round(pdf(items, out) / 1e6, 2), "MB")
json.dump([k for k, _ in items], open(os.path.join(U, "v35_manifest.json"), "w"))

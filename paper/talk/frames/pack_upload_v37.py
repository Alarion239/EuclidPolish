"""12-02 (user: "same outline as before; in the most zoomed-in view show the split"). Applied to a copy of the deck
from before the one-split change (now the main deck, ijwjxcvn2znt). v37.pdf = the five window splits
SPLITW_dss/ps1/ls/hst/jwst (survey_split.window_splits; each replaces WIN_<s> on the window return), then the
badges that renumber for 33 stops (slide_badges.py -> v37_badges.pdf), each replacing its v29.pdf (35-stop) or
v33.pdf page. Manifest prezi_upload/v37_manifest.json: [[key, old ref]]."""
import json
import os
import subprocess

from pack_upload_v13 import T, U, pdf

SPLITS = [(f"SPLITW_{s}", f"v24/SPLITW_{s}.jpg", old) for s, old in
          (("dss", "v24_1:1"), ("ps1", "v24_1:2"), ("ls", "v24_1:3"), ("hst", "v24_1:4"), ("jwst", "v32:9"))]
OLD29 = {"hero": [1, 32], "c0": [2, 6], "c10": [3, 9], "win": [4, 8, 30], "res": [5], "euc": [7], "c2": [10],
         "c11": [11], "c1": [12], "c3": [13], "c4": [14], "c5": [15], "c6": [16, 19], "c7": [17], "c12": [18],
         "c13": [20, 23], "lens1": [21], "lens2": [22], "c8": [24, 29], "g1": [25], "g2": [26], "g3": [27],
         "g4": [28], "c9": [31], "next": [33], "qr": [34], "close": [35]}          # v29.pdf badges, pages 5..
page29, p = {}, 5
for v, vis in OLD29.items():
    for k in range(1, len(vis) + 1):
        page29[(v, k)] = p
        p += 1
V33 = {("hero", 2): 1, ("c9", 1): 2, ("next", 1): 3, ("qr", 1): 4, ("close", 1): 5}   # v33.pdf pages
CURRENT = {"hero": [1, 31], "c0": [2, 6], "c10": [3, 9], "win": [4, 8], "res": [5], "euc": [7], "c2": [10],
           "c11": [11], "c1": [12], "c3": [13], "c4": [14], "c5": [15], "c6": [16, 19], "c7": [17], "c12": [18],
           "c13": [20, 23], "lens1": [21], "lens2": [22], "c8": [24, 29], "g1": [25], "g2": [26], "g3": [27],
           "g4": [28], "c9": [30], "next": [32], "qr": [33], "close": [34]}    # what the deck shows (0294b7fb)
badges = []
for m in json.load(open(os.path.join(U, "v37_badges.json"))):
    v, vis = m["view"], m["visits"]
    k = len(vis)
    if CURRENT[v][:k] == vis:
        continue                                                   # unchanged
    old = f"v33:{V33[(v, k)]}" if (v, k) in V33 else f"v29:{page29[(v, k)]}"
    badges.append((m["page"], f"{v}{vis}", old))
tmp = os.path.join(T, "prezi_pdf", "v37_jpg.pdf")
pdf([(k, f) for k, f, _ in SPLITS], tmp)
sub = os.path.join(T, "prezi_pdf", "v37_badges_sub.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", f"-sPageList={','.join(str(p) for p, _, _ in badges)}", "-o", sub,
                os.path.join(U, "v37_badges.pdf")], check=True)
out = os.path.join(T, "prezi_pdf", "v37.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=92", "-o", out, tmp, sub], check=True)
man = [[k, old] for k, _, old in SPLITS] + [[k, old] for _, k, old in badges]
json.dump(man, open(os.path.join(U, "v37_manifest.json"), "w"))
print(out, len(man), "pages", round(os.path.getsize(out) / 1e6, 2), "MB")

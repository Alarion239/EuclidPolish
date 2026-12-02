"""12-02 (user, design A): 29 stops, so the slide badges from the Euclid card on renumber. v36.pdf = the 26 badges
that changed (slide_badges.py -> v36_badges.pdf), each replacing the Prezi badge object it renumbers: its v29.pdf
page (35-stop numbering) or, for the five swapped earlier today, its v33.pdf page. The old sky-share card's badge
(c10 [3]) becomes the split card's [4]. Manifest: prezi_upload/v36_manifest.json = [[view, visits, old page]]."""
import json
import os
import subprocess

from pack_upload_v13 import T, U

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
new = json.load(open(os.path.join(U, "v36_badges.json")))
items = []
for m in new:
    view, visits = m["view"], m["visits"]
    k = len(visits)
    src = ("c10", k) if view == "split" else (view, k)
    old = f"v33:{V33[src]}" if src in V33 else f"v29:{page29[src]}"
    if view in ("c0",) or (view == "hero" and k == 1):
        continue                                   # unchanged: chart 2, title 1
    items.append((m["page"], view, visits, old))
pages = ",".join(str(pg) for pg, *_ in items)
out = os.path.join(T, "prezi_pdf", "v36.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", f"-sPageList={pages}", "-o", out,
                os.path.join(U, "v36_badges.pdf")], check=True)
json.dump([[v, vis, old] for _, v, vis, old in items], open(os.path.join(U, "v36_manifest.json"), "w"))
print(out, len(items), "badges")

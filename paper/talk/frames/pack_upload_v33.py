"""12-02 (user): the window callback after the JWST card is dropped (stop 30), so the badges of the later stops
renumber. v33.pdf = the five badges that changed (slide_badges.py -> v33_badges.pdf): hero return [1, 31],
limits 30, Next 32, QR 33, closing 34, each replacing its v29.pdf page (old numbers 32/31/33/34/35); the window's
third-visit pill (v29:13) is deleted in Prezi."""
import json
import os
import subprocess

from pack_upload_v13 import T, U

man = {(m["view"], tuple(m["visits"])): m["page"] for m in json.load(open(os.path.join(U, "v33_badges.json")))}
items = [(("hero", (1, 31)), "v29:6"), (("c9", (30,)), "v29:36"), (("next", (32,)), "v29:37"),
         (("qr", (33,)), "v29:38"), (("close", (34,)), "v29:39")]
pages = ",".join(str(man[k]) for k, _ in items)
out = os.path.join(T, "prezi_pdf", "v33.pdf")
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", f"-sPageList={pages}", "-o", out,
                os.path.join(U, "v33_badges.pdf")], check=True)
json.dump([[f"{v}{list(vs)}", old] for (v, vs), old in items], open(os.path.join(U, "v33_manifest.json"), "w"))
print(out, pages)

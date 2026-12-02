"""Opening / closing hero: the NEXUS f200w-0253 grand-design spiral (triples #36; was the f200w-0063 barred
spiral until 11-23, which comes out smooth in POLISHed) as full-bleed 16:9 frames (Euclid, POLISHed, JWST),
identically framed so they fade into each other. The galaxy sits in the left third at the same scale as the
triples; the right side (darkened by a gentle gradient) carries the title at the start.

Opening (meeting 11-23, "from this to THIS"): HERO_1_euclid sits under the title text; HERO_1b_euclid_from
(the same frame + "From this…") fades in over the title, then HERO_2_polished ("…to THIS.") over it. The finale
fades in HERO_3_jwst ("JWST, for comparison."). Realistic colour: the viewer's AB balance (ab_colour.py), one
stretch for all three set on the JWST galaxy square. Small label top-left (the Prezi logo sits bottom-left).
The JWST frame's colour (not its brightness) is smoothed at the NIRCam PSF scale so its pixel noise is grey."""
import io
import os
import sys
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from ab_colour import ab_rgb, auto_levels, noise_sigma, raw_triple

sys.path.insert(0, os.environ.get("SEGNO_PATH", ""))
import segno  # noqa: E402  (pip install segno; SEGNO_PATH = where it is, if not in the env)

warnings.filterwarnings("ignore")
T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILE, CX, CY, HW = "f200w-0253", 123, 273, 80
H = 2 * HW                                   # rows
W = int(round(H * 16 / 9))
X0 = CX - int(0.32 * W)                      # galaxy centred at 32% of the width
lr, sr, jw = raw_triple(TILE)
ny, nx = jw.shape[:2]
assert X0 >= 0 and X0 + W <= nx and CY - HW >= 0 and CY + HW <= ny, (X0, W, nx, ny)
sq = (slice(CY - HW, CY + HW), slice(CX - HW, CX + HW))
rect = (slice(CY - HW, CY + HW), slice(X0, X0 + W))
lev = auto_levels(jw[sq], q=20, black_sigma=2.0, sigma=noise_sigma(lr[rect]))
BOLD = os.path.join(T, "fonts", "SpaceGrotesk-Bold.ttf")
FONT, BIG, HUGE = (ImageFont.truetype(BOLD, s) for s in (42, 132, 190))
TEAL = (47, 212, 191)
OUTW, OUTH = 2400, 1350
TX, TY = int(0.60 * OUTW), OUTH // 2         # phrase anchor: left edge of the dark right side, mid-height


def frame(cube, name, label):
    im = ab_rgb(cube[rect], **lev)
    im[~np.isfinite(cube[rect]).all(-1)] = 0.0
    if name == "jwst":      # colour-only smoothing (sigma 1.5 px ~ the NIRCam PSF): pixel noise as grey grain
        L = im.mean(-1, keepdims=True)
        sm = gaussian_filter(im, (1.5, 1.5, 0))
        im = (sm + 0.02) / (sm.mean(-1, keepdims=True) + 0.02) * L
    xs = np.linspace(0, 1, im.shape[1])[None, :, None]
    im = im * (1 - 0.68 * np.clip((xs - 0.48) / 0.22, 0, 1))  # darker right side for the text
    arr = (np.clip(im[::-1], 0, 1) * 255).astype(np.uint8)     # rows are y-up
    pil = Image.fromarray(arr).resize((OUTW, OUTH), Image.NEAREST if name == "euclid" else Image.LANCZOS)
    ImageDraw.Draw(pil).text((44, 44), label, font=FONT, fill="white", anchor="lt", stroke_width=4,
                             stroke_fill="black")
    return pil


def save(pil, stem):
    out = os.path.join(T, "prezi_upload", f"{stem}.jpg")
    pil.save(out, quality=93)
    print(out)


eu = frame(lr, "euclid", "Euclid")
save(eu, "HERO_1_euclid")
d = ImageDraw.Draw(eu)
d.text((TX, TY), "From this…", font=BIG, fill="white", anchor="lm")
save(eu, "HERO_1b_euclid_from")
po = frame(sr, "polished", "POLISHed")
save(po, "HERO_2_plain")      # 11-25 (user): the title and names replace "...to THIS." on this frame, as Prezi text
d = ImageDraw.Draw(po)
d.text((TX, TY), "…to", font=BIG, fill="white", anchor="ls")
x = TX + d.textlength("…to ", font=BIG)
d.text((x, TY), "THIS.", font=HUGE, fill=TEAL, anchor="ls")
save(po, "HERO_2_polished")
js = frame(jw, "jwst", "JWST")
d = ImageDraw.Draw(js)
d.text((TX, TY), "JWST,", font=BIG, fill="white", anchor="ls")
d.text((TX, TY + 40), "for comparison.", font=ImageFont.truetype(BOLD, 84), fill=(200, 205, 212), anchor="lt")
save(js, "HERO_3_jwst")

# 11-25 review: the finale's final state is a triptych of the title galaxy (Euclid | POLISHed | JWST, one stretch),
# so the closing zoom-out shows the comparison instead of "JWST, for comparison." on its own. Replaces HERO_3.
def square(cube, name):
    im = ab_rgb(cube[sq], **lev)
    im[~np.isfinite(cube[sq]).all(-1)] = 0.0
    if name == "jwst":
        L = im.mean(-1, keepdims=True)
        sm = gaussian_filter(im, (1.5, 1.5, 0))
        im = (sm + 0.02) / (sm.mean(-1, keepdims=True) + 0.02) * L
    arr = (np.clip(im[::-1], 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr)


SIDE, GAP3 = 720, 40
x0 = (OUTW - 3 * SIDE - 2 * GAP3) // 2
y0 = (OUTH - SIDE) // 2                # 11-29: deck label style, inside each square, top-left, white
tri = Image.new("RGB", (OUTW, OUTH), (0, 0, 0))
d = ImageDraw.Draw(tri)
LAB = ImageFont.truetype(BOLD, int(0.09 * SIDE))
for k, (cube, name, label) in enumerate(((lr, "euclid", "Euclid"), (sr, "polished", "POLISHed"),
                                         (jw, "jwst", "JWST"))):
    x = x0 + k * (SIDE + GAP3)
    tri.paste(square(cube, name).resize((SIDE, SIDE), Image.NEAREST if name == "euclid" else Image.LANCZOS),
              (x, y0))
    d.text((x + 26, y0 + 20), label, font=LAB, fill="white", stroke_width=5, stroke_fill="black", anchor="la")
# 11-29 (user): no caption under the triptych
save(tri, "HERO_3_triptych")

# 11-25 (user): "From this… …to THIS." side by side on one slide, before the title (the title and names, Prezi
# text over HERO_2_plain, come up when the pair fades out). OPEN_pair_from = Euclid + "From this…" with the right
# half empty; OPEN_pair_full = the same plus POLISHed + "…to THIS." on the right. In Prezi the "from" layer sits on
# top of the "full" one and fades out at click 2 (the right half appears), the full pair fades out at click 3.
PSIDE = 800
px0 = (OUTW - 2 * PSIDE - 220) // 2
px1 = px0 + PSIDE + 220
py0 = 150
CAP = py0 + PSIDE + 200                          # caption baseline


def pair(with_polished):
    im = Image.new("RGB", (OUTW, OUTH), (0, 0, 0))
    d = ImageDraw.Draw(im)
    im.paste(square(lr, "euclid").resize((PSIDE, PSIDE), Image.NEAREST), (px0, py0))
    d.text((px0 + PSIDE // 2, CAP), "From this…", font=BIG, fill="white", anchor="ms")
    if with_polished:
        im.paste(square(sr, "polished").resize((PSIDE, PSIDE), Image.LANCZOS), (px1, py0))
        w1 = d.textlength("…to ", font=BIG)
        w2 = d.textlength("THIS.", font=HUGE)
        x = px1 + PSIDE // 2 - (w1 + w2) / 2
        d.text((x, CAP), "…to ", font=BIG, fill="white", anchor="ls")
        d.text((x + w1, CAP), "THIS.", font=HUGE, fill=TEAL, anchor="ls")
    return im


save(pair(False), "OPEN_pair_from")
save(pair(True), "OPEN_pair_full")

# 11-29 (user): one background for the whole deck, white like the other cards; pictures fill the slide. White
# versions of the opening pair, the title view (galaxy square on the right, the Prezi title text on the left, in
# black) and the finale triptych. Ink #16202a, the deck's dark teal #0E8C7E (as the row numbers) for "THIS.".
INK, DTEAL = (22, 32, 42), (14, 140, 126)
LABW = ImageFont.truetype(BOLD, 70)


def labelled(cube, name, label, side, nearest=False):
    im = square(cube, name).resize((side, side), Image.NEAREST if nearest else Image.LANCZOS)
    ImageDraw.Draw(im).text((28, 22), label, font=ImageFont.truetype(BOLD, int(0.075 * side)), fill="white",
                            stroke_width=5, stroke_fill="black", anchor="la")
    return im


S2, G2 = 930, 200
x0 = (OUTW - 2 * S2 - G2) // 2
im = Image.new("RGB", (OUTW, OUTH), "white")
d = ImageDraw.Draw(im)
im.paste(labelled(lr, "euclid", "Euclid", S2, nearest=True), (x0, 70))
im.paste(labelled(sr, "polished", "POLISHed", S2), (x0 + S2 + G2, 70))
cap = 70 + S2 + 175
d.text((x0 + S2 // 2, cap), "From this…", font=BIG, fill=INK, anchor="ms")
w1, w2 = d.textlength("…to ", font=BIG), d.textlength("THIS.", font=HUGE)
xx = x0 + S2 + G2 + S2 // 2 - (w1 + w2) / 2
d.text((xx, cap), "…to ", font=BIG, fill=INK, anchor="ls")
d.text((xx + w1, cap), "THIS.", font=HUGE, fill=DTEAL, anchor="ls")
save(im, "OPEN_pair_white")

# 12-02 (user): the QR code to the viewer on the first slide. The same pair with smaller pictures and a wider
# middle gap holding the code (the bare page, which opens on the poster galaxy in DR1: a short URL gives a coarse,
# easily scanned code). Replaces OPEN_pair_white in Prezi at the same size and place.
VIEWER_URL = "https://cutout-production-538f5738.up.railway.app/"
S4, G4, Y4 = 840, 500, 95
x0 = (OUTW - 2 * S4 - G4) // 2
im = Image.new("RGB", (OUTW, OUTH), "white")
d = ImageDraw.Draw(im)
im.paste(labelled(lr, "euclid", "Euclid", S4, nearest=True), (x0, Y4))
im.paste(labelled(sr, "polished", "POLISHed", S4), (x0 + S4 + G4, Y4))
cap = Y4 + S4 + 175
d.text((x0 + S4 // 2, cap), "From this…", font=BIG, fill=INK, anchor="ms")
xx = x0 + S4 + G4 + S4 // 2 - (w1 + w2) / 2
d.text((xx, cap), "…to ", font=BIG, fill=INK, anchor="ls")
d.text((xx + w1, cap), "THIS.", font=HUGE, fill=DTEAL, anchor="ls")
qr = segno.make(VIEWER_URL, error="m")
nmod = qr.symbol_size(border=0)[0]
QR = (G4 - 60) // nmod * nmod                    # whole pixels per module
buf = io.BytesIO()
qr.save(buf, kind="png", scale=QR // nmod, border=0)
code = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
cx, cy = OUTW // 2, Y4 + S4 // 2
im.paste(code, (cx - QR // 2, cy - QR // 2 + 30))
d.text((cx, cy - QR // 2 - 10), "Try it", font=ImageFont.truetype(BOLD, 58), fill=DTEAL, anchor="ms")
save(im, "OPEN_pair_white_qr")

ST = 1190                                       # title view: the POLISHed galaxy, right; text goes left
im = Image.new("RGB", (OUTW, OUTH), "white")
im.paste(labelled(sr, "polished", "POLISHed", ST), (OUTW - 80 - ST, (OUTH - ST) // 2))
save(im, "TITLE_white")

S3, G3 = 740, 60
x0 = (OUTW - 3 * S3 - 2 * G3) // 2
im = Image.new("RGB", (OUTW, OUTH), "white")
for k, (cube, name, label) in enumerate(((lr, "euclid", "Euclid"), (sr, "polished", "POLISHed"), (jw, "jwst", "JWST"))):
    im.paste(labelled(cube, name, label, S3, nearest=name == "euclid"), (x0 + k * (S3 + G3), (OUTH - S3) // 2))
save(im, "TRI_white")

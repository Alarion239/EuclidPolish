"""11-29 (user, option A): the super-resolution card, after the lenses card. A toy lens (lens galaxy + an arc
of a clumpy background source, SIS with a 1" Einstein radius) goes through Euclid's forward model, one step per
panel: Sky -> Blur (the measured VIS ePSF, data/euclid_psf/psf_fig_full_mean.npz) -> Pixelation (0.1") -> Noise.
A teal arrow back from the last panel to the first is super-resolution. White background (the card is white),
panel labels in the deck style (Space Grotesk Bold, white with a black stroke, top-left inside the panel).
Output: prezi_upload/SUPERRES_diagram.jpg."""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import zoom
from scipy.signal import fftconvolve

from style import TALK

PIX, N = 0.02, 160                                   # 0.02"/px, 3.2" field
y, x = (np.indices((N, N)) - (N - 1) / 2) * PIX
RNG = np.random.default_rng(3)


def sersic(xx, yy, re, n, q=1.0, pa=0.0):
    c, s = np.cos(pa), np.sin(pa)
    u, v = c * xx + s * yy, (-s * xx + c * yy) / q
    b = 2 * n - 1 / 3
    return np.exp(-b * ((np.hypot(u, v) / re) ** (1 / n) - 1))


# SIS lens: beta = theta - thetaE * theta_hat
TE = 1.0
r = np.hypot(x, y) + 1e-9
bx, by = x - TE * x / r, y - TE * y / r
src = 0.5 * sersic(bx - 0.10, by - 0.06, 0.10, 1.0, 0.7, 0.5)
for cx, cy, a in ((0.02, 0.12, 2.0), (0.20, -0.04, 1.6), (0.16, 0.16, 1.2)):    # star-forming clumps
    src += a * np.exp(-((bx - cx) ** 2 + (by - cy) ** 2) / (2 * 0.018 ** 2))
lens = 0.5 * sersic(x, y, 0.22, 4.0, 0.85, 0.3)
LENS_C, SRC_C = np.array([1.0, 0.72, 0.42]), np.array([0.55, 0.78, 1.0])
sky = lens[..., None] * LENS_C + src[..., None] * SRC_C

psf = np.load("/Users/alarion239/Desktop/EuclidPolish/data/euclid_psf/psf_fig_full_mean.npz")["VIS"].astype(float)
c = np.array(np.unravel_index(np.argmax(psf), psf.shape))
psf = psf[c[0] - 40:c[0] + 41, c[1] - 40:c[1] + 41]       # 4" of the 0.05"/px ePSF
psf = np.clip(zoom(psf, 0.05 / PIX, order=1), 0, None)
psf /= psf.sum()
blur = np.dstack([fftconvolve(sky[..., k], psf, mode="same") for k in range(3)])
B = int(round(0.1 / PIX))
pix = blur.reshape(N // B, B, N // B, B, 3).mean(axis=(1, 3))
noise = pix + RNG.normal(0, 0.03, pix.shape[:2])[..., None]          # grey grain


def show(a, side):
    v = np.arcsinh(np.clip(a, 0, None) / 0.15) / np.arcsinh(2.0 / 0.15)
    im = Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8))
    return im.resize((side, side), Image.NEAREST if a.shape[0] < N else Image.LANCZOS)


FONT = os.path.join(TALK, "fonts", "SpaceGrotesk-Bold.ttf")
# 11-29 (user: fill the slide): a 2 x 2 cycle instead of a strip, so the card's left two thirds are filled.
# Forward model clockwise: Sky -> Blur -> Pixelation -> Noise; the teal arrow back from Noise up to Sky, labelled on
# the left. Dark teal #0E8C7E = the row numbers' teal (readable on white).
S, G, LW = 680, 250, 430                                   # panel side, gap, label column
X0, Y0 = LW + 150, 20
W, H = X0 + 2 * S + G + 20, Y0 + 2 * S + G + 20
TEAL, GREY = (14, 140, 126), (150, 158, 168)
im = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(im)
lab = ImageFont.truetype(FONT, int(0.085 * S))
pos = {"Sky": (X0, Y0), "Blur": (X0 + S + G, Y0), "Pixelation": (X0 + S + G, Y0 + S + G), "Noise": (X0, Y0 + S + G)}
for (a, name) in ((sky, "Sky"), (blur, "Blur"), (pix, "Pixelation"), (noise, "Noise")):
    x, y = pos[name]
    im.paste(show(a, S), (x, y))
    d.text((x + 24, y + 18), name, font=lab, fill="white", stroke_width=5, stroke_fill="black")


def head(x1, y1, ang, col, w):
    """Filled arrowhead with its tip at (x1, y1); returns where the shaft must stop (the head's base)."""
    L = 3.2 * w
    pts = [(x1, y1), (x1 - L * np.cos(ang - 0.45), y1 - L * np.sin(ang - 0.45)),
           (x1 - L * np.cos(ang + 0.45), y1 - L * np.sin(ang + 0.45))]
    d.polygon(pts, fill=col)
    b = 0.85 * L * np.cos(0.45)                       # a little inside the base, so no gap shows
    return x1 - b * np.cos(ang), y1 - b * np.sin(ang)


def arrow(x0, y0, x1, y1, col, w):
    """12-02 (user: arrows overlapped the straight segments): the shaft ends at the head's base."""
    ang = np.arctan2(y1 - y0, x1 - x0)
    bx, by = head(x1, y1, ang, col, w)
    d.line([(x0, y0), (bx, by)], fill=col, width=w)


c = S // 2
arrow(X0 + S + 35, Y0 + c, X0 + S + G - 35, Y0 + c, GREY, 13)                       # Sky -> Blur
arrow(X0 + S + G + c, Y0 + S + 35, X0 + S + G + c, Y0 + S + G - 35, GREY, 13)       # Blur -> Pixelation
arrow(X0 + S + G - 35, Y0 + S + G + c, X0 + S + 35, Y0 + S + G + c, GREY, 13)       # Pixelation -> Noise
xa = LW + 60                                                                          # Noise -> Sky, teal
TW = 17
y_lo, y_hi = Y0 + S + G + c, Y0 + c
bx, _ = head(X0 - 30, y_hi, 0.0, TEAL, TW)
# one polyline with mitred (square) corners: rectangles, so the elbows are solid and nothing pokes out
h = TW // 2
d.rectangle([xa - h, y_lo - h, X0 - 30, y_lo + h], fill=TEAL)                       # bottom leg (from Noise)
d.rectangle([xa - h, y_hi - h, xa + h, y_lo + h], fill=TEAL)                        # upright
d.rectangle([xa - h, y_hi - h, bx, y_hi + h], fill=TEAL)                            # top leg into the head
f2 = ImageFont.truetype(FONT, int(0.105 * S))
ym = Y0 + S + G // 2
d.text((xa - 40, ym - 8), "Super-", font=f2, fill=TEAL, anchor="rs")
d.text((xa - 40, ym + 8), "resolution", font=f2, fill=TEAL, anchor="rt")
out = os.path.join(TALK, "prezi_upload", "SUPERRES_diagram.jpg")
im.save(out, quality=93)
print(out, im.size)

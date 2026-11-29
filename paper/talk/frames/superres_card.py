"""11-29 (user, option A): the super-resolution card, after the lenses card. A toy lens (lens galaxy + an arc
of a clumpy background source, SIS with a 1" Einstein radius) goes through Euclid's forward model, one step per
panel: Sky -> Blur (the measured VIS ePSF, data/euclid_psf/psf_fig_full_mean.npz) -> Pixels (0.1") -> Noise.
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
S, GAP, M = 620, 190, 40                                  # panel side, gap (arrows), margin
W = 2 * M + 4 * S + 3 * GAP
H = M + S + 250
TEAL, INK = (47, 212, 191), (22, 32, 42)
im = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(im)
lab = ImageFont.truetype(FONT, int(0.09 * S))
xs = [M + k * (S + GAP) for k in range(4)]
for x0, (a, name) in zip(xs, ((sky, "Sky"), (blur, "Blur"), (pix, "Pixels"), (noise, "Noise"))):
    im.paste(show(a, S), (x0, M))
    d.text((x0 + 26, M + 20), name, font=lab, fill="white", stroke_width=5, stroke_fill="black")


def arrow(x0, y0, x1, y1, col, w):
    d.line([(x0, y0), (x1, y1)], fill=col, width=w)
    ang = np.arctan2(y1 - y0, x1 - x0)
    L = 3.2 * w
    pts = [(x1, y1), (x1 - L * np.cos(ang - 0.45), y1 - L * np.sin(ang - 0.45)),
           (x1 - L * np.cos(ang + 0.45), y1 - L * np.sin(ang + 0.45))]
    d.polygon(pts, fill=col)


for k in range(3):                                         # forward model: grey arrows between panels
    arrow(xs[k] + S + 30, M + S // 2, xs[k + 1] - 30, M + S // 2, (150, 158, 168), 12)
# super-resolution: teal arrow back, under the row, from Noise to Sky
yb = M + S + 120
x_noise, x_sky = xs[3] + S // 2, xs[0] + S // 2
d.line([(x_noise, M + S + 25), (x_noise, yb)], fill=TEAL, width=16)
d.line([(x_noise, yb), (x_sky, yb)], fill=TEAL, width=16)
arrow(x_sky, yb, x_sky, M + S + 25, TEAL, 16)
d.text(((x_noise + x_sky) // 2, yb + 40), "Super-resolution", font=ImageFont.truetype(FONT, int(0.11 * S)),
       fill=TEAL, anchor="mt")
out = os.path.join(TALK, "prezi_upload", "SUPERRES_diagram.jpg")
im.save(out, quality=93)
print(out, im.size)

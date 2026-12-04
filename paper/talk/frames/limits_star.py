"""12-02 (user: "we don't have the hole limitation anymore; include the bright stars limitation"): the limits
card's picture is now a very bright real DR1 star (VIS ~8-10 mag, star 17 of the bright-star check inputs,
data/bright_star_check/bright_star_check_inputs_20261127.npz) as Euclid sees it and as member_285 @3M POLISHes
it (output/bright_star_check_20261201b, scripts/bright_star_check.py). Two 30" squares centred on the star, Euclid
and POLISHed (the card shows Euclid on arrival and fades POLISHed in on top, as it did for the poster core), same AB stretch (ab_colour.py); blank Euclid pixels (exact zeros: the saturated core and
its bleed trail) near-black, as the model sees them. 285 was trained without bright stars, so it breaks the spikes and halo into dark
rays. 12-04 (user: "use specific words of saturation/diffraction spikes"): the Euclid panel names its saturated
core and a diffraction spike. Output: prezi_upload/LIM4_star_{euclid,polished}.jpg (1600 px, the size of the hole panels they replace)."""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ab_colour import ab_intensity, ab_rgb, noise_sigma

T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = "/Users/alarion239/Desktop/EuclidPolish"
STAR, HALF = 17, 300                                         # star index; half-width in 0.05" pixels (15")
lr = np.load(os.path.join(ROOT, "data/bright_star_check/bright_star_check_inputs_20261127.npz"))["centred"][STAR]
sr = np.load(os.path.join(ROOT, "output/bright_star_check_20261201b/sr_milestone-member_285-3000000.npz"))[
    f"centred_{STAR}"].astype(float)
lr = lr.astype(float)
lr[np.any(lr == 0, axis=-1)] = np.nan                       # blanks -> near-black
up = np.repeat(np.repeat(lr, 2, 0), 2, 1) / 4                # e- per 0.05" pixel, like the SR
c = sr.shape[0] // 2
sl = (slice(c - HALF, c + HALF), slice(c - HALF, c + HALF))
L, S = up[sl], sr[sl]
w = float(np.nanpercentile(ab_intensity(L), 99.0))
lev = dict(white=w, knee=w / 30, black=1.5 * noise_sigma(L))
a, b = ab_rgb(L, hole=0.04, **lev), ab_rgb(S, **lev)
font = ImageFont.truetype(os.path.join(T, "fonts", "SpaceGrotesk-Bold.ttf"), 96)
small = ImageFont.truetype(os.path.join(T, "fonts", "SpaceGrotesk-Bold.ttf"), 62)
# (text, text anchor point, line from, line to) in 1600 px output coordinates
NOTES = (("saturated core", (55, 215), (330, 270), (735, 735)),
         ("diffraction spike", (945, 150), (1240, 205), (1325, 300)))


def note(draw, text, at, a, b):
    draw.line([a, b], fill="black", width=13)
    draw.line([a, b], fill="white", width=6)
    draw.text(at, text, font=small, fill="white", stroke_width=6, stroke_fill="black", anchor="lm")


for rgb, name, label in ((a, "euclid", "Euclid"), (b, "polished", "POLISHed")):
    out = Image.fromarray((rgb * 255).astype(np.uint8)).resize((1600, 1600), Image.LANCZOS)
    dr = ImageDraw.Draw(out)
    dr.text((50, 40), label, font=font, fill="white", stroke_width=7, stroke_fill="black")
    if name == "euclid":
        for n in NOTES:
            note(dr, *n)
    path = os.path.join(T, "prezi_upload", f"LIM4_star_{name}.jpg")
    out.save(path, quality=92)
    print(path)

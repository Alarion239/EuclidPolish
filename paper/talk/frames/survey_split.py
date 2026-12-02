"""11-27 (user, slides 8-9): on the returns to the survey window and to the sky-share card, Euclid on one
side and every other survey in turn on the other, so the audience sees Euclid is only beaten by Hubble/JWST
in sharpness and by the all-sky surveys in coverage.

WIN_<s>.jpg   the zoom window, 16:9: the same 25" x 28" field around the HUDF spiral, Euclid (left) | survey s
              (right), each at its native pixel and with the same colour as its inset on the first visit.
COV_<s>.jpg   the sky-share card below its title: one square of the DSS2 all-sky box (3317"), dimmed, split down
              the middle: Euclid's box on the left half, survey s's box on the right (side ∝ sqrt(area), each
              filled with that survey's own wide image).
              Needs data/al_cache/ from hudf_area_ladder.py.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

import hudf_area_ladder as AL
import hudf_ladder as L
from style import TALK

OUTD = os.path.join(TALK, "prezi_upload", "v24")
os.makedirs(OUTD, exist_ok=True)
FONT = os.path.join(TALK, "fonts", "SpaceGrotesk-Bold.ttf")
SURVEYS = ["dss", "ps1", "ls", "hst", "jwst"]
PSF = {k: v[2] for k, v in AL.NAMES.items()}
NAME = {k: v[0] for k, v in AL.NAMES.items()}
AREA = {k: v[1] for k, v in AL.NAMES.items()}

# ---------- window pairs ----------
FW, FH = 25.1, 28.35                       # field of one half, arcsec (two halves + gap = the 50.4" window)
GAP_PX, PX = 8, 0.025                      # output: 0.025"/px -> 2016 x 1134
CW, CH = int(round(FW / PX)), int(round(FH / PX))
CRA = AL.GRA - 0.6 / 3600 / AL.COSD        # the spiral, nudged 0.6" west so Euclid's field covers the left edge
CDEC = AL.GDEC


def sources(inst):
    """(planes as (array, wcs), native scale, smoothing sigma in px, stats region (ra, dec, size))."""
    if inst == "dss":
        a, w = L.load("dsswide_red.fits")
        a[a == 0] = np.nan
        return [(a, w)] * 3, 1.0, 0, (AL.WIN_RA, AL.WIN_DEC, 160.0)
    if inst == "ps1":
        return [L.load(f"ps1big_{b}.fits") for b in ("i", "r", "g")], 0.25, 1.0, (AL.WIN_RA, AL.WIN_DEC, 160.0)
    if inst == "ls":
        big, wb = L.load("lsbig_griz.fits")
        return [(big[i], wb) for i in (3, 1, 0)], 0.262, 0.7, (AL.WIN_RA, AL.WIN_DEC, 160.0)
    if inst == "euclid":
        return L.bands("euclid"), 0.1, 0, (L.RA0, L.DEC0, L.FIELD)
    return L.bands(inst), 0.03, 0, (AL.GRA, AL.GDEC, AL.SIDE[inst])


def half(inst, ra=None, dec=None, fw=FW, fh=FH, px=None):
    """inst's image of the fw x fh field around (ra, dec) (default: one half of the split window), resized to
    the 0.025"/px output grid (or ``px``)."""
    ra, dec = (CRA, CDEC) if ra is None else (ra, dec)
    src, sc, sm, (sra, sdec, ssz) = sources(inst)
    stat = [AL.resample(a, w, sra, sdec, sc, ssz) for a, w in src]
    if sm:
        stat = [gaussian_filter(p, sm) for p in stat]
    med, white = AL.stretch(stat, inst)
    planes = [AL.resample(a, w, ra, dec, sc, fw, fh) for a, w in src]
    if sm:
        planes = [gaussian_filter(p, sm) for p in planes]
    chroma = {"euclid": AL.CHROMA["euclid"] / 0.1, "ps1": AL.CHROMA["ground"] / sc, "ls": AL.CHROMA["ground"] / sc}
    img = AL.colour(planes, med, white, L.INST[inst][3], chroma_px=chroma.get(inst, 0), cap=inst == "euclid")
    im = Image.fromarray((img[::-1] * 255).astype(np.uint8))           # grid is y-up
    px = px or PX
    size = (int(round(fw / px)), int(round(fh / px)))
    return im.resize(size, Image.LANCZOS if inst in ("hst", "jwst") else Image.NEAREST)


def label(d, xy, text, size, anchor="la", ink=False):
    f = ImageFont.truetype(FONT, size)
    if ink:                                   # on the white card: plain ink, no outline
        d.text(xy, text, font=f, fill=(22, 32, 42), anchor=anchor)
        return
    d.text(xy, text, font=f, fill="white", stroke_width=max(2, size // 12), stroke_fill="black", anchor=anchor)


def window_pairs():
    eu = half("euclid")
    size = int(round(AL.WIN_LABEL / PX))
    pad = int(round(0.03 * FH / PX))
    for s in SURVEYS:
        canvas = Image.new("RGB", (2 * CW + GAP_PX, CH), "black")
        canvas.paste(eu, (0, 0))
        canvas.paste(half(s), (CW + GAP_PX, 0))
        d = ImageDraw.Draw(canvas)
        label(d, (pad, pad), f"Euclid, {PSF['euclid']}", size)
        label(d, (CW + GAP_PX + pad, pad), f"{NAME[s]}, {PSF[s]}", size)
        canvas.save(os.path.join(OUTD, f"WIN_{s}.jpg"), quality=92)
        print("WIN", s, canvas.size, flush=True)


# ---------- resolution walk (slide 5) ----------
# 11-29 (user, slide 4): coverage and resolution are separate slides. The window slide shows the Hubble and JWST
# boxes by area; the next slide is this frame beside it, the whole 50" window in one survey at a time, sharpest
# first: JWST, Hubble, DES, DSS2.
RES = ["jwst", "hst", "ls", "dss"]


def res_frames():
    size = int(round(AL.WIN_LABEL / PX))
    pad = int(round(0.03 * AL.WIN_H / PX))
    for s in RES:
        im = half(s, AL.WIN_RA, AL.WIN_DEC, AL.WIN_W, AL.WIN_H)
        label(ImageDraw.Draw(im), (pad, pad), f"{NAME[s]}, {PSF[s]}", size)
        im.save(os.path.join(OUTD, f"RES_{s}.jpg"), quality=92)
        print("RES", s, im.size, flush=True)


# ---------- coverage split ----------
# 11-29 (user, slide 8): one field split down the middle, not the field repeated: the DSS2 all-sky box, dimmed,
# Euclid's box (concentric, side ∝ sqrt(area)) on the left half, survey s's box on the right half. Labels sit in
# the black margins beside the square. A box too small to see gets a ring around it.
SQ, W2, H2 = 1900, 4180, 2000              # px; the card's content area below the title is 17411 x 8331 units
DIM = 0.35
LAB = 92


def box_layer(inst, bg):
    """The full square: dimmed DSS2 with inst's box (its own image) pasted at the centre, outlined."""
    c = np.load(os.path.join(AL.CACHE_DIR, f"AL_cache_{inst}.npz"))
    img = Image.fromarray((c["img"][::-1] * 255).astype(np.uint8))
    if inst == "dss":
        sq, n = img.resize((SQ, SQ), Image.LANCZOS), SQ
    else:
        sq = bg.copy()
        n = max(2, int(round(AL.SIDE[inst] / AL.SIDE["dss"] * SQ)))
        sq.paste(img.resize((n, n), Image.LANCZOS), ((SQ - n) // 2, (SQ - n) // 2))
    d = ImageDraw.Draw(sq)
    x0 = (SQ - n) // 2
    d.rectangle([x0, x0, x0 + n - 1, x0 + n - 1], outline=(235, 235, 235), width=5 if n > 40 else 2)
    if n < 40:
        r = 46
        d.ellipse([SQ // 2 - r, SQ // 2 - r, SQ // 2 + r, SQ // 2 + r], outline=(235, 235, 235), width=5)
    return sq


def coverage_pairs():
    dss = np.load(os.path.join(AL.CACHE_DIR, "AL_cache_dss.npz"))["img"][::-1]
    bg = Image.fromarray((dss * DIM * 255).astype(np.uint8)).resize((SQ, SQ), Image.LANCZOS)
    eu = box_layer("euclid", bg)
    x0, y0 = (W2 - SQ) // 2, (H2 - SQ) // 2
    for s in SURVEYS:
        sq = box_layer(s, bg)
        sq.paste(eu.crop((0, 0, SQ // 2, SQ)), (0, 0))
        d = ImageDraw.Draw(sq)
        d.line([(SQ // 2, 0), (SQ // 2, SQ)], fill=(255, 255, 255), width=6)
        canvas = Image.new("RGB", (W2, H2), "white")   # 11-29: white like every card (the window layers fall
        canvas.paste(sq, (x0, y0))                     # inside the dark square, so no speck shows)
        d = ImageDraw.Draw(canvas)
        label(d, (x0 - 50, y0 + 10), "Euclid", LAB, anchor="ra", ink=True)
        label(d, (x0 - 50, y0 + 10 + int(1.25 * LAB)), AREA["euclid"], LAB, anchor="ra", ink=True)
        label(d, (x0 + SQ + 50, y0 + 10), NAME[s], LAB, anchor="la", ink=True)
        label(d, (x0 + SQ + 50, y0 + 10 + int(1.25 * LAB)), AREA[s], LAB, anchor="la", ink=True)
        canvas.save(os.path.join(OUTD, f"COV_{s}.jpg"), quality=92)
        print("COV", s, canvas.size, flush=True)


# ---------- all areas nested (11-29, user) ----------
# One picture instead of five clicks: the DSS2 all-sky box with every survey's box nested inside it, largest first
# (Pan-STARRS, Euclid, DES, Hubble, JWST), each filled with that survey's own image; Euclid's box in the deck teal.
# Labels top-left inside the big boxes; Hubble and JWST (dots at this scale) labelled in the right margin.
def nested():
    NQ, W3, H3 = 1940, 4180, 2000
    sq = Image.fromarray((np.load(os.path.join(AL.CACHE_DIR, "AL_cache_dss.npz"))["img"][::-1] * 255)
                         .astype(np.uint8)).resize((NQ, NQ), Image.LANCZOS)
    d = ImageDraw.Draw(sq)
    lab = ImageFont.truetype(FONT, 66)
    boxes = {}
    for inst in ("ps1", "euclid", "ls", "hst", "jwst"):
        n = max(2, int(round(AL.SIDE[inst] / AL.SIDE["dss"] * NQ)))
        img = Image.fromarray((np.load(os.path.join(AL.CACHE_DIR, f"AL_cache_{inst}.npz"))["img"][::-1] * 255)
                              .astype(np.uint8)).resize((n, n), Image.LANCZOS)
        x0 = (NQ - n) // 2
        sq.paste(img, (x0, x0))
        boxes[inst] = (x0, n)
    teal = (14, 140, 126)
    for inst in ("dss", "ps1", "euclid", "ls", "hst", "jwst"):
        x0, n = boxes.get(inst, (0, NQ))
        col = (47, 212, 191) if inst == "euclid" else (235, 235, 235)
        d.rectangle([x0, x0, x0 + n - 1, x0 + n - 1], outline=col, width=9 if inst == "euclid" else (5 if n > 40 else 2))
        if n > 200:
            d.text((x0 + 16, x0 + 12), f"{NAME[inst]}, {AREA[inst]}", font=lab, fill=col if inst == "euclid" else "white",
                   stroke_width=5, stroke_fill="black")
    canvas = Image.new("RGB", (W3, H3), "white")
    x0, y0 = (W3 - NQ) // 2, (H3 - NQ) // 2
    canvas.paste(sq, (x0, y0))
    d = ImageDraw.Draw(canvas)
    cx, cy = x0 + NQ // 2, y0 + NQ // 2
    ink = (22, 32, 42)
    for k, inst in enumerate(("hst", "jwst")):
        ty = cy - 70 + 140 * k
        tx = x0 + NQ + 60
        d.line([(cx + 8, cy), (x0 + NQ - 30, ty)], fill=(235, 235, 235), width=3)
        d.line([(x0 + NQ - 30, ty), (tx - 12, ty)], fill=ink, width=3)
        d.text((tx, ty), f"{NAME[inst]}, {AREA[inst]}", font=lab, fill=ink, anchor="lm")
    canvas.save(os.path.join(OUTD, "COV_nested.jpg"), quality=92)
    print("COV_nested", canvas.size)


# ---------- one patch, one split (12-02, user: design A) ----------
# The whole resolution/coverage section on ONE patch: a 32" x 18" frame 3.5" west of the HUDF spiral (Euclid's stack
# covers it to the edge), split down the spiral's column like the website's split: Euclid on the left, one survey
# on the right (DSS2 on arrival, then Pan-STARRS, DES, Hubble, JWST), each labelled with its PSF and sky area.
SPLIT_FW, SPLIT_FH, SPLIT_PX, SPLIT_WEST, SPIRAL_DX = 32.0, 18.0, 0.0125, 3.5, 0.0
SPLIT_ORDER = ["dss", "ps1", "ls", "hst", "jwst"]


def patch_splits():
    ra = AL.GRA - SPLIT_WEST / 3600 / AL.COSD
    eu = half("euclid", ra, AL.GDEC, SPLIT_FW, SPLIT_FH, SPLIT_PX)
    W, H = eu.size
    seam = W // 2 - int(round((SPLIT_WEST - SPIRAL_DX) / SPLIT_PX))   # the spiral's column (GRA: its measured blue centroid is within 0.1")
    big, small = int(0.05 * W), int(0.034 * W)
    pad = int(0.018 * W)

    def lab(d, x, text, sub, anchor):
        d.text((x, pad), text, font=ImageFont.truetype(FONT, big), fill="white", stroke_width=big // 10,
               stroke_fill="black", anchor=anchor)
        d.text((x, pad + int(1.2 * big)), sub, font=ImageFont.truetype(FONT, small), fill="white",
               stroke_width=small // 9, stroke_fill="black", anchor=anchor)
    for s in SPLIT_ORDER:
        im = eu.copy()
        im.paste(half(s, ra, AL.GDEC, SPLIT_FW, SPLIT_FH, SPLIT_PX).crop((seam, 0, W, H)), (seam, 0))
        d = ImageDraw.Draw(im)
        d.line([(seam, 0), (seam, H)], fill="white", width=max(4, W // 320))
        lab(d, pad, "Euclid", f"{PSF['euclid']}, {AREA['euclid']}", "la")
        lab(d, W - pad, NAME[s], f"{PSF[s]}, {AREA[s]}", "ra")
        im.save(os.path.join(OUTD, f"SPLIT_{s}.jpg"), quality=92)
        print("SPLIT", s, im.size, flush=True)


# ---------- the window, split (12-02, user: "same outline; in the most zoomed-in view show the split") ----------
# The 50" zoom window itself (AL.WIN_RA/DEC, WIN_W x WIN_H: the exact field and size of WIN_<s>/RES_<s>, so each
# replaces a WIN_<s> in place), split down the HUDF spiral's column like the viewer's split: Euclid left of the seam,
# survey s right of it. Labels as on the window pictures: name and PSF, top-left / top-right.
def window_splits():
    eu = half("euclid", AL.WIN_RA, AL.WIN_DEC, AL.WIN_W, AL.WIN_H)
    W, H = eu.size
    seam = int(round(W / 2 + (-(AL.GRA - AL.WIN_RA) * AL.COSD * 3600) / PX))      # x right = west
    size = int(round(AL.WIN_LABEL / PX))
    pad = int(round(0.03 * AL.WIN_H / PX))
    for s in SPLIT_ORDER:
        im = eu.copy()
        im.paste(half(s, AL.WIN_RA, AL.WIN_DEC, AL.WIN_W, AL.WIN_H).crop((seam, 0, W, H)), (seam, 0))
        d = ImageDraw.Draw(im)
        d.line([(seam, 0), (seam, H)], fill="white", width=6)
        label(d, (pad, pad), f"Euclid, {PSF['euclid']}", size)
        label(d, (W - pad, pad), f"{NAME[s]}, {PSF[s]}", size, anchor="ra")
        im.save(os.path.join(OUTD, f"SPLITW_{s}.jpg"), quality=92)
        print("SPLITW", s, im.size, "seam", seam, flush=True)


if __name__ == "__main__":
    coverage_pairs()
    window_pairs()
    res_frames()

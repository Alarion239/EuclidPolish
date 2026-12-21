"""PSF-matching kernels for the viewer's spectrum panel (services/cutout/static/sed_kernels.json).

The panel measures a source's four-band magnitudes on the Euclid images in one
circular aperture. NISP's PSF is ~2.5× wider than VIS's (within 0.3″ VIS holds
~82% of a star's light, H ~39%), so raw aperture colours are far too blue. The
viewer therefore blurs VIS, Y and J to H's PSF with these kernels first: then a
point source (or any source) puts the same share of its light in the aperture in
every band and the colours are right. The aperture correction then turns the matched
aperture flux into the light a point source puts within 3″ in that band:
EE_band(3″) / EE_H(r). Not a total to infinity: the ePSFs put 2.6% (VIS) and 10–11%
(NISP) of the light beyond 3″, far wings from stacked stars that only a taper cleaned;
within 3″ real Q1 stars follow the ePSFs to a few per cent (checked 2026-12-03), and
these 3″ magnitudes match the MER catalogue's star colours (VIS_PSF − H_TEMPLFIT) to
0.02 mag, where totals to infinity came out 0.08 mag redder.

PSFs: each band's mean ePSF (HDU 0 of data/euclid_psf/euclid_psf_<band>.fits,
0.05″, cleaned as on load: radial taper, sum 1), shifted half an HR pixel and
2×2 sum-rebinned the way the forward model samples it, so a point source sits on
an LR pixel centre. Kernel: Fourier ratio with a split-cosine-bell window, then
cropped to KERNEL_SIDE (not re-normalised: the inner profile must stay right).

Checks printed (and stored in the JSON):
  * mean PSFs: matched EE vs H's EE at each aperture radius (should be ≲0.3%);
  * the 44 PSF clusters (the PSF varies over the sky; the viewer only has the
    mean): the colour error of a point source when the field's true PSF is a
    cluster's and the kernel is the mean's, per radius (median and 90th pct).

Run: python scripts/viewer_sed_kernels.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import fourier_shift

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid_polish.io.fits_values import image_hdu, number, pixels  # noqa: E402
from euclid_polish.psf.core import PSF_TAPER_INNER_FRAC, PSF_TAPER_OUTER_FRAC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PSF_DIR = ROOT / "data" / "euclid_psf"
OUT = ROOT / "services" / "cutout" / "static" / "sed_kernels.json"
BANDS = {"VIS": "VIS", "Y_E": "Y", "J_E": "J", "H_E": "H"}
LR = 0.1                    # ″ per Euclid MER pixel
KERNEL_SIDE = 51            # LR pixels (±2.5″)
HR_SIDE = 101               # H PSF at 0.05″ for blurring POLISH (±2.5″)
WORK_SIDE = 255             # LR stamp the kernels are computed on (25.5″)
RADII = [0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0]
TAPER_IN, TAPER_OUT = PSF_TAPER_INNER_FRAC, PSF_TAPER_OUTER_FRAC
SUB = 8                     # aperture sub-sampling per LR pixel side


def cleaned(data: np.ndarray) -> np.ndarray:
    """PSF.background_cleaned with the defaults (radial cosine taper, sum 1)."""
    d = np.asarray(data, np.float64).copy()
    H, W = d.shape
    half = min(H, W) / 2.0
    yy, xx = np.indices(d.shape, dtype=np.float64)
    rr = np.hypot(yy - (H - 1) / 2.0, xx - (W - 1) / 2.0)
    d *= 0.5 * (1.0 + np.cos(np.pi * np.clip((rr - TAPER_IN * half) / ((TAPER_OUT - TAPER_IN) * half), 0, 1)))
    return d / d.sum()


def to_lr(hr: np.ndarray) -> np.ndarray:
    """0.05″ PSF (odd side, centred) → 0.1″ PSF centred on an LR pixel centre."""
    n = hr.shape[0]
    shifted = np.fft.ifft2(fourier_shift(np.fft.fft2(hr), (0.5, 0.5))).real
    # The centre is now at (n−1)/2 + ½: HR pixels c, c+1 (c = (n−1)/2) form one LR pixel.
    c = (n - 1) // 2
    start = c % 2
    m = (n - start) // 2
    lr = shifted[start:start + 2 * m, start:start + 2 * m].reshape(m, 2, m, 2).sum(axis=(1, 3))
    centre = (c - start) // 2
    half = WORK_SIDE // 2
    pad = max(0, half - centre, half - (m - 1 - centre))
    lr = np.pad(lr, pad)
    centre += pad
    out = lr[centre - half:centre + half + 1, centre - half:centre + half + 1]
    return out


def aperture_mask(side: int, r_px: float) -> np.ndarray:
    """Fraction of each pixel inside a circle of r_px around the stamp's centre pixel."""
    c = (side - 1) / 2.0
    s = (np.arange(SUB) + 0.5) / SUB - 0.5
    y = (np.arange(side)[:, None] + s[None, :]).ravel() - c
    inside = (y[:, None] ** 2 + y[None, :] ** 2) <= r_px ** 2
    return inside.reshape(side, SUB, side, SUB).mean(axis=(1, 3))


MASKS = {r: aperture_mask(WORK_SIDE, r / LR) for r in RADII}


def ee(img: np.ndarray) -> np.ndarray:
    return np.array([(img * MASKS[r]).sum() for r in RADII])


def window(side: int, alpha: float, beta: float) -> np.ndarray:
    """photutils' SplitCosineBellWindow on a side×side frequency grid."""
    f = np.fft.fftshift(np.fft.fftfreq(side))
    rr = np.hypot(f[:, None], f[None, :]) / 0.5          # 1 at Nyquist along an axis
    w = np.ones_like(rr)
    r_in = 1 - alpha - beta
    taper = (rr >= r_in) & (rr <= 1 - beta)
    w[taper] = 0.5 * (1 + np.cos(np.pi * (rr[taper] - r_in) / alpha))
    w[rr > 1 - beta] = 0
    return np.fft.ifftshift(w)


def matching_kernel(src: np.ndarray, tgt: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    S, T = np.fft.fft2(np.fft.ifftshift(src)), np.fft.fft2(np.fft.ifftshift(tgt))
    ratio = np.where(np.abs(S) > 1e-12, T / np.where(np.abs(S) > 1e-12, S, 1), 0)
    k = np.fft.fftshift(np.fft.ifft2(ratio * window(src.shape[0], alpha, beta)).real)
    c, h = WORK_SIDE // 2, KERNEL_SIDE // 2
    return k[c - h:c + h + 1, c - h:c + h + 1]


def convolve(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    kp = np.zeros_like(img)
    c, h = WORK_SIDE // 2, KERNEL_SIDE // 2
    kp[c - h:c + h + 1, c - h:c + h + 1] = k
    return np.fft.ifft2(np.fft.fft2(img) * np.fft.fft2(np.fft.ifftshift(kp))).real


def load(band: str, hdu: int) -> np.ndarray:
    with fits.open(PSF_DIR / f"euclid_psf_{BANDS[band]}.fits") as h:
        return to_lr(cleaned(pixels(h, hdu)))


def cluster_coords(band: str) -> dict[tuple[float, float], int]:
    with fits.open(PSF_DIR / f"euclid_psf_{BANDS[band]}.fits") as h:
        headers = [image_hdu(h, i).header for i in range(1, len(h))]
    return {(round(number(x, "RA"), 6), round(number(x, "DEC"), 6)): i
            for i, x in enumerate(headers, start=1)}


def main() -> None:
    mean = {b: load(b, 0) for b in BANDS}
    ee_h = ee(mean["H_E"])
    best = {}
    for b in ("VIS", "Y_E", "J_E"):
        trials = []
        for alpha in (0.2, 0.35, 0.5):
            for beta in (0.0, 0.1, 0.2, 0.3):
                k = matching_kernel(mean[b], mean["H_E"], alpha, beta)
                err = ee(convolve(mean[b], k)) / ee_h - 1
                trials.append((float(np.max(np.abs(err))), alpha, beta, k, err))
        trials.sort(key=lambda t: t[0])
        worst, alpha, beta, k, err = trials[0]
        best[b] = {"kernel": k, "alpha": alpha, "beta": beta, "ee_err": err}
        print(f"{b:4s} → H  window α={alpha} β={beta}  kernel sum {k.sum():.4f}  "
              f"EE error per radius: " + " ".join(f"{e * 100:+.2f}%" for e in err))

    # PSF variation over the sky: NISP clusters (Y, J, H share positions), each
    # with the nearest VIS cluster (VIS has its own, fewer clusters).
    coords = {b: cluster_coords(b) for b in BANDS}
    common = set(coords["Y_E"]) & set(coords["J_E"]) & set(coords["H_E"])
    vis_pos = np.array(list(coords["VIS"]))

    def nearest_vis(pos):
        ra, dec = np.radians(vis_pos[:, 0]), np.radians(vis_pos[:, 1])
        r0, d0 = np.radians(pos[0]), np.radians(pos[1])
        cosd = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - r0)
        i = int(np.argmax(cosd))
        return coords["VIS"][tuple(vis_pos[i])], float(np.degrees(np.arccos(min(1, cosd[i]))))

    print(f"{len(common)} NISP PSF clusters, each paired with its nearest of {len(vis_pos)} VIS clusters")
    colour_err = {b: [] for b in ("VIS", "Y_E", "J_E")}
    total_err = []
    for pos in sorted(common):
        vis_hdu, sep = nearest_vis(pos)
        cl = {b: load(b, coords[b][pos]) for b in ("Y_E", "J_E", "H_E")}
        cl["VIS"] = load("VIS", vis_hdu)
        ee_hc = ee(cl["H_E"])
        total_err.append(-2.5 * np.log10(ee_hc / ee_h))          # H total mag error from the mean EE
        for b in colour_err:
            m = ee(convolve(cl[b], best[b]["kernel"]))
            colour_err[b].append(-2.5 * np.log10(m / ee_hc))      # band − H colour error (mag)
    sys = {}
    print("point-source colour error, field PSF = a cluster's, kernel = the mean's (mag):")
    print("  r″     " + "  ".join(f"{r:>5.2f}" for r in RADII))
    for b, errs in colour_err.items():
        a = np.abs(np.array(errs))
        sys[b] = {"median": np.median(a, 0).round(4).tolist(),
                  "p90": np.percentile(a, 90, 0).round(4).tolist()}
        print(f"  {b}−H p50 " + "  ".join(f"{v:5.3f}" for v in np.median(a, 0)))
        print(f"  {b}−H p90 " + "  ".join(f"{v:5.3f}" for v in np.percentile(a, 90, 0)))
    a = np.abs(np.array(total_err))
    sys["H_total"] = {"median": np.median(a, 0).round(4).tolist(),
                      "p90": np.percentile(a, 90, 0).round(4).tolist()}
    print("  H tot p50 " + "  ".join(f"{v:5.3f}" for v in np.median(a, 0)))
    print("  H tot p90 " + "  ".join(f"{v:5.3f}" for v in np.percentile(a, 90, 0)))

    # Encircled energy of H's PSF on a fine radius grid, for the aperture correction.
    ee_r = np.round(np.arange(0.1, 3.0001, 0.05), 3)
    ee_tab = [float((mean["H_E"] * aperture_mask(WORK_SIDE, r / LR)).sum()) for r in ee_r]
    # H's PSF at 0.05″ (cleaned, not re-normalised after the crop): the viewer blurs
    # POLISH's 0.05″ output with it, so POLISH is measured at H's resolution like Euclid.
    with fits.open(PSF_DIR / "euclid_psf_H.fits") as h:
        hr = cleaned(pixels(h))
    c, k = (hr.shape[0] - 1) // 2, HR_SIDE // 2
    psf_h_hr = hr[c - k:c + k + 1, c - k:c + k + 1]
    print(f"H PSF at 0.05″, {HR_SIDE}² crop: sum {psf_h_hr.sum():.4f}")

    def b64(a: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(a, "<f4").tobytes()).decode()

    out = {
        "about": "scripts/viewer_sed_kernels.py. kernels: VIS/Y/J → H PSF-matching kernels at 0.1″ "
                 "(side `side`); psf_h_hr: H's PSF at 0.05″ (side `hr_side`); both centred, row-major, "
                 "little-endian float32 in base64. ee_h: H's encircled energy at radius ee_r (″); "
                 "ee3: each band's at 3″.",
        "pixel_arcsec": LR,
        "side": KERNEL_SIDE,
        "hr_side": HR_SIDE,
        "kernels": {b: b64(best[b]["kernel"]) for b in best},
        "psf_h_hr": b64(psf_h_hr),
        "windows": {b: [best[b]["alpha"], best[b]["beta"]] for b in best},
        "ee_r": ee_r.tolist(),
        "ee_h": [round(v, 6) for v in ee_tab],
        "ee3": {b: round(float((mean[b] * aperture_mask(WORK_SIDE, 3.0 / LR)).sum()), 6) for b in BANDS},
        "check": {
            "radii": RADII,
            "matched_ee_error": {b: np.round(best[b]["ee_err"], 5).tolist() for b in best},
            "cluster_colour_error_mag": sys,
            "n_clusters": len(common),
        },
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

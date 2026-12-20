"""DR1 coverage for the viewer's map (services/cutout/static/moc/): IRSA's Wide and Deep
MOCs degraded to HEALPix order 10 (3.4' cells).

Aladin Lite rebuilds a MOC's outline or fill on every frame the map moves; IRSA's
order-13 MOCs (25" cells, 201k + 19k) took ~29 ms of page-thread time per frame at a
1 deg view (2.1 GHz Xeon; perf/run.py --only map), order 10 ~7 ms. The coverage grows
by at most one order-10 cell at its edge (sky fraction +1.5% for Wide). Also 155 KB
to download instead of 892 KB.

    pip install mocpy
    python scripts/viewer_mocs.py [--order 10]
"""
import argparse
import tempfile
import urllib.request
from pathlib import Path

from mocpy import MOC  # pyright: ignore[reportMissingImports] - installed by hand for this script

IRSA = "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/dr1/MOC/euclid_dr1_{}.moc.moc.fits"
OUT = Path(__file__).resolve().parents[1] / "services" / "cutout" / "static" / "moc"


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--order", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("wide", "deep"):
            src = Path(tmp) / f"{name}.fits"
            urllib.request.urlretrieve(IRSA.format(name), src)
            moc = MOC.from_fits(src)
            small = moc.degrade_to_order(args.order)
            dst = OUT / f"dr1_{name}.o{args.order}.fits"
            small.save(dst, format="fits", overwrite=True)
            print(f"{dst.name}: {dst.stat().st_size} B, "
                  f"sky fraction {moc.sky_fraction:.6f} -> {small.sky_fraction:.6f}")


if __name__ == "__main__":
    main()

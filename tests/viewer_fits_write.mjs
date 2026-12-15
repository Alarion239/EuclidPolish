// Writes the viewer's FITS cutouts (services/cutout/static/fits.js) for
// tests/test_viewer_fits.py, which reads them back with astropy:
//   node viewer_fits_write.mjs <mosaic header text> <out dir> <x0> <y0> <w> <h>
// Euclid: pixel value = 1000·row + col of the mosaic (0-based). POLISH (2×): each
// mosaic pixel's value / 4 in its four POLISH pixels, so 2×2 sums give it back.
// Also a stored zip of both, and one multi-extension file of both.
import { readFileSync, writeFileSync } from "node:fs";
import { headerCards, cutoutHeader, card, textCards, fitsFile, multiExtensionFile, zipParts } from "../services/cutout/static/fits.js";

const [headerPath, out, ...nums] = process.argv.slice(2);
const [x0, y0, w, h] = nums.map(Number);
const cards = headerCards(readFileSync(headerPath, "latin1"));
const longName = "EUC_MER_BGSUB-MOSAIC-VIS_TILE102160611-FB51F8_20250730T045747.236479Z_00.00.fits";
const extra = (s) => [card("CUTX0", x0 + 1, "mosaic column of the cutout's first pixel (1-based)"),
                      ...textCards("HISTORY", `Cut out of ${longName} for a test.`),
                      ...(s > 1 ? [card("SRFACTOR", s, "POLISH pixels per mosaic pixel, per axis"),
                                   card("SRMODEL", "member_291 @1M", "POLISH model")] : [])];
const euclid = new Float32Array(w * h), polish = new Float32Array(4 * w * h);
for (let r = 0; r < h; r++)
  for (let c = 0; c < w; c++) {
    const v = 1000 * (y0 + r) + (x0 + c);
    euclid[r * w + c] = v;
    for (const [dr, dc] of [[0, 0], [0, 1], [1, 0], [1, 1]]) polish[(2 * r + dr) * 2 * w + 2 * c + dc] = v / 4;
  }
const files = [
  { name: "euclid.fits", bytes: fitsFile(cutoutHeader(cards, { x0, y0, w, h, extra: extra(1) }), euclid) },
  { name: "polish.fits", bytes: fitsFile(cutoutHeader(cards, { x0, y0, w, h, scale: 2, extra: extra(2) }), polish) },
];
for (const f of files) writeFileSync(`${out}/${f.name}`, f.bytes);
writeFileSync(`${out}/both.zip`, Buffer.concat(zipParts(files).map((p) => Buffer.from(p))));
writeFileSync(`${out}/combined.fits`, multiExtensionFile([card("NEXTEND", 2, "number of image extensions")], [
  { extname: "EUCLID_VIS", cards: cutoutHeader(cards, { x0, y0, w, h, extra: extra(1) }), data: euclid },
  { extname: "POLISH_VIS", cards: cutoutHeader(cards, { x0, y0, w, h, scale: 2, extra: extra(2) }), data: polish },
]));
let threw = false;
try { fitsFile(cutoutHeader(cards, { x0, y0, w, h, scale: 2 }), euclid); } catch { threw = true; }
if (!threw) throw new Error("fitsFile took an image of the wrong size");

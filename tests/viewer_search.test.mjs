// Node test of the viewer's search parser (services/cutout/static/search.js),
// run by tests/test_viewer_search.py: `node tests/viewer_search.test.mjs`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseQuery, parseCoords, normName, indexObjects, findObject, suggest, galacticToIcrs } from "../services/cutout/static/search.js";

const near = (a, b, tol = 2e-4) => Math.abs(a - b) <= tol;
const COSMOS = [150.119167, 2.205833];        // 10:00:28.6 +02:12:21
let failures = 0;
function coords(text, ra, dec, tol) {
  const q = parseQuery(text);
  const ok = q.kind === "coords" && near(q.ra, ra, tol) && near(q.dec, dec, tol);
  if (!ok) { failures++; console.error(`FAIL ${JSON.stringify(text)} → ${JSON.stringify(q)}, want ${ra} ${dec}`); }
}
function kind(text, k) {
  const q = parseQuery(text);
  if (q.kind !== k) { failures++; console.error(`FAIL ${JSON.stringify(text)} → ${JSON.stringify(q)}, want kind ${k}`); }
}

for (const t of [
  "150.119167 2.205833", "150.119167, 2.205833", "150.119167,+2.205833", "150.119167d 2.205833d",
  "150.119167° +2.205833°", "150.119167 deg 2.205833 deg", "10:00:28.6 +02:12:21", "10:00:28.6 02:12:21",
  "10 00 28.6 +02 12 21", "10 00 28.6 02 12 21", "10 00 28.6, 02 12 21", "10h00m28.6s +02d12m21s",
  "10h 00m 28.6s 2d 12m 21s", "10h00m28.6s 2°12′21″", "10h00m28.6s +2°12'21\"", "10h00m28.6s+02d12m21s",
  "10:00:28.6+02:12:21", "RA 150.119167 Dec 2.205833", "ra=150.119167, dec=+2.205833", "Dec 2.205833 RA 150.119167",
  "DEC: +02:12:21, RA: 10:00:28.6", "ra=150.119167&dec=2.205833", "α 10h00m28.6s δ +2°12′21″",
  "RA = 10h00m28.6s, Dec = +02°12'21\"", "right ascension 150.119167 declination 2.205833",
  "150.119167 dec 2.205833", "10.0079444h +2.205833", "J100028.60+021221.0", "COSMOS J100028.60+021221.0",
  "  ra 150.119167   dec 2.205833  J2000 ", "ICRS 150.119167 2.205833", "2.205833 150.119167",
  "10 hours 00 minutes 28.6 seconds +2 degrees 12 arcmin 21 arcsec",
]) coords(t, COSMOS[0], COSMOS[1], 5e-4);

coords("12:36:49.4 −62:12:58", 189.205833, -62.216111);        // Unicode minus
coords("05 35 17.3 -05 23 28", 83.822083, -5.391111);
coords("00 42 44.3 +41 16 09", 10.684583, 41.269167);
coords("0 0", 0, 0);
coords("-0.5 10", 10, -0.5);                                    // a Dec then an RA
coords("10 -00 30", 10, -0.5);
coords("12h -0d30m", 180, -0.5);
coords("23:59:59.9 -89:59:59", 359.999583, -89.999722);

// Galactic: the Galactic centre and the north Galactic pole.
const [gcRa, gcDec] = galacticToIcrs(0, 0);
assert.ok(near(gcRa, 266.40499, 1e-3) && near(gcDec, -28.93617, 1e-3), `GC ${gcRa} ${gcDec}`);
coords("l=0 b=0", 266.40499, -28.93617, 1e-3);
coords("galactic 0 90", 192.85948, 27.12825, 1e-3);
coords("gal 0, 0", 266.40499, -28.93617, 1e-3);

for (const t of ["M31", "M 31", "Messier 31", "NGC 1300", "IC 342", "Andromeda Galaxy", "Whirlpool", "3C 273",
                 "1E 0657-56", "Abell 2218", "SDSS J1004+4112", "Sgr A*", "Horsehead nebula", "Betelgeuse", "Hoag's Object"])
  kind(t, "name");
coords("10 95", 95, 10);                                        // swapped: RA 95, Dec 10
for (const t of ["400 10", "100 95", "25h 10d", "150.1", "RA 150", "ra 10:00:00 dec 95"]) kind(t, "error");
for (const t of ["tile 102160611 100 200", "102160611 100 200"]) kind(t, "tile");

assert.equal(normName("Messier 031"), "m31");
assert.equal(normName("NGC 0224"), "ngc224");
assert.equal(normName("The Cat's Eye Nebula"), "catseyenebula");
assert.equal(normName("M 31 · Andromeda Galaxy"), "m31andromedagalaxy");

// The built-in list: every Messier object, unique labels, sane coordinates.
const list = JSON.parse(readFileSync(new URL("../services/cutout/static/objects.json", import.meta.url)));
const idx = indexObjects(list);
for (let i = 1; i <= 110; i++) assert.ok(findObject(idx, `M${i}`), `M${i} missing`);
for (const o of list) assert.ok(o.ra >= 0 && o.ra < 360 && Math.abs(o.dec) <= 90 && o.s > 0, JSON.stringify(o));
const m31 = findObject(idx, "andromeda");
assert.ok(m31 && near(m31.ra, 10.6847, 0.01) && near(m31.dec, 41.2688, 0.01), JSON.stringify(m31));
assert.equal(findObject(idx, "Messier 1").n, findObject(idx, "Crab Nebula").n);
assert.equal(findObject(idx, "M 31 · Andromeda Galaxy"), m31);
assert.ok(suggest(idx, "whirl").some((o) => o.n === "M 51"));
assert.ok(suggest(idx, "M10").length >= 2);

if (failures) { console.error(`${failures} failures`); process.exit(1); }
console.log("ok");

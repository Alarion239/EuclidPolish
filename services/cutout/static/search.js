// The viewer's search box: coordinates in (nearly) any notation, Euclid tile
// positions, and object names (a built-in list of Messier, NGC/IC and famous
// named objects first, then the Sesame name resolver for everything else).
//
// Coordinates accepted (case, spacing, commas and order of keywords don't matter):
//   150.1192 2.2058          150.1192, +2.2058        150.1192d 2.2058d     150.1° 2.2°
//   10:00:28.6 +02:12:21     10 00 28.6 +02 12 21     10h00m28.6s +02d12m21s
//   10h00m28.6s 2°12′21″     RA 150.1 Dec 2.2         Dec=+2.2, RA=150.1    α 10h00m28.6s δ +2°12′21″
//   ra=150.1&dec=2.2         10.0079h +2.2058         J100028.60+021221.0   EUCL J180035.32+663412.4
//   l=236.8 b=42.1           galactic 236.8 42.1      (Galactic, converted to RA/Dec)
// RA is read in hours when written in hours (h, colons or spaces with no unit) and
// in degrees otherwise (a single number, or d / ° / deg). Dec is always degrees.
// A pair with no keywords whose first number cannot be an RA but fits as a Dec is
// read the other way round.

const SEP = /[\s,;&=]/;
const KEYWORDS = /(?<![a-z])(ra|dec|de|glon|glat|l|b)(?![a-z])\s*[:=]?/g;
const KEY_SIDE = { ra: "ra", dec: "dec", de: "dec", glon: "l", glat: "b", l: "l", b: "b" };

// Unicode signs, primes and words → the plain characters the scanner reads.
function normalise(text) {
  let s = text.toLowerCase().normalize("NFKC")
    .replace(/[−‒–—‐]/g, "-").replace(/＋/g, "+")
    .replace(/[′’‘´`]/g, "'").replace(/[″”“]|''/g, '"')
    .replace(/[°º˚]/g, "d").replace(/α/g, " ra ").replace(/δ/g, " dec ");
  const words = [
    [/right\s+ascension/g, " ra "], [/declination|decl/g, " dec "],
    [/(?<![a-z])(degrees?|degs?)(?![a-z])/g, "d"], [/(?<![a-z])(hours?|hrs?)(?![a-z])/g, "h"],
    [/(?<![a-z])arcmin(utes?)?(?![a-z])/g, "'"], [/(?<![a-z])arcsec(onds?)?(?![a-z])/g, '"'],
    [/(?<![a-z])(minutes?|mins?)(?![a-z])/g, "m"], [/(?<![a-z])(seconds?|secs?)(?![a-z])/g, "s"],
    [/(?<![a-z])(j2000(\.0)?|icrs|fk5|equatorial|eq|coordinates|coords?|position|pos)(?![a-z])/g, " "],
  ];
  for (const [re, to] of words) s = s.replace(re, to);
  return s;
}

// Numbers with their sign, unit (h d m s ' ") and whether a colon continues them.
// Null if the text has anything else in it (so it is a name, not coordinates).
function scan(s) {
  const tokens = [];
  let i = 0, sawSep = false;
  while (i < s.length) {
    if (SEP.test(s[i])) { if (s[i] === "," || s[i] === ";" || s[i] === "&") sawSep = true; i++; continue; }
    const m = /^([+-]?)\s*(\d+(?:\.\d*)?|\.\d+)\s*([hdms'"]?)\s*(:?)/.exec(s.slice(i));
    if (!m) return null;
    tokens.push({ sign: m[1], val: parseFloat(m[2]), unit: m[3], colon: m[4] === ":", afterSep: sawSep && tokens.length > 0 });
    sawSep = false;
    i += m[0].length;
  }
  return tokens;
}

// Where Dec starts in a token list holding RA then Dec.
function splitIndex(t) {
  const n = t.length;
  const seps = t.map((x, i) => (x.afterSep ? i : -1)).filter((i) => i > 0);
  if (seps.length === 1) return seps[0];                                     // "…, …"
  for (let i = 1; i < n; i++) if (t[i].sign) return i;                       // the Dec's sign
  for (let i = 1; i < n; i++) if ((t[i].unit === "h" || t[i].unit === "d") && !t[i - 1].colon) return i;
  for (let i = 1; i < n; i++) if (t[i - 1].unit === "s" || t[i - 1].unit === '"') return i;
  if (t.some((x) => x.colon)) { for (let i = 1; i < n; i++) if (!t[i - 1].colon) return i; }
  if (t.every((x) => !x.unit && !x.colon) && n % 2 === 0) return n / 2;     // 2, 4 or 6 bare numbers
  return -1;
}

// One coordinate from 1–3 tokens: {deg, hours} or null. `ra` reads hours by default
// for sexagesimal input; Dec is always degrees.
function value(t, ra) {
  if (!t.length || t.length > 3) return null;
  if (t.slice(1).some((x) => x.sign || x.unit === "h" || x.unit === "d")) return null;
  if (!ra && t[0].unit === "h") return null;
  if (t.slice(1).some((x) => x.val >= 60)) return null;
  if (t[0].unit === "m" || t[0].unit === "s" || t[0].unit === "'" || t[0].unit === '"') return null;
  const mag = t[0].val + (t[1] ? t[1].val / 60 : 0) + (t[2] ? t[2].val / 3600 : 0);
  const sign = t[0].sign === "-" ? -1 : 1;
  const hours = ra && (t[0].unit === "h" || (t[0].unit !== "d" && (t.length > 1 || t[0].colon)));
  return { deg: sign * mag * (hours ? 15 : 1), hours, sign: t[0].sign };
}

const okRa = (v) => v && v.sign !== "-" && v.deg >= 0 && v.deg <= 360 && !(v.hours && v.deg / 15 > 24);
const okDec = (v) => v && Math.abs(v.deg) <= 90;

// Galactic (l, b) → ICRS (RA, Dec), degrees.
const GAL_TO_ICRS = [   // transpose of the ICRS → Galactic matrix (Hipparcos)
  [-0.0548755604162154, 0.4941094278755837, -0.8676661490190047],
  [-0.8734370902348850, -0.4448296299600112, -0.1980763734312015],
  [-0.4838350155487132, 0.7469822444972189, 0.4559837761750669],
];
export function galacticToIcrs(l, b) {
  const r = Math.PI / 180, v = [Math.cos(b * r) * Math.cos(l * r), Math.cos(b * r) * Math.sin(l * r), Math.sin(b * r)];
  const [x, y, z] = GAL_TO_ICRS.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  return [((Math.atan2(y, x) / r) + 360) % 360, Math.asin(Math.max(-1, Math.min(1, z))) / r];
}

// IAU-style designation "J100028.60+021221.0" (any prefix): RA hhmmss.s, Dec ±ddmmss.s.
function designation(s) {
  const m = /(?:^|\s)j(\d{2})(\d{2})(\d{2}(?:\.\d+)?)\s*([+-])(\d{2})(\d{2})(\d{2}(?:\.\d+)?)\s*$/.exec(s.trim());
  if (!m) return null;
  const ra = 15 * (+m[1] + m[2] / 60 + m[3] / 3600);
  const dec = (m[4] === "-" ? -1 : 1) * (+m[5] + m[6] / 60 + m[7] / 3600);
  return ra < 360 && dec <= 90 ? { ra, dec } : null;
}

// Coordinates in `text` → {ra, dec, note?}; {error} for coordinates that don't make
// sense; null when the text isn't coordinates at all (a name).
export function parseCoords(text) {
  const raw = normalise(text);
  const named = designation(raw);
  if (named) return named;
  let s = raw, galactic = false;
  s = s.replace(/(?<![a-z])(galactic|gal)(?![a-z])/g, () => { galactic = true; return " "; });
  const keys = [...s.matchAll(KEYWORDS)];
  if (keys.length) {
    const parts = {};
    const head = s.slice(0, keys[0].index);
    keys.forEach((k, i) => {
      const side = KEY_SIDE[k[1]];
      parts[side] = s.slice(k.index + k[0].length, i + 1 < keys.length ? keys[i + 1].index : s.length);
    });
    if (head.trim()) {                                     // "150.1 dec 2.2": the unnamed one first
      const missing = ["ra", "dec", "l", "b"].find((k) => !(k in parts) && (k === "ra" || k === "dec" ? "dec" in parts || "ra" in parts : "l" in parts || "b" in parts));
      if (!missing) return null;
      parts[missing] = head;
    }
    const gal = "l" in parts || "b" in parts;
    const [a, b] = gal ? [parts.l, parts.b] : [parts.ra, parts.dec];
    if (a == null || b == null) return { error: gal ? "Give both l and b" : "Give both RA and Dec" };
    const ta = scan(a), tb = scan(b);
    if (!ta || !tb) return null;
    if (gal) {
      const l = value(ta, false), bb = value(tb, false);
      if (!l || !okDec(bb)) return { error: "Galactic latitude b must be within ±90°" };
      const [ra, dec] = galacticToIcrs(l.deg, bb.deg);
      return { ra, dec, note: `l ${fmt(l.deg)}, b ${fmt(bb.deg)}` };
    }
    const ra = value(ta, true), dec = value(tb, false);
    if (!okRa(ra)) return { error: "RA must be 0–360° (or 0–24 h)" };
    if (!okDec(dec)) return { error: "Dec must be within ±90°" };
    return { ra: ra.deg % 360, dec: dec.deg };
  }
  const t = scan(s);
  if (!t || !t.length) return null;
  if (t.length === 1) return { error: "Coordinates need two values: RA and Dec" };
  const k = splitIndex(t);
  if (k < 1) return { error: "Could not tell where RA ends and Dec begins — try 'RA … Dec …'" };
  if (galactic) {
    const l = value(t.slice(0, k), false), b = value(t.slice(k), false);
    if (!l || !okDec(b)) return { error: "Galactic latitude b must be within ±90°" };
    const [ra, dec] = galacticToIcrs(l.deg, b.deg);
    return { ra, dec, note: `l ${fmt(l.deg)}, b ${fmt(b.deg)}` };
  }
  const ra = value(t.slice(0, k), true), dec = value(t.slice(k), false);
  if (okRa(ra) && okDec(dec)) return { ra: ra.deg % 360, dec: dec.deg };
  // "2.2 150.1": a Dec then an RA.
  const ra2 = value(t.slice(k), true), dec2 = value(t.slice(0, k), false);
  if (okRa(ra2) && okDec(dec2)) return { ra: ra2.deg % 360, dec: dec2.deg, note: "read as Dec, RA" };
  if (!okRa(ra)) return { error: "RA must be 0–360° (or 0–24 h)" };
  return { error: "Dec must be within ±90°" };
}

const fmt = (x) => (+x.toFixed(4)).toString();

// Names: lower case, letters and digits only; "Messier 31" / "M031" → "m31".
export function normName(text) {
  let s = text.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "")
    .replace(/^the\s+/, "").replace(/[^a-z0-9+\-.]/g, "");
  s = s.replace(/^messier/, "m").replace(/^(m|ngc|ic)0+(?=\d)/, "$1");
  return s.replace(/[.\-+]/g, (c, i) => (/\d/.test(s[i - 1] || "") && /\d/.test(s[i + 1] || "") ? c : ""));
}

// The built-in list (static/objects.json): [{n: label, a: [aliases], ra, dec, s: size in arcmin}].
export function indexObjects(list) {
  const byName = new Map();
  for (const o of list) for (const name of [o.n, ...(o.a || [])]) {
    // "Andromeda Galaxy" is also "Andromeda"; the first object listed keeps a short name.
    const short = name.replace(/\s+(galaxy|galaxies|nebula|cluster|globular cluster|star cloud|quasar)$/i, "");
    for (const key of [normName(name), normName(short)]) if (key && !byName.has(key)) byName.set(key, o);
  }
  const labels = list.map((o) => [o, [o.n, ...(o.a || [])].map(normName)]);
  return { byName, labels };
}

export function findObject(index, text) {
  if (!index) return null;
  const key = normName(text.split(" · ")[0]);
  return (key && index.byName.get(key)) || index.byName.get(normName(text)) || null;
}

// Objects whose names start with (then contain) what was typed: for suggestions and
// as the last resort when the resolver doesn't know a name.
export function suggest(index, text, n = 8) {
  const key = normName(text);
  if (!index || !key) return [];
  const starts = [], contains = [];
  for (const [o, names] of index.labels) {
    if (names.some((x) => x.startsWith(key))) starts.push(o);
    else if (key.length >= 3 && names.some((x) => x.includes(key))) contains.push(o);
  }
  return [...starts, ...contains].slice(0, n);
}

// Map field of view (degrees) that frames an object of `sizeArcmin`.
export function fovFor(sizeArcmin) {
  if (!(sizeArcmin > 0)) return 0.1;
  return Math.min(120, Math.max(0.05, (sizeArcmin * 1.6) / 60));   // ≥ 3′: the map surveys blur below
}

// Everything the box accepts → {kind: "tile"|"coords"|"name"|"error", …}.
export function parseQuery(text) {
  const words = text.trim().split(/[\s,]+/).filter(Boolean);
  if (!words.length) return { kind: "error", message: "Type a name or coordinates" };
  if (words[0].toLowerCase() === "tile" && words.length === 4 && words.slice(2).every((w) => Number.isFinite(+w)))
    return { kind: "tile", tile: words[1], x: +words[2], y: +words[3] };
  if (words.length === 3 && /^\d{6,}$/.test(words[0]) && words.slice(1).every((w) => Number.isFinite(+w)))
    return { kind: "tile", tile: words[0], x: +words[1], y: +words[2] };
  const c = parseCoords(text);
  if (c && c.error) return { kind: "error", message: c.error };
  if (c) return { kind: "coords", ...c };
  return { kind: "name", name: text.trim() };
}

// Sesame (CDS name resolver: SIMBAD, then NED, then VizieR). The CfA mirror first:
// CDS itself redirects there and is often down (2026-11-18, 2026-12-02).
const SESAME = ["https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oxp/SNV?",
                "https://cds.unistra.fr/cgi-bin/nph-sesame/-oxp/SNV?"];
export async function sesame(name, timeoutMs = 8000) {
  let lastError = null;
  for (const base of SESAME) {
    const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch(base + encodeURIComponent(name), { signal: ctl.signal, credentials: "omit" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const xml = await r.text();
      const tag = (t) => { const m = new RegExp(`<${t}>([^<]*)</${t}>`).exec(xml); return m ? m[1].trim() : null; };
      const ra = parseFloat(tag("jradeg")), dec = parseFloat(tag("jdedeg"));
      if (!Number.isFinite(ra) || !Number.isFinite(dec)) return null;      // answered: unknown name
      return { ra, dec, name: (tag("oname") || name).replace(/\s+/g, " "), otype: tag("otype") || "" };
    } catch (e) { lastError = e; } finally { clearTimeout(timer); }
  }
  throw lastError || new Error("name resolver unavailable");
}

// Field of view for a resolved object with no size: by its SIMBAD type.
export function fovForType(otype) {
  if (/^(ClG|GrG|CGG|SCG|PCG|C\?G|Gr\?)/.test(otype)) return 0.3;
  if (/^(Cl\*|OpC|GlC|As\*|MoC|HII|SNR|PN|RNe|DNe|ISM|Cld)/.test(otype)) return 0.3;
  if (/^(G|AGN|Sy|LIN|QSO|Bla|BL|EmG|SBG|bCG|GiG|GiC|BiC|IG|PaG|LSB|H2G|rG|LIC)/.test(otype)) return 0.1;
  return 0.05;
}

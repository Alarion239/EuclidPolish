// FITS cutouts in the format of Euclid's MER mosaics, written in the browser.
//
// A MER mosaic (Q1 and DR1, e.g. EUC_MER_BGSUB-MOSAIC-VIS_TILE…fits) is one primary
// HDU: a 2-D float32 image (BITPIX −32) in ADU/s, a TAN WCS in CD-matrix form, and
// the pipeline's own keywords (MAGZERO, FILTER, PPOID, DATASETR, …). A cutout keeps
// that header card for card (the server's /v1/header gives it verbatim) and changes
// only what the cut changes: NAXIS1/2 and CRPIX1/2, and for POLISH's 2× finer grid
// the CD matrix too. Its own cards go at the end, before END.
//
// Pixel grids. Tile pixel (column c, row r), 0-based, has FITS coordinates
// (c + 1, r + 1). A cutout from column x0, row y0 has CRPIX − (x0, y0). POLISH pixel k
// (0-based, s per Euclid pixel) covers Euclid pixel coordinates [k/s, (k + 1)/s) in
// the "edge" frame where Euclid pixel c spans [c, c + 1); its FITS centre X_s = k + 1
// sits at Euclid FITS X = (X_s − ½)/s + ½. So CRPIX_s = s·(CRPIX − x0) − (s − 1)/2,
// CD_s = CD / s. POLISH values are per POLISH pixel (s² of them sum to the Euclid
// pixel), so MAGZERO applies unchanged.

const CARD = 80, BLOCK = 2880;

// The header's cards (80-character strings) up to, not including, END.
export function headerCards(text) {
  const cards = [];
  for (let i = 0; i + CARD <= text.length; i += CARD) {
    const c = text.slice(i, i + CARD);
    if (c.startsWith("END ") || c.trimEnd() === "END") return cards;
    cards.push(c);
  }
  throw new Error("FITS header without an END card");
}

const keyOf = (card) => card.slice(0, 8).trimEnd();

// A value as FITS writes it: integers as they are, reals with a decimal point or
// an upper-case exponent (shortest form that reads back as the same double).
export function fitsNumber(v) {
  if (Number.isInteger(v) && Math.abs(v) < 1e15) return String(v);
  let s = String(v).toUpperCase();
  if (!/[.E]/.test(s)) s += ".0";
  else if (!s.includes(".")) s = s.replace("E", ".0E");
  return s;
}

function fitsString(s) {
  const q = `'${String(s).replace(/'/g, "''").padEnd(8)}'`;
  if (q.length > 70) throw new Error(`FITS string too long: ${s}`);
  return q;
}

// One card: KEY = value / comment (value right-aligned to column 30 when it is a
// number or logical, as the fixed format has it).
export function card(key, value, comment = "") {
  let v;
  if (typeof value === "boolean") v = (value ? "T" : "F").padStart(20);
  else if (typeof value === "number") v = fitsNumber(value).padStart(20);
  else v = fitsString(value);
  let c = `${key.padEnd(8)}= ${v}`;
  if (comment) c += ` / ${comment}`;
  if (c.length > CARD) c = c.slice(0, CARD);
  if (!/^[\x20-\x7e]*$/.test(c)) throw new Error(`non-ASCII FITS card: ${c}`);
  return c.padEnd(CARD);
}

// COMMENT / HISTORY lines, wrapped at 72 characters (a longer word, such as a
// Euclid file name, is broken across lines).
export function textCards(key, text) {
  const out = [];
  const words = String(text).split(/\s+/).filter(Boolean).flatMap((w) => w.match(/.{1,72}/g));
  let line = "";
  for (const w of words) {
    if (line && line.length + 1 + w.length > 72) { out.push(`${key.padEnd(8)}${line}`.padEnd(CARD)); line = w; }
    else line = line ? `${line} ${w}` : w;
  }
  out.push(`${key.padEnd(8)}${line}`.padEnd(CARD));
  return out;
}

// The comment of a value card (after the value's " / "), kept when its value changes.
function commentOf(c) {
  const body = c.slice(10);
  let i = 0;
  if (body.trimStart().startsWith("'")) {           // skip the quoted string ('' is a quote)
    i = body.indexOf("'") + 1;
    for (;;) {
      const j = body.indexOf("'", i);
      if (j < 0) return "";
      if (body[j + 1] === "'") { i = j + 2; continue; }
      i = j + 1; break;
    }
  }
  const slash = body.indexOf("/", i);
  return slash < 0 ? "" : body.slice(slash + 1).trim();
}

// The numeric value of a card (NaN if it is not a number).
export function cardNumber(cards, key) {
  const c = cards.find((x) => keyOf(x) === key);
  if (!c || c.slice(8, 10) !== "= ") return NaN;
  return Number(c.slice(10).split("/")[0].trim().replace(/D/g, "E"));
}

// The cutout's header: the mosaic's cards with the new size and WCS, then `extra`.
// (x0, y0, w, h) is the region in mosaic pixels; `scale` is image pixels per mosaic
// pixel (1 Euclid, 2 POLISH), so the image is scale·w × scale·h. Cards that describe
// storage the cutout does not use (BSCALE/BZERO, checksums) are dropped.
export function cutoutHeader(mosaicCards, { x0, y0, w, h, scale = 1, extra = [] }) {
  const set = new Map([["NAXIS1", scale * w], ["NAXIS2", scale * h]]);
  for (const [axis, off] of [["1", x0], ["2", y0]]) {
    const crpix = cardNumber(mosaicCards, `CRPIX${axis}`);
    if (!Number.isFinite(crpix)) throw new Error(`the mosaic header has no CRPIX${axis}`);
    set.set(`CRPIX${axis}`, scale * (crpix - off) - (scale - 1) / 2);
  }
  if (scale !== 1) {
    for (const k of ["CD1_1", "CD1_2", "CD2_1", "CD2_2"]) {
      const v = cardNumber(mosaicCards, k);
      if (!Number.isFinite(v)) throw new Error(`the mosaic header has no ${k} (a CD matrix is expected)`);
      set.set(k, v / scale);
    }
    for (const k of ["CDELT1", "CDELT2"]) {
      const v = cardNumber(mosaicCards, k);
      if (Number.isFinite(v)) set.set(k, v / scale);
    }
  }
  const drop = new Set(["BSCALE", "BZERO", "CHECKSUM", "DATASUM"]);
  const out = [];
  for (const c of mosaicCards) {
    const k = keyOf(c);
    if (drop.has(k)) continue;
    if (set.has(k) && c.slice(8, 10) === "= ") out.push(card(k, set.get(k), commentOf(c)));
    else out.push(c);
  }
  for (const k of ["SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2"]) {
    if (!out.some((c) => keyOf(c) === k)) throw new Error(`the mosaic header has no ${k}`);
  }
  if (cardNumber(out, "BITPIX") !== -32 || cardNumber(out, "NAXIS") !== 2) throw new Error("expected a 2-D float32 mosaic header");
  return out.concat(extra);
}

// One HDU: header padded with spaces to 2880 bytes, then the (h, w) float32 image
// big-endian, row 0 first (FITS row 1: the image's bottom, south), padded with zeros.
// A header with NAXIS = 0 (an empty primary HDU) has no data.
export function fitsFile(cards, data) {
  const empty = cardNumber(cards, "NAXIS") === 0;
  const w = empty ? 0 : cardNumber(cards, "NAXIS1"), h = empty ? 0 : cardNumber(cards, "NAXIS2");
  if ((empty ? 0 : data.length) !== w * h) throw new Error(`image has ${data.length} values, header says ${w}×${h}`);
  const bad = cards.find((c) => c.length !== CARD);
  if (bad !== undefined) throw new Error(`FITS card not 80 characters: ${bad}`);
  const head = cards.join("") + "END".padEnd(CARD);
  const headLen = Math.ceil(head.length / BLOCK) * BLOCK;
  const dataLen = Math.ceil((4 * w * h) / BLOCK) * BLOCK;
  const buf = new ArrayBuffer(headLen + dataLen);
  const bytes = new Uint8Array(buf);
  bytes.fill(0x20, 0, headLen);
  for (let i = 0; i < head.length; i++) bytes[i] = head.charCodeAt(i);
  const dv = new DataView(buf, headLen);
  for (let i = 0; i < data.length; i++) dv.setFloat32(4 * i, data[i], false);
  return bytes;
}

// ───────────────────── several images in one file (multi-extension) ─────────────────────
// An empty primary HDU (`primaryCards` after its mandatory cards), then one IMAGE
// extension per image. An extension's header is its cutout header as it would stand
// alone (the mosaic's cards, cut), with SIMPLE turned into XTENSION = 'IMAGE', PCOUNT
// and GCOUNT after the axes, and EXTNAME naming it: astropy, DS9 and the like read it
// as they read the mosaic.

export function extensionHeader(cutoutCards, extname) {
  if (keyOf(cutoutCards[0]) !== "SIMPLE") throw new Error("a cutout header starts with SIMPLE");
  const out = [card("XTENSION", "IMAGE", "Image extension")];
  for (const c of cutoutCards.slice(1)) {
    const k = keyOf(c);
    if (k === "EXTEND" || k === "PCOUNT" || k === "GCOUNT" || k === "EXTNAME") continue;
    out.push(c);
    if (k === "NAXIS2") out.push(card("PCOUNT", 0, "number of parameters"), card("GCOUNT", 1, "number of groups"),
                                  card("EXTNAME", extname, "extension name"));
  }
  return out;
}

// images: [{extname, cards (a cutout header), data}] → the file's bytes.
export function multiExtensionFile(primaryCards, images) {
  const primary = [card("SIMPLE", true, "conforms to FITS standard"), card("BITPIX", 8, "array data type"),
                   card("NAXIS", 0, "no data in the primary HDU"), card("EXTEND", true, "extensions follow"),
                   ...primaryCards];
  const parts = [fitsFile(primary, []), ...images.map((im) => fitsFile(extensionHeader(im.cards, im.extname), im.data))];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

// ─────────────────────────── a zip of several files (stored) ───────────────────────────
// FITS float data barely compresses, so the files are stored as they are: a zip is
// only the container for downloading several at once.

let crcTable = null;
export function crc32(bytes) {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      crcTable[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

// files: [{name, bytes}] → the zip's parts (for a Blob). Sizes must stay under 4 GB.
export function zipParts(files, date = new Date()) {
  const enc = new TextEncoder();
  const time = (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1);
  const day = ((date.getFullYear() - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const parts = [], central = [];
  let offset = 0;
  for (const f of files) {
    const name = enc.encode(f.name), crc = crc32(f.bytes), size = f.bytes.length;
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true);   // UTF-8 names
    local.setUint16(8, 0, true); local.setUint16(10, time, true); local.setUint16(12, day, true);
    local.setUint32(14, crc, true); local.setUint32(18, size, true); local.setUint32(22, size, true);
    local.setUint16(26, name.length, true); local.setUint16(28, 0, true);
    parts.push(new Uint8Array(local.buffer), name, f.bytes);
    const cen = new DataView(new ArrayBuffer(46));
    cen.setUint32(0, 0x02014b50, true); cen.setUint16(4, 20, true); cen.setUint16(6, 20, true); cen.setUint16(8, 0x0800, true);
    cen.setUint16(10, 0, true); cen.setUint16(12, time, true); cen.setUint16(14, day, true);
    cen.setUint32(16, crc, true); cen.setUint32(20, size, true); cen.setUint32(24, size, true);
    cen.setUint16(28, name.length, true); cen.setUint32(42, offset, true);
    central.push(new Uint8Array(cen.buffer), name);
    offset += 30 + name.length + size;
  }
  const cenSize = central.reduce((s, p) => s + p.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, cenSize, true); end.setUint32(16, offset, true);
  return [...parts, ...central, new Uint8Array(end.buffer)];
}

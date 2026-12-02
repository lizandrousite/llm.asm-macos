import { readFileSync } from 'node:fs';

const cont = (b, i, lo = 0x80, hi = 0xbf) => i < b.length && b[i] >= lo && b[i] <= hi;
const decode = (b, i) => {
  const c = b[i];
  if (c < 0x80) return [c, 1];
  if (c >= 0xc2 && c < 0xe0 && cont(b, i + 1)) return [((c & 0x1f) << 6) | (b[i + 1] & 0x3f), 2];
  if (c >= 0xe0 && c < 0xf0) {
    const lo = c === 0xe0 ? 0xa0 : 0x80, hi = c === 0xed ? 0x9f : 0xbf;
    if (cont(b, i + 1, lo, hi) && cont(b, i + 2)) return [((c & 0xf) << 12) | ((b[i + 1] & 0x3f) << 6) | (b[i + 2] & 0x3f), 3];
  }
  if (c >= 0xf0 && c <= 0xf4) {
    const lo = c === 0xf0 ? 0x90 : 0x80, hi = c === 0xf4 ? 0x8f : 0xbf;
    if (cont(b, i + 1, lo, hi) && cont(b, i + 2) && cont(b, i + 3))
      return [((c & 7) << 18) | ((b[i + 1] & 0x3f) << 12) | ((b[i + 2] & 0x3f) << 6) | (b[i + 3] & 0x3f), 4];
  }
  return [-1, 1];
};

const bytes = readFileSync(process.argv[2]);
let text = '';
for (let i = 0; i < bytes.length; ) {
  const [cp, len] = decode(bytes, i);
  text += cp < 0 ? String.fromCharCode(0xdc00 | bytes[i]) : String.fromCodePoint(cp);
  i += len;
}

const isolated = (re) => (s) => {
  const out = [];
  let last = 0;
  for (const m of s.matchAll(re)) {
    if (m.index > last) out.push(s.slice(last, m.index));
    out.push(m[0]);
    last = m.index + m[0].length;
  }
  if (last < s.length) out.push(s.slice(last));
  return out;
};

const splits = [
  /\p{N}{1,3}/gu,
  /[一-龥぀-ゟ゠-ヿ]+/gu,
  /[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gv,
];
let pieces = [text];
for (const re of splits) pieces = pieces.flatMap(isolated(re));

const byteLen = (s) => {
  let n = 0;
  for (const ch of s) {
    const c = ch.codePointAt(0);
    n += c >= 0xdc00 && c <= 0xdcff ? 1 : c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
  }
  return n;
};
let end = 0;
console.log(pieces.map((p) => (end += byteLen(p))).join(','));

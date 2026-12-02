import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const dir = process.argv[2];
if (!dir) {
  console.error("usage: node tools/tokidx.mjs <model dir>");
  process.exit(1);
}
const fail = (msg) => {
  console.error(`error: ${msg}`);
  process.exit(1);
};

const tj = JSON.parse(readFileSync(join(dir, "tokenizer.json"), "utf8"));
const vocab = tj.model.vocab;
const merges = tj.model.merges;
const added = tj.added_tokens;

const bs = [];
for (let b = 33; b <= 126; b++) bs.push(b);
for (let b = 161; b <= 172; b++) bs.push(b);
for (let b = 174; b <= 255; b++) bs.push(b);
const cs = [...bs];
let extra = 0;
for (let b = 0; b < 256; b++) {
  if (!bs.includes(b)) {
    bs.push(b);
    cs.push(256 + extra++);
  }
}
const decode = new Map(cs.map((c, i) => [c, bs[i]]));

const nBase = Object.keys(vocab).length;
const nTok = nBase + added.length;
const toks = new Array(nTok);
for (const [s, id] of Object.entries(vocab)) {
  if (id < 0 || id >= nBase || toks[id]) fail(`bad vocab id ${id}`);
  const out = [];
  for (const ch of s) {
    const b = decode.get(ch.codePointAt(0));
    if (b === undefined) fail(`token ${id} has a character outside the byte alphabet`);
    out.push(b);
  }
  toks[id] = Buffer.from(out);
}
for (const t of added) {
  if (t.id < nBase || t.id >= nTok || toks[t.id]) fail(`bad added token id ${t.id}`);
  toks[t.id] = Buffer.from(t.content, "utf8");
}

const b2t = new Uint32Array(256).fill(0xffffffff);
for (let id = 0; id < nBase; id++) if (toks[id].length === 1) b2t[toks[id][0]] = id;
for (let b = 0; b < 256; b++) if (b2t[b] === 0xffffffff) fail(`byte ${b} has no single-byte token`);

const HT_BITS = 19;
const htSize = 1 << HT_BITS;
if (merges.length * 2 > htSize) fail("merge table too small");
const FIB = 0x9e3779b97f4a7c15n;
const M64 = (1n << 64n) - 1n;
const ht = Buffer.alloc(htSize * 16);
for (let s = 0; s < htSize; s++) ht.writeUInt32LE(0xffffffff, s * 16 + 12);
merges.forEach(([l, r], rank) => {
  const li = vocab[l], ri = vocab[r], mi = vocab[l + r];
  if (li === undefined || ri === undefined || mi === undefined) fail(`merge ${rank} refers to a missing token`);
  const key = (BigInt(li) << 32n) | BigInt(ri);
  let slot = Number(((key * FIB) & M64) >> BigInt(64 - HT_BITS));
  while (ht.readUInt32LE(slot * 16 + 12) !== 0xffffffff) {
    if (ht.readBigUInt64LE(slot * 16) === key) return;
    slot = (slot + 1) & (htSize - 1);
  }
  ht.writeBigUInt64LE(key, slot * 16);
  ht.writeUInt32LE(mi, slot * 16 + 8);
  ht.writeUInt32LE(rank, slot * 16 + 12);
});

const addedIds = Uint32Array.from(
  [...added].sort((a, b) => toks[b.id].length - toks[a.id].length || a.id - b.id).map((t) => t.id),
);

const offs = new Uint32Array(nTok + 1);
for (let i = 0; i < nTok; i++) offs[i + 1] = offs[i] + toks[i].length;
const blob = Buffer.concat(toks);

const parts = [
  Buffer.from(offs.buffer),
  blob,
  Buffer.from(b2t.buffer),
  ht,
  Buffer.from(addedIds.buffer),
];
const header = Buffer.alloc(64);
const chunks = [header];
let pos = 64;
const at = [];
for (const p of parts) {
  const pad = (16 - (pos % 16)) % 16;
  chunks.push(Buffer.alloc(pad));
  pos += pad;
  at.push(pos);
  chunks.push(p);
  pos += p.length;
}
[nTok, at[0], at[1], at[2], at[3], htSize - 1, at[4], addedIds.length].forEach((v, i) =>
  header.writeBigUInt64LE(BigInt(v), i * 8),
);
writeFileSync(join(dir, "tokenizer.bin"), Buffer.concat(chunks));
console.log(`tokenizer.bin: ${nTok} tokens, ${merges.length} merges, ${addedIds.length} added, ${pos} bytes`);

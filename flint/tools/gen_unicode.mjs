import { writeFileSync } from 'node:fs';

const re = /(\p{White_Space})|(\p{Lu})|(\p{Ll})|(\p{Lt})|(\p{Lm})|(\p{Lo})|(\p{M})|(\p{N})|(\p{P})|(\p{S})/u;
const ids = [10, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const classOf = (cp) => {
  const m = re.exec(String.fromCodePoint(cp));
  if (!m) return 0;
  for (let i = 0; i < ids.length; i++) if (m[i + 1] !== undefined) return ids[i];
  return 0;
};

const entries = [];
let prev = -1;
for (let cp = 0; cp <= 0x10ffff; cp++) {
  const c = classOf(cp);
  if (c !== prev) entries.push(((cp << 8) | c) >>> 0);
  prev = c;
}

const lines = [
  '#include "defs.h"',
  '',
  '    .section __TEXT,__const',
  '    .globl _unicode_ranges',
  '    .globl _unicode_range_count',
  '    .p2align 3',
  '_unicode_range_count:',
  `    .quad ${entries.length}`,
  '    .p2align 2',
  '_unicode_ranges:',
];
for (let i = 0; i < entries.length; i += 8)
  lines.push('    .long ' + entries.slice(i, i + 8).map((e) => '0x' + e.toString(16).padStart(8, '0')).join(', '));
writeFileSync(new URL('../src/unicode_tables.S', import.meta.url), lines.join('\n') + '\n');

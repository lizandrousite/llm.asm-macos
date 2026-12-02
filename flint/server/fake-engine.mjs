import fs from 'node:fs'

let cancelled = false
process.on('SIGUSR1', () => { cancelled = true })

const dir = process.argv[process.argv.indexOf('-m') + 1]
const tok = JSON.parse(fs.readFileSync(`${dir}/tokenizer.json`, 'utf8'))
const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i)
const bs = [...range(33, 126), ...range(161, 172), ...range(174, 255)]
const cs = [...bs]
for (let b = 0, n = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++) }
const byte = new Map(cs.map((c, i) => [String.fromCodePoint(c), bs[i]]))
const text = []
for (const [s, id] of Object.entries(tok.model.vocab)) text[id] = Buffer.from([...s].map(ch => byte.get(ch)))
for (const a of tok.added_tokens) text[a.id] = Buffer.from(a.content)
const STOP = new Set([150001, 150003, 150005, 150018])
const ids = (process.env.FAKE_TOKENS ?? '').split(',').filter(s => s.trim()).map(Number)

let buf = Buffer.alloc(0), eof = false, wake = () => {}
process.stdin.on('data', d => { buf = Buffer.concat([buf, d]); wake() })
process.stdin.on('end', () => { eof = true; wake() })
const need = async ok => { while (!ok()) { if (eof) return false; await new Promise(r => { wake = r }) } return true }
const line = async () => {
  if (!await need(() => buf.includes(10))) return null
  const i = buf.indexOf(10), s = buf.subarray(0, i).toString()
  buf = buf.subarray(i + 1)
  return s
}
const bytes = async n => {
  if (!await need(() => buf.length >= n)) return null
  const b = buf.subarray(0, n)
  buf = buf.subarray(n)
  return b
}
const out = s => process.stdout.write(s)

out('R\n')
for (;;) {
  const l = await line()
  if (l === null) process.exit(0)
  const f = l.split(' ')
  if (f[0] !== 'G') continue
  const [plen, max, , , , , , , k, masked] = f.slice(1).map(Number)
  const prompt = await bytes(plen)
  if (!prompt) process.exit(0)
  if (process.env.FAKE_PROMPT_LOG) fs.appendFileSync(process.env.FAKE_PROMPT_LOG, Buffer.concat([prompt, Buffer.from([0])]))
  cancelled = false
  out(`P ${plen} 0\n`)
  let gen = 0, stop = 0
  for (const id of ids) {
    if (cancelled) { stop = -1; break }
    if (gen >= max) break
    if (masked) {
      out('N\n')
      const r = await line()
      if (r === 'C') { stop = -1; break }
      const m = /^M (\d+)$/.exec(r ?? '')
      if (!m || (m[1] !== '0' && m[1] !== '18768')) { console.error(`fake-engine: bad mask reply ${JSON.stringify(r)}`); process.exit(1) }
      await bytes(+m[1])
    }
    if (STOP.has(id)) { stop = id; break }
    out(`T ${id} ${text[id].length} ${k < 0 ? 0 : -0.1}\n`)
    out(text[id])
    for (let j = 0; j < k; j++) {
      const a = j ? j - 1 : id
      out(`A ${a} ${text[a].length} ${-0.1 - j}\n`)
      out(text[a])
    }
    gen++
    await new Promise(r => setImmediate(r))
  }
  out(`E ${stop} ${plen} 0 ${gen} 1 1\n`)
}

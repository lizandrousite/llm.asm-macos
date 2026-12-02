import { readFileSync } from 'node:fs'

const base = process.argv[2] ?? 'http://127.0.0.1:11600'
const fixture = JSON.parse(readFileSync(new URL('fixtures/tools/01.json', import.meta.url), 'utf8'))
const add = { messages: [{ role: 'user', content: 'What is 2 plus 40?' }], tools: fixture.tools }
const france = [{ role: 'user', content: 'What is the capital of France? Answer in one word.' }]
const person = [{ role: 'user', content: 'Give a person as JSON.' }]
const assert = (c, m) => { if (!c) throw new Error(m) }
const parse = c => { try { return JSON.parse(c.message.content) } catch { throw new Error(`not JSON: ${JSON.stringify(c.message.content)} ${c.finish_reason}`) } }

async function post(route, body, signal = AbortSignal.timeout(90000)) {
  const r = await fetch(base + route, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal })
  return r
}
async function chat(body, route = '/v1/chat/completions') {
  const r = await post(route, { temperature: 0, ...body })
  const j = await r.json()
  assert(r.status === 200 && j.choices, `status ${r.status}: ${JSON.stringify(j).slice(0, 300)}`)
  return j
}
async function sse(body) {
  const r = await post('/v1/chat/completions', { temperature: 0, ...body, stream: true })
  assert(r.status === 200, `status ${r.status}`)
  const m = { content: '', reasoning_content: '', tool_calls: [] }
  let finish = null, done = false
  for (const line of (await r.text()).split('\n')) {
    if (!line.startsWith('data: ')) continue
    if (line === 'data: [DONE]') { done = true; continue }
    const o = JSON.parse(line.slice(6))
    assert(!o.error, o.error?.message)
    const c = o.choices[0]
    if (!c) continue
    finish = c.finish_reason ?? finish
    const d = c.delta ?? {}
    m.content += d.content ?? ''
    m.reasoning_content += d.reasoning_content ?? ''
    for (const t of d.tool_calls ?? []) {
      const x = m.tool_calls[t.index] ??= { id: '', type: 'function', function: { name: '', arguments: '' } }
      x.id += t.id ?? ''
      x.function.name += t.function?.name ?? ''
      x.function.arguments += t.function?.arguments ?? ''
    }
  }
  assert(done, 'no [DONE]')
  return { message: m, finish_reason: finish }
}
const weather = c => {
  const t = c.message.tool_calls ?? []
  assert(t.length === 1 && t[0].function.name === 'get_weather', `calls ${JSON.stringify(t)}`)
  const a = JSON.parse(t[0].function.arguments)
  assert(a.city === 'Paris' && a.unit === 'celsius', `arguments ${t[0].function.arguments}`)
  assert(c.finish_reason === 'tool_calls', `finish ${c.finish_reason}`)
  assert(c.message.reasoning_content?.length, 'empty reasoning_content')
}

const checks = {
  async tools() { weather((await chat({ ...fixture, max_tokens: 500 })).choices[0]) },
  async tools_stream() { weather(await sse({ ...fixture, max_tokens: 500 })) },
  async required() {
    const c = (await chat({ ...fixture, tool_choice: 'required', max_tokens: 500 })).choices[0]
    assert(c.message.tool_calls?.length >= 1 && c.finish_reason === 'tool_calls', JSON.stringify(c.message))
  },
  async named() {
    const c = (await chat({ ...add, tool_choice: { type: 'function', function: { name: 'add' } }, max_tokens: 500 })).choices[0]
    const t = c.message.tool_calls ?? []
    assert(t.length === 1 && t[0].function.name === 'add', JSON.stringify(c.message))
    const a = JSON.parse(t[0].function.arguments)
    assert(typeof a.a === 'number' && typeof a.b === 'number', t[0].function.arguments)
  },
  async json_schema() {
    const schema = { type: 'object', properties: { name: { type: 'string' }, age: { type: 'integer' } }, required: ['name', 'age'], additionalProperties: false }
    const c = (await chat({ messages: person, max_tokens: 600, response_format: { type: 'json_schema', json_schema: { name: 'p', strict: true, schema } } })).choices[0]
    const o = parse(c)
    assert(typeof o.name === 'string' && Number.isInteger(o.age) && c.finish_reason === 'stop', `${c.message.content} ${c.finish_reason}`)
  },
  async json_object() {
    const c = (await chat({ messages: person, max_tokens: 600, response_format: { type: 'json_object' } })).choices[0]
    const o = parse(c)
    assert(o && typeof o === 'object' && !Array.isArray(o), c.message.content)
  },
  async n2() {
    const j = await chat({ messages: france, n: 2, temperature: 1, seed: 7, max_tokens: 8 })
    assert(j.choices.length === 2 && j.choices[1].index === 1, `${j.choices.length} choices`)
  },
  async stop() {
    const c = (await chat({ messages: france, stop: ['Paris'], max_tokens: 500 })).choices[0]
    assert(!c.message.content.includes('Paris') && c.finish_reason === 'stop', `${JSON.stringify(c.message.content)} ${c.finish_reason}`)
  },
  async logprobs() {
    const c = (await chat({ messages: france, logprobs: true, top_logprobs: 3, max_tokens: 8 })).choices[0]
    const e = c.logprobs?.content ?? []
    assert(e.length === 8 && e.every(x => x.top_logprobs.length === 3), `${e.length} entries, ${e.map(x => x.top_logprobs.length)}`)
  },
  async cached() {
    const a = (await chat({ messages: france, max_tokens: 200 })).choices[0].message
    const j = await chat({ messages: [...france, a, { role: 'user', content: 'And of Italy?' }], max_tokens: 8 })
    assert(j.usage.prompt_tokens_details.cached_tokens > 0, JSON.stringify(j.usage))
  },
  async round_trip() {
    const call = { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris","unit":"celsius"}' } }
    const messages = [...fixture.messages, { role: 'assistant', content: null, tool_calls: [call] }, { role: 'tool', tool_call_id: 'call_1', content: '{"temp_c": 21}' }]
    const c = (await chat({ messages, tools: fixture.tools, max_tokens: 500 })).choices[0]
    assert(c.message.content?.includes('21') && c.finish_reason === 'stop', `${JSON.stringify(c.message.content)} ${c.finish_reason}`)
  },
  async completions() {
    const c = (await chat({ prompt: 'The capital of France is', max_tokens: 8 }, '/v1/completions')).choices[0]
    assert(c.text.length > 0, 'empty text')
  },
  async abort() {
    const ac = new AbortController()
    const r = await post('/v1/chat/completions', { messages: france, stream: true, max_tokens: 2000 }, ac.signal)
    const rd = r.body.getReader()
    for (let n = 0; n < 10;) { const { value, done } = await rd.read(); if (done) break; n += (new TextDecoder().decode(value).match(/^data: /gm) ?? []).length }
    ac.abort()
    const t = Date.now()
    await chat({ prompt: 'The capital of France is', max_tokens: 8 }, '/v1/completions')
    assert(Date.now() - t < 20000, `next request took ${Date.now() - t} ms`)
  },
}

let failed = 0
for (const [name, fn] of Object.entries(checks)) {
  const t = Date.now()
  try { await fn(); console.log(`ok ${name} ${((Date.now() - t) / 1000).toFixed(1)}s`) } catch (e) { failed++; console.log(`FAIL ${name}: ${e.message}`) }
}
process.exit(failed ? 1 : 0)

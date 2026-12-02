import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const NV = 150000, MB = 18768;
const EOT = 150001, USER = 150003, OBS = 150005, THO = 150006, THC = 150007;
const TCO = 150010, TCC = 150011, AKO = 150012, AKC = 150013, AVO = 150014, AVC = 150015;
const TYPES = ['object', 'array', 'string', 'number', 'integer', 'boolean', 'null'];
const KEYWORDS = new Set(['type', 'properties', 'required', 'items', 'enum', 'const', 'anyOf', 'description', 'title', 'additionalProperties']);
const lat = s => Buffer.from(String(s), 'utf8').toString('latin1');
const utf = s => Buffer.from(s, 'latin1').toString('utf8');
const bad = m => { const e = new Error(m); e.status = 400; throw e; };
const isObj = x => x !== null && typeof x === 'object' && !Array.isArray(x);

export function loadVocab(modelDir) {
  const vocab = JSON.parse(readFileSync(join(modelDir, 'tokenizer.json'), 'utf8')).model.vocab;
  const u2b = new Int16Array(0x144).fill(-1);
  for (let b = 0, n = 0; b < 256; b++) u2b[(b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae ? b : 0x100 + n++] = b;
  const strs = new Array(NV).fill('');
  for (const s in vocab) {
    const id = vocab[s];
    if (id >= NV) continue;
    const a = Buffer.allocUnsafe(s.length);
    for (let i = 0; i < s.length; i++) {
      const b = u2b[s.charCodeAt(i)];
      if (!(b >= 0)) throw new Error(`vocab: unexpected character in token ${id}`);
      a[i] = b;
    }
    strs[id] = a.toString('latin1');
  }
  const order = [];
  let cap = 1, maxDepth = 0;
  for (let i = 0; i < NV; i++) {
    const l = strs[i].length;
    if (!l) continue;
    order.push(i);
    cap += l;
    if (l > maxDepth) maxDepth = l;
  }
  order.sort((a, b) => strs[a] < strs[b] ? -1 : strs[a] > strs[b] ? 1 : 0);
  const label = new Uint8Array(cap), depth = new Uint16Array(cap), tok = new Int32Array(cap).fill(-1), skip = new Int32Array(cap);
  const stack = [0];
  let n = 1, prev = '';
  for (const id of order) {
    const s = strs[id], lim = Math.min(s.length, prev.length);
    let l = 0;
    while (l < lim && s.charCodeAt(l) === prev.charCodeAt(l)) l++;
    while (stack.length - 1 > l) skip[stack.pop()] = n;
    for (let d = l + 1; d <= s.length; d++) { label[n] = s.charCodeAt(d - 1); depth[n] = d; stack.push(n++); }
    tok[stack[s.length]] = id;
    prev = s;
  }
  while (stack.length) skip[stack.pop()] = n;
  return { strs, label, depth, tok, skip, nodes: n, maxDepth, textBits: new Uint8Array(MB).fill(0xff, 0, NV >> 3) };
}

export function createMatcher(vocab, { tools, toolChoice, responseFormat } = {}) {
  const nodes = [];
  const node = o => (nodes.push(o), nodes.length - 1);
  const ANY = node({ types: null, props: null, keys: null, req: [], items: 0, lits: null, any: null });

  function compile(s) {
    if (!isObj(s)) bad('schema must be an object');
    for (const k of Object.keys(s)) if (!KEYWORDS.has(k)) bad(`unsupported schema keyword: ${k}`);
    if ('additionalProperties' in s && s.additionalProperties !== false) bad('additionalProperties must be false');
    if ('anyOf' in s) {
      if (!Array.isArray(s.anyOf) || !s.anyOf.length) bad('anyOf must be a non-empty array');
      for (const k of ['type', 'properties', 'required', 'items', 'enum', 'const']) if (k in s) bad(`anyOf with ${k} is not supported`);
      return node({ any: s.anyOf.map(compile) });
    }
    const n = { types: null, props: null, keys: null, req: s.required ?? [], items: ANY, lits: null, any: null };
    if ('type' in s) {
      const t = [].concat(s.type);
      for (const x of t) if (!TYPES.includes(x)) bad(`unsupported type: ${x}`);
      n.types = new Set(t);
    }
    if ('enum' in s) {
      if (!Array.isArray(s.enum) || !s.enum.length) bad('enum must be a non-empty array');
      n.lits = s.enum.map(v => lat(JSON.stringify(v)));
    }
    if ('const' in s) n.lits = [lat(JSON.stringify(s.const))];
    if ('properties' in s) {
      if (!isObj(s.properties)) bad('properties must be an object');
      n.props = new Map();
      n.keys = [];
      for (const [k, v] of Object.entries(s.properties)) {
        n.props.set(k, compile(v));
        n.keys.push([lat(JSON.stringify(k).slice(1, -1)), k]);
      }
    }
    if (!Array.isArray(n.req) || n.req.some(r => !n.props?.has(r))) bad('required must list declared properties');
    if ('items' in s) n.items = compile(s.items);
    return node(n);
  }

  const ts = (tools ?? []).map(t => {
    if (t?.type !== 'function' || typeof t.function?.name !== 'string') bad('unsupported tool');
    const f = t.function, p = f.parameters ?? {};
    if (!isObj(p) || (p.properties !== undefined && !isObj(p.properties))) bad(`bad parameters for tool ${f.name}`);
    const strict = f.strict === true;
    return {
      name: lat(f.name), strict, schemas: p.properties ?? {}, props: Object.keys(p.properties ?? {}),
      req: strict ? p.required ?? [] : [], pnode: strict ? nodes[compile(p)] : null,
    };
  });

  let mode = 'auto', named = -1;
  if (typeof toolChoice === 'string') {
    if (!['auto', 'none', 'required'].includes(toolChoice)) bad(`unsupported tool_choice: ${toolChoice}`);
    mode = toolChoice;
  } else if (toolChoice != null) {
    if (toolChoice.type !== 'function') bad('unsupported tool_choice');
    named = ts.findIndex(t => t.name === lat(toolChoice.function?.name));
    if (named < 0) bad('tool_choice names an unknown function');
    mode = 'named';
  }
  if (mode === 'required' && !ts.length) bad('tool_choice required without tools');
  const callsOK = ts.length > 0 && mode !== 'none';
  const stopOK = !callsOK || mode === 'auto';

  let body = -1;
  const rf = responseFormat?.type ?? 'text';
  if (rf === 'json_object') body = node({ types: new Set(['object']), props: null, keys: null, req: [], items: ANY, lits: null, any: null });
  else if (rf === 'json_schema') {
    if (!isObj(responseFormat.json_schema?.schema)) bad('json_schema.schema is required');
    body = compile(responseFormat.json_schema.schema);
  } else if (rf !== 'text') bad(`unsupported response_format: ${rf}`);

  const D = { t: 0, k: 'D' };
  const V = (n, c) => ({ t: 1, n, c, k: `V${n}>${c.k}` });
  const Str = c => ({ t: 2, c, k: `S>${c.k}` });
  const Esc = c => ({ t: 3, c, k: `E>${c.k}` });
  const Hex = (i, c) => ({ t: 4, i, c, k: `U${i}>${c.k}` });
  const Lit = (s, i, c) => ({ t: 5, s, i, c, k: `L${i}${JSON.stringify(s)}>${c.k}` });
  const Num = (ph, int, c) => ({ t: 6, ph, int, c, k: `N${ph}${int ? 1 : 0}>${c.k}` });
  const Obj = (n, used, ph, key, c) => ({ t: 7, n, used, ph, key, c, k: `O${n}${ph}${JSON.stringify(used)}${JSON.stringify(key)}>${c.k}` });
  const Key = (n, used, pre, c) => ({ t: 8, n, used, pre, c, k: `K${n}${JSON.stringify(used)}${JSON.stringify(pre)}>${c.k}` });
  const Arr = (n, ph, c) => ({ t: 9, n, ph, c, k: `A${n}${ph}>${c.k}` });
  const dig = b => b >= 48 && b <= 57;
  const reqOK = (o, used) => o.req.every(r => used.includes(r));

  function start(n, c, b, out) {
    const o = nodes[n];
    if (o.any) { for (const x of o.any) start(x, c, b, out); return; }
    if (o.lits) { for (const s of o.lits) if (s.charCodeAt(0) === b) out.push(s.length === 1 ? c : Lit(s, 1, c)); return; }
    const has = t => !o.types || o.types.has(t);
    if (b === 123 && has('object')) out.push(Obj(n, [], '{', '', c));
    else if (b === 91 && has('array')) out.push(Arr(n, '[', c));
    else if (b === 34 && has('string')) out.push(Str(c));
    else if ((b === 45 || dig(b)) && (has('number') || has('integer'))) out.push(Num(b === 45 ? 'm' : b === 48 ? 'z' : 'i', !has('number'), c));
    else if (b === 116 && has('boolean')) out.push(Lit('true', 1, c));
    else if (b === 102 && has('boolean')) out.push(Lit('false', 1, c));
    else if (b === 110 && has('null')) out.push(Lit('null', 1, c));
  }

  function keyStart(t, out) {
    const o = nodes[t.n];
    if (!o.props) out.push(Str(Obj(t.n, [], 'k', '', t.c)));
    else if (o.keys.some(([, name]) => !t.used.includes(name))) out.push(Key(t.n, t.used, '', t.c));
  }

  function step(t, b, out) {
    switch (t.t) {
      case 1: start(t.n, t.c, b, out); return;
      case 2: if (b === 34) out.push(t.c); else if (b === 92) out.push(Esc(t.c)); else if (b >= 32) out.push(t); return;
      case 3: if ([34, 92, 47, 98, 102, 110, 114, 116].includes(b)) out.push(Str(t.c)); else if (b === 117) out.push(Hex(0, t.c)); return;
      case 4: if (dig(b) || (b >= 65 && b <= 70) || (b >= 97 && b <= 102)) out.push(t.i === 3 ? Str(t.c) : Hex(t.i + 1, t.c)); return;
      case 5: if (b === t.s.charCodeAt(t.i)) out.push(t.i + 1 === t.s.length ? t.c : Lit(t.s, t.i + 1, t.c)); return;
      case 6: {
        const d = dig(b), e = b === 101 || b === 69, p = t.ph;
        let nx = '';
        if (p === 'm') nx = b === 48 ? 'z' : d ? 'i' : '';
        else if (p === 'z' || p === 'i') nx = p === 'i' && d ? 'i' : t.int ? '' : b === 46 ? 'd' : e ? 'e' : '';
        else if (p === 'd') nx = d ? 'f' : '';
        else if (p === 'f') nx = d ? 'f' : e ? 'e' : '';
        else if (p === 'e') nx = b === 43 || b === 45 ? 's' : d ? 'x' : '';
        else nx = d ? 'x' : '';
        if (nx) out.push(nx === p ? t : Num(nx, t.int, t.c));
        else if ('zifx'.includes(p)) step(t.c, b, out);
        return;
      }
      case 7: {
        const o = nodes[t.n], p = t.ph;
        if ((p === '{' || p === 'a') && b === 125 && reqOK(o, t.used)) out.push(t.c);
        else if (p === 'a' && b === 44 && (!o.props || o.keys.some(([, name]) => !t.used.includes(name)))) out.push(Obj(t.n, t.used, ',', '', t.c));
        else if (p === ',' && b === 32) out.push(Obj(t.n, t.used, ',s', '', t.c));
        else if ((p === '{' || p === ',' || p === ',s') && b === 34) keyStart(t, out);
        else if (p === 'k' && b === 58) out.push(Obj(t.n, t.used, ':', t.key, t.c));
        else if (p === ':' && b === 32) out.push(Obj(t.n, t.used, ':s', t.key, t.c));
        else if (p === ':' || p === ':s') start(o.props ? o.props.get(t.key) : ANY, Obj(t.n, o.props ? [...t.used, t.key].sort() : [], 'a', '', t.c), b, out);
        return;
      }
      case 8: {
        const o = nodes[t.n];
        if (b === 34) { for (const [esc, name] of o.keys) if (esc === t.pre && !t.used.includes(name)) out.push(Obj(t.n, t.used, 'k', name, t.c)); return; }
        const pre = t.pre + String.fromCharCode(b);
        if (o.keys.some(([esc, name]) => esc.startsWith(pre) && !t.used.includes(name))) out.push(Key(t.n, t.used, pre, t.c));
        return;
      }
      case 9: {
        const p = t.ph;
        if ((p === '[' || p === 'a') && b === 93) out.push(t.c);
        else if (p === 'a') { if (b === 44) out.push(Arr(t.n, ',', t.c)); }
        else if (p === ',' && b === 32) out.push(Arr(t.n, ',s', t.c));
        else start(nodes[t.n].items, Arr(t.n, 'a', t.c), b, out);
      }
    }
  }
  const fin = t => t.t === 0 || (t.t === 6 && 'zifx'.includes(t.ph) && fin(t.c));

  const els = [], elIds = new Map(), rows = [], emask = [], setIds = new Map();
  function intern(key, make) {
    let id = elIds.get(key);
    if (id === undefined) { id = els.length; els.push(make()); elIds.set(key, id); }
    return id;
  }
  const TEXT = intern('T', () => ({ k: 'T' })), NONE = intern('-', () => ({ k: '-' }));
  function qEl(set, pre) {
    const sk = JSON.stringify(set);
    let si = setIds.get(sk);
    if (si === undefined) setIds.set(sk, si = setIds.size);
    return intern(`Q${si}:${pre}`, () => ({ k: 'Q', set, pre }));
  }
  function jEl(ths) {
    const m = new Map();
    for (const t of ths) m.set(t.k, t);
    const ks = [...m.keys()].sort();
    return intern(`J${ks.join('\u0002')}`, () => ({ k: 'J', ths: ks.map(k => m.get(k)) }));
  }
  function calc(e, b) {
    const o = els[e];
    if (o.k === 'T') return e;
    if (o.k === '-') return -2;
    if (o.k === 'Q') { const p = o.pre + String.fromCharCode(b); return o.set.some(s => s.startsWith(p)) ? qEl(o.set, p) : -2; }
    const out = [];
    for (const t of o.ths) step(t, b, out);
    return out.length ? jEl(out) : -2;
  }
  function tr(e, b) {
    const r = rows[e] ??= new Int32Array(256).fill(-1);
    let v = r[b];
    if (v === -1) v = r[b] = calc(e, b);
    return v;
  }
  function done(e) {
    const o = els[e];
    return o.k === 'Q' ? o.set.includes(o.pre) : o.k === 'J' ? o.ths.some(fin) : true;
  }
  function walk(e) {
    if (e === TEXT) return vocab.textBits;
    if (emask[e]) return emask[e];
    const m = new Uint8Array(MB), { label, depth, tok, skip, nodes: N } = vocab, st = new Int32Array(vocab.maxDepth + 1);
    st[0] = e;
    for (let i = 1; i < N;) {
      const t = tr(st[depth[i] - 1], label[i]);
      if (t < 0) { i = skip[i]; continue; }
      st[depth[i]] = t;
      const id = tok[i];
      if (id >= 0) m[id >> 3] |= 1 << (id & 7);
      i++;
    }
    return emask[e] = m;
  }

  const names = [...new Set(named >= 0 ? [ts[named].name] : ts.map(t => t.name))];
  const nameIdx = new Map();
  ts.forEach((t, i) => { if (!nameIdx.has(t.name)) nameIdx.set(t.name, i); });
  const acceptsStr = s => isObj(s) && (s.anyOf ? s.anyOf.some(acceptsStr) : 'enum' in s || 'const' in s ? false : !('type' in s) || [].concat(s.type).includes('string'));
  function valStart(t, key) {
    if (!t.strict) return TEXT;
    const s = t.schemas[key];
    if (Array.isArray(s.enum) && s.enum.some(v => typeof v === 'string')) return qEl(s.enum.map(v => lat(typeof v === 'string' ? v : JSON.stringify(v))), '');
    if (typeof s.const === 'string') return qEl([lat(s.const)], '');
    if (acceptsStr(s)) return TEXT;
    return jEl([V(t.pnode.props?.get(key) ?? ANY, D)]);
  }
  const keyEl = (t, used) => qEl(t.props.filter(p => !used.includes(p)).map(lat), '');
  const bodyStart = callsOK && mode !== 'auto' ? NONE : body < 0 ? TEXT : jEl([V(body, D)]);

  const states = new Map();
  function st(ph, th, tool, used, key, e) {
    const k = `${ph}|${th}|${tool}|${used.join('\u0003')}|${key}|${e}`;
    let s = states.get(k);
    if (!s) states.set(k, s = { ph, th, tool, used, key, e, mk: null, mask: null });
    return s;
  }
  const DONE = () => st('X', 0, -1, [], '', NONE);
  const CALL = () => st('N', 0, -1, [], '', qEl(names, ''));
  function markers(s) {
    if (s.mk) return s.mk;
    const r = [], add = (id, f) => r.push([id, f]), fin = done(s.e);
    const pairNext = (ti, used) => {
      const t = ts[ti];
      if (t.props.some(p => !used.includes(p))) add(AKO, () => st('K', 0, ti, used, '', keyEl(t, used)));
      if (!t.strict || t.req.every(x => used.includes(x))) add(TCC, () => st('C', 0, -1, [], '', NONE));
    };
    switch (s.ph) {
      case 'B':
        if (s.th) add(THO, () => st('T', 0, -1, [], '', TEXT));
        if (fin && stopOK) { add(EOT, DONE); add(USER, DONE); }
        if (callsOK && (body < 0 || s.e === bodyStart)) add(TCO, CALL);
        break;
      case 'T': add(THC, () => st('B', 0, -1, [], '', bodyStart)); break;
      case 'N': if (fin) pairNext(nameIdx.get(els[s.e].pre), []); break;
      case 'K': if (fin) add(AKC, () => st('k', 0, s.tool, s.used, utf(els[s.e].pre), NONE)); break;
      case 'k': add(AVO, () => st('V', 0, s.tool, s.used, s.key, valStart(ts[s.tool], s.key))); break;
      case 'V': if (fin) add(AVC, () => st('P', 0, s.tool, [...s.used, s.key].sort(), '', NONE)); break;
      case 'P': pairNext(s.tool, s.used); break;
      case 'C': if (mode !== 'named') add(TCO, CALL); add(OBS, DONE); break;
    }
    return s.mk = r;
  }
  function maskOf(s) {
    if (s.mask) return s.mask;
    const base = walk(s.e), mk = markers(s);
    if (!mk.length) return s.mask = base;
    const m = new Uint8Array(base);
    for (const [id] of mk) m[id >> 3] |= 1 << (id & 7);
    return s.mask = m;
  }

  let cur = st('B', 1, -1, [], '', bodyStart), last = null;
  return {
    mask() {
      const m = maskOf(cur);
      if (last && (m === last || Buffer.compare(m, last) === 0)) return null;
      return last = m;
    },
    accept(id) {
      const m = maskOf(cur);
      if (!(Number.isInteger(id) && id >= 0 && id < MB * 8 && (m[id >> 3] >> (id & 7)) & 1)) throw new Error(`grammar: token ${id} is not allowed`);
      if (id >= NV) { cur = markers(cur).find(x => x[0] === id)[1](); return; }
      let e = cur.e;
      const s = vocab.strs[id];
      for (let i = 0; i < s.length; i++) e = tr(e, s.charCodeAt(i));
      cur = st(cur.ph, 0, cur.tool, cur.used, cur.key, e);
    },
  };
}

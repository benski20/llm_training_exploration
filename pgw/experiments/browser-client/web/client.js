// Feasibility spike: the PGW client in a web page. This file only moves bytes; all client arithmetic
// (plaintext float ops, quantization, masking, both checks, unmasking, LM head) runs in pgw_web_core.wasm.
// What leaves the page: masked activations x_hat = xq + r (mod 2^32) with public framing (linear id, row
// count, model fingerprint, ring name). Nothing else: no seed, no mask, no token id, no text.
import { Tokenizer, chatPrompt } from './tokenizer.js';

const now = () => performance.now();

// ---- msgpack: exactly the ComputeRequest shape, and a small general decoder for the replies ----
function mpStr(out, s) {
  const b = new TextEncoder().encode(s);
  if (b.length < 32) out.push(0xa0 | b.length); else { out.push(0xd9, b.length); }
  for (const x of b) out.push(x);
}
function mpUint(out, v) {
  if (v < 128) out.push(v); else if (v < 65536) out.push(0xcd, v >> 8, v & 255);
  else out.push(0xce, (v >>> 24) & 255, (v >>> 16) & 255, (v >>> 8) & 255, v & 255);
}
function encodeRequest(id, fp, ring, linear, rows, xhat) {
  const h = [0x85];
  mpStr(h, 'v'); mpUint(h, 1);
  mpStr(h, 'type'); mpStr(h, 'compute');
  mpStr(h, 'id'); mpStr(h, id);
  mpStr(h, 'fp'); mpStr(h, fp);
  mpStr(h, 'ring'); mpStr(h, ring);
  const it = [];
  mpStr(it, 'items'); it.push(0x91, 0x83);
  mpStr(it, 'linear'); mpStr(it, linear);
  mpStr(it, 'rows'); mpUint(it, rows);
  mpStr(it, 'x_hat'); it.push(0xc6, (xhat.length >>> 24) & 255, (xhat.length >>> 16) & 255, (xhat.length >>> 8) & 255, xhat.length & 255);
  // 'items' must be inside the top-level map: 5 keys v,type,id,fp,ring + items = 6
  h[0] = 0x86;
  const buf = new Uint8Array(h.length + it.length + xhat.length);
  buf.set(h, 0); buf.set(it, h.length); buf.set(xhat, h.length + it.length);
  return buf;
}
function decode(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let p = 0;
  const td = new TextDecoder();
  const str = (n) => { const s = td.decode(buf.subarray(p, p + n)); p += n; return s; };
  const bin = (n) => { const b = buf.subarray(p, p + n); p += n; return b; };
  const arr = (n) => { const a = []; for (let i = 0; i < n; i++) a.push(val()); return a; };
  const map = (n) => { const m = {}; for (let i = 0; i < n; i++) { const k = val(); m[k] = val(); } return m; };
  function val() {
    const c = buf[p++];
    if (c < 0x80) return c;
    if (c >= 0xe0) return c - 256;
    if (c >= 0xa0 && c <= 0xbf) return str(c & 31);
    if (c >= 0x90 && c <= 0x9f) return arr(c & 15);
    if (c >= 0x80 && c <= 0x8f) return map(c & 15);
    switch (c) {
      case 0xc0: return null;
      case 0xc2: return false;
      case 0xc3: return true;
      case 0xc4: { const n = buf[p++]; return bin(n); }
      case 0xc5: { const n = dv.getUint16(p); p += 2; return bin(n); }
      case 0xc6: { const n = dv.getUint32(p); p += 4; return bin(n); }
      case 0xca: { const v = dv.getFloat32(p); p += 4; return v; }
      case 0xcb: { const v = dv.getFloat64(p); p += 8; return v; }
      case 0xcc: return buf[p++];
      case 0xcd: { const v = dv.getUint16(p); p += 2; return v; }
      case 0xce: { const v = dv.getUint32(p); p += 4; return v; }
      case 0xcf: { const v = Number(dv.getBigUint64(p)); p += 8; return v; }
      case 0xd0: { const v = dv.getInt8(p); p += 1; return v; }
      case 0xd1: { const v = dv.getInt16(p); p += 2; return v; }
      case 0xd2: { const v = dv.getInt32(p); p += 4; return v; }
      case 0xd3: { const v = Number(dv.getBigInt64(p)); p += 8; return v; }
      case 0xd9: { const n = buf[p++]; return str(n); }
      case 0xda: { const n = dv.getUint16(p); p += 2; return str(n); }
      case 0xdb: { const n = dv.getUint32(p); p += 4; return str(n); }
      case 0xdc: { const n = dv.getUint16(p); p += 2; return arr(n); }
      case 0xdd: { const n = dv.getUint32(p); p += 4; return arr(n); }
      case 0xde: { const n = dv.getUint16(p); p += 2; return map(n); }
      case 0xdf: { const n = dv.getUint32(p); p += 4; return map(n); }
      default: throw new Error('msgpack: unsupported type ' + c);
    }
  }
  return val();
}

async function fetchInto(url, ex, mem, onBytes) {
  // stream a file straight into wasm memory (no second copy in the JS heap)
  const res = await fetch(url);
  if (!res.ok) throw new Error(url + ': HTTP ' + res.status);
  const len = Number(res.headers.get('content-length'));
  const ptr = ex.pgw_alloc(len);
  const rd = res.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    new Uint8Array(mem.buffer, ptr + at, value.length).set(value);
    at += value.length;
    if (onBytes) onBytes(value.length);
  }
  if (at !== len) throw new Error(url + ': short read');
  return { ptr, len };
}

export class Client {
  constructor(opts) {
    this.assets = opts.assets;            // base URL of the public model files
    this.wsUrl = opts.wsUrl;              // provider compute channel (WebSocket)
    this.tamper = !!opts.tamper;          // test hook: flip one bit of every reply before the checks
    this.log = opts.log || (() => {});
    this.stats = { download_bytes: 0, t: {}, trips: [] };
  }

  async load(maxPos) {
    const S = this.stats;
    let t = now();
    const [meta, tokJson, wasmBytes] = await Promise.all([
      fetch(this.assets + 'meta.json').then((r) => r.json()),
      fetch(this.assets + 'tokenizer.json').then((r) => r.arrayBuffer()),
      fetch('pgw_web_core.wasm').then((r) => r.arrayBuffer()),
    ]);
    S.download_bytes += tokJson.byteLength + wasmBytes.byteLength;
    S.wasm_bytes = wasmBytes.byteLength;
    this.meta = meta;
    this.tok = new Tokenizer(JSON.parse(new TextDecoder().decode(tokJson)));
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const ex = (this.ex = instance.exports);
    const mem = (this.mem = ex.memory);
    const a = meta.arch;
    const ring = /^K(\d+)A(\d+)(?:C(\d+))?$/.exec(meta.ring);
    if (ring[1] !== '32') throw new Error('this spike speaks 32-bit rings only');
    // the visitor's whole secret: 32 bytes from the browser CSPRNG, handed to the module and wiped there
    const seedPtr = ex.pgw_alloc(32);
    crypto.getRandomValues(new Uint8Array(mem.buffer, seedPtr, 32));
    this.maxPos = Math.min(maxPos || meta.max_pos, meta.max_pos);
    ex.pgw_init(a.layers, a.hidden, a.inter, a.heads, a.kv_heads, a.head_dim, a.vocab, this.maxPos, a.eps,
      Number(ring[2]), Number(ring[3] || 0), 7, this.torchVec || 16, seedPtr);
    ex.pgw_free(seedPtr, 32);
    S.t.boot_ms = now() - t;

    t = now();
    const count = (n) => { S.download_bytes += n; };
    const small = await fetchInto(this.assets + 'small.f32', ex, mem, count);
    const L = a.layers, ix = meta.index;
    const offs = [ix.final_norm[0]];
    for (let i = 0; i < L; i++) offs.push(ix['in_norm.' + i][0]);
    for (let i = 0; i < L; i++) offs.push(ix['post_norm.' + i][0]);
    offs.push(ix.rope_cos[0], ix.rope_sin[0]);
    const offPtr = ex.pgw_alloc(offs.length * 4);
    new Uint32Array(mem.buffer, offPtr, offs.length).set(offs);
    ex.pgw_set_small(small.ptr, small.len / 4, offPtr, offs.length);
    ex.pgw_free(offPtr, offs.length * 4);
    const emb = await fetchInto(this.assets + meta.embed, ex, mem, count);
    ex.pgw_set_embed(emb.ptr, emb.len / 2);
    S.embed_bytes = emb.len;
    // Public int8 weights. Used here for (1) the Freivalds check values u^T W8 and (2) W8 r of the plain mask
    // scheme (the stand-in for provider-assisted masks). A thin client streams them once for (1) only.
    const w = await fetchInto(this.assets + 'linears.safetensors', ex, mem, count);
    S.weights_bytes = w.len;
    const hl = Number(new DataView(mem.buffer, w.ptr, 8).getBigUint64(0, true));
    const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(mem.buffer, w.ptr + 8, hl)));
    ex.pgw_set_weights(w.ptr, w.len);
    for (const l of meta.linears) {
      const e = hdr['linears.' + l.id + '.weight'];
      if (e.dtype !== 'I8' || e.shape[0] !== l.m || e.shape[1] !== l.n) throw new Error('weight shape');
      ex.pgw_add_linear(l.m, l.n, 8 + hl + e.data_offsets[0], ix['scale.' + l.id][0],
        l.bias ? ix['bias.' + l.id][0] : -1, l.wnorm);
    }
    S.t.download_ms = now() - t;

    t = now();
    ex.pgw_derive_head();
    S.t.derive_head_ms = now() - t;
    t = now();
    for (let li = 0; li < meta.linears.length; li++) ex.pgw_make_checks(li);
    S.t.check_values_ms = now() - t;
    S.wasm_memory_bytes = mem.buffer.byteLength;
  }

  makeMasks(rows) {
    const t = now();
    for (let li = 0; li < this.meta.linears.length; li++) this.ex.pgw_make_masks(li, rows);
    const ms = now() - t;
    this.stats.mask_slots = (this.stats.mask_slots || 0) + rows;
    this.stats.t.masks_ms = (this.stats.t.masks_ms || 0) + ms;
    return ms;
  }

  async connect() {
    const t = now();
    const ws = (this.ws = new WebSocket(this.wsUrl));
    ws.binaryType = 'arraybuffer';
    this.waiters = new Map();
    await new Promise((ok, bad) => {
      ws.onopen = ok;
      ws.onerror = () => bad(new Error('WebSocket failed'));
      ws.onclose = (e) => bad(new Error('WebSocket closed ' + e.code + ' ' + e.reason));
    });
    ws.onclose = () => { for (const w of this.waiters.values()) w.bad(new Error('WebSocket closed')); };
    ws.onmessage = (ev) => {
      const u8 = new Uint8Array(ev.data);
      const msg = decode(u8);
      const w = this.waiters.get(msg.id);
      if (w) { this.waiters.delete(msg.id); w.ok({ msg, bytes: u8.length }); }
    };
    this.stats.t.ws_connect_ms = now() - t;
    this.seq = 0;
  }

  async pass(ids) {
    const { ex, mem, meta } = this;
    const nl = meta.linears.length;
    const idPtr = ex.pgw_alloc(ids.length * 4);
    new Uint32Array(mem.buffer, idPtr, ids.length).set(ids);
    let rc = ex.pgw_pass_begin(idPtr, ids.length);
    ex.pgw_free(idPtr, ids.length * 4);
    if (rc !== 0) throw new Error('pass_begin: ' + rc);
    const P = { rows: ids.length, trips: 0, prep_ms: 0, finish_ms: 0, net_ms: 0, up: 0, down: 0, provider_ms: 0 };
    const t0 = now();
    for (;;) {
      let t = now();
      const li = ex.pgw_trip_prepare();
      if (li < 0) throw new Error('trip_prepare: ' + li);
      if (li >= nl) break;
      const xhat = new Uint8Array(mem.buffer, ex.pgw_out_ptr(), ex.pgw_out_len());
      const id = 'w' + (this.seq++);
      const req = encodeRequest(id, meta.fingerprint, meta.ring, meta.linears[li].id, ids.length, xhat);
      P.prep_ms += now() - t;
      t = now();
      const reply = await new Promise((ok, bad) => { this.waiters.set(id, { ok, bad }); this.ws.send(req); });
      P.net_ms += now() - t;
      t = now();
      const msg = reply.msg;
      if (msg.type !== 'compute_result') throw new Error('provider error: ' + msg.code + ' ' + msg.message);
      const y = msg.items[0].y_hat;
      if (msg.timing && msg.timing.compute_ms) P.provider_ms += msg.timing.compute_ms + (msg.timing.queue_ms || 0);
      const yPtr = ex.pgw_alloc(y.length);
      const dst = new Uint8Array(mem.buffer, yPtr, y.length);
      dst.set(y);
      if (this.tamper) dst[5] ^= 1; // an active provider returning a wrong result
      rc = ex.pgw_trip_finish(yPtr, y.length);
      ex.pgw_free(yPtr, y.length);
      if (rc !== 0) throw new Error('integrity_check_failed (code ' + rc + '): the reply was not used');
      P.finish_ms += now() - t;
      P.trips++; P.up += req.length; P.down += reply.bytes;
    }
    let t = now();
    const tokId = ex.pgw_head();
    if (tokId < 0) throw new Error('head: ' + tokId);
    P.head_ms = now() - t;
    P.total_ms = now() - t0;
    P.token = tokId;
    this.stats.trips.push(P);
    return tokId;
  }

  logits() {
    return new Float32Array(this.mem.buffer, this.ex.pgw_logits_ptr(), this.meta.arch.vocab).slice();
  }

  async chat(user, maxTokens, onToken) {
    const ids = this.tok.encode(chatPrompt(user));
    const need = ids.length + maxTokens - 1;
    if (need > this.maxPos) throw new Error('prompt too long for this demo');
    if (this.ex.pgw_masks_left() < need) this.makeMasks(need - this.ex.pgw_masks_left());
    const eos = new Set(this.meta.arch.eos);
    const out = [];
    let step = ids;
    let first = null;
    const t0 = now();
    for (let i = 0; i < maxTokens; i++) {
      const tk = await this.pass(step);
      if (i === 0) { first = this.logits(); this.stats.t.ttft_ms = now() - t0; }
      out.push(tk);
      if (onToken) onToken(this.tok.decode(out));
      if (eos.has(tk)) break;
      step = [tk];
    }
    this.stats.t.generate_ms = now() - t0;
    this.stats.wasm_memory_bytes = this.mem.buffer.byteLength;
    return { prompt_ids: ids, tokens: out, text: this.tok.decode(out), first_logits: first };
  }
}

export async function sha256Hex(buf) {
  const d = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(d)).map((b) => b.toString(16).padStart(2, '0')).join('');
}

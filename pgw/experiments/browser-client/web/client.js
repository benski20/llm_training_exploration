// The PGW client of the page. Runs inside a Web Worker (worker.js). This file only moves bytes; all client
// arithmetic (plaintext float ops, quantization, masking, both checks, unmasking, LM head, sampling) runs in
// pgw_web_core.wasm.
// What leaves the page: masked activations x_hat = xq + r (mod 2^32) with public framing (linear id, row
// count, model fingerprint, ring name), and the session token. Nothing else: no seed, no mask, no token id,
// no text.
import { Tokenizer } from './tokenizer.js';

const now = () => performance.now();
const CACHE_NAME = 'pgw-model-files-v1';
const IM_END = '<|im_end|>';

// Errors the page shows as they are. `code` tells the page what to do next.
export class ClientError extends Error {
  constructor(code, message) { super(message); this.code = code; }
}
const integrityError = () => new ClientError('integrity',
  'A reply from the server failed its integrity check. It was not used. This conversation has been stopped; reload the page to start again.');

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
  const h = [0x86];
  mpStr(h, 'v'); mpUint(h, 1);
  mpStr(h, 'type'); mpStr(h, 'compute');
  mpStr(h, 'id'); mpStr(h, id);
  mpStr(h, 'fp'); mpStr(h, fp);
  mpStr(h, 'ring'); mpStr(h, ring);
  mpStr(h, 'items'); h.push(0x91, 0x83);
  mpStr(h, 'linear'); mpStr(h, linear);
  mpStr(h, 'rows'); mpUint(h, rows);
  mpStr(h, 'x_hat'); h.push(0xc6, (xhat.length >>> 24) & 255, (xhat.length >>> 16) & 255, (xhat.length >>> 8) & 255, xhat.length & 255);
  const buf = new Uint8Array(h.length + xhat.length);
  buf.set(h, 0); buf.set(xhat, h.length);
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
    if (p >= buf.length) throw new Error('msgpack: truncated');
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

export async function sha256Hex(buf) {
  const d = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(d)).map((b) => b.toString(16).padStart(2, '0')).join('');
}

// The new text of one user turn (ChatML). Mirrors tools/reference.py `turn_text`.
export function turnText(user, first, system) {
  const head = first ? (system ? `<|im_start|>system\n${system}${IM_END}\n` : '') : '\n';
  return `${head}<|im_start|>user\n${user}${IM_END}\n<|im_start|>assistant\n`;
}

export class Client {
  constructor(opts) {
    this.log = opts.log || (() => {});
    this.stats = { download_bytes: 0, cached_bytes: 0, t: {}, passes: [] };
    this.pending = [];     // ids that belong to the conversation but are not in the key/value cache yet
    this.stopFlag = false;
    this.busy = false;
    this.fillLi = 0;
    this.seq = 0;
    this.waiters = new Map();
  }

  // ---- model files: every piece is checked against the manifest before it is used or cached ----

  async getPiece(cache, base, piece, onBytes) {
    const url = base + piece.file;
    if (cache) {
      const hit = await cache.match(url).catch(() => null);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        if (buf.length === piece.bytes && (await sha256Hex(buf)) === piece.sha256) {
          this.stats.cached_bytes += buf.length;
          onBytes(buf.length);
          return buf;
        }
        await cache.delete(url).catch(() => {}); // a damaged cache entry: drop it and download again
      }
    }
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) throw new ClientError('download', `A model file could not be downloaded (HTTP ${res.status}). Reload to try again.`);
    const buf = new Uint8Array(piece.bytes);
    const rd = res.body.getReader();
    let at = 0;
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      if (at + value.length > buf.length) { at += value.length; rd.cancel().catch(() => {}); break; }
      buf.set(value, at);
      at += value.length;
      this.stats.download_bytes += value.length;
      onBytes(value.length);
    }
    if (at !== piece.bytes || (await sha256Hex(buf)) !== piece.sha256) {
      throw new ClientError('asset_mismatch',
        'A downloaded model file does not match its published SHA-256 checksum. It was discarded and nothing was run. Reload to try again.');
    }
    if (cache) {
      // only verified bytes are stored; a full disk just means the next visit downloads again
      await cache.put(url, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {
        this.stats.cache_write_failed = true;
      });
    }
    return buf;
  }

  async load({ config, assetsBase, wasmUrl, maxPos, torchVec, onProgress }) {
    const S = this.stats;
    const t0 = now();
    const progress = onProgress || (() => {});
    const [manifest, wasmBytes] = await Promise.all([
      fetch(config.manifest, { cache: 'no-store' }).then((r) => {
        if (!r.ok) throw new ClientError('download', 'The model manifest could not be loaded. Reload to try again.');
        return r.arrayBuffer();
      }),
      fetch(wasmUrl).then((r) => r.arrayBuffer()),
    ]);
    S.manifest_sha256 = await sha256Hex(manifest);
    const meta = (this.meta = JSON.parse(new TextDecoder().decode(manifest)));
    if (meta.format !== 'pgw-browser-assets/1') throw new ClientError('config', 'This page and the model files are of different versions. Reload to try again.');
    if ((config.model && config.model !== meta.model) || (config.ring && config.ring !== meta.ring)) {
      throw new ClientError('config', 'The server announces a different model than the model files describe. Nothing was run.');
    }
    const ring = /^K(\d+)A(\d+)(?:C(\d+))?$/.exec(meta.ring);
    if (!ring || ring[1] !== '32') throw new ClientError('config', 'This page speaks 32-bit rings only.');
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const ex = (this.ex = instance.exports);
    const mem = (this.mem = ex.memory);
    const a = meta.arch;
    // the visitor's whole secret: 32 bytes from the browser CSPRNG, handed to the module and wiped there
    const seedPtr = ex.pgw_alloc(32);
    crypto.getRandomValues(new Uint8Array(mem.buffer, seedPtr, 32));
    this.maxPos = Math.min(maxPos || meta.max_pos, meta.max_pos);
    ex.pgw_init(a.layers, a.hidden, a.inter, a.heads, a.kv_heads, a.head_dim, a.vocab, this.maxPos, a.eps,
      Number(ring[2]), Number(ring[3] || 0), 7, torchVec || 16, seedPtr);
    ex.pgw_free(seedPtr, 32);
    this.eos = new Set(a.eos);
    this.system = (meta.chat && meta.chat.system) || '';

    // -- download (or read from this browser's cache), 4 pieces at a time, each verified before use --
    let cache = null;
    try { cache = await caches.open(CACHE_NAME); } catch (e) { S.no_cache = true; }
    if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
    const B = meta.blobs;
    const dest = {};
    for (const k of ['small', 'embed', 'weights']) dest[k] = { ptr: ex.pgw_alloc(B[k].bytes) };
    dest.tokenizer = { js: new Uint8Array(B.tokenizer.bytes) };
    const jobs = [];
    for (const k of ['tokenizer', 'small', 'embed', 'weights']) {
      let off = 0;
      for (const piece of B[k].pieces) { jobs.push({ k, off, piece }); off += piece.bytes; }
      if (off !== B[k].bytes) throw new ClientError('config', 'The model manifest is inconsistent. Nothing was run.');
    }
    const total = meta.total_bytes;
    let done = 0;
    const tick = (n) => { done += n; progress({ phase: 'files', done, total, network: S.download_bytes }); };
    let next = 0;
    const lane = async () => {
      while (next < jobs.length) {
        const j = jobs[next++];
        const buf = await this.getPiece(cache, assetsBase, j.piece, tick);
        if (dest[j.k].js) dest[j.k].js.set(buf, j.off);
        else new Uint8Array(mem.buffer, dest[j.k].ptr + j.off, buf.length).set(buf);
      }
    };
    await Promise.all([lane(), lane(), lane(), lane()]);
    S.t.files_ms = now() - t0;
    if (cache) {
      // drop pieces of older model versions
      const keep = new Set(jobs.map((j) => new URL(assetsBase + j.piece.file, self.location.href).href));
      cache.keys().then((ks) => ks.forEach((rq) => { if (!keep.has(rq.url)) cache.delete(rq); })).catch(() => {});
    }

    let t = now();
    progress({ phase: 'prepare', done: 0, total: 1 });
    this.tok = new Tokenizer(JSON.parse(new TextDecoder().decode(dest.tokenizer.js)));
    this.imEnd = this.tok.encode(IM_END)[0];
    const L = a.layers, ix = meta.index;
    const offs = [ix.final_norm[0]];
    for (let i = 0; i < L; i++) offs.push(ix['in_norm.' + i][0]);
    for (let i = 0; i < L; i++) offs.push(ix['post_norm.' + i][0]);
    offs.push(ix.rope_cos[0], ix.rope_sin[0]);
    const offPtr = ex.pgw_alloc(offs.length * 4);
    new Uint32Array(mem.buffer, offPtr, offs.length).set(offs);
    ex.pgw_set_small(dest.small.ptr, B.small.bytes / 4, offPtr, offs.length);
    ex.pgw_free(offPtr, offs.length * 4);
    ex.pgw_set_embed(dest.embed.ptr, B.embed.bytes / 2);
    // Public int8 weights. Used for (1) the check values u^T W8 and (2) W8 r of the single-use masks.
    ex.pgw_set_weights(dest.weights.ptr, B.weights.bytes);
    this.chunk = 48;                    // rows per prompt pass
    this.maskCap = 2 * this.chunk;      // unused mask rows kept per linear (bounds memory)
    ex.pgw_set_mask_capacity(this.maskCap);
    for (const l of meta.linears) {
      ex.pgw_add_linear(l.m, l.n, l.w_off, ix['scale.' + l.id][0], l.bias ? ix['bias.' + l.id][0] : -1, l.wnorm);
    }
    this.nl = meta.linears.length;
    ex.pgw_derive_head();
    S.t.derive_head_ms = now() - t;
    t = now();
    for (let li = 0; li < this.nl; li++) {
      ex.pgw_make_checks(li);
      if (li % 8 === 7) { progress({ phase: 'prepare', done: li + 1, total: this.nl }); await new Promise((r) => setTimeout(r)); }
    }
    S.t.check_values_ms = now() - t;
    S.t.load_ms = now() - t0;
    S.wasm_memory_bytes = mem.buffer.byteLength;
    S.total_bytes = total;
  }

  // ---- masks: made ahead of use, in small units so the worker stays responsive ----

  // Make up to `rows` rows for every linear, now (blocks the worker; used when a pass needs them).
  ensureMasks(rows) {
    const t = now();
    for (let li = 0; li < this.nl; li++) {
      const have = this.ex.pgw_masks_left_of(li);
      if (have < rows) this.ex.pgw_make_masks(li, rows - have);
    }
    this.stats.t.masks_ms = (this.stats.t.masks_ms || 0) + now() - t;
  }

  // One small unit of mask work (one linear). Returns false when the pool is full.
  maskUnit(rows) {
    for (let i = 0; i < this.nl; i++) {
      const li = this.fillLi;
      this.fillLi = (this.fillLi + 1) % this.nl;
      if (this.ex.pgw_masks_left_of(li) < this.maskCap) {
        const t = now();
        this.ex.pgw_make_masks(li, rows);
        this.stats.t.masks_ms = (this.stats.t.masks_ms || 0) + now() - t;
        return true;
      }
    }
    return false;
  }

  // Fill the pool while nothing else runs (the visitor is typing or reading).
  async idleFill() {
    if (this.filling) return;
    this.filling = true;
    try {
      while (!this.busy && this.ex && this.maskUnit(4)) await new Promise((r) => setTimeout(r));
    } finally { this.filling = false; }
  }

  masksLeft() { return this.ex ? this.ex.pgw_masks_left() : 0; }

  // ---- compute channel ----

  async connect(wsUrl, token) {
    const t = now();
    if (this.ws) { try { this.ws.close(); } catch (e) { /* closed */ } }
    const ws = (this.ws = new WebSocket(wsUrl, 'pgw.v1'));
    ws.binaryType = 'arraybuffer';
    this.serverError = null;
    this.limits = await new Promise((ok, bad) => {
      ws.onopen = () => ws.send(JSON.stringify({ token }));
      ws.onerror = () => {};
      ws.onclose = (e) => bad(e.code === 1008
        ? new ClientError('auth', 'Your session has ended. Please start again.')
        : new ClientError('network', 'The connection to the server could not be opened. Check your connection and try again.'));
      ws.onmessage = (ev) => {
        if (typeof ev.data !== 'string') return;
        let m = null;
        try { m = JSON.parse(ev.data); } catch (e) { /* not ours */ }
        if (m && m.ok) ok(m.limits || {});
        else if (m && m.error) bad(new ClientError(m.error === 'unauthorized' ? 'auth' : 'limit', m.message || 'The server refused the session.'));
      };
    });
    const fail = (err) => { for (const w of this.waiters.values()) w.bad(err); this.waiters.clear(); };
    ws.onclose = () => fail(this.serverError || new ClientError('network', 'The connection to the server was lost. Send your message again.'));
    ws.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        // a text frame after the handshake: a limit was hit; the server closes next
        let m = null;
        try { m = JSON.parse(ev.data); } catch (e) { /* ignore */ }
        if (m && m.error) { this.serverError = new ClientError('limit', m.message || 'A usage limit was reached.'); this.serverError.limit = m.error; fail(this.serverError); }
        return;
      }
      const u8 = new Uint8Array(ev.data);
      let msg;
      try { msg = decode(u8); } catch (e) { fail(new ClientError('network', 'The server sent a reply this page cannot read. It was not used.')); return; }
      const w = this.waiters.get(msg.id);
      if (w) { this.waiters.delete(msg.id); w.ok({ msg, bytes: u8.length }); }
    };
    this.stats.t.ws_connect_ms = now() - t;
    return this.limits;
  }

  connected() { return !!this.ws && this.ws.readyState === 1; }

  stop() {
    this.stopFlag = true;
    for (const w of this.waiters.values()) w.bad(new ClientError('stopped', 'Stopped.'));
    this.waiters.clear();
  }

  // One pass over `ids` (new rows of the conversation). With `wantLogits`, ends with the LM head and returns
  // the greedy token; the logits stay in the module for sampling.
  async pass(ids, wantLogits) {
    const { ex, mem, meta } = this;
    if (this.stopFlag) throw new ClientError('stopped', 'Stopped.');
    this.ensureMasks(ids.length);
    const idPtr = ex.pgw_alloc(ids.length * 4);
    new Uint32Array(mem.buffer, idPtr, ids.length).set(ids);
    let rc = ex.pgw_pass_begin(idPtr, ids.length);
    ex.pgw_free(idPtr, ids.length * 4);
    if (rc === -5) throw integrityError();
    if (rc !== 0) throw new ClientError('internal', 'The page could not start this step (code ' + rc + ').');
    const P = { rows: ids.length, trips: 0, prep_ms: 0, finish_ms: 0, net_ms: 0, up: 0, down: 0, provider_ms: 0, head_ms: 0 };
    const t0 = now();
    try {
      for (;;) {
        let t = now();
        const li = ex.pgw_trip_prepare();
        if (li < 0) throw new ClientError('internal', 'The page could not prepare this step (code ' + li + ').');
        if (li >= this.nl) break;
        const xhat = new Uint8Array(mem.buffer, ex.pgw_out_ptr(), ex.pgw_out_len());
        const id = 'w' + (this.seq++);
        const req = encodeRequest(id, meta.fingerprint, meta.ring, meta.linears[li].id, ids.length, xhat);
        P.prep_ms += now() - t;
        t = now();
        if (!this.connected()) throw this.serverError || new ClientError('network', 'The connection to the server was lost. Send your message again.');
        const waiting = new Promise((ok, bad) => { this.waiters.set(id, { ok, bad }); });
        this.ws.send(req);
        // while the request travels: one unit of mask work, so the pool is refilled as fast as it is used
        if (ids.length === 1) this.maskUnit(1);
        const reply = await waiting;
        P.net_ms += now() - t;
        t = now();
        const msg = reply.msg;
        if (msg.type !== 'compute_result' || !msg.items || !msg.items[0] || !(msg.items[0].y_hat instanceof Uint8Array)) {
          throw new ClientError('server', 'The server could not process this step' + (msg.message ? ': ' + msg.message : '.'));
        }
        const y = msg.items[0].y_hat;
        if (msg.timing && msg.timing.compute_ms) P.provider_ms += msg.timing.compute_ms + (msg.timing.queue_ms || 0);
        const yPtr = ex.pgw_alloc(y.length);
        new Uint8Array(mem.buffer, yPtr, y.length).set(y);
        // both checks run inside; the reply is used only if they pass
        rc = ex.pgw_trip_finish(yPtr, y.length);
        ex.pgw_free(yPtr, y.length);
        if (rc !== 0) throw integrityError();
        P.finish_ms += now() - t;
        P.trips++; P.up += req.length; P.down += reply.bytes;
        if (this.stopFlag) throw new ClientError('stopped', 'Stopped.');
      }
    } catch (e) {
      ex.pgw_pass_abort(); // consumed mask rows stay consumed; the cache position is unchanged
      throw e;
    }
    let tok = -1;
    if (wantLogits) {
      const t = now();
      tok = ex.pgw_head();
      if (tok < 0) throw new ClientError('internal', 'The page could not compute the next token (code ' + tok + ').');
      P.head_ms = now() - t;
    } else if (ex.pgw_pass_end() !== 0) {
      throw new ClientError('internal', 'The page could not finish this step.');
    }
    P.total_ms = now() - t0;
    this.stats.passes.push(P);
    return tok;
  }

  logits() {
    return new Float32Array(this.mem.buffer, this.ex.pgw_logits_ptr(), this.meta.arch.vocab).slice();
  }

  // Choose the next token: greedy when temperature is 0, otherwise sampled inside the module with 64 random
  // bits from the browser CSPRNG.
  choose(greedyTok, o) {
    if (!(o.temperature > 0)) return greedyTok;
    const r = crypto.getRandomValues(new Uint32Array(2));
    return this.ex.pgw_sample(o.temperature, o.top_p, o.top_k, r[0], r[1]);
  }

  promptRows(user) {
    const first = this.ex.pgw_position() === 0 && this.pending.length === 0;
    return this.pending.length + this.tok.encode(turnText(user, first, this.system)).length;
  }

  newConversation() {
    this.ex.pgw_reset_conversation();
    this.pending = [];
  }

  // One user turn on the kept key/value cache: only the new rows are sent.
  async chat(user, o, onToken) {
    const { ex } = this;
    const lim = o.limits || {};
    const pos = ex.pgw_position();
    const first = pos === 0 && this.pending.length === 0;
    const newIds = this.tok.encode(turnText(user, first, this.system));
    const maxPrompt = lim.max_prompt_tokens || 256;
    if (newIds.length > maxPrompt) {
      throw new ClientError('prompt_too_long', `This message is too long for the preview: ${newIds.length} tokens, the limit is ${maxPrompt}. Please shorten it.`);
    }
    const feed = this.pending.concat(newIds);
    if (pos + feed.length + 1 > this.maxPos) {
      throw new ClientError('context_full', 'This conversation has reached the length the preview supports. Start a new chat to continue.');
    }
    const budget = Math.max(1, Math.min(o.max_tokens || lim.max_new_tokens || 200, this.maxPos - pos - feed.length));
    const eos = this.eos;
    const out = [];
    const before = this.pending;
    const chunk = Math.max(1, Math.min(o.chunk || this.chunk, this.maskCap));
    let committed = 0, finish = 'length', firstLogits = null;
    this.stopFlag = false;
    this.busy = true;
    const t0 = now();
    let tFirst = 0;
    const mark = this.stats.passes.length;
    try {
      let g = -1;
      while (committed < feed.length) {
        const ids = feed.slice(committed, committed + chunk);
        g = await this.pass(ids, committed + ids.length === feed.length);
        committed += ids.length;
      }
      for (;;) {
        if (o.keep_first_logits && !firstLogits) firstLogits = this.logits();
        const tk = this.choose(g, o);
        out.push(tk);
        if (out.length === 1) tFirst = now();
        if (onToken) onToken({ text: this.tok.decode(out), tokens: out.length, elapsed_ms: now() - tFirst, ttft_ms: tFirst - t0 });
        if (eos.has(tk)) { finish = 'stop'; break; }
        if (out.length >= budget) break;
        g = await this.pass([tk], true);
      }
    } catch (e) {
      if (e.code !== 'stopped') throw e;
      finish = 'cancelled';
    } finally {
      // what the next turn must feed first: the last token (not in the cache yet) and the end-of-turn mark
      if (out.length) {
        const last = out[out.length - 1];
        this.pending = last === this.imEnd ? [last] : [last, this.imEnd];
      } else if (committed > 0) {
        this.pending = feed.slice(committed).concat([this.imEnd]);
      } else {
        this.pending = before; // nothing of this turn reached the cache: the turn is dropped
      }
      this.busy = false;
      this.stopFlag = false;
      this.stats.wasm_memory_bytes = this.mem.buffer.byteLength;
    }
    const passes = this.stats.passes.slice(mark);
    const dec = passes.filter((p) => p.rows === 1 && p.head_ms > 0);
    const sum = (k) => dec.reduce((x, p) => x + p[k], 0);
    return {
      prompt_ids: newIds, feed_rows: feed.length, tokens: out, text: this.tok.decode(out), finish,
      first_logits: firstLogits, ttft_ms: tFirst ? tFirst - t0 : null, total_ms: now() - t0,
      decode: dec.length ? {
        tokens: dec.length, tok_per_s: dec.length / (sum('total_ms') / 1e3), trips_per_token: sum('trips') / dec.length,
        wait_ms_per_trip: sum('net_ms') / sum('trips'), up_bytes_per_token: sum('up') / dec.length,
        down_bytes_per_token: sum('down') / dec.length,
      } : null,
    };
  }
}

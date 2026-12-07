// The PGW client of the page. Runs inside a Web Worker (worker.js). This file only moves bytes; all client
// arithmetic (plaintext float ops, quantization, masking, both checks, unmasking, LM head, sampling) runs in
// pgw_web_core.wasm.
// What leaves the page: masked activations x_hat = xq + r (mod 2^32) with public framing (linear id, row
// count, model fingerprint, ring name), and the session token. Nothing else: no seed, no mask, no token id,
// no text.
import { Tokenizer } from './tokenizer.js';
import { PieceStore, BlobReader, storageAvailable } from './store.js';

const now = () => performance.now();
const CACHE_NAME = 'pgw-model-files-v1';
const IM_END = '<|im_end|>';
const STREAM_ABOVE = 1.5e9;   // model files larger than this never sit in WebAssembly memory (32-bit: 4 GB in all)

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
export function encodeRequest(id, fp, ring, linear, rows, xhat) {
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
    this.rows = 1;         // rows per decode pass (fixed for the session)
    this.hist = [];        // the conversation's token ids that are in the key/value cache (for prompt lookup)
    this.owed = 0;         // dummy passes still due (see chat)
    this.draining = false;
  }

  // ---- model files: every piece is checked against the manifest before it is used or cached ----

  async getPiece(backend, base, piece, onBytes) {
    const url = base + piece.file;
    if (backend) {
      const buf = await backend.get(piece, url).catch(() => null);
      if (buf) {
        if (buf.length === piece.bytes && (await sha256Hex(buf)) === piece.sha256) {
          this.stats.cached_bytes += buf.length;
          onBytes(buf.length);
          return buf;
        }
        await backend.drop(piece, url).catch(() => {}); // a damaged stored piece: drop it and download again
      }
    }
    let res = null;
    for (let attempt = 0; attempt < 3 && !(res && res.ok); attempt++) {
      if (attempt) await new Promise((r) => setTimeout(r, 1500 * attempt));
      res = await fetch(url, { cache: 'no-store' }).catch(() => null);
    }
    if (!res || !res.ok) {
      throw new ClientError('download', `A model file could not be downloaded${res ? ' (HTTP ' + res.status + ')' : ''}. Reload to continue; what is already here is kept.`);
    }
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
    if (backend) await backend.put(piece, url, buf);   // only verified bytes are stored
    return buf;
  }

  async load({ config, assetsBase, wasmUrl, maxPos, torchVec, stream, workers, localWorkers, local, rows, draft, onProgress, mode, base, token, onMasks, ondemand, ahead, warm }) {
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
      Number(ring[2]), Number(ring[3] || 0), 7, torchVec || 8, seedPtr);
    ex.pgw_free(seedPtr, 32);
    this.eos = new Set(a.eos);
    this.system = (meta.chat && meta.chat.system) || '';

    // Two ways to hold the model files, same checks, same results:
    //  - in memory: everything in WebAssembly memory, pieces kept in the Cache API (small models);
    //  - streaming: pieces in the origin-private file system, never whole in memory; embedding rows are read
    //    when needed, check values are computed one linear at a time, masks are made by background workers.
    this.stream = stream === undefined || stream === null ? meta.total_bytes > STREAM_ABOVE : !!stream;
    if (this.stream && !storageAvailable()) {
      if (meta.total_bytes > STREAM_ABOVE) throw new ClientError('storage', 'This browser cannot store a model of this size. Please choose the smaller model.');
      this.stream = false;
    }
    S.mode = this.stream ? 'streaming' : 'memory';
    const B = meta.blobs;
    const L = a.layers, ix = meta.index;
    // The LM head. Tied to the embeddings: the module derives it from the embedding table. A head of its own
    // (the manifest then lists a 'head' blob: the int8 head and, in the index, its scales): it is loaded, never
    // derived; deriving it from the embeddings of such a model would give wrong tokens.
    const ownHead = !!B.head;
    if ((a.tied_head === false) !== ownHead || (ownHead && (B.head.bytes !== a.vocab * a.hidden || !ix.head_scale || ix.head_scale[1] !== a.vocab))) {
      throw new ClientError('config', 'The model manifest is inconsistent. Nothing was run.');
    }
    // "No model download": no weights, no embedding table, no head in this page (see loadThin).
    this.mode = mode === 'thin' ? 'thin' : 'full';
    if (this.mode === 'thin') {
      this.stream = false;
      S.mode = 'thin';
      await this.loadThin({ config, assetsBase, wasmUrl, base, token, progress, onMasks, t0, ondemand, ahead, warm });
      return;
    }
    // Rows per decode pass (public, fixed for the session): the pending token plus rows - 1 drafted tokens.
    // The drafts come from prompt lookup and, when the manifest lists one and the embeddings are in this
    // module, the model's draft head: one more public file, checked like every other.
    this.rows = Math.max(1, Math.min(Math.floor(rows || 1), 4));
    const headPieces = meta.draft && meta.draft.format === 'pgw-web-draft-head/1' && Array.isArray(meta.draft.pieces) ? meta.draft.pieces : [];
    const wantHead = this.rows > 1 && headPieces.length > 0 && !this.stream && draft !== 'lookup' && draft !== 'none';
    this.draftMode = this.rows > 1 && draft !== 'none' ? 1 : 0;      // bit 0: prompt lookup, bit 1: draft head
    const total = meta.total_bytes + (wantHead ? meta.draft.bytes : 0);
    let done = 0;
    const tick = (n) => { done += n; progress({ phase: 'files', done, total, network: S.download_bytes }); };
    const jobs = [];
    for (const k of ['tokenizer', 'small', 'embed', 'weights'].concat(ownHead ? ['head'] : [])) {
      let off = 0;
      for (const piece of B[k].pieces) { jobs.push({ k, off, piece }); off += piece.bytes; }
      if (off !== B[k].bytes) throw new ClientError('config', 'The model manifest is inconsistent. Nothing was run.');
    }
    if (wantHead) {
      let off = 0;
      for (const piece of headPieces) { jobs.push({ k: 'draft', off, piece }); off += piece.bytes; }
      if (off !== meta.draft.bytes) throw new ClientError('config', 'The model manifest is inconsistent. Nothing was run.');
    }
    if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
    const dest = { tokenizer: { js: new Uint8Array(B.tokenizer.bytes) } };
    if (wantHead) dest.draft = { js: new Uint8Array(meta.draft.bytes) };
    const known = jobs.map((j) => j.piece.file).concat(headPieces.map((x) => x.file));   // files of this model version
    let backend = null, store = null;
    if (this.stream) {
      store = await PieceStore.open(meta.fingerprint);
      backend = {
        get: async (piece) => { const f = await store.blob(piece); return f ? new Uint8Array(await f.arrayBuffer()) : null; },
        drop: (piece) => store.remove(piece.file),
        put: async (piece, url, buf) => {
          try { await store.put(piece, buf); } catch (e) {
            throw new ClientError('storage', `This browser does not have enough free storage for this model (${(total / 1e9).toFixed(1)} GB are needed). Free some disk space, or choose the smaller model.`);
          }
        },
      };
      dest.small = { js: new Uint8Array(B.small.bytes) };
    } else {
      let cache = null;
      try { cache = await caches.open(CACHE_NAME); } catch (e) { S.no_cache = true; }
      if (cache) {
        backend = {
          get: async (piece, url) => { const hit = await cache.match(url); return hit ? new Uint8Array(await hit.arrayBuffer()) : null; },
          drop: (piece, url) => cache.delete(url),
          // a full disk just means the next visit downloads again
          put: (piece, url, buf) => cache.put(url, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } }))
            .catch(() => { S.cache_write_failed = true; }),
        };
        // drop pieces of older versions of this model
        const keep = new Set(known.map((f) => new URL(assetsBase + f, self.location.href).href));
        cache.keys().then((ks) => ks.forEach((rq) => { if (rq.url.startsWith(new URL(assetsBase, self.location.href).href) && !keep.has(rq.url)) cache.delete(rq); })).catch(() => {});
      }
      for (const k of ['small', 'embed', 'weights']) dest[k] = { ptr: ex.pgw_alloc(B[k].bytes) };
      if (ownHead) dest.head = { js: new Uint8Array(B.head.bytes) };
    }
    // 4 pieces at a time; each is verified before it is stored or used
    let next = 0, failed = false;
    const lane = async () => {
      while (next < jobs.length && !failed) {
        const j = jobs[next++];
        const buf = await this.getPiece(backend, assetsBase, j.piece, tick).catch((e) => { failed = true; throw e; });
        const d = dest[j.k];
        if (!d) continue;                           // streaming: weights and embeddings stay in storage
        if (d.js) d.js.set(buf, j.off);
        else new Uint8Array(mem.buffer, d.ptr + j.off, buf.length).set(buf);
      }
    };
    await Promise.all([lane(), lane(), lane(), lane()]);
    S.t.files_ms = now() - t0;
    if (store) store.prune(new Set(known)).catch(() => {});

    let t = now();
    progress({ phase: 'prepare', done: 0, total: 1 });
    this.tok = new Tokenizer(JSON.parse(new TextDecoder().decode(dest.tokenizer.js)));
    this.imEnd = this.tok.encode(IM_END)[0];
    const offs = [ix.final_norm[0]];
    for (let i = 0; i < L; i++) offs.push(ix['in_norm.' + i][0]);
    for (let i = 0; i < L; i++) offs.push(ix['post_norm.' + i][0]);
    offs.push(ix.rope_cos[0], ix.rope_sin[0]);
    const offPtr = ex.pgw_alloc(offs.length * 4);
    new Uint32Array(mem.buffer, offPtr, offs.length).set(offs);
    if (this.stream) {
      dest.small.ptr = ex.pgw_alloc(B.small.bytes);
      new Uint8Array(mem.buffer, dest.small.ptr, B.small.bytes).set(dest.small.js);
    }
    ex.pgw_set_small(dest.small.ptr, B.small.bytes / 4, offPtr, offs.length);
    ex.pgw_free(offPtr, offs.length * 4);
    this.nl = meta.linears.length;
    // Linears the page computes itself (bit k: kind k of 0 qkv, 1 o, 2 gate_up, 3 down). 11: the provider only
    // computes gate_up, one round trip per layer; the results are the same bits. The weights of the local linears
    // are in this module (in memory) or in the page's local-linear workers (streaming).
    this.local = (local === undefined || local === null ? 11 : local) & 11;
    if (ex.pgw_set_local(this.local) !== 0) throw new ClientError('internal', 'The page could not be configured.');
    const remote = (li) => ((this.local >> (li % 4)) & 1) === 0;
    this.trips = meta.linears.filter((l, li) => remote(li)).length;            // round trips per pass
    const slotBytes = meta.linears.reduce((x, l, li) => x + (remote(li) ? 4 * (l.m + l.n) : 0), 0);   // one mask row of every remote linear
    this.chunk = 48;                                                           // rows per prompt pass
    this.maskCap = slotBytes * 96 <= (256 << 20) ? 96 : 64;                    // unused mask rows kept (bounds memory)
    this.chunk = Math.min(this.chunk, this.maskCap >> 1);
    ex.pgw_set_mask_capacity(this.maskCap);
    for (const l of meta.linears) {
      ex.pgw_add_linear(l.m, l.n, l.w_off, ix['scale.' + l.id][0], l.bias ? ix['bias.' + l.id][0] : -1, l.wnorm);
    }
    const copyParts = (parts, ptr) => { let at = 0; for (const p of parts) { new Uint8Array(mem.buffer, ptr + at, p.length).set(p); at += p.length; } };
    // a head of its own: int8 rows from `read(offset, bytes)` (parts), then its scales from the small blob
    const loadHead = async (read) => {
      const rowsPer = Math.max(1, Math.floor((8 << 20) / a.hidden));
      const tmp = ex.pgw_alloc(rowsPer * a.hidden);
      ex.pgw_head_begin();
      for (let row0 = 0; row0 < a.vocab; row0 += rowsPer) {
        const cnt = Math.min(rowsPer, a.vocab - row0);
        copyParts(await read(row0 * a.hidden, cnt * a.hidden), tmp);
        if (ex.pgw_head_rows_i8(row0, tmp, cnt * a.hidden) !== 0) throw new ClientError('internal', 'The page could not prepare the model.');
      }
      ex.pgw_free(tmp, rowsPer * a.hidden);
      if (ex.pgw_head_scale(ix.head_scale[0]) !== 0 || ex.pgw_head_end() !== 0) throw new ClientError('internal', 'The page could not prepare the model.');
    };
    if (!this.stream) {
      ex.pgw_set_embed(dest.embed.ptr, B.embed.bytes / 2);
      // Public int8 weights. Used for (1) the check values u^T W8 and (2) W8 r of the single-use masks.
      ex.pgw_set_weights(dest.weights.ptr, B.weights.bytes);
      if (ownHead) {
        await loadHead(async (off, len) => [dest.head.js.subarray(off, off + len)]);
        dest.head = null;
      } else {
        ex.pgw_derive_head();
      }
      S.t.derive_head_ms = now() - t;
      t = now();
      for (let li = 0; li < this.nl; li++) {
        ex.pgw_make_checks(li);
        if (li % 8 === 7) { progress({ phase: 'prepare', done: li + 1, total: this.nl }); await new Promise((r) => setTimeout(r)); }
      }
    } else {
      // masks first: the background workers start while this worker builds the head and the check values
      this.startMaskWorkers(workers, wasmUrl, remote);
      const localsReady = this.startLocalWorkers(localWorkers, wasmUrl, remote);
      // the int8 LM head, from the embedding rows read in chunks
      this.embReader = new BlobReader(store, B.embed);
      this.rowBytes = a.hidden * 2;
      if (ownHead) {
        const hReader = new BlobReader(store, B.head);
        await loadHead((off, len) => hReader.read(off, len));
      } else {
        const rowsPer = Math.max(1, Math.floor((8 << 20) / this.rowBytes));
        const tmp = ex.pgw_alloc(rowsPer * this.rowBytes);
        ex.pgw_head_begin();
        for (let row0 = 0; row0 < a.vocab; row0 += rowsPer) {
          const cnt = Math.min(rowsPer, a.vocab - row0);
          copyParts(await this.embReader.read(row0 * this.rowBytes, cnt * this.rowBytes), tmp);
          if (ex.pgw_head_rows(row0, tmp, cnt * a.hidden) !== 0) throw new ClientError('internal', 'The page could not prepare the model.');
        }
        ex.pgw_free(tmp, rowsPer * this.rowBytes);
        if (ex.pgw_head_end() !== 0) throw new ClientError('internal', 'The page could not prepare the model.');
      }
      S.t.derive_head_ms = now() - t;
      t = now();
      // the check values u^T W8: every linear's weights pass through once and are not kept
      const wReader = new BlobReader(store, B.weights);
      const wmax = Math.max(...meta.linears.map((l) => l.m * l.n));
      const wtmp = ex.pgw_alloc(wmax);
      for (let li = 0; li < this.nl; li++) {
        const l = meta.linears[li];
        if (!remote(li)) continue;                 // a local linear has no reply to check
        copyParts(await wReader.read(l.w_off, l.m * l.n), wtmp);
        if (ex.pgw_make_checks_with(li, wtmp, l.m * l.n) !== 0) throw new ClientError('internal', 'The page could not prepare the checks.');
        progress({ phase: 'prepare', done: li + 1, total: this.nl });
      }
      ex.pgw_free(wtmp, wmax);
      await localsReady;
    }
    if (wantHead) {
      // the draft head only proposes tokens (drafts are kept only when the model itself confirms them)
      const ptr = ex.pgw_alloc(dest.draft.js.length);
      new Uint8Array(mem.buffer, ptr, dest.draft.js.length).set(dest.draft.js);
      if (ex.pgw_draft_load(ptr, dest.draft.js.length) === 0) this.draftMode |= 2;
      ex.pgw_free(ptr, dest.draft.js.length);
    }
    S.rows = this.rows;
    S.draft = this.rows === 1 ? 'off' : (this.draftMode & 2) ? 'head+lookup' : (this.draftMode & 1) ? 'lookup' : 'none';
    S.t.check_values_ms = now() - t;
    S.t.load_ms = now() - t0;
    S.wasm_memory_bytes = mem.buffer.byteLength;
    S.total_bytes = total;
  }

  // ---- "no model download" (MODES.md) ----
  //
  // The page fetches the tokenizer, the small tables, the head's public row scales and the hint files, and
  // nothing else of the model. The provider computes all four linears of every layer and the LM head (the
  // masked linear `<layers>.lm_head`). What the page would otherwise derive from the weights comes from the
  // remote weight source (ndm.js, NDM.md): the single-use masks (r, W8 r), the check values (u, u^T W8) and
  // the embedding rows, each verified inside the source before it is handed over. The online path is the one
  // of the full mode: the same masking, the same two checks on every reply before it is used.

  //
  // On demand (`ondemand`, research note section 12; UNREVIEWED like the mode itself): the page is ready as
  // soon as the tokenizer and the small tables are here. Nothing that is derived from the model's weights is
  // fetched before the visitor sends a message. Then, and only as far as that message needs it: each matrix's
  // part of the public hint files (an HTTP Range request, checked against the manifest's SHA-256 for that
  // matrix before use; kept in the Cache API when the browser has one, never required), the session's check
  // values, and mask groups that carry the rows the turn needs (not a fixed 50 of every matrix). Mask rows are
  // uploaded with short bodies. Every check of the mode is unchanged and runs before use.

  async loadThin({ config, assetsBase, wasmUrl, base, token, progress, onMasks, t0, ondemand, ahead, warm }) {
    const S = this.stats, meta = this.meta, ex = this.ex, mem = this.mem;
    const a = meta.arch, B = meta.blobs, ix = meta.index, L = a.layers;
    const unavailable = () => new ClientError('config', 'The mode without a model download is not available on this server. Start again and choose the full download.');
    const double = config.ndm_test_double === true;        // development server only (tools/devserver.js --rws-double)
    const m = meta.modes && meta.modes.thin;
    const need = ['pgw_import_checks', 'pgw_head_remote', 'pgw_head_prepare', 'pgw_head_finish', 'pgw_set_lin_source'];
    if (!m || !meta.head || !(config.ndm === true || double) || need.some((f) => typeof ex[f] !== 'function')) throw unavailable();
    const hints = meta.hints || {};
    if (!double && m.hints.some((h) => !hints[h])) throw unavailable();
    const lean = !!ondemand && !double && !!(meta.ndm && meta.ndm.matrices);
    const hintBytes = lean ? 0 : m.hints.reduce((x, h) => x + (hints[h] ? hints[h].bytes : 0), 0);
    const total = m.blobs.reduce((x, k) => x + B[k].bytes, 0) + hintBytes;
    let done = 0;
    const tick = (n) => { done += n; progress({ phase: 'files', done, total, network: S.download_bytes }); };
    let cache = null;
    try { cache = await caches.open(CACHE_NAME); } catch (e) { S.no_cache = true; }
    const backend = cache ? {
      get: async (piece, url) => { const hit = await cache.match(url); return hit ? new Uint8Array(await hit.arrayBuffer()) : null; },
      drop: (piece, url) => cache.delete(url),
      put: (piece, url, buf) => cache.put(url, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } }))
        .catch(() => { S.cache_write_failed = true; }),
    } : null;
    const blob = async (b) => {
      const out = new Uint8Array(b.bytes);
      let off = 0;
      for (const piece of b.pieces) { out.set(await this.getPiece(backend, assetsBase, piece, tick), off); off += piece.bytes; }
      if (off !== b.bytes) throw new ClientError('config', 'The model manifest is inconsistent. Nothing was run.');
      return out;
    };
    const got = {};
    await Promise.all(m.blobs.map(async (k) => { got[k] = await blob(B[k]); }));
    this.tok = new Tokenizer(JSON.parse(new TextDecoder().decode(got.tokenizer)));
    this.imEnd = this.tok.encode(IM_END)[0];
    // the small tables, with the head's row scales after them when they are a file of their own
    const own = meta.head.scale === 'head_scale';
    const scales = own ? got.head_scale : null;
    if ((own && (!scales || scales.length !== a.vocab * 4)) || (!own && (!ix.head_scale || ix.head_scale[1] !== a.vocab))) {
      throw new ClientError('config', 'The model manifest is inconsistent. Nothing was run.');
    }
    const smallBytes = B.small.bytes + (own ? scales.length : 0);
    const sp = ex.pgw_alloc(smallBytes);
    new Uint8Array(mem.buffer, sp, B.small.bytes).set(got.small);
    if (own) new Uint8Array(mem.buffer, sp + B.small.bytes, scales.length).set(scales);
    const offs = [ix.final_norm[0]];
    for (let i = 0; i < L; i++) offs.push(ix['in_norm.' + i][0]);
    for (let i = 0; i < L; i++) offs.push(ix['post_norm.' + i][0]);
    offs.push(ix.rope_cos[0], ix.rope_sin[0]);
    const offPtr = ex.pgw_alloc(offs.length * 4);
    new Uint32Array(mem.buffer, offPtr, offs.length).set(offs);
    ex.pgw_set_small(sp, smallBytes / 4, offPtr, offs.length);
    ex.pgw_free(offPtr, offs.length * 4);
    const nl = (this.nl = meta.linears.length);
    this.local = 0;
    this.rows = 1;                       // one row per decode pass in this mode
    this.draftMode = 0;
    this.trips = nl + 1;                 // every linear and the head
    this.group = (meta.ndm && meta.ndm.group_rows) || 50;     // rows one mask group carries (NDM.md)
    this.maskCap = 2 * this.group;       // room for a new group while one is in use
    this.chunk = Math.min(48, this.group);
    if (ex.pgw_set_local(0) !== 0) throw new ClientError('internal', 'The page could not be configured.');
    ex.pgw_set_mask_capacity(this.maskCap);
    for (const l of meta.linears) {
      ex.pgw_add_linear(l.m, l.n, l.w_off, ix['scale.' + l.id][0], l.bias ? ix['bias.' + l.id][0] : -1, l.wnorm);
    }
    for (let li = 0; li < nl; li++) if (ex.pgw_set_lin_source(li, 1) !== 0) throw new ClientError('internal', 'The page could not be configured.');
    if (ex.pgw_head_remote(own ? B.small.bytes / 4 : ix.head_scale[0], meta.head.wnorm) !== 0) throw new ClientError('internal', 'The page could not be configured.');
    S.t.files_ms = now() - t0;

    // the remote weight source
    let t = now();
    progress({ phase: 'source', done: 0, total: 1 });
    let mod;
    try { mod = await import('./ndm.js'); } catch (e) { throw unavailable(); }
    const hintCache = new Map();
    const ctx = {
      meta, base, token, wasmUrl,
      hint: (name) => {
        if (!hints[name]) return Promise.reject(new ClientError('config', 'The model manifest lists no hint file "' + name + '".'));
        if (!hintCache.has(name)) hintCache.set(name, blob(hints[name]));
        return hintCache.get(name);
      },
    };
    if (lean) {
      // hints on demand: one matrix's part of its hint file, verified before it is handed to the source
      S.hint_bytes = 0; S.hint_cached_bytes = 0; S.hint_parts = 0;
      const lanes = { free: 4, waiting: [] };
      ctx.part = (mid, e) => this.hintPart(hints, assetsBase, backend, lanes, mid, e);
      ctx.short = true;
    }
    try { this.source = await mod.open(ctx); } catch (e) { throw this.sourceError(e, 'open'); }
    S.source = mod.kind || 'ndm';
    S.t.source_open_ms = now() - t;
    this.onMasks = onMasks || (() => {});
    this.maskWaiters = [];
    this.mrows = { fetched: 0, head_fetched: 0, used: 0, head_used: 0, groups: 0, wait_ms: 0, fetch_ms: 0, dropped: 0, errors: 0 };
    this.ondemand = lean && typeof this.source.masksFor === 'function';
    S.rows = 1;
    S.draft = 'off';
    S.total_bytes = total;
    if (this.ondemand) {
      // ready now: check values and masks are asked for when the first message needs them
      this.ahead = Math.max(0, Math.min(ahead === undefined || ahead === null ? 8 : Math.floor(ahead), this.group));
      this.turn = null;
      this.nowNeed = null;
      this.checksP = null;
      S.ondemand = true;
      S.t.check_values_ms = 0;
      S.t.load_ms = now() - t0;
      S.wasm_memory_bytes = mem.buffer.byteLength;
      if (warm) this.ensureChecks().catch(() => {});     // optional: start while the visitor types
      return;
    }
    // masks first (they take the longest), then the check values; nothing can be sent before both are here
    this.fillMasks();
    if (this.source.prepare) Promise.resolve().then(() => this.source.prepare({ embed: this.group })).catch(() => {});
    t = now();
    progress({ phase: 'checks', done: 0, total: 1 });
    await this.importChecks();
    S.t.check_values_ms = now() - t;
    S.t.load_ms = now() - t0;
    S.wasm_memory_bytes = mem.buffer.byteLength;
    S.hint_bytes = hintBytes;
  }

  // The session's check values (u, u^T W8) of every linear and the head, from the source, into the module.
  async importChecks() {
    const { ex, meta, nl } = this;
    const a = meta.arch;
    const all = Array.from({ length: nl + 1 }, (_, i) => i);
    let cv;
    try { cv = await this.source.checks(all); } catch (e) { throw this.sourceError(e, 'checks'); }
    const K = (meta.ndm && meta.ndm.checks) || 7;
    if (K !== 7) throw new ClientError('config', 'This page and the model files are of different versions. Reload to try again.');
    for (let li = 0; li <= nl; li++) {
      const l = li < nl ? meta.linears[li] : { m: a.vocab, n: a.hidden };
      const c = cv[li];
      if (!c || c.u.length !== K * l.m || c.uw.length !== K * l.n) throw new ClientError('internal', 'The page could not prepare the checks.');
      const up = this.putU32(c.u), wp = this.putU32(c.uw);
      const rc = ex.pgw_import_checks(li, up.ptr, wp.ptr);
      up.wipe(); wp.wipe();
      c.u.fill(0); c.uw.fill(0);
      if (rc !== 0) throw new ClientError('internal', 'The page could not prepare the checks.');
    }
  }

  // On demand: the check values, once, when the first message needs them. A failed attempt may be repeated
  // (an integrity failure may not: the source refuses everything after it).
  ensureChecks() {
    if (!this.checksP) {
      const t = now();
      this.checksP = this.importChecks().then(() => { this.stats.t.check_values_ms = now() - t; this.stats.wasm_memory_bytes = this.mem.buffer.byteLength; },
        (e) => { this.checksP = null; throw e; });
    }
    return this.checksP;
  }

  // On demand: bytes [e.off, e.off + e.bytes) of hint file `e.hint` (the part of matrix `mid`), by HTTP Range
  // requests on the file's pieces, at most 4 at a time. Returned only if its SHA-256 is the manifest's value for
  // this matrix (the source's module checks the same pin again before it keeps the bytes). A verified part is
  // kept in the Cache API when there is one; a stored part is verified again when it is read.
  async hintPart(hints, assetsBase, backend, lanes, mid, e) {
    const S = this.stats;
    const file = hints[e && e.hint];
    if (!file || !Array.isArray(file.pieces) || !(e.bytes > 0) || !/^[0-9a-f]{64}$/.test(e.sha256)) {
      throw new ClientError('config', 'The model manifest lists no hint for "' + mid + '".');
    }
    const key = { file: 'ndm-part-' + e.sha256, bytes: e.bytes, sha256: e.sha256 };
    const url = assetsBase + key.file;                       // a name for the browser's store only: never fetched
    if (backend) {
      const buf = await backend.get(key, url).catch(() => null);
      if (buf) {
        if (buf.length === e.bytes && (await sha256Hex(buf)) === e.sha256) { S.cached_bytes += buf.length; S.hint_cached_bytes += buf.length; return buf; }
        await backend.drop(key, url).catch(() => {});
      }
    }
    if (lanes.free > 0) lanes.free--; else await new Promise((r) => lanes.waiting.push(r));
    try {
      const out = new Uint8Array(e.bytes);
      let pieceOff = 0;
      for (const piece of file.pieces) {
        const a = Math.max(e.off, pieceOff), b = Math.min(e.off + e.bytes, pieceOff + piece.bytes);
        if (a < b) {
          let res = null;
          for (let attempt = 0; attempt < 3 && !(res && res.ok); attempt++) {
            if (attempt) await new Promise((r) => setTimeout(r, 1500 * attempt));
            res = await fetch(assetsBase + piece.file, { cache: 'no-store', headers: { Range: `bytes=${a - pieceOff}-${b - pieceOff - 1}` } }).catch(() => null);
          }
          if (!res || !res.ok) throw new ClientError('download', `A hint file could not be fetched${res ? ' (HTTP ' + res.status + ')' : ''}. Send your message again.`);
          let got = new Uint8Array(await res.arrayBuffer());
          S.download_bytes += got.length; S.hint_bytes += got.length;
          if (res.status === 200 && got.length === piece.bytes) got = got.subarray(a - pieceOff, b - pieceOff);   // a server without ranges
          if (got.length !== b - a) throw new ClientError('asset_mismatch', 'A hint file has the wrong length. It was discarded and nothing of it was used.');
          out.set(got, a - e.off);
        }
        pieceOff += piece.bytes;
      }
      if ((await sha256Hex(out)) !== e.sha256) {
        throw new ClientError('asset_mismatch', 'A part of a hint file does not match its published SHA-256 checksum. It was discarded and nothing of it was used.');
      }
      S.hint_parts++;
      if (backend) await backend.put(key, url, out);          // only verified bytes are stored
      return out;
    } finally {
      const next = lanes.waiting.shift();
      if (next) next(); else lanes.free++;
    }
  }

  // On demand: what the next group should carry, or null. `nowNeed`: the rows the waiting pass needs (it
  // blocks); `turn`: the rows the running turn may still use (it bounds what is asked for ahead). Blocking: up
  // to the pass's rows plus `ahead`; while a turn generates and fewer than `ahead` rows are left: a whole group
  // (so that its key and check slots are spread over as many rows as possible). Nothing while no turn runs.
  planDemand() {
    const { ex, nl } = this;
    const G = this.group, A = this.ahead;
    let left = Infinity;
    for (let li = 0; li < nl; li++) left = Math.min(left, ex.pgw_masks_left_of(li) >>> 0);
    const headLeft = ex.pgw_masks_left_of(nl) >>> 0;
    const need = this.nowNeed || { rows: 0, head: 0 };
    const T = this.turn || { rows: 0, head: 0 };
    let decTarget = 0, headTarget = 0;
    if (left < need.rows || headLeft < need.head) {
      decTarget = Math.min(G, Math.max(need.rows, Math.min(T.rows, need.rows + A)));
      headTarget = Math.min(G, Math.max(need.head, Math.min(T.head, need.head + A)));
    } else if (left < Math.min(A, T.rows) || headLeft < Math.min(A, T.head)) {
      decTarget = Math.min(G, T.rows);
      headTarget = Math.min(G, T.head);
    } else {
      return null;
    }
    const dec = Math.max(0, decTarget - left), head = Math.max(0, headTarget - headLeft);
    const list = [];
    if (dec > 0) for (let li = 0; li < nl; li++) if ((ex.pgw_mask_room_of(li) >>> 0) >= dec) list.push({ li, rows: dec });
    if (head > 0 && this.maskCap - headLeft - 1 >= head) list.push({ li: nl, rows: head });
    const embed = Math.max(0, Math.min(G, decTarget - this.source.lookupLeft()));
    return list.length || embed ? { list, embed } : null;
  }

  // Copy a Uint32Array into the module; wipe() clears and frees the copy.
  putU32(arr) {
    const { ex, mem } = this;
    const len = arr.length * 4;
    const ptr = ex.pgw_alloc(len);
    new Uint32Array(mem.buffer, ptr, arr.length).set(arr);
    return { ptr, wipe: () => { new Uint8Array(this.mem.buffer, ptr, len).fill(0); ex.pgw_free(ptr, len); } };
  }

  // An error of the remote weight source as the page shows it. 'integrity': a verification inside the source
  // failed. Nothing is used after that: the module is stopped for good, as after a failed reply check.
  sourceError(e, during) {
    if (e instanceof ClientError) return e;
    const code = e && e.code;
    if (code === 'integrity') {
      if (this.ex && this.ex.pgw_poison) this.ex.pgw_poison();
      this.sourceDead = integrityError();
      return this.sourceDead;
    }
    if (code === 'limit') { const err = new ClientError('limit', (e && e.message) || 'A usage limit was reached.'); err.retry_after_s = e.retry_after_s; return err; }
    if (code === 'unavailable') return new ClientError('config', 'The mode without a model download is not available on this server right now.');
    return new ClientError('network', 'The server could not be reached' + (during ? ' (' + during + ')' : '') + '. Check your connection and try again.');
  }

  maskState(extra) {
    const { ex, nl } = this;
    let left = Infinity;
    for (let li = 0; li < nl; li++) left = Math.min(left, ex.pgw_masks_left_of(li) >>> 0);
    const st = { left, head_left: ex.pgw_masks_left_of(nl) >>> 0, fetching: !!this.filling, ...this.mrows, ...extra };
    this.onMasks(st);
    return st;
  }

  // Ask the source for mask groups ahead of use: whenever fewer than one group of rows is left for the layers'
  // linears (they are used in step: one row per token position), and for the head when it runs low (one row
  // per decode pass). One call at a time; a group is one request of `group` rows for every listed linear.
  // A failed request is retried after a pause; an integrity failure ends everything.
  async fillMasks() {
    if (this.filling || !this.source || this.sourceDead || this.closed) return;
    this.filling = true;
    const { ex, nl } = this;
    const G = this.group;
    let pause = 2000;
    try {
      for (;;) {
        if (this.sourceDead || this.closed) break;
        const lins = [];
        let rowsOf = null;              // on demand: rows per entry of `lins`
        let plan = null;
        if (this.ondemand) {
          plan = this.planDemand();
          if (!plan) break;
          rowsOf = plan.list.map((x) => x.rows);
          for (const x of plan.list) lins.push(x.li);
        } else {
          for (let li = 0; li < nl; li++) if ((ex.pgw_masks_left_of(li) >>> 0) < G && (ex.pgw_mask_room_of(li) >>> 0) >= G) lins.push(li);
          const headLeft = ex.pgw_masks_left_of(nl) >>> 0;
          const headRoom = this.maskCap - headLeft - 1 >= G;      // one row may be awaiting its reply
          if (headRoom && (headLeft < 8 || (lins.length && headLeft < G / 2))) lins.push(nl);
          if (!lins.length) break;
        }
        const t = now();
        this.maskState({ requesting: true });
        let got;
        try {
          got = plan ? await this.source.masksFor(plan.list, plan.embed) : await this.source.masks(lins, G);
        } catch (e) {
          const err = this.sourceError(e, 'masks');
          this.mrows.errors++;
          if (this.sourceDead) break;
          this.maskError = err;
          const wait = err.retry_after_s ? err.retry_after_s * 1000 : pause;
          pause = Math.min(pause * 2, 30000);
          this.maskState({ failed: err.message, retry_ms: wait });
          this.wakeMasks();
          await new Promise((r) => setTimeout(r, wait));
          continue;
        }
        pause = 2000;
        this.maskError = null;
        for (let i = 0; i < lins.length; i++) {
          const li = lins[i], g = got[i];
          const l = li < nl ? this.meta.linears[li] : { m: this.meta.arch.vocab, n: this.meta.arch.hidden };
          const n = rowsOf ? rowsOf[i] : G;
          let took = 0;
          if (g && g.r.length === n * l.n && g.wr.length === n * l.m) {
            const rp = this.putU32(g.r), wp = this.putU32(g.wr);
            took = ex.pgw_import_masks(li, n, rp.ptr, wp.ptr);
            rp.wipe(); wp.wipe();
          }
          if (g) { g.r.fill(0); g.wr.fill(0); }                // every copy outside the ring is wiped
          if (took !== n) this.mrows.dropped += n;
          else if (li === nl) this.mrows.head_fetched += n; else if (li === 0) this.mrows.fetched += n;
        }
        this.mrows.groups++;
        this.mrows.fetch_ms += now() - t;
        this.stats.wasm_memory_bytes = this.mem.buffer.byteLength;
        this.wakeMasks();
      }
    } finally {
      this.filling = false;
      this.wakeMasks();
      if (!this.closed) this.maskState({});
    }
  }

  wakeMasks() { const ws = this.maskWaiters || []; this.maskWaiters = []; ws.forEach((r) => r()); }

  // Wait until `rows` rows of every linear (and `headRows` of the head) are ready. The page is told that it
  // is waiting and for what; Stop ends the wait.
  async needMasks(rows, headRows) {
    const { ex, nl } = this;
    const short = () => {
      let left = Infinity;
      for (let li = 0; li < nl; li++) left = Math.min(left, ex.pgw_masks_left_of(li) >>> 0);
      return left < rows || (ex.pgw_masks_left_of(nl) >>> 0) < headRows;
    };
    if (this.ondemand) {
      if (!this.checksDone) {
        // the first message of the session: the hint parts and the check values are fetched now
        const t = now();
        this.maskState({ waiting: true, preparing: true, wanted: rows });
        await this.ensureChecks();
        this.checksDone = true;
        this.mrows.wait_ms += now() - t;
      }
      this.nowNeed = { rows, head: headRows };
    }
    if (!short()) { this.nowNeed = null; this.fillMasks(); await this.reopen(); return; }
    const t = now();
    try {
      while (short()) {
        if (this.sourceDead) throw this.sourceDead;
        if (this.stopFlag) throw new ClientError('stopped', 'Stopped.');
        this.fillMasks();
        this.maskState({ waiting: true, wanted: rows, failed: this.maskError ? this.maskError.message : undefined });
        await new Promise((r) => this.maskWaiters.push(r));
      }
    } finally { this.nowNeed = null; }
    this.mrows.wait_ms += now() - t;
    this.maskState({});
    await this.reopen();
  }

  // On demand, the first message waits for hint parts, check values and masks, which can be longer than the
  // compute channel may stay idle: if the server closed it for that reason, open it again before the pass.
  async reopen() {
    if (!this.ondemand || this.connected() || !this.wsUrl) return;
    if (this.serverError && this.serverError.limit !== 'idle_timeout') return;
    await this.connect(this.wsUrl, this.wsToken);
  }

  // One request and its reply on the compute channel.
  async trip(req, id) {
    if (!this.connected()) throw this.serverError || new ClientError('network', 'The connection to the server was lost. Send your message again.');
    const waiting = new Promise((ok, bad) => { this.waiters.set(id, { ok, bad }); });
    this.ws.send(req);
    const reply = await waiting;
    const msg = reply.msg;
    if (msg.type !== 'compute_result' || !msg.items || !msg.items[0] || !(msg.items[0].y_hat instanceof Uint8Array)) {
      throw new ClientError('server', 'The server could not process this step' + (msg.message ? ': ' + msg.message : '.'));
    }
    return reply;
  }

  // The LM head as the provider's masked linear: the last row of the finished pass, masked; the reply is
  // checked inside the module before any logit exists. Returns the greedy token; the pass is over.
  async remoteHead(P) {
    const { ex, mem, meta } = this;
    let t = now();
    const li = ex.pgw_head_prepare();
    if (li === -5) throw integrityError();
    if (li !== this.nl) throw new ClientError('internal', 'The page could not prepare the last step (code ' + li + ').');
    const xhat = new Uint8Array(mem.buffer, ex.pgw_out_ptr(), ex.pgw_out_len());
    const id = 'w' + (this.seq++);
    const req = encodeRequest(id, meta.head.fingerprint, meta.ring, meta.head.linear, 1, xhat);
    P.prep_ms += now() - t;
    t = now();
    this.mrows.head_used++;
    const reply = await this.trip(req, id);
    P.net_ms += now() - t;
    t = now();
    const y = reply.msg.items[0].y_hat;
    if (reply.msg.timing && reply.msg.timing.compute_ms) P.provider_ms += reply.msg.timing.compute_ms + (reply.msg.timing.queue_ms || 0);
    const yPtr = ex.pgw_alloc(y.length);
    new Uint8Array(mem.buffer, yPtr, y.length).set(y);
    const tok = ex.pgw_head_finish(yPtr, y.length);
    ex.pgw_free(yPtr, y.length);
    if (tok < 0) throw integrityError();
    P.head_ms = now() - t;
    P.trips++; P.up += req.length; P.down += reply.bytes;
    return tok;
  }

  // ---- streaming path: masks come from background workers (maskworker.js), each with its own seed ----

  // Local-linear workers: each holds one range of the output rows of every local linear (see localworker.js).
  startLocalWorkers(count, wasmUrl, remote) {
    this.lw = [];
    const linears = this.meta.linears.map((l, li) => ({ li, m: l.m, n: l.n, w_off: l.w_off })).filter((l) => !remote(l.li));
    if (!linears.length) return Promise.resolve();
    const hc = navigator.hardwareConcurrency || 4;
    const k = Math.max(1, Math.min(count || Math.floor(hc / 2), 4));
    this.stats.local_workers = k;
    this.localWaiters = new Map();
    this.localSeq = 0;
    const ready = [];
    for (let part = 0; part < k; part++) {
      const worker = new Worker(new URL('localworker.js', import.meta.url), { type: 'module' });
      ready.push(new Promise((ok, bad) => {
        worker.onmessage = (ev) => {
          const m = ev.data;
          if (m.type === 'ready') ok();
          else if (m.type === 'y') { const w = this.localWaiters.get(m.id + ':' + part); if (w) { this.localWaiters.delete(m.id + ':' + part); w.ok(m.y); } }
          else if (m.type === 'error') {
            const err = new ClientError('internal', 'A background worker of this page stopped (' + m.message + '). Reload the page.');
            bad(err);
            for (const w of this.localWaiters.values()) w.bad(err);
            this.localWaiters.clear();
          }
        };
      }));
      worker.postMessage({ type: 'init', wasmUrl, fingerprint: this.meta.fingerprint, weights: this.meta.blobs.weights, linears, part, parts: k });
      this.lw.push(worker);
    }
    return Promise.all(ready);
  }

  // One local linear of a pass: the int16 rows from the module go to every local-linear worker, their ranges of
  // W8 xq come back and are put together for the module (which range-checks and dequantizes them).
  async localMul(li, rows) {
    const { ex, mem } = this;
    const l = this.meta.linears[li];
    const xq = new Uint8Array(mem.buffer, ex.pgw_out_ptr(), ex.pgw_out_len()).slice();
    const id = this.localSeq++;
    const k = this.lw.length;
    const parts = await Promise.all(this.lw.map((w, part) => new Promise((ok, bad) => {
      this.localWaiters.set(id + ':' + part, { ok, bad });
      w.postMessage({ type: 'mul', id, li, rows, xq: xq.buffer.slice(0) });
    })));
    xq.fill(0);
    const len = rows * l.m * 4;
    const ptr = ex.pgw_alloc(len);
    const dst = new Int32Array(mem.buffer, ptr, rows * l.m);
    for (let part = 0; part < k; part++) {
      const j0 = Math.floor(l.m * part / k), j1 = Math.floor(l.m * (part + 1) / k), w = j1 - j0;
      const src = new Int32Array(parts[part]);
      for (let t = 0; t < rows; t++) dst.set(src.subarray(t * w, (t + 1) * w), t * l.m + j0);
      src.fill(0);
    }
    const rc = ex.pgw_local_finish(ptr, rows * l.m);
    new Uint8Array(mem.buffer, ptr, len).fill(0);
    ex.pgw_free(ptr, len);
    if (rc !== 0) throw new ClientError('internal', 'The page could not compute this step (code ' + rc + ').');
  }

  startMaskWorkers(count, wasmUrl, remote) {
    const hc = navigator.hardwareConcurrency || 4;
    const k = Math.max(1, Math.min(count || Math.max(1, Math.floor(hc / 4)), 4));
    this.mw = [];
    this.inflight = 0;
    this.demand = 0;
    this.maskWaiters = [];
    this.batchRows = 16;
    this.stats.mask_workers = k;
    this.stats.mask_batches = [];
    const wake = () => { const ws = this.maskWaiters; this.maskWaiters = []; ws.forEach((r) => r()); };
    this.wakeMaskWaiters = wake;
    for (let i = 0; i < k; i++) {
      const w = { worker: new Worker(new URL('maskworker.js', import.meta.url), { type: 'module' }), ready: false, busy: false };
      w.worker.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'ready') { w.ready = true; this.pumpMasks(); }
        else if (m.type === 'masks') {
          const { ex, mem } = this;
          const r = new Uint8Array(m.r), wr = new Uint8Array(m.wr);
          const rPtr = ex.pgw_alloc(r.length), wrPtr = ex.pgw_alloc(wr.length);
          new Uint8Array(mem.buffer, rPtr, r.length).set(r);
          new Uint8Array(mem.buffer, wrPtr, wr.length).set(wr);
          const took = ex.pgw_import_masks(m.li, m.rows, rPtr, wrPtr);
          // wipe every copy outside the ring
          new Uint8Array(mem.buffer, rPtr, r.length).fill(0);
          new Uint8Array(mem.buffer, wrPtr, wr.length).fill(0);
          r.fill(0); wr.fill(0);
          ex.pgw_free(rPtr, r.length);
          ex.pgw_free(wrPtr, wr.length);
          if (took !== m.rows) this.stats.masks_dropped = (this.stats.masks_dropped || 0) + m.rows;
          wake();
        } else if (m.type === 'batch') {
          w.busy = false;
          this.inflight -= m.rows;
          this.stats.mask_batches.push({ rows: m.rows, ms: Math.round(m.ms), read_ms: Math.round(m.read_ms) });
          wake();
          this.pumpMasks();
        } else if (m.type === 'error') {
          w.busy = false; w.ready = false;
          this.maskError = new ClientError('internal', 'A background worker of this page stopped (' + m.message + '). Reload the page.');
          wake();
        }
      };
      w.worker.postMessage({ type: 'init', wasmUrl, fingerprint: this.meta.fingerprint, weights: this.meta.blobs.weights,
        linears: this.meta.linears.map((l, li) => ({ li, m: l.m, n: l.n, w_off: l.w_off })).filter((l) => remote(l.li)), count: this.nl });
      this.mw.push(w);
    }
  }

  // Ask idle mask workers for more rows while the ring has room (whole batches, unless a pass is waiting).
  pumpMasks() {
    if (!this.mw || !this.ex) return;
    for (const w of this.mw) {
      if (!w.ready || w.busy) continue;
      const room = this.ex.pgw_mask_room() - this.inflight;
      const short = this.ex.pgw_masks_left() + this.inflight < this.demand;
      if (room < 1 || (room < this.batchRows && !short)) break;
      const rows = Math.min(room, this.batchRows);
      w.busy = true;
      this.inflight += rows;
      w.worker.postMessage({ type: 'make', rows });
    }
  }

  async waitMasks(rows) {
    const t = now();
    while (this.ex.pgw_masks_left() < rows) {
      if (this.maskError) throw this.maskError;
      if (this.stopFlag) throw new ClientError('stopped', 'Stopped.');
      this.demand = rows;
      this.pumpMasks();
      await new Promise((r) => this.maskWaiters.push(r));
    }
    this.demand = 0;
    this.stats.t.mask_wait_ms = (this.stats.t.mask_wait_ms || 0) + now() - t;
  }

  // ---- masks: made ahead of use, in small units so the worker stays responsive ----

  // Make up to `rows` rows for every linear, now (blocks the worker; used when a pass needs them).
  ensureMasks(rows) {
    if (this.mode === 'thin') return;
    const t = now();
    for (let li = 0; li < this.nl; li++) {
      const have = (this.ex.pgw_masks_left_of(li) >>> 0);
      if (have < rows) this.ex.pgw_make_masks(li, rows - have);
    }
    this.stats.t.masks_ms = (this.stats.t.masks_ms || 0) + now() - t;
  }

  // One small unit of mask work (one linear). Returns false when the pool is full.
  maskUnit(rows) {
    for (let i = 0; i < this.nl; i++) {
      const li = this.fillLi;
      this.fillLi = (this.fillLi + 1) % this.nl;
      if ((this.ex.pgw_masks_left_of(li) >>> 0) < this.maskCap) {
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
    if (this.mode === 'thin') { this.fillMasks(); return; }
    if (this.stream) { this.pumpMasks(); return; }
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
    this.wsUrl = wsUrl; this.wsToken = token;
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
    if (this.draining) { this.stopPending = true; return; }   // dummy passes are not the visitor's to cancel: the stop applies to the turn that waits for them
    this.stopFlag = true;
    for (const w of this.waiters.values()) w.bad(new ClientError('stopped', 'Stopped.'));
    this.waiters.clear();
    if (this.wakeMaskWaiters) this.wakeMaskWaiters();
    if (this.mode === 'thin') this.wakeMasks();
  }

  // One pass over `ids` (new rows of the conversation). With `wantLogits`, ends with the LM head and returns
  // the greedy token; the logits stay in the module for sampling. With `wantLogits === 'rows'` the pass is left
  // open for the caller: pgw_head_row for every row, then pgw_pass_keep.
  async pass(ids, wantLogits) {
    const { ex, mem, meta } = this;
    if (this.stopFlag) throw new ClientError('stopped', 'Stopped.');
    let rows = null;
    const thin = this.mode === 'thin';
    const tStart = now();
    if (thin) {
      await this.needMasks(ids.length, wantLogits ? 1 : 0);
      if (this.turn) { this.turn.rows -= ids.length; if (wantLogits) this.turn.head -= 1; }   // what the turn may still use
      // the embedding rows of these tokens, from the remote weight source (the ids never leave the page in the clear)
      let e;
      try { e = await this.source.embed(Uint32Array.from(ids)); } catch (err) { throw this.sourceError(err, 'embedding'); }
      if (!(e instanceof Uint16Array) || e.length !== ids.length * this.meta.arch.hidden) throw new ClientError('internal', 'The page could not start this step.');
      rows = [[new Uint8Array(e.buffer, e.byteOffset, e.byteLength)]];
      this.rowBytes = this.meta.arch.hidden * 2;
      if (this.stopFlag) { rows[0][0].fill(0); throw new ClientError('stopped', 'Stopped.'); }
    } else if (this.stream) {
      await this.waitMasks(ids.length);
      // the embedding rows of these tokens, read from this browser's storage (a local read)
      rows = await Promise.all(ids.map((id) => this.embReader.read(id * this.rowBytes, this.rowBytes)));
    } else {
      this.ensureMasks(ids.length);
    }
    const idPtr = ex.pgw_alloc(ids.length * 4);
    new Uint32Array(mem.buffer, idPtr, ids.length).set(ids);
    let rc;
    if (rows) {
      const eLen = ids.length * this.rowBytes;
      const ePtr = ex.pgw_alloc(eLen);
      let at = 0;
      for (const parts of rows) for (const p of parts) { new Uint8Array(mem.buffer, ePtr + at, p.length).set(p); at += p.length; }
      rc = ex.pgw_pass_begin_rows(idPtr, ids.length, ePtr, eLen / 2);
      new Uint8Array(mem.buffer, ePtr, eLen).fill(0);
      ex.pgw_free(ePtr, eLen);
      if (thin) rows[0][0].fill(0);
    } else {
      rc = ex.pgw_pass_begin(idPtr, ids.length);
    }
    ex.pgw_free(idPtr, ids.length * 4);
    if (rc === -5) throw integrityError();
    if (rc !== 0) throw new ClientError('internal', 'The page could not start this step (code ' + rc + ').');
    const P = { rows: ids.length, trips: 0, prep_ms: 0, finish_ms: 0, net_ms: 0, up: 0, down: 0, provider_ms: 0, head_ms: 0, local_ms: 0, mask_ms: 0 };
    const t0 = now();
    try {
      for (;;) {
        let t = now();
        const li = ex.pgw_trip_prepare();
        if (li < 0) throw new ClientError('internal', 'The page could not prepare this step (code ' + li + ').');
        if (li >= this.nl) break;
        if (ex.pgw_pending_local()) {
          await this.localMul(li, ids.length);     // computed in the page: no trip
          P.local_ms += now() - t;
          if (this.stopFlag) throw new ClientError('stopped', 'Stopped.');
          continue;
        }
        const xhat = new Uint8Array(mem.buffer, ex.pgw_out_ptr(), ex.pgw_out_len());
        const id = 'w' + (this.seq++);
        const req = encodeRequest(id, meta.fingerprint, meta.ring, meta.linears[li].id, ids.length, xhat);
        P.prep_ms += now() - t;
        t = now();
        if (!this.connected()) throw this.serverError || new ClientError('network', 'The connection to the server was lost. Send your message again.');
        const waiting = new Promise((ok, bad) => { this.waiters.set(id, { ok, bad }); });
        this.ws.send(req);
        // while the request travels: one unit of mask work, so the pool is refilled as fast as it is used
        if (ids.length <= this.rows && !this.stream && !thin) { const tm = now(); this.maskUnit(ids.length); P.mask_ms += now() - tm; }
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
      if (thin) this.mrows.used += ids.length;
      throw e;
    }
    if (thin) this.mrows.used += ids.length;
    let tok = -1;
    if (thin && wantLogits) {
      try { tok = await this.remoteHead(P); } catch (e) { ex.pgw_pass_abort(); throw e; }
    } else if (wantLogits === 'rows') {
      P.open = true;
    } else if (wantLogits) {
      const t = now();
      tok = ex.pgw_head();
      if (tok < 0) throw new ClientError('internal', 'The page could not compute the next token (code ' + tok + ').');
      P.head_ms = now() - t;
    } else if (ex.pgw_pass_end() !== 0) {
      throw new ClientError('internal', 'The page could not finish this step.');
    }
    P.total_ms = now() - (thin ? tStart : t0);       // without the weights: the wait for masks and the embedding lookup count
    if (thin) P.pre_ms = t0 - tStart;
    this.stats.passes.push(P);
    if (this.stream) this.pumpMasks();
    if (thin) this.fillMasks();
    return tok;
  }

  // Bytes moved since the page was opened: files (tokenizer, small tables, hint parts), the remote weight
  // source's requests (keys, masks, check values, lookups) and the compute channel.
  netTotals() {
    const S = this.stats;
    const src = this.source && this.source.stats ? this.source.stats() : null;
    let up = 0, down = 0;
    for (const p of S.passes) { up += p.up || 0; down += p.down || 0; }
    return { files_down: S.download_bytes, hints_down: S.hint_bytes || 0, hints_from_cache: S.hint_cached_bytes || 0,
      source_up: src ? src.up : 0, source_down: src ? src.down : 0, source_requests: src ? src.requests : 0, groups: src ? src.groups : 0,
      stream_up: up, stream_down: down };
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
    this.hist = [];
  }

  // ---- several rows per decode pass (?rows=N) ----
  //
  // A decode pass always has exactly `this.rows` rows: the pending token, then drafted next tokens, then filler
  // rows. The pass returns the model's own next token after every row. A drafted row is kept only if its draft
  // equals the token the model itself chose for the row before it: drafts decide how many tokens a pass yields,
  // never which. Every row takes its own mask row, used once, kept or not.
  //
  // What the provider sees must not depend on how well the drafts did (it would learn how predictable the text
  // is). So the schedule is fixed: `rows` rows in every pass, and one decode pass per generated token. An answer
  // of N tokens takes N - 1 decode passes whatever was accepted; the passes that are left when the answer is
  // complete run afterwards as dummy passes (filler rows, the same work in the page, nothing kept), see drain().

  // `k` draft tokens after the conversation `ctx` (its last id is the pending token); -1 where there is none.
  // The same work for every call: the core reads its whole lookup window and runs k head steps.
  draft(ctx, k) {
    if (k < 1) return [];
    const { ex, mem } = this;
    const tail = ctx.slice(-4096);
    const ptr = ex.pgw_alloc((tail.length + k) * 4 + 4);
    new Uint32Array(mem.buffer, ptr, tail.length).set(tail);
    const outPtr = ptr + tail.length * 4;
    ex.pgw_draft(ptr, tail.length, k, this.draftMode, outPtr);
    const out = Array.from(new Int32Array(mem.buffer, outPtr, k));
    new Uint8Array(mem.buffer, ptr, (tail.length + k) * 4).fill(0);
    ex.pgw_free(ptr, (tail.length + k) * 4 + 4);
    return out;
  }

  filler(n) {
    const r = crypto.getRandomValues(new Uint32Array(n));
    return Array.from(r, (v) => v % this.meta.arch.vocab);
  }

  // One decode pass. `ctx`: the conversation up to and including the pending token, or null for a dummy pass.
  // Returns the model's own token after every row (chosen with the turn's sampling settings) and the drafts
  // that rode along; the pass stays open until keepRows().
  async decodePass(ctx, o) {
    const { ex } = this;
    const R = this.rows;
    const t0 = now();
    const drafts = this.draft(ctx || this.hist, R - 1);          // a dummy pass drafts too: the same work
    const cut = drafts.indexOf(-1);
    const nDrafts = ctx ? (cut < 0 ? drafts.length : cut) : 0;
    const ids = ctx ? [ctx[ctx.length - 1]].concat(drafts.slice(0, nDrafts), this.filler(R - 1 - nDrafts)) : this.filler(R);
    const draftMs = now() - t0;
    await this.pass(ids, 'rows');
    const P = this.stats.passes[this.stats.passes.length - 1];
    const t = now();
    const toks = [];
    for (let r = 0; r < R; r++) {            // every row's head and choice, always
      const g = ex.pgw_head_row(r);
      if (g < 0) {
        ex.pgw_pass_keep(0);                 // as if the pass had not run: its mask rows stay spent
        throw new ClientError('internal', 'The page could not compute the next token (code ' + g + ').');
      }
      toks.push(this.choose(g, o));
    }
    P.head_ms = now() - t;
    P.draft_ms = draftMs;
    P.total_ms += P.head_ms + draftMs;
    P.dummy = !ctx;
    return { ids, nDrafts, toks, P };
  }

  // Keep the first `n` rows of the open pass in the key/value cache (0 after a dummy pass); `featRow` is the
  // row that produced the newest token (the next draft starts from its feature).
  keepRows(n, featRow) {
    if (featRow >= 0) this.ex.pgw_draft_take(featRow);
    if (this.ex.pgw_pass_keep(n) !== 0) throw new ClientError('internal', 'The page could not finish this step.');
  }

  // The dummy passes that are due: after an answer (the visitor already has it), or left over from a turn whose
  // connection was lost. They cannot be cancelled, and the next message waits for them.
  async drain() {
    const { ex } = this;
    const t0 = now();
    let passes = 0;
    if (this.owed < 1 || this.draining) return { passes, ms: 0, owed: this.owed };
    this.draining = true;
    this.busy = true;
    this.stopFlag = false;
    try {
      while (this.owed > 0 && ex.pgw_position() + this.rows <= this.maxPos) {
        await this.decodePass(null, this.lastOpts || {});
        this.keepRows(0, -1);
        this.owed--;
        passes++;
      }
    } catch (e) {
      if (e.code === 'integrity') this.owed = 0;     // the conversation has been stopped: nothing more is sent
      throw e;
    } finally {
      this.draining = false;
      this.busy = false;
    }
    return { passes, ms: now() - t0, owed: this.owed };
  }

  // One user turn on the kept key/value cache: only the new rows are sent.
  async chat(user, o, onToken) {
    const { ex } = this;
    const R = this.rows;
    const lim = o.limits || {};
    const pos = ex.pgw_position();
    const first = pos === 0 && this.pending.length === 0;
    const newIds = this.tok.encode(turnText(user, first, this.system));
    const maxPrompt = lim.max_prompt_tokens || 256;
    if (newIds.length > maxPrompt) {
      throw new ClientError('prompt_too_long', `This message is too long for the preview: ${newIds.length} tokens, the limit is ${maxPrompt}. Please shorten it.`);
    }
    const feed = this.pending.concat(newIds);
    if (pos + feed.length + R > this.maxPos) {
      throw new ClientError('context_full', 'This conversation has reached the length the preview supports. Start a new chat to continue.');
    }
    // every decode pass (dummy passes too) needs room for its R rows
    const budget = Math.max(1, Math.min(o.max_tokens || lim.max_new_tokens || 200, this.maxPos - pos - feed.length - (R - 1)));
    const eos = this.eos;
    const out = [];
    const before = this.pending;
    const histBefore = this.hist;
    const chunk = Math.max(1, Math.min(o.chunk || this.chunk, this.maskCap));
    let committed = 0, finish = 'length', firstLogits = null;
    this.stopFlag = !!this.stopPending;      // a stop pressed while this turn waited for dummy passes
    this.stopPending = false;
    this.busy = true;
    this.lastOpts = { temperature: o.temperature, top_p: o.top_p, top_k: o.top_k };
    const t0 = now();
    let tFirst = 0, tLast = 0;
    let passes = 0, failed = false;      // decode passes of this turn that ran to their end
    const mark = this.stats.passes.length;
    const rows0 = this.mrows ? { used: this.mrows.used, head_used: this.mrows.head_used, wait_ms: this.mrows.wait_ms } : null;
    // without the weights: the rows this turn may still use bound what is asked for ahead (planDemand)
    if (this.mode === 'thin') this.turn = { rows: feed.length + budget - 1, head: budget };
    let netFirst = null;
    const emit = (tk) => {
      out.push(tk);
      tLast = now();
      if (out.length === 1) { tFirst = tLast; netFirst = this.netTotals(); }
      if (onToken) onToken({ text: this.tok.decode(out), tokens: out.length, elapsed_ms: tLast - tFirst, ttft_ms: tFirst - t0 });
      if (eos.has(tk)) { finish = 'stop'; return false; }
      return out.length < budget;
    };
    try {
      let g = -1, lastRows = 0;
      while (committed < feed.length) {
        const ids = feed.slice(committed, committed + chunk);
        g = await this.pass(ids, committed + ids.length === feed.length);
        committed += ids.length;
        lastRows = ids.length;
      }
      if (o.keep_first_logits) firstLogits = this.logits();
      if (R > 1) ex.pgw_draft_take(lastRows - 1);
      let more = emit(this.choose(g, o));
      const ctx = histBefore.concat(feed);
      while (more) {
        ctx.push(out[out.length - 1]);                         // the pending token: fed in row 0 of this pass
        if (R === 1) {
          more = emit(this.choose(await this.pass([out[out.length - 1]], true), o));
          passes++;
          continue;
        }
        const { ids, nDrafts, toks } = await this.decodePass(ctx, o);
        passes++;
        // row 0 was fed the model's own token, so toks[0] is the next token. Row r + 1 was fed draft r: if the
        // draft equals toks[r], row r + 1 was fed the model's own token too and toks[r + 1] is the token after.
        let kept = 0;
        for (;;) {
          more = emit(toks[kept]);
          if (!more || kept >= nDrafts || ids[kept + 1] !== toks[kept]) break;
          ctx.push(ids[kept + 1]);
          kept++;
        }
        this.keepRows(kept + 1, kept);
      }
    } catch (e) {
      failed = e.code !== 'stopped';
      if (!failed) finish = 'cancelled';
      else if (e.code !== 'integrity' && R > 1 && out.length) this.owed += Math.max(0, out.length - 1 - passes);
      if (failed) throw e;
    } finally {
      // what the next turn must feed first: the last token (not in the cache yet) and the end-of-turn mark
      if (out.length) {
        const last = out[out.length - 1];
        this.pending = last === this.imEnd ? [last] : [last, this.imEnd];
        this.hist = histBefore.concat(feed, out.slice(0, -1));
      } else if (committed > 0) {
        this.pending = feed.slice(committed).concat([this.imEnd]);
        this.hist = histBefore.concat(feed.slice(0, committed));
      } else {
        this.pending = before; // nothing of this turn reached the cache: the turn is dropped
      }
      this.busy = false;
      this.stopFlag = false;
      this.turn = null;
      this.stats.wasm_memory_bytes = this.mem.buffer.byteLength;
    }
    // One decode pass per generated token: what is left of that runs as dummy passes (drain), also after a stop.
    if (R > 1 && out.length) this.owed += Math.max(0, out.length - 1 - passes);
    const all = this.stats.passes.slice(mark);
    const dec = all.filter((p) => R > 1 ? p.open : p.rows === 1 && p.head_ms > 0);
    const sum = (k) => dec.reduce((x, p) => x + (p[k] || 0), 0);
    const n = out.length - 1;                                   // tokens after the first
    return {
      prompt_ids: newIds, feed_rows: feed.length, tokens: out, text: this.tok.decode(out), finish,
      first_logits: firstLogits, ttft_ms: tFirst ? tFirst - t0 : null, total_ms: now() - t0,
      rows: R, draft: this.stats.draft, dummy_passes_owed: this.owed,
      // bytes this page has moved since it was opened, when the first token of this turn appeared and now
      net_first_token: netFirst, net_end: this.netTotals(),
      // without the weights: mask rows this turn consumed (one of every layer linear per token position, one of
      // the head per pass that ended with the head) and the time it waited for masks
      mask_rows: rows0 ? { layers: this.mrows.used - rows0.used, head: this.mrows.head_used - rows0.head_used,
        wait_ms: this.mrows.wait_ms - rows0.wait_ms } : null,
      decode: dec.length ? {
        // the speed the visitor sees: tokens after the first over the time until the answer was complete
        tokens: R > 1 ? n : dec.length, tok_per_s: R > 1 ? n / ((tLast - tFirst) / 1e3) : dec.length / (sum('total_ms') / 1e3),
        passes: dec.length, tokens_per_pass: R > 1 ? n / dec.length : 1, ms_per_pass: sum('total_ms') / dec.length,
        trips_per_token: sum('trips') / dec.length,          // round trips per decode pass
        wait_ms_per_trip: sum('net_ms') / sum('trips'),
        // with one pass per generated token (dummy passes included) a token costs one pass of traffic
        up_bytes_per_token: sum('up') / dec.length,
        down_bytes_per_token: sum('down') / dec.length,
        head_ms_per_token: sum('head_ms') / dec.length, client_ms_per_trip: (sum('prep_ms') + sum('finish_ms')) / sum('trips'),
        provider_ms_per_trip: sum('provider_ms') / sum('trips'), local_ms_per_token: sum('local_ms') / dec.length,
        draft_ms_per_pass: sum('draft_ms') / dec.length, prep_ms_per_trip: sum('prep_ms') / sum('trips'),
        finish_ms_per_trip: sum('finish_ms') / sum('trips'), mask_ms_per_trip: sum('mask_ms') / sum('trips'),
      } : null,
    };
  }
}

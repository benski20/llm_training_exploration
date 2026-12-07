// The remote weight source of the mode without a model download (NDM.md).
//
// UNREVIEWED DESIGN: needs a cryptographer before it ships (docs/research/no-download-masks.md). Loaded only
// when the visitor chose that mode and /c/config says "ndm": true.
//
// This file moves bytes: public hint files in (already checked by the page against the manifest; the module
// checks each matrix's part against its own pin again), request bodies out, replies back in. Everything
// secret (the group keys, the masks before they are handed over, the check values, the token ids) lives in a
// wasm instance of its own (the `pgw_ndm_*` exports of the page's core module, `rust/pgw-ndm`), and every
// reply is verified there before anything of it is returned:
//
//   masks(lins, rows)   check slots against the pinned hint (and, once check values exist for the linear,
//                       u . (W r) = (u W) . r for every pair)
//   checks(lins)        the same, on the transposed matrices
//   embed(ids)          ring check with the lookup's own check values, then the range of every byte
//
// A failed verification rejects with Error.code = 'integrity' and the source refuses all further work.
//
// On demand (ctx.part, research note section 12): no hint file is fetched ahead. A matrix's part of its hint
// file is fetched when a group first needs it (ctx.part(mid, entry): an HTTP Range request, checked by the
// page against the manifest's SHA-256 for that matrix; the module checks it against the same pin again). Mask
// rows then go out with short bodies (ctx.short: 3 bytes per value instead of 7, pgw_ndm_request_short), and
// a group carries only the rows the caller asks for (masksFor).

export const kind = 'ndm';

const INTEGRITY = new Set([-1, -2, -5, -7, -8, -9]);

function fail(code, message, extra) {
  const e = new Error(message);
  e.code = code;
  return Object.assign(e, extra || {});
}

function unhex(s) {
  const out = new Uint8Array(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.substr(2 * i, 2), 16);
  return out;
}

export async function open(ctx) {
  const meta = ctx.meta;
  const N = meta && meta.ndm;
  if (!N || N.format !== 'pgw-ndm/0' || !N.matrices || !meta.head || !meta.hints) throw fail('unavailable', 'This model has no hint files.');
  let instance;
  try {
    const bytes = await (await fetch(ctx.wasmUrl)).arrayBuffer();
    ({ instance } = await WebAssembly.instantiate(bytes, {}));
  } catch (e) { throw fail('network', 'The page could not load its module.'); }
  const ex = instance.exports;
  if (typeof ex.pgw_ndm_init !== 'function') throw fail('unavailable', 'This build of the page has no remote weight source.');
  const src = new Source(ctx, ex);
  src.init();
  return src;
}

class Source {
  constructor(ctx, ex) {
    this.ctx = ctx; this.ex = ex; this.meta = ctx.meta; this.N = ctx.meta.ndm;
    this.fp = this.meta.fingerprint;
    this.d = this.N.slots; this.cs = this.N.check_slots; this.K = this.N.checks;
    this.G = this.N.group_rows || (this.d - this.cs);
    this.nl = this.meta.linears.length;
    this.handles = new Map();        // matrix id -> handle in the module
    this.queue = [];                 // slot groups wait here: one group at a time, check values first
    this.running = false;
    this.lookupChecks = false;       // the lookup has its check values
    this.short = !!ctx.short && typeof ex.pgw_ndm_request_short === 'function';   // 3-byte bodies for mask rows
    this.lean = typeof ctx.part === 'function';                                    // hints and rows on demand
    this.parts = new Map();          // on demand: matrix id -> Promise of its hint part (until it is registered)
    this.embedChain = Promise.resolve();
    this.dead = null;
    this.closed = false;
    this.S = { up: 0, down: 0, requests: 0, groups: 0, client_ms: 0, provider_ms: 0, lookups: 0 };
  }

  init() {
    const { ex } = this;
    const fp = new TextEncoder().encode(this.fp);
    const p = this.put(fp);
    const rc = ex.pgw_ndm_init(p, fp.length, this.d, this.cs);
    ex.pgw_ndm_free(p, fp.length);
    if (rc !== 0) throw fail('unavailable', 'The remote weight source could not start.');
  }

  // ---- memory ----
  mem() { return this.ex.memory.buffer; }
  put(bytes) {
    const p = this.ex.pgw_ndm_alloc(bytes.length);
    new Uint8Array(this.mem(), p, bytes.length).set(bytes);
    return p;
  }
  out() { return new Uint8Array(this.mem(), this.ex.pgw_ndm_out_ptr(), this.ex.pgw_ndm_out_len()).slice(); }
  check(rc, what) {
    if (rc >= 0) return rc;
    if (INTEGRITY.has(rc)) {
      this.dead = fail('integrity', 'A verification failed (' + what + ', code ' + rc + '). Nothing of that reply was used.');
      throw this.dead;
    }
    throw fail('unavailable', 'The remote weight source refused a step (' + what + ', code ' + rc + ').');
  }

  matrixId(li) {
    if (li === this.nl) return this.meta.head.linear;
    if (!(li >= 0 && li < this.nl)) throw fail('unavailable', 'No such linear.');
    return this.meta.linears[li].id;
  }

  // Register a matrix (its part of a hint file, pinned by the manifest); with its transposed matrix when the
  // manifest has one, so that masks are cross-checked against the check values.
  async handle(mid, pair = true) {
    if (this.handles.has(mid)) return this.handles.get(mid);
    const e = this.N.matrices[mid];
    if (!e) throw fail('unavailable', 'The manifest has no hint for ' + mid + '.');
    let part;
    if (this.lean) {
      try { part = await this.part(mid); } catch (err) { this.parts.delete(mid); throw err; }
    } else {
      const file = await this.ctx.hint(e.hint);
      part = file.subarray(e.off, e.off + e.bytes);
    }
    if (this.handles.has(mid)) return this.handles.get(mid);
    if (part.length !== e.bytes) throw fail('unavailable', 'The hint of ' + mid + ' has the wrong length.');
    const t0 = performance.now();
    const { ex } = this;
    const id = new TextEncoder().encode(mid);
    const ip = this.put(id), hp = this.put(part), sp = this.put(unhex(e.sha256));
    const h = ex.pgw_ndm_matrix(ip, id.length, e.m, e.n, hp, e.bytes, sp);   // kept only if it has the pinned SHA-256
    ex.pgw_ndm_free(ip, id.length); ex.pgw_ndm_free(hp, e.bytes); ex.pgw_ndm_free(sp, 32);
    this.check(h, 'hint of ' + mid);
    this.handles.set(mid, h);
    this.parts.delete(mid);              // the module has its copy
    this.S.client_ms += performance.now() - t0;
    if (pair && !mid.startsWith('t/') && this.N.matrices['t/' + mid]) {
      const t = await this.handle('t/' + mid, false);
      if (ex.pgw_ndm_pair(h, t) !== 0) throw fail('unavailable', 'The hint files do not fit together.');
      if (mid === 'embed') {
        const a = this.meta.arch;
        if (ex.pgw_ndm_lookup_init(h, a.vocab, a.hidden, this.N.embed.tokens_per_column) !== 0) throw fail('unavailable', 'The embedding hint does not fit this model.');
      }
    }
    return h;
  }

  // On demand: the part of a hint file that belongs to one matrix (a promise, shared until it is registered).
  part(mid) {
    if (!this.parts.has(mid)) this.parts.set(mid, Promise.resolve().then(() => this.ctx.part(mid, this.N.matrices[mid])));
    return this.parts.get(mid);
  }

  // On demand: start fetching the hint parts of these matrices (and of their transposed matrices) now, so that
  // a group does not fetch them one after the other. Failures surface when the matrix is registered.
  want(mids) {
    if (!this.lean) return;
    for (const mid of mids) {
      for (const id of mid.startsWith('t/') ? [mid, mid.slice(2)] : [mid, 't/' + mid]) {
        if (this.N.matrices[id] && !this.handles.has(id)) this.part(id).catch(() => {});
      }
    }
  }

  // ---- transport ----
  async post(op, head, payload) {
    const hb = new TextEncoder().encode(JSON.stringify(head));
    const body = new Uint8Array(4 + hb.length + (payload ? payload.length : 0));
    new DataView(body.buffer).setUint32(0, hb.length, true);
    body.set(hb, 4);
    if (payload) body.set(payload, 4 + hb.length);
    let r;
    try {
      r = await fetch(this.ctx.base + 'ndm/' + op, { method: 'POST', body, headers: { Authorization: 'Bearer ' + this.ctx.token, 'Content-Type': 'application/octet-stream' } });
    } catch (e) { throw fail('network', 'The server could not be reached.'); }
    this.S.up += body.length; this.S.requests++;
    if (r.status === 429) {
      let msg = 'A usage limit was reached.';
      try { msg = (await r.json()).message || msg; } catch (e) { /* the default text */ }
      throw fail('limit', msg, { retry_after_s: Number(r.headers.get('retry-after')) || 5 });
    }
    if (r.status === 401 || r.status === 403 || r.status === 404) throw fail('unavailable', 'The server does not offer this mode for this session.');
    if (!r.ok) throw fail('network', 'The server answered ' + r.status + '.');
    let raw;
    try { raw = new Uint8Array(await r.arrayBuffer()); } catch (e) { throw fail('network', 'The answer was cut off.'); }
    this.S.down += raw.length;
    if (op === 'key' || op === 'drop') return { head: JSON.parse(new TextDecoder().decode(raw)), payload: null };
    if (raw.length < 4) throw fail('network', 'The answer was cut off.');
    const n = new DataView(raw.buffer, raw.byteOffset).getUint32(0, true);
    if (4 + n > raw.length) throw fail('network', 'The answer was cut off.');
    const h = JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + n)));
    if (h.ms) this.S.provider_ms += h.ms.total || h.ms.apply || 0;
    return { head: h, payload: raw.subarray(4 + n) };
  }

  // ---- slot groups: one at a time ----
  enqueue(prio, fn) {
    if (this.dead) return Promise.reject(this.dead);
    if (this.closed) return Promise.reject(fail('unavailable', 'The source is closed.'));
    return new Promise((resolve, reject) => {
      this.queue.push({ prio, fn, resolve, reject });
      if (!this.running) { this.running = true; Promise.resolve().then(() => this.run()); }
    });
  }

  async run() {
    while (this.queue.length) {
      let best = 0;
      for (let i = 1; i < this.queue.length; i++) if (this.queue[i].prio < this.queue[best].prio) best = i;
      const job = this.queue.splice(best, 1)[0];
      if (this.dead || this.closed) { job.reject(this.dead || fail('unavailable', 'The source is closed.')); continue; }
      try { job.resolve(await job.fn()); } catch (e) { job.reject(e); }
    }
    this.running = false;
  }

  // One group under a fresh key: jobs = [{ mid, rows, keep }]. Returns, per job, { r, wr } (copies; the module's
  // are wiped) or, for the lookup's matrices (keep), the number of rows kept inside.
  async group(jobs) {
    const { ex } = this;
    const hs = [];
    this.want(jobs.map((j) => j.mid));
    for (const j of jobs) hs.push(await this.handle(j.mid));
    let t0 = performance.now();
    const seed = new Uint8Array(32);
    crypto.getRandomValues(seed);
    const sp = this.put(seed);
    seed.fill(0);
    const rc = ex.pgw_ndm_group_begin(sp);          // wipes the seed
    ex.pgw_ndm_free(sp, 32);
    this.check(rc, 'group');
    const key = this.out();
    this.S.client_ms += performance.now() - t0;
    let kid = null;
    const out = [];
    try {
      kid = (await this.post('key', { fp: this.fp, slots: this.d }, key)).head.key;
      for (let i = 0; i < jobs.length; i++) {
        const j = jobs[i], h = hs[i], e = this.N.matrices[j.mid];
        t0 = performance.now();
        // short: the mask rows are taken from the group's own pads, so only 3 of a body's 7 bytes go out
        this.check(this.short ? ex.pgw_ndm_request_short(h, j.rows) : ex.pgw_ndm_request(h, j.rows), 'request');
        const bodies = this.out();
        this.S.client_ms += performance.now() - t0;
        const head = { fp: this.fp, key: kid, matrix: j.mid, slots: j.rows + this.cs };
        if (this.short) head.short = j.rows;
        const reply = (await this.post('masks', head, bodies)).payload;
        t0 = performance.now();
        const rp = this.put(reply);
        const frc = ex.pgw_ndm_finish(h, rp, reply.length);   // decrypt, check slots, cross-check: before anything is released
        ex.pgw_ndm_free(rp, reply.length);
        this.check(frc, 'mask reply of ' + j.mid);
        if (j.keep) {
          out.push(this.check(ex.pgw_ndm_lookup_keep(h), 'lookup rows'));
        } else {
          const nr = j.rows * e.n, nw = j.rows * e.m;
          const pr = ex.pgw_ndm_alloc(nr * 4), pw = ex.pgw_ndm_alloc(nw * 4);
          const trc = ex.pgw_ndm_take(h, pr, pw);
          const r = new Uint32Array(this.mem(), pr, nr).slice(), wr = new Uint32Array(this.mem(), pw, nw).slice();
          new Uint32Array(this.mem(), pr, nr).fill(0); new Uint32Array(this.mem(), pw, nw).fill(0);
          ex.pgw_ndm_free(pr, nr * 4); ex.pgw_ndm_free(pw, nw * 4);
          if (trc !== j.rows) { r.fill(0); wr.fill(0); this.check(trc < 0 ? trc : -3, 'rows of ' + j.mid); }
          out.push({ r, wr });
        }
        this.S.client_ms += performance.now() - t0;
      }
      this.S.groups++;
      return out;
    } catch (e) {
      for (const o of out) if (o && o.r) { o.r.fill(0); o.wr.fill(0); }   // rows of a group that failed are never used
      throw e;
    } finally {
      ex.pgw_ndm_group_end();
      if (kid !== null) this.post('drop', { key: kid }, null).catch(() => {});
    }
  }

  // ---- the interface ----

  // `rows` single-use mask rows of every listed linear: { r, wr } per linear.
  masks(lins, rows) {
    return this.enqueue(2, async () => {
      const mids = lins.map((li) => this.matrixId(li));
      const res = lins.map((li, i) => {
        const e = this.N.matrices[mids[i]];
        return { r: new Uint32Array(rows * e.n), wr: new Uint32Array(rows * e.m), e };
      });
      try {
        for (let done = 0; done < rows;) {
          const g = Math.min(this.G, rows - done);
          const jobs = mids.map((mid) => ({ mid, rows: g }));
          // the lookup's masks ride along when it is short of a group
          const withLookup = this.N.matrices.embed && this.lookupChecks && this.ex.pgw_ndm_lookup_left() < this.G;
          if (withLookup) jobs.push({ mid: 'embed', rows: this.G, keep: true });
          const got = await this.group(jobs);
          for (let i = 0; i < mids.length; i++) {
            res[i].r.set(got[i].r, done * res[i].e.n); res[i].wr.set(got[i].wr, done * res[i].e.m);
            got[i].r.fill(0); got[i].wr.fill(0);
          }
          done += g;
        }
      } catch (e) {
        for (const x of res) { x.r.fill(0); x.wr.fill(0); }
        throw e;
      }
      return res.map((x) => ({ r: x.r, wr: x.wr }));
    });
  }

  // On demand: one group that carries exactly what is asked for. `list`: [{ li, rows }] (rows <= group_rows,
  // each linear once); `embedRows`: rows of the lookup's masks to make in the same group (0: none; they need
  // the lookup's check values, which checks() makes). Returns { r, wr } per entry of `list`.
  masksFor(list, embedRows) {
    return this.enqueue(2, async () => {
      const jobs = list.map((x) => ({ mid: this.matrixId(x.li), rows: x.rows }));
      if (jobs.some((j) => !(j.rows >= 1 && j.rows <= this.G))) throw fail('unavailable', 'A group carries at most ' + this.G + ' rows.');
      const er = Math.min(this.G, embedRows || 0);
      if (er > 0 && this.N.matrices.embed && this.lookupChecks) jobs.push({ mid: 'embed', rows: er, keep: true });
      if (!jobs.length) return [];
      const got = await this.group(jobs);
      return list.map((_, i) => ({ r: got[i].r, wr: got[i].wr }));
    });
  }

  lookupLeft() { return this.closed ? 0 : this.ex.pgw_ndm_lookup_left(); }

  // Check values of every listed linear, once per session: { u: K x m, uw: K x n }.
  checks(lins) {
    return this.enqueue(0, async () => {
      const jobs = lins.map((li) => ({ mid: 't/' + this.matrixId(li), rows: this.K }));
      for (const li of lins) await this.handle(this.matrixId(li));       // pairs the forward matrix with it
      const lookup = !this.lookupChecks && this.N.matrices.embed;
      if (lookup) { await this.handle('embed'); jobs.push({ mid: 't/embed', rows: this.K, keep: true }); }
      const got = await this.group(jobs);
      if (lookup) this.lookupChecks = true;
      // for the transposed matrix (n x m) the mask rows are u (K x m) and the products are u W8 (K x n)
      return lins.map((_, i) => ({ u: got[i].r, uw: got[i].wr }));
    });
  }

  // Masks (and, the first time, check values) of the embedding lookup for `rows` more ids.
  refill(rows, prio) {
    return this.enqueue(prio, async () => {
      await this.handle('embed');
      if (!this.lookupChecks) {
        await this.group([{ mid: 't/embed', rows: this.K, keep: true }]);
        this.lookupChecks = true;
      }
      for (;;) {
        const left = this.ex.pgw_ndm_lookup_left();
        if (left >= rows) break;
        // on demand: only the rows that are missing; otherwise a whole group
        await this.group([{ mid: 'embed', rows: this.lean ? Math.min(this.G, rows - left) : this.G, keep: true }]);
      }
    });
  }

  prepare(want) {
    const rows = Math.min((want && want.embed) || 0, this.G);
    if (!rows || (this.lookupChecks && this.ex.pgw_ndm_lookup_left() >= rows)) return Promise.resolve();
    return this.refill(rows, 3);
  }

  // The bfloat16 embedding rows of secret token ids. One lookup at a time.
  embed(ids) {
    const run = async () => {
      if (this.dead) throw this.dead;
      const { ex } = this;
      const n = ids.length, hidden = this.meta.arch.hidden;
      if (!this.lookupChecks || ex.pgw_ndm_lookup_left() < n) await this.refill(n, 1);
      let t0 = performance.now();
      const ip = ex.pgw_ndm_alloc(n * 4);
      new Uint32Array(this.mem(), ip, n).set(ids);
      const rc = ex.pgw_ndm_lookup_prepare(ip, n);          // the mask rows are consumed here
      new Uint32Array(this.mem(), ip, n).fill(0);
      ex.pgw_ndm_free(ip, n * 4);
      this.check(rc, 'lookup');
      const x = this.out();
      this.S.client_ms += performance.now() - t0;
      const y = (await this.post('apply', { fp: this.fp, matrix: 'embed', rows: n }, x)).payload;
      t0 = performance.now();
      const yp = this.put(y), dp = ex.pgw_ndm_alloc(n * hidden * 2);
      const frc = ex.pgw_ndm_lookup_finish(yp, y.length, dp, n * hidden);   // ring check, then every byte's range
      ex.pgw_ndm_free(yp, y.length);
      let rows = null;
      if (frc === 0) rows = new Uint16Array(this.mem(), dp, n * hidden).slice();
      new Uint16Array(this.mem(), dp, n * hidden).fill(0);
      ex.pgw_ndm_free(dp, n * hidden * 2);
      this.check(frc, 'lookup reply');
      this.S.client_ms += performance.now() - t0;
      this.S.lookups += n;
      return rows;
    };
    const p = this.embedChain.then(run, run);
    this.embedChain = p.catch(() => {});
    return p;
  }

  stats() { return { ...this.S, lookup_rows_left: this.closed ? 0 : this.ex.pgw_ndm_lookup_left() }; }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.ex.pgw_ndm_close();            // wipes keys, masks, check values
    for (const j of this.queue.splice(0)) j.reject(fail('unavailable', 'The source is closed.'));
  }
}

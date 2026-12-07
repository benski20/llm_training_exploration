// TEST DOUBLE of the remote weight source (the interface of web/ndm.js, MODES.md / NDM.md). DEVELOPMENT ONLY.
//
// It protects NOTHING: it asks the development server (tools/devserver.js --rws-double, route /c/dev/rws/<op>)
// to compute W8 r, u^T W8 and the embedding rows from the model files in the clear, sending the mask seed, the
// check vectors and the token ids to it. It exists so that the page's "no model download" mode can be tested
// before the real source (lattice cryptography, another branch) is there.
//
// It cannot be enabled on a deployed page: this file is not in web/ (only the development server, started with
// --rws-double, serves it in place of /c/ndm.js), and the route it calls exists in that server only.
//
// What it keeps of the real contract: r is made in the page (the same derivation as the page's own mask
// makers: pgw_maskgen of the core, in an instance of its own, from a fresh 32-byte seed per group); every
// reply is verified before anything is returned (here: a SHA-256 the server appends, a stand-in for the real
// source's check slots and cross-checks); after a failed verification the source is dead and returns nothing.
export const kind = 'test-double';

class SourceError extends Error {
  constructor(code, message) { super(message); this.code = code; }
}

export async function open(ctx) {
  console.warn('pgw: TEST DOUBLE of the remote weight source in use. Masks, check vectors and token ids go to the development server in the clear. Not for real use.');
  const { meta, base, token, wasmUrl } = ctx;
  const a = meta.arch, nl = meta.linears.length;
  const dims = (li) => (li < nl ? meta.linears[li] : { m: a.vocab, n: a.hidden });
  const { instance } = await WebAssembly.instantiate(await (await fetch(wasmUrl)).arrayBuffer(), {});
  const ex = instance.exports;
  const st = { up: 0, down: 0, requests: 0, groups: 0, client_ms: 0, provider_ms: 0 };
  let dead = false, closed = false;

  async function call(op, head, body) {
    if (dead) throw new SourceError('integrity', 'the source stopped after a failed verification');
    if (closed) throw new SourceError('unavailable', 'closed');
    const hj = new TextEncoder().encode(JSON.stringify({ fp: meta.fingerprint, ...head }));
    const buf = new Uint8Array(4 + hj.length + (body ? body.length : 0));
    new DataView(buf.buffer).setUint32(0, hj.length, true);
    buf.set(hj, 4);
    if (body) buf.set(body, 4 + hj.length);
    const t = performance.now();
    let res;
    try {
      res = await fetch(base + 'dev/rws/' + op, { method: 'POST', cache: 'no-store', body: buf,
        headers: { Authorization: 'Bearer ' + token, 'Content-Type': 'application/octet-stream' } });
    } catch (e) { throw new SourceError('network', 'request failed'); }
    st.requests++; st.up += buf.length;
    if (res.status === 429) { const e = new SourceError('limit', 'limit'); e.retry_after_s = Number(res.headers.get('Retry-After')) || 5; throw e; }
    if (res.status === 404 || res.status === 401) throw new SourceError('unavailable', 'HTTP ' + res.status);
    if (!res.ok) throw new SourceError('network', 'HTTP ' + res.status);
    let all;
    try { all = new Uint8Array(await res.arrayBuffer()); } catch (e) { throw new SourceError('network', 'reply cut off'); }
    st.down += all.length; st.provider_ms += performance.now() - t;
    const t1 = performance.now();
    if (all.length < 32) { dead = true; throw new SourceError('integrity', 'short reply'); }
    const payload = all.subarray(0, all.length - 32);
    const want = all.subarray(all.length - 32);
    const got = new Uint8Array(await crypto.subtle.digest('SHA-256', payload));
    let diff = 0;
    for (let i = 0; i < 32; i++) diff |= got[i] ^ want[i];
    st.client_ms += performance.now() - t1;
    if (diff !== 0) { dead = true; throw new SourceError('integrity', 'a reply failed its verification'); }
    return payload;
  }

  // r for `rows` rows of every listed linear from one fresh seed, made here
  function drawR(seed, lins, rows) {
    const sp = ex.pgw_alloc(32);
    new Uint8Array(ex.memory.buffer, sp, 32).set(seed);
    ex.pgw_maskgen_init(sp, nl + 1);     // wipes the copy
    ex.pgw_free(sp, 32);
    return lins.map((li) => {
      const n = dims(li).n, len = rows * n * 4;
      const rp = ex.pgw_alloc(len), dummy = ex.pgw_alloc(8);
      const rc = ex.pgw_maskgen(li, rows, 0, n, dummy, rp, dummy);
      if (rc !== 0) throw new SourceError('unavailable', 'mask maker: code ' + rc);
      const r = new Uint32Array(ex.memory.buffer.slice(rp, rp + len));
      new Uint8Array(ex.memory.buffer, rp, len).fill(0);
      ex.pgw_free(rp, len); ex.pgw_free(dummy, 8);
      return r;
    });
  }

  return {
    async masks(lins, rows) {
      const t = performance.now();
      const seed = crypto.getRandomValues(new Uint8Array(32));
      const rs = drawR(seed, lins, rows);
      st.client_ms += performance.now() - t;
      let payload;
      try {
        payload = await call('masks', { lins, rows, seed: Array.from(seed) });
      } catch (e) { rs.forEach((r) => r.fill(0)); throw e; }
      seed.fill(0);
      let at = 0;
      const out = lins.map((li, i) => {
        const len = rows * dims(li).m * 4;
        const wr = new Uint32Array(payload.buffer.slice(payload.byteOffset + at, payload.byteOffset + at + len));
        at += len;
        return { r: rs[i], wr };
      });
      if (at !== payload.length) { dead = true; out.forEach((o) => { o.r.fill(0); o.wr.fill(0); }); throw new SourceError('integrity', 'a reply has the wrong size'); }
      st.groups++;
      return out;
    },

    async checks(lins) {
      const K = 7;
      let total = 0;
      for (const li of lins) total += K * dims(li).m * 4;
      const body = new Uint8Array(total);
      for (let at = 0; at < total; at += 65536) crypto.getRandomValues(body.subarray(at, Math.min(total, at + 65536)));
      const payload = await call('checks', { lins, k: K }, body);
      let ua = 0, wa = 0;
      const out = lins.map((li) => {
        const d = dims(li);
        const u = new Uint32Array(body.buffer.slice(ua, ua + K * d.m * 4));
        ua += K * d.m * 4;
        const uw = new Uint32Array(payload.buffer.slice(payload.byteOffset + wa, payload.byteOffset + wa + K * d.n * 4));
        wa += K * d.n * 4;
        return { u, uw };
      });
      body.fill(0);
      if (wa !== payload.length) { dead = true; throw new SourceError('integrity', 'a reply has the wrong size'); }
      return out;
    },

    async embed(ids) {
      const payload = await call('embed', { ids: Array.from(ids) });
      if (payload.length !== ids.length * a.hidden * 2) { dead = true; throw new SourceError('integrity', 'a reply has the wrong size'); }
      return new Uint16Array(payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.length));
    },

    async prepare() { /* nothing to make ahead in the double */ },
    stats: () => ({ ...st }),
    close() { closed = true; },
  };
}

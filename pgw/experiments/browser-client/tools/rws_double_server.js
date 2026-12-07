// Server half of the TEST DOUBLE of the remote weight source (tools/rws_double.js). DEVELOPMENT ONLY: it is
// loaded by tools/devserver.js when started with --rws-double and by nothing else. It computes, from the public
// model files of the assets directory and IN THE CLEAR, what the real source obtains under encryption:
//   masks:  W8 r mod 2^32 for the rows r that the page derives from the seed it sends (the core's pgw_maskgen)
//   checks: u^T W8 mod 2^32 for the vectors u the page sends
//   embed:  the bfloat16 embedding rows of the token ids the page sends
// for the 4L layer linears and the int8 LM head (index 4L, derived from the embedding table when it is tied).
// Every reply is `payload || SHA-256(payload)`; the page double checks it (the stand-in for the real source's
// verification). Heavy work runs in worker threads so that the server keeps relaying the compute channel.
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');

const K = 7;

if (!isMainThread) {
  // ---- worker thread: the kernels ----
  const { wasm, models } = workerData;        // models: fp -> { weights: SAB, head: SAB, lins: [{m, n, off, head}] }
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm), {});
  const ex = instance.exports;
  const put = (bytes) => { const p = ex.pgw_alloc(bytes.length); new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes); return p; };
  const wOf = (md, li) => {
    const l = md.lins[li];
    return new Uint8Array(l.head ? md.head : md.weights, l.off, l.m * l.n);
  };
  parentPort.on('message', (job) => {
    try {
      const md = models[job.fp];
      const out = [];
      if (job.op === 'masks') {
        for (const li of job.lins) {
          const l = md.lins[li];
          // the same seed and the same call as the page: the same r; here with the weights, so W8 r comes out
          const sp = put(job.seed);
          ex.pgw_maskgen_init(sp, md.lins.length);
          ex.pgw_free(sp, 32);
          const w = wOf(md, li);
          const wp = put(w);
          const rLen = job.rows * l.n * 4, wrLen = job.rows * l.m * 4;
          const rp = ex.pgw_alloc(rLen), wrp = ex.pgw_alloc(wrLen);
          const rc = ex.pgw_maskgen(li, job.rows, l.m, l.n, wp, rp, wrp);
          if (rc !== 0) throw new Error('maskgen ' + rc);
          out.push(ex.memory.buffer.slice(wrp, wrp + wrLen));
          ex.pgw_free(wp, w.length); ex.pgw_free(rp, rLen); ex.pgw_free(wrp, wrLen);
        }
      } else if (job.op === 'checks') {
        for (let i = 0; i < job.lins.length; i++) {
          const l = md.lins[job.lins[i]];
          const w = new Int8Array(wOf(md, job.lins[i]).buffer, wOf(md, job.lins[i]).byteOffset, l.m * l.n);
          const u = new Int32Array(job.u[i]);
          const uw = new Int32Array(K * l.n);
          for (let k = 0; k < K; k++) {
            const acc = uw.subarray(k * l.n, (k + 1) * l.n);
            for (let j = 0; j < l.m; j++) {
              const uj = u[k * l.m + j], row = j * l.n;
              for (let c = 0; c < l.n; c++) acc[c] = (acc[c] + Math.imul(uj, w[row + c])) | 0;
            }
          }
          out.push(uw.buffer);
        }
      }
      parentPort.postMessage({ id: job.id, out }, out);
    } catch (e) {
      parentPort.postMessage({ id: job.id, error: String(e && e.message ? e.message : e) });
    }
  });
} else {
  // ---- main thread ----
  const bf16 = (() => { const f = new Float32Array(1), u = new Uint32Array(f.buffer); return (v) => { u[0] = v << 16; return f[0]; }; })();
  const rte = (x) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; };   // round half to even

  function loadBlob(dir, blob) {
    const sab = new SharedArrayBuffer(blob.bytes);
    const out = new Uint8Array(sab);
    let at = 0;
    for (const p of blob.pieces) {
      const b = fs.readFileSync(path.join(dir, p.file));
      if (crypto.createHash('sha256').update(b).digest('hex') !== p.sha256) throw new Error('model file does not match the manifest: ' + p.file);
      out.set(b, at); at += b.length;
    }
    return sab;
  }

  // The int8 head of a tied model, as the engine and the page derive it: per row s = amax / 127, q = rte(v / s).
  function deriveHead(embed, vocab, hidden) {
    const e = new Uint16Array(embed);
    const sab = new SharedArrayBuffer(vocab * hidden);
    const h = new Int8Array(sab);
    const row = new Float64Array(hidden);
    for (let j = 0; j < vocab; j++) {
      let amax = 0;
      for (let i = 0; i < hidden; i++) { const v = bf16(e[j * hidden + i]); row[i] = v; const f = Math.abs(v); if (f > amax) amax = f; }
      const s = amax > 0 ? amax / 127 : 1;
      for (let i = 0; i < hidden; i++) h[j * hidden + i] = Math.max(-127, Math.min(127, rte(row[i] / s)));
    }
    return sab;
  }

  function createDouble(assetsDir, wasmPath, threads) {
    const models = {};
    const metas = {};
    for (const f of fs.readdirSync(assetsDir).filter((x) => /^manifest(\..+)?\.json$/.test(x))) {
      const m = JSON.parse(fs.readFileSync(path.join(assetsDir, f)));
      if (!m.head || !m.modes || !m.modes.thin) continue;
      const weights = loadBlob(assetsDir, m.blobs.weights);
      const embed = loadBlob(assetsDir, m.blobs.embed);
      const a = m.arch;
      const head = m.blobs.head ? loadBlob(assetsDir, m.blobs.head) : deriveHead(embed, a.vocab, a.hidden);
      const lins = m.linears.map((l) => ({ m: l.m, n: l.n, off: l.w_off, head: false }));
      lins.push({ m: a.vocab, n: a.hidden, off: 0, head: true });
      models[m.fingerprint] = { weights, head, lins };
      metas[m.fingerprint] = { embed: new Uint8Array(embed), a, lins };
    }
    const wasm = fs.readFileSync(wasmPath);
    const workers = [];
    const waiting = new Map();
    let seq = 0;
    for (let i = 0; i < (threads || 2); i++) {
      const w = new Worker(__filename, { workerData: { wasm, models } });
      w.on('message', (m) => { const p = waiting.get(m.id); waiting.delete(m.id); if (p) (m.error ? p.bad(new Error(m.error)) : p.ok(m.out)); });
      w.unref();
      workers.push(w);
    }
    const run = (w, job) => new Promise((ok, bad) => { const id = ++seq; waiting.set(id, { ok, bad }); w.postMessage({ ...job, id }); });
    const stats = { requests: 0, mask_rows: 0, head_rows: 0, bytes_up: 0, bytes_down: 0, ms: 0, groups: 0 };

    // body: 4-byte length, JSON header, binary rest. Returns the payload (Buffer) or throws { status }.
    async function handle(op, body) {
      const t0 = Date.now();
      stats.requests++; stats.bytes_up += body.length;
      const hl = body.readUInt32LE(0);
      const head = JSON.parse(body.subarray(4, 4 + hl).toString());
      const rest = body.subarray(4 + hl);
      const md = metas[head.fp];
      if (!md) throw { status: 404 };
      const nl = md.lins.length - 1;
      let payload;
      if (op === 'embed') {
        const rb = md.a.hidden * 2;
        const ids = head.ids;
        if (!Array.isArray(ids) || ids.some((t) => !(t >= 0 && t < md.a.vocab))) throw { status: 400 };
        payload = Buffer.alloc(ids.length * rb);
        ids.forEach((t, i) => payload.set(md.embed.subarray(t * rb, (t + 1) * rb), i * rb));
      } else if (op === 'masks' || op === 'checks') {
        const lins = head.lins;
        if (!Array.isArray(lins) || lins.some((li) => !(li >= 0 && li <= nl))) throw { status: 400 };
        // split the linears over the worker threads by cost, keep the order of the reply
        const cost = (li) => md.lins[li].m * md.lins[li].n;
        const parts = workers.map(() => ({ idx: [], cost: 0 }));
        lins.map((li, i) => i).sort((x, y) => cost(lins[y]) - cost(lins[x])).forEach((i) => {
          const p = parts.reduce((b, q) => (q.cost < b.cost ? q : b));
          p.idx.push(i); p.cost += cost(lins[i]);
        });
        let u = null;
        if (op === 'checks') {
          u = []; let at = 0;
          for (const li of lins) { const len = K * md.lins[li].m * 4; const ab = new ArrayBuffer(len); new Uint8Array(ab).set(rest.subarray(at, at + len)); u.push(ab); at += len; }
          if (at !== rest.length) throw { status: 400 };
        } else {
          if (!(head.rows >= 1 && head.rows <= 64) || !Array.isArray(head.seed) || head.seed.length !== 32) throw { status: 400 };
          stats.groups++;
          if (lins.includes(0)) stats.mask_rows += head.rows;
          if (lins.includes(nl)) stats.head_rows += head.rows;
        }
        const outs = new Array(lins.length);
        await Promise.all(parts.map(async (p, wi) => {
          if (!p.idx.length) return;
          const job = op === 'masks' ? { op, fp: head.fp, lins: p.idx.map((i) => lins[i]), rows: head.rows, seed: Uint8Array.from(head.seed) }
            : { op, fp: head.fp, lins: p.idx.map((i) => lins[i]), u: p.idx.map((i) => u[i]) };
          const res = await run(workers[wi], job);
          p.idx.forEach((i, k) => { outs[i] = Buffer.from(res[k]); });
        }));
        payload = Buffer.concat(outs);
      } else {
        throw { status: 404 };
      }
      stats.ms += Date.now() - t0;
      stats.bytes_down += payload.length + 32;
      return payload;
    }
    return { handle, stats, close: () => Promise.all(workers.map((w) => w.terminate())) };
  }

  module.exports = { createDouble };
}

// A background mask maker (streaming path). It has its own WebAssembly instance and its own 32-byte seed from
// crypto.getRandomValues, reads the public int8 weights of one linear at a time from this browser's storage,
// computes single-use masks r and W8 r for a batch of rows, and hands them to the client worker of the same
// page (transferred, then wiped here). Nothing leaves the page.
import { PieceStore, BlobReader } from './store.js';

let ex = null, mem = null, reader = null, lins = null, wPtr = 0;

async function init(m) {
  const { instance } = await WebAssembly.instantiate(await (await fetch(m.wasmUrl)).arrayBuffer(), {});
  ex = instance.exports;
  mem = ex.memory;
  const seedPtr = ex.pgw_alloc(32);
  crypto.getRandomValues(new Uint8Array(mem.buffer, seedPtr, 32));
  ex.pgw_maskgen_init(seedPtr, m.count);   // wipes the seed bytes at seedPtr
  ex.pgw_free(seedPtr, 32);
  lins = m.linears;
  reader = new BlobReader(await PieceStore.open(m.fingerprint), m.weights);
  wPtr = ex.pgw_alloc(Math.max(...lins.map((l) => l.m * l.n)));
  self.postMessage({ type: 'ready' });
}

async function make(rows) {
  const t0 = performance.now();
  let readMs = 0;
  for (const l of lins) {      // the linears the provider computes (the others need no masks)
    const li = l.li;
    const t = performance.now();
    const parts = await reader.read(l.w_off, l.m * l.n);
    let at = 0;
    for (const p of parts) { new Uint8Array(mem.buffer, wPtr + at, p.length).set(p); at += p.length; }
    readMs += performance.now() - t;
    const rLen = rows * l.n * 4, wrLen = rows * l.m * 4;
    const rPtr = ex.pgw_alloc(rLen), wrPtr = ex.pgw_alloc(wrLen);
    const rc = ex.pgw_maskgen(li, rows, l.m, l.n, wPtr, rPtr, wrPtr);
    if (rc !== 0) throw new Error('mask maker: code ' + rc);
    const r = mem.buffer.slice(rPtr, rPtr + rLen), wr = mem.buffer.slice(wrPtr, wrPtr + wrLen);
    new Uint8Array(mem.buffer, rPtr, rLen).fill(0);
    new Uint8Array(mem.buffer, wrPtr, wrLen).fill(0);
    ex.pgw_free(rPtr, rLen);
    ex.pgw_free(wrPtr, wrLen);
    self.postMessage({ type: 'masks', li, rows, r, wr }, [r, wr]);   // transferred: no copy stays here
  }
  self.postMessage({ type: 'batch', rows, ms: performance.now() - t0, read_ms: readMs });
}

let chain = Promise.resolve();
self.onmessage = (ev) => {
  const m = ev.data;
  chain = chain.then(() => (m.type === 'init' ? init(m) : make(m.rows)))
    .catch((e) => self.postMessage({ type: 'error', message: String(e && e.message ? e.message : e) }));
};

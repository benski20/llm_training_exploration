// A local-linear worker (streaming path, large models). The linears the page computes itself (attention and
// down) need their public int8 weights at hand; for a large model they do not fit in the client's WebAssembly
// memory. Each of these workers holds one range of the output rows of every local linear in its own
// WebAssembly memory and computes its part of W8 xq (exact integer arithmetic) when the client worker asks.
// The quantized activations it receives are plaintext: they stay inside the page (worker to worker).
import { PieceStore, BlobReader } from './store.js';

let ex = null, mem = null;
const held = new Map();   // linear index -> { ptr, rows (output rows held), n }

async function init(m) {
  const { instance } = await WebAssembly.instantiate(await (await fetch(m.wasmUrl)).arrayBuffer(), {});
  ex = instance.exports;
  mem = ex.memory;
  const reader = new BlobReader(await PieceStore.open(m.fingerprint), m.weights);
  for (const l of m.linears) {
    const j0 = Math.floor(l.m * m.part / m.parts), j1 = Math.floor(l.m * (m.part + 1) / m.parts);
    const bytes = (j1 - j0) * l.n;
    const ptr = ex.pgw_alloc(bytes);
    let at = 0;
    for (const p of await reader.read(l.w_off + j0 * l.n, bytes)) { new Uint8Array(mem.buffer, ptr + at, p.length).set(p); at += p.length; }
    held.set(l.li, { ptr, rows: j1 - j0, n: l.n });
  }
  self.postMessage({ type: 'ready', bytes: mem.buffer.byteLength });
}

function mul(m) {
  const h = held.get(m.li);
  const xq = new Uint8Array(m.xq);
  const xPtr = ex.pgw_alloc(xq.length), oLen = m.rows * h.rows * 4, oPtr = ex.pgw_alloc(oLen);
  new Uint8Array(mem.buffer, xPtr, xq.length).set(xq);
  ex.pgw_w8_xq(h.ptr, h.rows, h.n, xPtr, m.rows, oPtr);
  const y = mem.buffer.slice(oPtr, oPtr + oLen);
  new Uint8Array(mem.buffer, xPtr, xq.length).fill(0);
  new Uint8Array(mem.buffer, oPtr, oLen).fill(0);
  xq.fill(0);
  ex.pgw_free(xPtr, xq.length);
  ex.pgw_free(oPtr, oLen);
  self.postMessage({ type: 'y', id: m.id, y }, [y]);
}

let chain = Promise.resolve();
self.onmessage = (ev) => {
  const m = ev.data;
  chain = chain.then(() => (m.type === 'init' ? init(m) : mul(m)))
    .catch((e) => self.postMessage({ type: 'error', message: String(e && e.message ? e.message : e) }));
};

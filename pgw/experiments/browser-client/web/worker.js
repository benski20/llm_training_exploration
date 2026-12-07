// The worker that holds the client: the visitor's key, the masks, the conversation's key/value cache and the
// connection to the compute channel all live here, off the page's main thread. The page (app.js) sends text and
// receives text; nothing in this worker is stored anywhere.
import { Client, ClientError, sha256Hex } from './client.js';

const client = new Client({});
let session = null;       // { token, wsUrl, limits }
let chain = Promise.resolve();
const post = (m) => self.postMessage(m);
const fail = (e, during, id) => {
  const known = e instanceof ClientError;
  post({ type: 'error', during, id, code: known ? e.code : 'internal', limit: e.limit || null,
    message: known ? e.message : 'Something went wrong in this page: ' + (e && e.message ? e.message : String(e)) });
};

async function init(m) {
  const t0 = performance.now();
  const base = m.base;
  const res = await fetch(base + 'config', { cache: 'no-store' });
  if (!res.ok) throw new ClientError('config', 'The service is not available right now. Please try again later.');
  let config = await res.json();
  if (Array.isArray(config.models) && config.models.length) {
    // several models on offer: the one the visitor picked (default: the first)
    const pick = config.models.find((x) => x.model === m.model) || config.models[0];
    config = { ...config, ...pick };
  }
  config.manifest = new URL(config.manifest, base).href;
  const assetsBase = config.manifest.slice(0, config.manifest.lastIndexOf('/') + 1);
  const wsUrl = base.replace(/^http/, 'ws') + 'stream';
  session = { token: m.token, wsUrl, limits: config.limits || {} };
  // check the session first: a refused token should not cost a download
  Object.assign(session.limits, await client.connect(wsUrl, m.token));
  let last = 0;
  await client.load({
    config, assetsBase, wasmUrl: base + 'pgw_web_core.wasm',
    maxPos: session.limits.max_context_tokens || 0,
    stream: m.stream, workers: m.workers, localWorkers: m.lworkers, local: m.local, rows: m.rows, draft: m.draft,
    mode: m.mode, base, token: m.token, ondemand: m.ondemand, ahead: m.ahead, warm: m.warm,
    onMasks: (st) => post({ type: 'masks', ...st }),
    torchVec: m.torchvec,   // float32 lanes of torch's sum in the native reference's final norm (default 8, as measured)
    onProgress: (p) => {
      const now = performance.now();
      if (p.phase === 'files' && p.done < p.total && now - last < 100) return;
      last = now;
      post({ type: 'progress', ...p });
    },
  });
  const S = client.stats;
  post({ type: 'ready', model: client.meta.model, ring: client.meta.ring, fingerprint: client.meta.fingerprint,
    manifest_sha256: S.manifest_sha256, limits: session.limits, max_pos: client.maxPos,
    trips_per_token: client.trips, local: client.local, rows: client.rows, draft: S.draft, sampling: client.meta.sampling || {}, mode: S.mode, source: S.source || null, ondemand: !!S.ondemand, mask_workers: S.mask_workers || 0, local_workers: S.local_workers || 0,
    stats: { startup_ms: performance.now() - t0, download_bytes: S.download_bytes, cached_bytes: S.cached_bytes,
      total_bytes: S.total_bytes, t: S.t, wasm_memory_bytes: S.wasm_memory_bytes, layers: client.meta.arch.layers, isolated: self.crossOriginIsolated } });
  client.idleFill();
}

// The dummy passes that keep the schedule fixed with several rows per pass (client.js, drain). The visitor's
// answer is already on the page; a lost connection leaves them owed, and they run before the next message.
async function drain(id) {
  let d = { passes: 0, ms: 0, owed: client.owed };
  try {
    d = await client.drain();
  } catch (e) {
    if (e instanceof ClientError && e.code === 'integrity') throw e;
    d = { passes: 0, ms: 0, owed: client.owed, failed: true };
  }
  if (id !== undefined && client.rows > 1) post({ type: 'drained', id, ...d });
}

async function chat(m) {
  if (!client.connected()) Object.assign(session.limits, await client.connect(session.wsUrl, session.token));
  await drain();
  const o = { ...m.opts, limits: session.limits };
  const r = await client.chat(m.text, o, (t) => post({ type: 'token', id: m.id, ...t }));
  if (r.first_logits) r.first_logits_sha256 = await sha256Hex(r.first_logits.buffer);
  delete r.first_logits;
  r.masks_left = client.masksLeft();
  r.mask_wait_ms = client.stats.t.mask_wait_ms || 0;
  r.mask_batches = client.stats.mask_batches || [];
  r.wasm_memory_bytes = client.stats.wasm_memory_bytes;
  r.position = client.ex.pgw_position();
  if (client.mode === 'thin') r.masks = client.maskState({});
  post({ type: 'done', id: m.id, result: r });
  await drain(m.id);
}

self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'stop') { client.stop(); return; }   // not queued: it must reach a running turn
  chain = chain.then(async () => {
    try {
      if (m.type === 'init') await init(m);
      else if (m.type === 'chat') await chat(m);
      else if (m.type === 'new') { client.newConversation(); post({ type: 'reset' }); }
    } catch (e) {
      fail(e, m.type, m.id);
    }
    if (client.ex) client.idleFill();
  });
};

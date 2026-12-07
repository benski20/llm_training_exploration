// Serve the page (with cross-origin isolation headers) and drive it in headless Chromium.
//   node tools/run.js --assets /dev/shm/bc/assets --wasm /dev/shm/bc/target/wasm32-unknown-unknown/release/pgw_web_core.wasm \
//        --ws ws://127.0.0.1:18555/pgw/v1/stream [--prompt "..."] [--tokens 8] [--tamper] [--ref ref.json]
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const flag = (k) => process.argv.includes('--' + k);
const WEB = path.join(__dirname, '..', 'web');
const ASSETS = arg('assets');
const WASM = arg('wasm');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };

const server = http.createServer((req, res) => {
  const u = new URL(req.url, 'http://x');
  let f;
  if (u.pathname === '/pgw_web_core.wasm') f = WASM;
  else if (u.pathname.startsWith('/assets/')) f = path.join(ASSETS, path.basename(u.pathname));
  else f = path.join(WEB, u.pathname === '/' ? 'index.html' : path.basename(u.pathname));
  fs.stat(f, (err, st) => {
    if (err) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, {
      'Content-Type': TYPES[path.extname(f)] || 'application/octet-stream',
      'Content-Length': st.size,
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Resource-Policy': 'same-origin',
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(f).pipe(res);
  });
});

(async () => {
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage();
  page.on('console', (m) => console.error('[page]', m.text()));
  page.on('pageerror', (e) => console.error('[pageerror]', String(e)));
  const qs = new URLSearchParams({ auto: '1', ws: arg('ws', 'ws://127.0.0.1:18555/pgw/v1/stream'),
    tokens: arg('tokens', '8'), prompt: arg('prompt', 'What is the capital of France? Answer in one word.'),
    torchvec: arg('torchvec', '16'), maxpos: arg('maxpos', '160') });
  if (flag('tamper')) qs.set('tamper', '1');
  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${port}/?${qs}`);
  await page.waitForFunction(() => window.__result !== undefined, null, { timeout: 30 * 60 * 1000 });
  const out = await page.evaluate(() => window.__result);
  out.wall_ms = Date.now() - t0;
  await browser.close();
  server.close();
  const s = out.stats;
  const trips = s.trips || [];
  const dec = trips.filter((p) => p.rows === 1);
  const sum = (a, k) => a.reduce((x, p) => x + p[k], 0);
  const summary = { ok: out.ok, error: out.error, isolated: out.isolated, wall_ms: out.wall_ms, t: s.t,
    download_MB: +(s.download_bytes / 1e6).toFixed(1), wasm_KB: +(s.wasm_bytes / 1e3).toFixed(1),
    wasm_memory_MB: +(s.wasm_memory_bytes / 1e6).toFixed(0), js_heap_MB: out.js_heap ? +(out.js_heap / 1e6).toFixed(0) : null,
    mask_slots: s.mask_slots, passes: trips.length };
  if (trips.length) {
    const p0 = trips[0];
    summary.prompt_pass = { rows: p0.rows, trips: p0.trips, total_ms: +p0.total_ms.toFixed(0), client_ms: +(p0.prep_ms + p0.finish_ms + p0.head_ms).toFixed(0),
      up_MB: +(p0.up / 1e6).toFixed(2), down_MB: +(p0.down / 1e6).toFixed(2) };
  }
  if (dec.length) {
    const n = dec.length, tr = sum(dec, 'trips');
    summary.decode = { tokens: n, trips_per_token: tr / n, tok_per_s: +(n / (sum(dec, 'total_ms') / 1e3)).toFixed(2),
      ms_per_token: +(sum(dec, 'total_ms') / n).toFixed(1),
      client_ms_per_trip: +((sum(dec, 'prep_ms') + sum(dec, 'finish_ms')) / tr).toFixed(3),
      head_ms_per_token: +(sum(dec, 'head_ms') / n).toFixed(1),
      wait_ms_per_trip: +(sum(dec, 'net_ms') / tr).toFixed(3), provider_ms_per_trip: +(sum(dec, 'provider_ms') / tr).toFixed(3),
      up_MB_per_token: +(sum(dec, 'up') / n / 1e6).toFixed(3), down_MB_per_token: +(sum(dec, 'down') / n / 1e6).toFixed(3) };
  }
  if (out.ok) {
    summary.tokens = out.result.tokens; summary.text = out.result.text;
    const refFile = arg('ref');
    if (refFile) {
      const ref = JSON.parse(fs.readFileSync(refFile));
      summary.prompt_ids_equal = JSON.stringify(ref.prompt_ids) === JSON.stringify(out.result.prompt_ids);
      summary.tokens_equal_native = JSON.stringify(ref.tokens) === JSON.stringify(out.result.tokens);
      summary.first_logits_bit_identical = ref.logits_sha256[0] === out.result.first_logits_sha256;
    }
  }
  console.log(JSON.stringify(summary, null, 1));
  process.exit(out.ok ? 0 : 1);
})().catch((e) => { console.error(e); process.exit(2); });

// Load test of the page with synthetic model files of a large model's shapes (tools/synth_assets.py): download,
// verify, store in OPFS, build the head and the check values, load the local-linear workers, make mask batches.
// No provider can serve the synthetic model: the prompt at the end stops at its first round trip (expected),
// after the embedding lookup, the local attention linears of layer 0 and the mask import have run.
//
//   node tools/run_synth.js --assets /dev/shm/bc/synth --profile /dev/shm/bc/synth-profile [--upstream ws://...]
const fs = require('fs');
const { execSync } = require('child_process');
const { chromium } = require('playwright');
const { startServer } = require('./devserver.js');

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const r1 = (x) => Math.round(x * 10) / 10;
const rssMB = () => {
  try {
    return Math.round(execSync('ps -eo rss,args').toString().split('\n').filter((l) => /chrom|headless_shell/i.test(l))
      .reduce((s, l) => s + Number(l.trim().split(/\s+/)[0] || 0), 0) / 1024);
  } catch (e) { return null; }
};

(async () => {
  const srv = await startServer({ assets: arg('assets'), upstream: arg('upstream') });
  const man = JSON.parse(fs.readFileSync(arg('assets') + '/manifest.json'));
  const ctx = await chromium.launchPersistentContext(arg('profile'), { headless: true });
  const page = ctx.pages()[0] || await ctx.newPage();
  page.on('pageerror', (e) => console.error('[pageerror]', String(e)));
  page.on('console', (m) => { if (m.type() === 'error') console.error('[console]', m.text()); });
  const t0 = Date.now();
  await page.goto(srv.url + '?temperature=0&max_tokens=2');
  await page.waitForFunction(() => window.__pgw && window.__pgw.state);
  const note = await page.evaluate(() => window.__pgw.state === 'signup' ? new Promise((r) => setTimeout(() => r(document.getElementById('signup-note').textContent), 1500)) : null);
  if (note !== null) { await page.fill('#email', 'synth@example.com'); await page.click('#start'); }
  let peak = 0, last = '';
  for (;;) {
    const s = await page.evaluate(() => ({ ready: window.__pgw.ready, errors: window.__pgw.errors, text: document.getElementById('loading-text').textContent }));
    peak = Math.max(peak, rssMB() || 0);
    if (s.ready || s.errors.length) break;
    if (s.text.slice(0, 24) !== last) { last = s.text.slice(0, 24); console.error(`[${Math.round((Date.now() - t0) / 1e3)} s] ${s.text}`); }
    await page.waitForTimeout(1000);
  }
  const st = await page.evaluate(() => window.__pgw);
  if (!st.ready) { console.log(JSON.stringify({ ok: false, error: st.errors[0] })); await ctx.close(); await srv.close(); process.exit(1); }
  const S = st.ready.stats;
  const ready_s = (Date.now() - t0) / 1e3;
  await page.waitForTimeout(Number(arg('settle-s', '20')) * 1000);       // let the mask workers fill the ring
  peak = Math.max(peak, rssMB() || 0);
  await page.fill('#input', 'Hello');
  await page.press('#input', 'Enter');
  await page.waitForFunction(() => window.__pgw.turns.length > 0 || window.__pgw.errors.length > 0, null, { timeout: 0 });
  const end = await page.evaluate(() => window.__pgw);
  peak = Math.max(peak, rssMB() || 0);
  const est = await page.evaluate(() => navigator.storage.estimate());
  const L = man.arch.layers;
  console.log(JSON.stringify({
    ok: true, model: st.ready.model, layers: L, total_GB: Math.round(man.total_bytes / 1e7) / 100, signup_note: note,
    mode: st.ready.mode, trips_per_token: st.ready.trips_per_token, mask_workers: st.ready.mask_workers, local_workers: st.ready.local_workers,
    ready_s: r1(ready_s), files_s: r1(S.t.files_ms / 1e3), download_GB: Math.round(S.download_bytes / 1e7) / 100, from_storage_GB: Math.round(S.cached_bytes / 1e7) / 100,
    derive_head_s: r1(S.t.derive_head_ms / 1e3), check_values_s: r1(S.t.check_values_ms / 1e3), check_values_s_per_layer: r1(S.t.check_values_ms / 1e3 / L * 10) / 10,
    client_wasm_memory_MB: Math.round(S.wasm_memory_bytes / 1e6), browser_rss_peak_MB: peak, storage_used_GB: Math.round((est.usage || 0) / 1e7) / 100,
    prompt_stops_at_first_round_trip: end.errors.length ? end.errors[end.errors.length - 1] : 'no error (unexpected)',
  }, null, 1));
  await ctx.close();
  await srv.close();
})().catch((e) => { console.error(e); process.exit(2); });

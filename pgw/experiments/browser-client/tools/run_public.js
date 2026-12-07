// Drive a DEPLOYED page in headless Chromium: sign up, pick a model, wait for the one-time download, ask the
// first prompt of a native reference greedily and compare the tokens. For the real large-model validation.
//
//   node tools/run_public.js --url https://HOST/c/ --email you@example.com --ref ref.json
//        [--model qwen2.5-7b-instruct] [--profile /data/chromium-profile] [--timeout-min 240]
//        [--torchvec N] [--stream 1] [--local 11] [--workers N] [--lworkers N] [--shots DIR] [--headed]
//
// --profile: a directory on a disk with room for the model files (the browser stores them in its profile:
//            8.5 GB for a 7B model). A second run with the same profile is a return visit (no download).
// --torchvec: float32 lanes of torch's sum on the machine that made ref.json (default 8; tools/check_final_norm.py
//            tells whether that holds there); the final norm of the native reference is torch's (README).
// ref.json: python tools/reference.py --pack PACK --tokens 8 --case "..." --out ref.json  (same ring as the page)
// Exit code 0 only if prompt ids and tokens equal the reference.
const fs = require('fs');
const path = require('path');
const os = require('os');
const { chromium } = require('playwright');

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const flag = (k) => process.argv.includes('--' + k);
if (!arg('url') || !arg('email') || !arg('ref')) { console.error('usage: see the head of this file'); process.exit(2); }
const REF = JSON.parse(fs.readFileSync(arg('ref')));
const ref = REF.cases[Number(arg('case', '0'))].turns[0];
const r1 = (x) => Math.round(x * 10) / 10;

(async () => {
  const q = new URLSearchParams({ temperature: '0', max_tokens: String(REF.max_tokens), logits: '1' });
  for (const k of ['torchvec', 'stream', 'local', 'workers', 'lworkers']) if (arg(k)) q.set(k, arg(k));
  const profile = arg('profile', fs.mkdtempSync(path.join(os.tmpdir(), 'pgw-profile-')));
  const ctx = await chromium.launchPersistentContext(profile, { headless: !flag('headed'), viewport: { width: 1100, height: 800 }, deviceScaleFactor: 2 });
  const page = ctx.pages()[0] || await ctx.newPage();
  const problems = [];
  page.on('console', (m) => { if (m.type() === 'error') problems.push(m.text()); });
  page.on('pageerror', (e) => problems.push('pageerror: ' + String(e)));
  const t0 = Date.now();
  await page.goto(arg('url') + '?' + q);
  await page.waitForFunction(() => window.__pgw && window.__pgw.state);
  if (await page.evaluate(() => window.__pgw.state) === 'signup') {
    const model = arg('model');
    if (model) {
      await page.waitForSelector('#models:not([hidden])', { timeout: 30e3 }).catch(() => {});
      const radio = await page.$(`#models input[value="${model}"]`);
      if (!radio) { console.error('the page does not offer ' + model + ' (is it in /c/config "models"?)'); process.exit(2); }
      if (await radio.isDisabled()) { console.error('the page refuses ' + model + ' on this machine: ' + await page.textContent('#models')); process.exit(2); }
      await radio.check();
    }
    await page.fill('#email', arg('email'));
    await page.click('#start');
  }
  const deadline = Date.now() + Number(arg('timeout-min', '240')) * 60e3;
  let last = '';
  for (;;) {
    const s = await page.evaluate(() => ({ ready: !!window.__pgw.ready, errors: window.__pgw.errors, text: document.getElementById('loading-text').textContent, signup: document.getElementById('signup-error').textContent }));
    if (s.ready) break;
    if (s.errors.length || s.signup) { console.error('the page stopped: ' + (s.signup || s.errors[0].message)); process.exit(1); }
    if (Date.now() > deadline) { console.error('timeout while: ' + s.text); process.exit(1); }
    if (s.text !== last) { last = s.text; console.error(`[${Math.round((Date.now() - t0) / 1e3)} s] ${s.text}`); }
    await page.waitForTimeout(5000);
  }
  const ready = await page.evaluate(() => window.__pgw.ready);
  const startup = (Date.now() - t0) / 1e3;
  console.error(`[${Math.round(startup)} s] ready: ${ready.model}, ${ready.mode}, ${ready.trips_per_token} trips per token`);
  await page.fill('#input', ref.user);
  await page.press('#input', 'Enter');
  await page.waitForFunction(() => window.__pgw.turns.length > 0 || window.__pgw.errors.length > 0, null, { timeout: 0 });
  const s = await page.evaluate(() => window.__pgw);
  if (arg('shots')) { fs.mkdirSync(arg('shots'), { recursive: true }); await page.screenshot({ path: path.join(arg('shots'), 'public-chat.png') }); }
  const turn = s.turns[0];
  const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const S = ready.stats;
  const out = {
    url: arg('url'), model: ready.model, ring: ready.ring, fingerprint: ready.fingerprint, fingerprint_equals_reference: ready.fingerprint === REF.fingerprint,
    mode: ready.mode, local: ready.local, trips_per_token: ready.trips_per_token, mask_workers: ready.mask_workers, local_workers: ready.local_workers,
    startup_s: r1(startup), download_GB: Math.round(S.download_bytes / 1e7) / 100, from_browser_storage_GB: Math.round(S.cached_bytes / 1e7) / 100,
    files_s: r1(S.t.files_ms / 1e3), derive_head_s: r1(S.t.derive_head_ms / 1e3), check_values_s: r1(S.t.check_values_ms / 1e3),
    client_wasm_memory_MB: Math.round(S.wasm_memory_bytes / 1e6), bundle_sha256: s.bundle_sha256, manifest_sha256: ready.manifest_sha256,
    error: turn ? null : s.errors[0],
  };
  if (turn) {
    Object.assign(out, {
      text: turn.text, reference_text: ref.text, prompt_ids_equal: eq(turn.prompt_ids, ref.prompt_ids), tokens_equal_native: eq(turn.tokens, ref.tokens),
      first_logits_bit_identical: turn.first_logits_sha256 === ref.logits_sha256[0],
      first_token_s: r1(turn.ttft_ms / 1e3), prompt_rows: turn.feed_rows, mask_wait_s: r1(turn.mask_wait_ms / 1e3), mask_batches: (turn.mask_batches || []).slice(0, 6),
      decode: turn.decode && { tokens: turn.decode.tokens, tok_per_s: Math.round(turn.decode.tok_per_s * 100) / 100, wait_ms_per_trip: r1(turn.decode.wait_ms_per_trip),
        local_ms_per_token: Math.round(turn.decode.local_ms_per_token), head_ms_per_token: Math.round(turn.decode.head_ms_per_token),
        up_MB_per_token: Math.round(turn.decode.up_bytes_per_token / 1e4) / 100, down_MB_per_token: Math.round(turn.decode.down_bytes_per_token / 1e4) / 100 },
    });
  }
  out.console_errors = problems;
  console.log(JSON.stringify(out, null, 1));
  await ctx.close();
  process.exit(turn && out.prompt_ids_equal && out.tokens_equal_native ? 0 : 1);
})().catch((e) => { console.error(e); process.exit(2); });

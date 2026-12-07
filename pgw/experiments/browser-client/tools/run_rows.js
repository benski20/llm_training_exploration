// Several rows per decode pass (?rows=N) in headless Chromium: exactness, the fixed schedule, and speed.
//
//   node tools/run_rows.js --assets /dev/shm/bc/assets --ref /dev/shm/bc/ref_speed.json --rows 2 \
//        [--upstream ws://127.0.0.1:18571/pgw/v1/stream] [--draft lookup] [--cases 0,1] [--temperature 0.7] [--label text]
//
// ref.json comes from tools/reference.py (any number of single-turn cases). For every case, in a new chat, with
// greedy decoding: the prompt ids, the tokens and the first logits must equal the native reference; the page
// must have sent exactly `trips x (prompt passes + tokens - 1)` requests once its dummy passes are done (one
// decode pass per generated token, whatever the drafts did). Exit code 0 only if all of that holds.
// With --temperature the answers are sampled: nothing is compared with the reference, the schedule still is.
// Put benchmarks/shaped_link.py between this script and the provider (--upstream) for a home line.
const fs = require('fs');
const { chromium } = require('playwright');
const { startServer } = require('./devserver.js');

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const REF = JSON.parse(fs.readFileSync(arg('ref')));
const ROWS = Number(arg('rows', '2'));
const TEMP = Number(arg('temperature', '0'));
const CASES = arg('cases') ? arg('cases').split(',').map(Number) : REF.cases.map((c, i) => i);
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const r2 = (x) => Math.round(x * 100) / 100;

(async () => {
  const srv = await startServer({ assets: arg('assets'), upstream: arg('upstream'), wasm: arg('wasm'), web: arg('web'), testHooks: true });
  const browser = await chromium.launch({ headless: true });
  const page = await (await browser.newContext()).newPage();
  const problems = [];
  page.on('console', (m) => { if (m.type() === 'error') problems.push(m.text()); });
  page.on('pageerror', (e) => problems.push('pageerror: ' + String(e)));
  await page.goto(srv.url + `?temperature=${TEMP}&max_tokens=${REF.max_tokens}&logits=1&rows=${ROWS}` + (arg('draft') ? '&draft=' + arg('draft') : ''));
  await page.fill('#email', 'rows@example.com');
  await page.click('#start');
  await page.waitForFunction(() => window.__pgw && (window.__pgw.ready || window.__pgw.errors.length), null, { timeout: 20 * 60e3 });
  const st = await page.evaluate(() => window.__pgw);
  if (!st.ready) { console.log(JSON.stringify({ ok: false, error: st.errors })); process.exit(1); }
  const trips = st.ready.trips_per_token;
  const out = { label: arg('label', ''), rows: st.ready.rows, draft: st.ready.draft, temperature: TEMP, trips_per_pass: trips,
    download_MB: r2(st.ready.stats.download_bytes / 1e6), cases: [] };
  let ok = st.ready.rows === ROWS;
  for (const ci of CASES) {
    const ref = REF.cases[ci].turns[0];
    if (out.cases.length) {
      await page.click('#new-chat');
      await page.waitForFunction(() => document.querySelectorAll('#messages .msg').length === 1);
    }
    const before = await page.evaluate(() => [window.__pgw.turns.length, window.__pgw.errors.length, window.__pgw.drains.length]);
    const up0 = srv.stats.frames_up;
    await page.fill('#input', ref.user);
    await page.press('#input', 'Enter');
    await page.waitForFunction(([t, e]) => window.__pgw.turns.length > t || window.__pgw.errors.length > e, before, { timeout: 30 * 60e3 });
    let s = await page.evaluate(() => window.__pgw);
    if (s.turns.length === before[0]) { out.cases.push({ case: ci, error: s.errors[s.errors.length - 1] }); ok = false; continue; }
    const shown = (await page.textContent('#speed')) || '';
    if (ROWS > 1) await page.waitForFunction((d) => window.__pgw.drains.length > d || window.__pgw.errors.length > 0, before[2], { timeout: 30 * 60e3 });
    s = await page.evaluate(() => window.__pgw);
    const t = s.turns[s.turns.length - 1];
    const drain = ROWS > 1 ? s.drains[s.drains.length - 1] : { passes: 0, ms: 0, owed: 0 };
    const d = t.decode || {};
    const n = t.tokens.length;
    const promptPasses = Math.ceil(t.feed_rows / 48);
    const frames = srv.stats.frames_up - up0;
    const c = {
      case: ci, prompt_rows: t.feed_rows, tokens: n, finish: t.finish,
      tokens_equal_native: TEMP > 0 ? null : eq(t.tokens, ref.tokens) && eq(t.prompt_ids, ref.prompt_ids),
      first_logits_bit_identical: TEMP > 0 ? null : t.first_logits_sha256 === ref.logits_sha256[0],
      tok_per_s: r2(d.tok_per_s), speed_shown: shown, tokens_per_pass: r2(d.tokens_per_pass), passes_with_text: d.passes,
      dummy_passes: drain.passes, dummy_s: r2(drain.ms / 1e3), dummy_owed_after: drain.owed,
      requests: frames, requests_expected: trips * (promptPasses + n - 1), schedule_fixed: frames === trips * (promptPasses + n - 1),
      ms_per_pass: Math.round(d.ms_per_pass), wait_ms_per_trip: r2(d.wait_ms_per_trip), head_ms_per_pass: r2(d.head_ms_per_token),
      local_ms_per_pass: r2(d.local_ms_per_token), draft_ms_per_pass: r2(d.draft_ms_per_pass), client_ms_per_trip: r2(d.client_ms_per_trip),
      prep_ms_per_trip: r2(d.prep_ms_per_trip), finish_ms_per_trip: r2(d.finish_ms_per_trip), mask_ms_per_trip: r2(d.mask_ms_per_trip),
      provider_ms_per_trip: r2(d.provider_ms_per_trip),
      up_MB_per_token: r2(d.up_bytes_per_token / 1e6), down_MB_per_token: r2(d.down_bytes_per_token / 1e6), ttft_s: r2(t.ttft_ms / 1e3),
      text: t.text.slice(0, 60),
    };
    out.cases.push(c);
    ok = ok && c.schedule_fixed && c.dummy_owed_after === 0 && (TEMP > 0 || (c.tokens_equal_native && c.first_logits_bit_identical));
  }
  out.problems = problems;
  out.ok = ok && problems.length === 0;
  console.log(JSON.stringify(out, null, 1));
  await browser.close();
  await srv.close();
  process.exit(out.ok ? 0 : 1);
})().catch((e) => { console.error(e); process.exit(2); });

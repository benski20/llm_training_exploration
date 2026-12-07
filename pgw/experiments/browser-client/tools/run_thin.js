// The "no model download" mode in headless Chromium, with the TEST DOUBLE of the remote weight source
// (tools/rws_double.js + tools/rws_double_server.js: development only, it protects nothing), against a local
// provider that serves the masked LM head (PGW_SERVICE_MASKED_HEAD=also).
//
//   node tools/run_thin.js --assets /dev/shm/bc/assets --ref /dev/shm/bc/ref.json
//        --upstream ws://127.0.0.1:18571/pgw/v1/stream [--only thin,reload,tamper,source_integrity,source_down,not_offered]
//        [--via http://127.0.0.1:PORT/c/]   (measure through a shaped link that forwards to --port; see MODES.md)
//
// With --provider the REAL source runs instead (web/ndm.js and the provider's POST /c/ndm/*, NDM.md): the page,
// the model files and the hint files come from a provider started with PGW_BROWSER_CLIENT=1, PGW_BROWSER_NDM=1,
// PGW_SERVICE_MASKED_HEAD=also (docs/operations/browser-client.md); no double, no development server:
//
//   node tools/run_thin.js --provider http://127.0.0.1:18642/c/ --assets ASSETS --ref REF.json
//
// With --ondemand as well: the same, with nothing derived from the model fetched before the first message
// (?hints=demand, NDM.md section 12): hint parts by Range requests, short bodies, a first group of the
// prompt's rows plus --ahead (default 8). --cache 1 keeps the hint parts in this browser (Cache API).
//
// Exit code 0 only if every check passed.
const fs = require('fs');
const { chromium } = require('playwright');
const { startServer } = require('./devserver.js');

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const ASSETS = arg('assets');
const REF = JSON.parse(fs.readFileSync(arg('ref')));
const ONLY = arg('only') ? arg('only').split(',') : null;
const GREEDY = `temperature=0&max_tokens=${REF.max_tokens}&logits=1`;
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const r1 = (x) => Math.round(x * 10) / 10;
const r2 = (x) => Math.round(x * 100) / 100;
const checks = [];
const report = {};
function check(name, ok, detail) {
  checks.push({ name, ok: !!ok });
  console.log((ok ? 'PASS  ' : 'FAIL  ') + name + (detail ? '  ' + detail : ''));
}

async function open(browser, url, context) {
  const ctx = context || await browser.newContext({ viewport: { width: 1100, height: 800 } });
  const page = await ctx.newPage();
  page.problems = [];
  page.on('console', (m) => { if (m.type() === 'error' || /Content Security Policy|Refused to/i.test(m.text())) page.problems.push(m.text()); });
  page.on('pageerror', (e) => page.problems.push('pageerror: ' + String(e)));
  await page.addInitScript(() => {
    window.__csp = [];
    document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(e.violatedDirective + ' ' + e.blockedURI));
  });
  await page.goto(url);
  return page;
}
async function signup(page, email) {
  await page.fill('#email', email);
  await page.click('#start');
}
async function waitReady(page) {
  await page.waitForFunction(() => window.__pgw && (window.__pgw.ready || window.__pgw.errors.length), null, { timeout: 30 * 60e3 });
  return page.evaluate(() => window.__pgw);
}
async function ask(page, text) {
  const before = await page.evaluate(() => [window.__pgw.turns.length, window.__pgw.errors.length]);
  await page.fill('#input', text);
  await page.press('#input', 'Enter');
  await page.waitForFunction(([t, e]) => window.__pgw.turns.length > t || window.__pgw.errors.length > e, before, { timeout: 30 * 60e3 });
  const s = await page.evaluate(() => window.__pgw);
  return s.turns.length > before[0] ? { turn: s.turns[s.turns.length - 1] } : { error: s.errors[s.errors.length - 1] };
}
async function newChat(page) {
  await page.click('#new-chat');
  await page.waitForFunction(() => document.querySelectorAll('#messages .msg').length === 1);
}
const sameAsRef = (turn, ref) => ({ ids: eq(turn.prompt_ids, ref.prompt_ids), tokens: eq(turn.tokens, ref.tokens), logits: turn.first_logits_sha256 === ref.logits_sha256[0] });
const allSame = (s) => s.ids && s.tokens && s.logits;
const problems = async (page) => page.problems.concat(await page.evaluate(() => window.__csp || []));

const scenarios = {
  // the mode is chosen on the sign-up screen; nothing of the model is downloaded; prompts and a two-turn
  // conversation equal the native reference; the rows of masks each turn consumed
  async thin(browser, srv, url) {
    const manifest = JSON.parse(fs.readFileSync(ASSETS + '/manifest.json'));
    const L = manifest.arch.layers;
    const page = await open(browser, url + '?' + GREEDY);
    await page.waitForSelector('#modes:not([hidden])');
    const offered = await page.evaluate(() => Array.from(document.querySelectorAll('input[name="mode"]')).map((i) => ({ v: i.value, on: i.checked, text: i.parentElement.textContent })));
    const thinBytes = manifest.modes.thin.blobs.reduce((x, k) => x + manifest.blobs[k].bytes, 0);
    check('sign-up offers both modes, the full download is the default', offered.length === 2 && offered[0].v === 'full' && offered[0].on && offered[1].v === 'thin' && !offered[1].on);
    check('the mode states its download size from the manifest and that it is not reviewed',
      offered[1] && offered[1].text.includes((thinBytes / 1e6).toFixed(1) + ' MB') && /has not had an independent security review/.test(offered[1].text) &&
      offered[1].text.includes(`${4 * L + 1} round trips`), offered[1] && offered[1].text);
    await page.check('input[name="mode"][value="thin"]');
    const t0 = Date.now();
    await signup(page, 'thin@example.com');
    const st = await waitReady(page);
    check('ready without the model files', !!st.ready && st.ready.mode === 'thin', st.errors.map((e) => e.message).join(' | '));
    if (!st.ready) return;
    const S = st.ready.stats;
    report.start = { ready_s: r1((Date.now() - t0) / 1e3), download_MB: r2(S.download_bytes / 1e6), files_s: r1(S.t.files_ms / 1e3),
      source_open_s: r1(S.t.source_open_ms / 1e3), check_values_s: r1(S.t.check_values_ms / 1e3), server_asset_MB: r2(srv.stats.asset_bytes / 1e6) };
    check('downloaded only the tokenizer, the small tables and the head scales', S.download_bytes === thinBytes && srv.stats.asset_bytes === thinBytes,
      `${S.download_bytes} bytes; server sent ${srv.stats.asset_bytes}`);
    check(`every linear and the head are remote: ${4 * L + 1} round trips per token`, st.ready.trips_per_token === 4 * L + 1 && st.ready.local === 0);
    check('the page says which source it uses', st.ready.source === 'test-double' && await page.evaluate(() => !document.getElementById('mode-note-double').hidden));
    const turns = [];
    const one = async (ref, label, rows) => {
      const t = Date.now();
      const r = await ask(page, ref.user);
      const same = r.turn ? sameAsRef(r.turn, ref) : {};
      check(`${label}: prompt ids, tokens and first logits equal the native reference`, allSame(same) && (!rows || r.turn.feed_rows === rows),
        r.turn ? JSON.stringify(r.turn.text) + ' ' + JSON.stringify(same) : r.error.message);
      if (r.turn) {
        const n = r.turn.tokens.length;
        check(`${label}: mask rows used = prompt rows + tokens - 1 for the layers, one head row per token`,
          r.turn.mask_rows.layers === r.turn.feed_rows + n - 1 && r.turn.mask_rows.head === n, JSON.stringify(r.turn.mask_rows));
        turns.push({ label, prompt_rows: r.turn.feed_rows, tokens: n, layer_rows: r.turn.mask_rows.layers, head_rows: r.turn.mask_rows.head,
          mask_wait_s: r1(r.turn.mask_rows.wait_ms / 1e3), ttft_s: r1(r.turn.ttft_ms / 1e3), total_s: r1((Date.now() - t) / 1e3),
          tok_per_s: r.turn.decode ? r2(r.turn.decode.tok_per_s) : null, trips_per_token: r.turn.decode ? r.turn.decode.trips_per_token : null,
          wait_ms_per_trip: r.turn.decode ? r2(r.turn.decode.wait_ms_per_trip) : null,
          up_MB_per_token: r.turn.decode ? r2(r.turn.decode.up_bytes_per_token / 1e6) : null, down_MB_per_token: r.turn.decode ? r2(r.turn.decode.down_bytes_per_token / 1e6) : null });
      }
      return r;
    };
    await one(REF.cases[0].turns[0], 'prompt 1');
    await newChat(page);
    await one(REF.cases[1].turns[0], 'prompt 2');
    await newChat(page);
    for (const [i, ref] of REF.cases[2].turns.entries()) await one(ref, `conversation turn ${i + 1} (kept cache)`, ref.feed_ids.length);
    report.turns = turns;
    const last = await page.evaluate(() => window.__pgw);
    report.masks = { rows_fetched: last.masks.fetched, head_rows_fetched: last.masks.head_fetched, rows_used: last.masks.used, head_rows_used: last.masks.head_used,
      groups: last.masks.groups, fetch_s: r1(last.masks.fetch_ms / 1e3), waits_shown: last.mask_waits, dropped: last.masks.dropped };
    report.double_server = { ...srv.stats.rws };
    report.memory = { wasm_MB: Math.round(last.turns.at(-1).wasm_memory_bytes / 1e6) };
    check('no mask row was dropped, none used twice (rows used <= rows fetched)', last.masks.dropped === 0 && last.masks.used <= last.masks.fetched && last.masks.head_used <= last.masks.head_fetched);
    check('"About this preview" says what the server computes and that it is not reviewed',
      /computes the mask corrections, the check values and the word lookup under encryption/.test(await page.textContent('#mode-note')) &&
      /has not had an\s+independent security review/.test(await page.textContent('#mode-note')) && await page.evaluate(() => !document.getElementById('mode-note').hidden));
    check('the mask status line is shown', /Masks: \d+ token positions? ready/.test(await page.textContent('#mask-status')), await page.textContent('#mask-status'));
    const pr = await problems(page);
    check('no CSP violations or console errors', pr.length === 0, pr.join(' | '));

    // reload in the same tab: the session and the mode are kept, nothing is downloaded, a new key and new masks
    const frames = srv.stats.frames_up;
    await page.reload();
    const st2 = await waitReady(page);
    check('reload: thin mode again, every file from this browser', !!st2.ready && st2.ready.mode === 'thin' && st2.ready.stats.download_bytes === 0 && st2.ready.stats.cached_bytes === thinBytes,
      st2.ready ? `${st2.ready.stats.download_bytes} bytes downloaded` : st2.errors.map((e) => e.message).join(' | '));
    if (st2.ready) {
      const ref = REF.cases[0].turns[0];
      const r = await ask(page, ref.user);
      check('reload: the same prompt gives the reference again', r.turn && allSame(sameAsRef(r.turn, ref)) && srv.stats.frames_up > frames, r.turn ? r.turn.text : r.error.message);
    }
    await page.context().close();
  },

  // one wrong bit in a reply of the compute channel: a layer linear, and the head
  async tamper(browser, srv, url) {
    const L = JSON.parse(fs.readFileSync(ASSETS + '/manifest.json')).arch.layers;
    for (const [email, what] of [['tamper+thin@example.com', 'a layer linear'], [`tamper+at${4 * L + 1}thin@example.com`, 'the LM head']]) {
      const page = await open(browser, url + '?mode=thin&' + GREEDY);
      await signup(page, email);
      const st = await waitReady(page);
      if (!st.ready) { check(`tampered reply (${what}): page ready`, false, st.errors.map((e) => e.message).join(' | ')); continue; }
      const r = await ask(page, REF.cases[0].turns[0].user);
      check(`tampered reply of ${what} is refused: integrity error, no answer`, r.error && r.error.code === 'integrity' &&
        (await page.evaluate(() => document.querySelectorAll('#messages .msg.assistant').length)) === 0, r.error ? r.error.message : 'answered: ' + r.turn.text);
      const frames = srv.stats.frames_up;
      const r2 = await ask(page, 'again');
      check(`after it (${what}) the conversation stays stopped and nothing more is sent`, r2.error && r2.error.code === 'integrity' && srv.stats.frames_up === frames);
      await page.context().close();
    }
  },

  // the remote weight source reports a failed verification (here: the double's digest check on the 2nd group)
  async source_integrity(browser, srv, url) {
    const page = await open(browser, url + '?mode=thin&' + GREEDY);
    await signup(page, 'rwsbad+thin@example.com');
    const st = await waitReady(page);
    if (!st.ready) { check('source integrity: page ready', false, st.errors.map((e) => e.message).join(' | ')); return; }
    // the first group is good; the second is asked for once rows are used
    const r = await ask(page, REF.cases[1].turns[0].user);
    await page.waitForFunction(() => window.__pgw.errors.length > 0 || (window.__pgw.masks && window.__pgw.masks.errors > 0), null, { timeout: 10 * 60e3 }).catch(() => {});
    const rows = await page.evaluate(() => window.__pgw.masks);
    const frames = srv.stats.frames_up;
    const r2 = await ask(page, 'again');
    check('a failed verification in the source stops the conversation: integrity error', (r.error ? r.error.code === 'integrity' : true) && r2.error && r2.error.code === 'integrity',
      (r.error ? r.error.message : 'first answer complete') + ' | ' + (r2.error ? r2.error.code : 'answered'));
    check('nothing of the refused group was taken, nothing more is sent', rows.fetched === 50 && srv.stats.frames_up === frames, `rows fetched ${rows.fetched}`);
    await page.context().close();
  },

  // the mask service fails twice: the page says that it waits, retries, and then answers correctly
  async source_down(browser, srv, url) {
    const page = await open(browser, url + '?mode=thin&' + GREEDY);
    await signup(page, 'rwsdown+thin@example.com');
    const st = await waitReady(page);
    if (!st.ready) { check('source down: page ready', false, st.errors.map((e) => e.message).join(' | ')); return; }
    const ref = REF.cases[0].turns[0];
    const p = ask(page, ref.user);
    const seen = await page.waitForFunction(() => /Waiting for our server to prepare encrypted masks|did not deliver/.test(document.getElementById('mask-status').textContent), null, { timeout: 60e3 })
      .then(() => page.textContent('#mask-status')).catch(() => null);
    check('while masks are missing the page says that it is waiting', !!seen, seen || 'no status seen');
    const r = await p;
    const T = await page.evaluate(() => window.__pgw);
    check('after the retries the answer equals the reference', r.turn && allSame(sameAsRef(r.turn, ref)) && T.mask_failures >= 2 && T.mask_waits >= 1,
      (r.turn ? r.turn.text : r.error.message) + ` failures shown ${T.mask_failures}, waits shown ${T.mask_waits}, waited ${r.turn ? r1(r.turn.mask_rows.wait_ms / 1e3) : '-'} s`);
    await page.context().close();
  },

  // without the double (as deployed today): the mode is not offered and cannot be forced
  async not_offered(browser) {
    const plain = await startServer({ assets: ASSETS, upstream: arg('upstream'), testHooks: true });
    const page = await open(browser, plain.url);
    await page.waitForFunction(() => document.getElementById('signup-note').textContent.length > 0);
    check('a server without the mask service does not offer the mode', await page.evaluate(() => document.getElementById('modes').hidden && !document.querySelector('input[name="mode"]')));
    await page.context().close();
    const forced = await open(browser, plain.url + '?mode=thin');
    await signup(forced, 'forced@example.com');
    const st = await waitReady(forced);
    check('forcing it in the URL is refused before anything of the model is fetched', !st.ready && st.errors[0] && st.errors[0].code === 'config' && plain.stats.asset_bytes === 0 && plain.stats.frames_up === 0,
      st.errors[0] ? st.errors[0].message : 'ready');
    await forced.context().close();
    await plain.close();
    // the double's server with the committed core (no dev shim): the page refuses as well
    if (fs.existsSync(require('path').join(__dirname, '..', 'web', 'ndm.js'))) return;
    const noshim = await startServer({ assets: ASSETS, upstream: arg('upstream'), testHooks: true, rwsDouble: true });
    const p2 = await open(browser, noshim.url + '?mode=thin');
    await signup(p2, 'noshim@example.com');
    const st2 = await waitReady(p2);
    check('the committed core has no test shim: the double alone cannot run the mode', !st2.ready && st2.errors[0] && st2.errors[0].code === 'config', st2.errors[0] ? st2.errors[0].message : 'ready');
    await p2.context().close();
    await noshim.close();
  },
};

// The real source against a real provider: the first prompt of the reference, start to answer.
async function real(browser, url, demand) {
  const manifest = JSON.parse(fs.readFileSync(ASSETS + '/manifest.json'));
  const L = manifest.arch.layers;
  const thinBytes = manifest.modes.thin.blobs.reduce((x, k) => x + manifest.blobs[k].bytes, 0);
  const hintBytes = manifest.modes.thin.hints.reduce((x, k) => x + manifest.hints[k].bytes, 0);
  const page = await open(browser, url + '?' + GREEDY);
  await page.waitForSelector('#modes:not([hidden])');
  const offered = await page.evaluate(() => Array.from(document.querySelectorAll('input[name="mode"]')).map((i) => ({ v: i.value, on: i.checked, text: i.parentElement.textContent })));
  check('the provider offers both modes, the full download is the default', offered.length === 2 && offered[0].on && offered[1].v === 'thin' && !offered[1].on);
  check('the mode states its download (small files plus hints) and that it is not reviewed',
    offered[1] && offered[1].text.includes(Math.round((thinBytes + hintBytes) / 1e6) + ' MB') && /has not had an independent security review/.test(offered[1].text), offered[1] && offered[1].text);
  if (demand) {
    // the same page with ?hints=demand: the choice is in the URL, the session is new
    await page.context().close();
    return realDemand(browser, url, manifest, thinBytes);
  }
  await page.check('input[name="mode"][value="thin"]');
  const t0 = Date.now();
  await signup(page, 'thin-real@example.com');
  const st = await waitReady(page);
  check('ready without the model files, with the real source', !!st.ready && st.ready.mode === 'thin' && st.ready.source === 'ndm', st.errors.map((e) => e.message).join(' | '));
  if (!st.ready) return;
  const S = st.ready.stats;
  report.start = { ready_s: r1((Date.now() - t0) / 1e3), download_MB: r2(S.download_bytes / 1e6), hint_MB: r2(S.hint_bytes / 1e6), files_s: r1(S.t.files_ms / 1e3),
    source_open_s: r1(S.t.source_open_ms / 1e3), check_values_s: r1(S.t.check_values_ms / 1e3) };
  check('downloaded the tokenizer, the small tables, the head scales and the hint files only', S.download_bytes + (S.cached_bytes || 0) === thinBytes + hintBytes,
    `${S.download_bytes} bytes downloaded, ${S.cached_bytes || 0} from this browser`);
  check(`every linear and the head are remote: ${4 * L + 1} round trips per token`, st.ready.trips_per_token === 4 * L + 1 && st.ready.local === 0);
  const ref = REF.cases[0].turns[0];
  const t = Date.now();
  const r = await ask(page, ref.user);
  const same = r.turn ? sameAsRef(r.turn, ref) : {};
  check('prompt ids, tokens and first logits equal the native reference', allSame(same), r.turn ? JSON.stringify(r.turn.text) + ' ' + JSON.stringify(same) : r.error.message);
  if (r.turn) {
    const n = r.turn.tokens.length;
    check('mask rows used = prompt rows + tokens - 1 for the layers, one head row per token',
      r.turn.mask_rows.layers === r.turn.feed_rows + n - 1 && r.turn.mask_rows.head === n, JSON.stringify(r.turn.mask_rows));
    report.turn = { prompt_rows: r.turn.feed_rows, tokens: n, mask_wait_s: r1(r.turn.mask_rows.wait_ms / 1e3), ttft_s: r1(r.turn.ttft_ms / 1e3), total_s: r1((Date.now() - t) / 1e3),
      tok_per_s: r.turn.decode ? r2(r.turn.decode.tok_per_s) : null, trips_per_token: r.turn.decode ? r.turn.decode.trips_per_token : null,
      up_MB_per_token: r.turn.decode ? r2(r.turn.decode.up_bytes_per_token / 1e6) : null, down_MB_per_token: r.turn.decode ? r2(r.turn.decode.down_bytes_per_token / 1e6) : null,
      wasm_MB: Math.round(r.turn.wasm_memory_bytes / 1e6) };
  }
  const last = await page.evaluate(() => window.__pgw);
  report.masks = { rows_fetched: last.masks.fetched, head_rows_fetched: last.masks.head_fetched, rows_used: last.masks.used, head_rows_used: last.masks.head_used,
    groups: last.masks.groups, fetch_s: r1(last.masks.fetch_ms / 1e3), waits_shown: last.mask_waits, dropped: last.masks.dropped };
  check('no mask row was dropped', last.masks.dropped === 0);
  const pr = await problems(page);
  check('no CSP violations or console errors', pr.length === 0, pr.join(' | '));
  await page.context().close();
}

const MBs = (x) => r2(x / 1e6);
const netMB = (n) => n && ({ files_down_MB: MBs(n.files_down), of_which_hint_parts_MB: MBs(n.hints_down), hint_parts_from_this_browser_MB: MBs(n.hints_from_cache),
  source_up_MB: MBs(n.source_up), source_down_MB: MBs(n.source_down), stream_up_MB: MBs(n.stream_up), stream_down_MB: MBs(n.stream_down),
  up_MB: MBs(n.source_up + n.stream_up), down_MB: MBs(n.files_down + n.source_down + n.stream_down), source_requests: n.source_requests, groups: n.groups });

// On demand: ready with the small files only; the first message fetches what it needs.
async function realDemand(browser, url, manifest, thinBytes) {
  const L = manifest.arch.layers;
  const seen = { hint: 0, hintBytes: 0, ndm: 0 };
  const ctx = await browser.newContext({ viewport: { width: 1100, height: 800 } });
  const page = await open(browser, url + '?mode=thin&hints=demand&ahead=' + arg('ahead', '8') + (arg('cache') ? '&warm=1' : '') + '&' + GREEDY, ctx);
  page.on('response', (r) => {
    const u = r.url();
    if (r.request().headers().range && u.includes('/assets/')) { seen.hint += 1; seen.hintBytes += Number(r.headers()['content-length'] || 0); }
    if (u.includes('/ndm/')) seen.ndm += 1;
  });
  const t0 = Date.now();
  await signup(page, 'thin-demand@example.com');
  const st = await waitReady(page);
  check('on demand: ready with the real source', !!st.ready && st.ready.mode === 'thin' && st.ready.source === 'ndm' && st.ready.ondemand === true, st.errors.map((e) => e.message).join(' | '));
  if (!st.ready) return;
  const S = st.ready.stats;
  report.start = { ready_s: r1((Date.now() - t0) / 1e3), download_MB: r2(S.download_bytes / 1e6), from_this_browser_MB: r2((S.cached_bytes || 0) / 1e6), hint_MB: r2((S.hint_bytes || 0) / 1e6),
    hint_requests_seen: seen.hint, mask_service_requests_seen: seen.ndm };
  check('on demand: ready after the tokenizer, the small tables and the head scales only; no hint byte fetched',
    S.download_bytes + (S.cached_bytes || 0) === thinBytes && (S.hint_bytes || 0) === 0 && seen.hint === 0,
    `${S.download_bytes} bytes downloaded; ${seen.hint} hint requests, ${seen.ndm} mask service requests before the first message`);
  check(`every linear and the head are remote: ${4 * L + 1} round trips per token`, st.ready.trips_per_token === 4 * L + 1 && st.ready.local === 0);
  const ref = REF.cases[0].turns[0];
  const t = Date.now();
  const r = await ask(page, ref.user);
  const same = r.turn ? sameAsRef(r.turn, ref) : {};
  check('on demand: prompt ids, tokens and first logits equal the native reference', allSame(same), r.turn ? JSON.stringify(r.turn.text) + ' ' + JSON.stringify(same) : r.error.message);
  if (r.turn) {
    const n = r.turn.tokens.length;
    check('mask rows used = prompt rows + tokens - 1 for the layers, one head row per token',
      r.turn.mask_rows.layers === r.turn.feed_rows + n - 1 && r.turn.mask_rows.head === n, JSON.stringify(r.turn.mask_rows));
    report.turn = { prompt_rows: r.turn.feed_rows, tokens: n, mask_wait_s: r1(r.turn.mask_rows.wait_ms / 1e3), ttft_s: r1(r.turn.ttft_ms / 1e3), total_s: r1((Date.now() - t) / 1e3),
      tok_per_s: r.turn.decode ? r2(r.turn.decode.tok_per_s) : null,
      up_MB_per_token: r.turn.decode ? r2(r.turn.decode.up_bytes_per_token / 1e6) : null, down_MB_per_token: r.turn.decode ? r2(r.turn.decode.down_bytes_per_token / 1e6) : null,
      wasm_MB: Math.round(r.turn.wasm_memory_bytes / 1e6) };
    report.to_first_token = netMB(r.turn.net_first_token);
    report.to_end_of_answer = netMB(r.turn.net_end);
    report.hint_range_requests = { count: seen.hint, MB: MBs(seen.hintBytes) };
    check('the hint parts came by Range requests after the first message', seen.hint > 0 || (r.turn.net_first_token && r.turn.net_first_token.hints_from_cache > 0), `${seen.hint} requests, ${MBs(seen.hintBytes)} MB`);
  }
  const last = await page.evaluate(() => window.__pgw);
  report.masks = { rows_fetched: last.masks.fetched, head_rows_fetched: last.masks.head_fetched, rows_used: last.masks.used, head_rows_used: last.masks.head_used,
    groups: last.masks.groups, fetch_s: r1(last.masks.fetch_ms / 1e3), waits_shown: last.mask_waits, dropped: last.masks.dropped };
  check('no mask row was dropped', last.masks.dropped === 0);
  const pr = await problems(page);
  check('no CSP violations or console errors', pr.length === 0, pr.join(' | '));
  await ctx.close();
}

(async () => {
  if (arg('provider')) {
    const browser = await chromium.launch({ headless: true });
    try { await real(browser, arg('provider'), process.argv.includes('--ondemand')); } finally { await browser.close(); }
    const failed = checks.filter((c) => !c.ok);
    console.log(JSON.stringify(report, null, 1));
    console.log(`${checks.length - failed.length} of ${checks.length} checks passed`);
    process.exit(failed.length ? 1 : 0);
  }
  const srv = await startServer({ assets: ASSETS, upstream: arg('upstream'), wasm: arg('wasm'), testHooks: true, rwsDouble: true, port: Number(arg('port', '0')),
    rwsThreads: Number(arg('threads', '2')) });
  const url = arg('via', srv.url);
  const browser = await chromium.launch({ headless: true });
  try {
    for (const [name, fn] of Object.entries(scenarios)) {
      if (ONLY && !ONLY.includes(name)) continue;
      console.log('--- ' + name);
      await fn(browser, srv, url);
    }
  } finally {
    await browser.close();
    await srv.close();
  }
  const failed = checks.filter((c) => !c.ok);
  console.log(JSON.stringify(report, null, 1));
  console.log(`${checks.length - failed.length} of ${checks.length} checks passed`);
  process.exit(failed.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });

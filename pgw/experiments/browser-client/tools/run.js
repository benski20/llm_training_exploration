// End-to-end tests of the page in headless Chromium, through the contract routes of tools/devserver.js
// (which proxies the compute channel to a locally started provider).
//
//   node tools/run.js --assets /dev/shm/bc/assets --ref /dev/shm/bc/ref.json [--shots shots] [--only name,name]   (names: main,reload,stream,two_tabs,tamper,limits,corrupt_asset,picker,rows,phone)
//                     [--upstream ws://127.0.0.1:18555/pgw/v1/stream] [--wasm FILE]
//
// ref.json comes from tools/reference.py with three cases: two single prompts and one two-turn conversation.
// Exit code 0 only if every check passed.
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { startServer } = require('./devserver.js');

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const ASSETS = arg('assets');
const REF = JSON.parse(fs.readFileSync(arg('ref')));
const SHOTS = arg('shots', path.join(__dirname, '..', 'shots'));
const ONLY = arg('only') ? arg('only').split(',') : null;
const GREEDY = `?temperature=0&max_tokens=${REF.max_tokens}&logits=1`;
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const r1 = (x) => Math.round(x * 10) / 10;
const checks = [];
const report = {};
function check(name, ok, detail) {
  checks.push({ name, ok: !!ok });
  console.log((ok ? 'PASS  ' : 'FAIL  ') + name + (detail ? '  ' + detail : ''));
}

async function open(browser, url, opts = {}) {
  const ctx = opts.context || await browser.newContext({ viewport: opts.viewport || { width: 1100, height: 800 }, deviceScaleFactor: 2 });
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
  await page.waitForFunction(() => window.__pgw && (window.__pgw.ready || window.__pgw.errors.length), null, { timeout: 20 * 60e3 });
  return page.evaluate(() => window.__pgw);
}
async function ask(page, text) {
  const before = await page.evaluate(() => [window.__pgw.turns.length, window.__pgw.errors.length]);
  await page.fill('#input', text);
  await page.press('#input', 'Enter');
  await page.waitForFunction(([t, e]) => window.__pgw.turns.length > t || window.__pgw.errors.length > e, before, { timeout: 20 * 60e3 });
  const s = await page.evaluate(() => window.__pgw);
  return s.turns.length > before[0] ? { turn: s.turns[s.turns.length - 1] } : { error: s.errors[s.errors.length - 1] };
}
async function newChat(page) {
  await page.click('#new-chat');
  await page.waitForFunction(() => document.querySelectorAll('#messages .msg').length === 1);
}
function sameAsRef(turn, ref) {
  return { ids: eq(turn.prompt_ids, ref.prompt_ids), tokens: eq(turn.tokens, ref.tokens), logits: turn.first_logits_sha256 === ref.logits_sha256[0] };
}
const problems = async (page) => page.problems.concat(await page.evaluate(() => window.__csp || []));

const scenarios = {
  // sign-up, first-visit download, two prompts and a two-turn conversation equal to the native reference
  async main(browser, srv) {
    const page = await open(browser, srv.url + GREEDY);
    await page.waitForSelector('#signup:not([hidden])');
    await page.waitForFunction(() => document.getElementById('signup-note').textContent.length > 0 || !document.getElementById('models').hidden);
    fs.mkdirSync(SHOTS, { recursive: true });
    await page.screenshot({ path: path.join(SHOTS, 'signup.png') });
    const t0 = Date.now();
    await signup(page, 'first@example.com');
    const st = await waitReady(page);
    check('sign-up then model ready through /c/ routes', !!st.ready, st.errors.map((e) => e.message).join(' | '));
    if (!st.ready) return;
    const S = st.ready.stats;
    report.first_visit = { startup_s: r1((Date.now() - t0) / 1e3), download_MB: r1(S.download_bytes / 1e6), cached_MB: r1(S.cached_bytes / 1e6),
      files_s: r1(S.t.files_ms / 1e3), derive_head_s: r1(S.t.derive_head_ms / 1e3), check_values_s: r1(S.t.check_values_ms / 1e3),
      wasm_memory_MB: Math.round(S.wasm_memory_bytes / 1e6), cross_origin_isolated: S.isolated, server_asset_MB: r1(srv.stats.asset_bytes / 1e6) };
    check('first visit downloaded every model file', S.download_bytes === S.total_bytes && S.cached_bytes === 0, `${S.download_bytes} bytes`);
    check('token kept in sessionStorage only', await page.evaluate(() => !!sessionStorage.getItem('pgw.session') && localStorage.length === 0 && document.cookie === ''));

    const speeds = [];
    for (const ci of [0, 1]) {
      const ref = REF.cases[ci].turns[0];
      if (ci > 0) await newChat(page);
      const r = await ask(page, ref.user);
      const same = r.turn ? sameAsRef(r.turn, ref) : {};
      check(`prompt ${ci + 1}: prompt ids, tokens and first logits equal the native reference`, same.ids && same.tokens && same.logits,
        r.turn ? JSON.stringify(r.turn.text) + ' ' + JSON.stringify(same) : r.error.message);
      if (r.turn) speeds.push({ rows: r.turn.feed_rows, ttft_s: r1(r.turn.ttft_ms / 1e3), decode: r.turn.decode });
      if (ci === 1) await page.screenshot({ path: path.join(SHOTS, 'chat.png') });
    }
    await newChat(page);
    const conv = REF.cases[2].turns;
    let ok = true;
    const texts = [];
    for (const ref of conv) {
      const r = await ask(page, ref.user);
      const same = r.turn ? sameAsRef(r.turn, ref) : {};
      ok = ok && same.ids && same.tokens && same.logits && r.turn.feed_rows === ref.feed_ids.length;
      texts.push(r.turn ? r.turn.text + ' ' + JSON.stringify(same) + ' rows ' + r.turn.feed_rows : r.error.message);
    }
    check('two-turn conversation on the kept cache equals the native reference', ok, JSON.stringify(texts));
    // the same conversation with the prompt fed in passes of 5 rows: same tokens
    await page.goto(srv.url + GREEDY + '&chunk=5&local=0');
    const st2 = await waitReady(page);
    let ok2 = !!st2.ready;
    for (const ref of ok2 ? conv : []) {
      const r = await ask(page, ref.user);
      ok2 = ok2 && r.turn && sameAsRef(r.turn, ref).tokens && sameAsRef(r.turn, ref).logits;
    }
    const t96 = await page.evaluate(() => window.__pgw.ready.trips_per_token);
    check('?local=0 (every linear at the provider, prompt fed in several passes) gives the same tokens', ok2 && t96 === st.ready.trips_per_token * 4, `${t96} trips per token`);
    check('local linears are the default: one round trip per layer', st.ready.local === 11 && st.ready.trips_per_token === st.ready.stats.layers &&
      speeds.every((s) => !s.decode || s.decode.trips_per_token === st.ready.trips_per_token), `${st.ready.trips_per_token} trips per token`);
    const d = speeds.filter((s) => s.decode).map((s) => s.decode).sort((a, b) => b.tokens - a.tokens)[0];
    if (d) {
      report.decode = { tokens: d.tokens, tok_per_s: r1(d.tok_per_s * 10) / 10, trips_per_token: d.trips_per_token, wait_ms_per_trip: Math.round(d.wait_ms_per_trip * 100) / 100,
        head_ms_per_token: r1(d.head_ms_per_token), client_ms_per_trip: Math.round(d.client_ms_per_trip * 100) / 100, provider_ms_per_trip: Math.round(d.provider_ms_per_trip * 100) / 100,
        up_MB_per_token: Math.round(d.up_bytes_per_token / 1e4) / 100, down_MB_per_token: Math.round(d.down_bytes_per_token / 1e4) / 100 };
    }
    report.time_to_first_token = speeds.map((s) => ({ prompt_rows: s.rows, s: s.ttft_s }));
    report.memory = { wasm_MB: Math.round((await page.evaluate(() => window.__pgw.turns.at(-1).wasm_memory_bytes)) / 1e6),
      page_js_heap_MB: Math.round((await page.evaluate(() => (performance.memory ? performance.memory.usedJSHeapSize : 0))) / 1e6) };
    report.bundle_sha256 = await page.evaluate(() => window.__pgw.bundle_sha256);
    check('bundle SHA-256 is shown', /^[0-9a-f]{64}$/.test(report.bundle_sha256 || '') && (await page.textContent('#bundle-hash')) === report.bundle_sha256);
    const pr = await problems(page);
    check('no CSP violations or console errors', pr.length === 0, pr.join(' | '));
    await page.context().close();
  },

  // a return visit: nothing is downloaded again; sampling and stop work
  async reload(browser, srv) {
    const page = await open(browser, srv.url + '?max_tokens=40');
    await signup(page, 'again@example.com');
    await waitReady(page);
    const bytes0 = srv.stats.asset_bytes, req0 = srv.stats.asset_requests;
    const t0 = Date.now();
    await page.reload();
    const st = await waitReady(page);
    const startup = (Date.now() - t0) / 1e3;
    check('reload: still signed in, model ready', !!st.ready && st.state === 'chat');
    check('reload uses the cache: no asset bytes fetched', srv.stats.asset_bytes === bytes0 && srv.stats.asset_requests === req0 && st.ready.stats.download_bytes === 0,
      `${srv.stats.asset_bytes - bytes0} bytes, ready in ${r1(startup)} s`);
    report.return_visit = { startup_s: r1(startup), files_s: r1(st.ready.stats.t.files_ms / 1e3), download_MB: 0 };
    const r = await ask(page, 'Give me three ideas for a weekend trip.');
    check('sampled answer (temperature and top-p from crypto.getRandomValues)', r.turn && r.turn.tokens.length > 3 && r.turn.text.length > 0, r.turn ? JSON.stringify(r.turn.text.slice(0, 80)) : r.error.message);
    // stop in the middle of an answer, then continue the conversation
    await page.fill('#input', 'Write a long story about a lighthouse.');
    await page.press('#input', 'Enter');
    await page.waitForFunction(() => document.querySelector('#messages .msg.assistant.pending') && document.querySelector('#messages .msg.assistant.pending').textContent.length > 12);
    const n = await page.evaluate(() => window.__pgw.turns.length);
    await page.click('#stop');
    await page.waitForFunction((k) => window.__pgw.turns.length > k, n);
    const stopped = await page.evaluate(() => window.__pgw.turns.at(-1));
    const after = await ask(page, 'Thanks. Say goodbye in one short sentence.');
    check('stop cancels the answer and the conversation continues', stopped.finish === 'cancelled' && stopped.tokens.length < 40 && after.turn && after.turn.text.length > 0,
      `${stopped.tokens.length} tokens before stop; then ${after.turn ? JSON.stringify(after.turn.text.slice(0, 60)) : after.error.message}`);
    const pr = await problems(page);
    check('reload page: no CSP violations or console errors', pr.length === 0, pr.join(' | '));
    await page.context().close();
  },

  // the streaming path that large models use, forced on this model: files in OPFS, weights and embeddings never
  // whole in memory, masks from background workers; the tokens must still equal the native reference
  async stream(browser, srv) {
    const page = await open(browser, srv.url + GREEDY + '&stream=1');
    const b0 = srv.stats.asset_bytes;
    const t0 = Date.now();
    await signup(page, 'stream@example.com');
    const st = await waitReady(page);
    check('streaming path: model ready from OPFS, local linears in workers', !!st.ready && st.ready.mode === 'streaming' && st.ready.local === 11 && st.ready.trips_per_token === st.ready.stats.layers && st.ready.local_workers > 0, st.errors.map((e) => e.message).join(' | '));
    if (!st.ready) return;
    const first = { startup_s: r1((Date.now() - t0) / 1e3), download_MB: r1((srv.stats.asset_bytes - b0) / 1e6), wasm_memory_MB: Math.round(st.ready.stats.wasm_memory_bytes / 1e6),
      derive_head_s: r1(st.ready.stats.t.derive_head_ms / 1e3), check_values_s: r1(st.ready.stats.t.check_values_ms / 1e3), mask_workers: st.ready.mask_workers, local_workers: st.ready.local_workers, trips_per_token: st.ready.trips_per_token };
    let ok = true, last = null;
    const texts = [];
    for (const ci of [0, 1, 2]) {
      if (ci > 0) await newChat(page);
      for (const ref of REF.cases[ci].turns) {
        const r = await ask(page, ref.user);
        const same = r.turn ? sameAsRef(r.turn, ref) : {};
        ok = ok && same.ids && same.tokens && same.logits;
        texts.push(r.turn ? r.turn.text + ' ' + JSON.stringify(same) + ' rows ' + r.turn.feed_rows : r.error.message);
        if (r.turn && r.turn.decode && (!last || r.turn.decode.tokens > last.decode.tokens)) last = r.turn;
      }
    }
    check('streaming path: two prompts and the two-turn conversation equal the native reference', ok, JSON.stringify(texts));
    const b1 = srv.stats.asset_bytes;
    const t1 = Date.now();
    await page.reload();
    const st2 = await waitReady(page);
    check('streaming path: reload downloads nothing', !!st2.ready && srv.stats.asset_bytes === b1 && st2.ready.stats.download_bytes === 0, `ready in ${r1((Date.now() - t1) / 1e3)} s`);
    const r = await ask(page, REF.cases[1].turns[0].user);
    check('streaming path: exact after reload', r.turn && sameAsRef(r.turn, REF.cases[1].turns[0]).tokens);
    report.streaming = { first_visit: first, return_visit_s: r1((Date.now() - t1) / 1e3),
      tok_per_s: last ? r1(last.decode.tok_per_s * 10) / 10 : null, local_ms_per_token: last ? r1(last.decode.local_ms_per_token) : null, head_ms_per_token: last ? r1(last.decode.head_ms_per_token) : null, wasm_memory_MB: r.turn ? Math.round(r.turn.wasm_memory_bytes / 1e6) : null,
      mask_batches: r.turn ? r.turn.mask_batches.slice(0, 4) : null, mask_wait_ms: r.turn ? Math.round(r.turn.mask_wait_ms) : null };
    const pr = await problems(page);
    check('streaming path: no CSP violations or console errors', pr.length === 0, pr.join(' | '));
    await page.context().close();
  },

  // two visitors at once, each with their own key, both exact
  async two_tabs(browser, srv) {
    const ref = REF.cases[1].turns[0];
    const pages = await Promise.all([0, 1].map(() => open(browser, srv.url + GREEDY)));
    await Promise.all(pages.map((p, i) => signup(p, `tab${i}@example.com`)));
    await Promise.all(pages.map(waitReady));
    const t0 = Date.now();
    const rs = await Promise.all(pages.map((p) => ask(p, ref.user)));
    const ok = rs.every((r) => r.turn && sameAsRef(r.turn, ref).tokens && sameAsRef(r.turn, ref).logits);
    check('two tabs at once: both equal the native reference', ok, rs.map((r) => (r.turn ? r1(r.turn.decode.tok_per_s) + ' tok/s' : r.error.message)).join(', '));
    report.two_tabs = { tok_per_s_each: rs.map((r) => (r.turn ? r1(r.turn.decode.tok_per_s) : null)), wall_s: r1((Date.now() - t0) / 1e3) };
    for (const p of pages) await p.context().close();
  },

  // an active provider flips one bit of one reply: refused before use, the visitor is told, nothing more is sent
  async tamper(browser, srv) {
    const page = await open(browser, srv.url + GREEDY);
    await signup(page, 'tamper+1@example.com');
    await waitReady(page);
    const r = await ask(page, REF.cases[0].turns[0].user);
    const up0 = srv.stats.frames_up;
    const shown = await page.textContent('#messages .msg.note.bad').catch(() => '');
    const answers = await page.$$eval('#messages .msg.assistant', (els) => els.map((e) => e.textContent));
    const again = await ask(page, 'hello');
    check('tampered reply fails closed (not used, visitor told, session stopped)',
      r.error && r.error.code === 'integrity' && /integrity check/.test(shown) && answers.join('') === '' &&
      again.error && again.error.code === 'integrity' && srv.stats.frames_up === up0,
      r.error ? r.error.message : 'answered: ' + JSON.stringify(r.turn.text));
    await page.context().close();
  },

  // limits are shown plainly
  async limits(browser, srv) {
    const page = await open(browser, srv.url + '?temperature=0&max_tokens=8');
    await signup(page, 'not-an-email');
    check('invalid email is refused on the page', /valid email/.test(await page.textContent('#signup-error')));
    await signup(page, 'busy+1@example.com');
    await page.waitForFunction(() => /Too many/.test(document.getElementById('signup-error').textContent));
    check('sign-up limit (429) message is shown', true);
    await signup(page, 'budget+1@example.com');
    await waitReady(page);
    const long = await ask(page, 'word '.repeat(400));
    check('prompt too long is shown plainly', long.error && long.error.code === 'prompt_too_long' && /too long/.test(await page.textContent('#messages .msg.note.bad')), long.error && long.error.message);
    const r = await ask(page, 'Write two sentences about the sea.');
    check('daily budget message from the server is shown', r.error && r.error.code === 'limit' && /allowance/.test(r.error.message) &&
      (await page.$$eval('#messages .msg.note.bad', (els) => els.map((e) => e.textContent).join(' '))).includes(r.error.message), r.error ? r.error.message : 'no error');
    // an unknown token: back to the first screen
    await page.evaluate(() => sessionStorage.setItem('pgw.session', 'not-a-token'));
    await page.reload();
    await page.waitForSelector('#signup:not([hidden])');
    check('an expired session returns to sign-up', /session has ended/.test(await page.textContent('#signup-error')));
    await page.context().close();
  },

  // a model file with one flipped bit (fresh origin, empty cache): refused, nothing runs, nothing is cached;
  // then the interrupted download resumes with the pieces already here. Both ways of holding the files.
  async corrupt_asset(browser) {
    const manifest = JSON.parse(fs.readFileSync(path.join(ASSETS, 'manifest.json')));
    const victim = manifest.blobs.weights.pieces[1].file;
    for (const mode of ['memory', 'streaming']) {
      const srv = await startServer({ assets: ASSETS, upstream: arg('upstream'), wasm: arg('wasm'), testHooks: true, corruptAsset: victim });
      const page = await open(browser, srv.url + GREEDY + (mode === 'streaming' ? '&stream=1' : ''));
      await signup(page, 'corrupt@example.com');
      const st = await waitReady(page);
      const text = await page.textContent('#loading-text');
      const kept = await page.evaluate(async (f) => {
        if (await (await caches.open('pgw-model-files-v1')).match(new URL('assets/' + f, location.href).href)) return true;
        try {
          const top = await (await navigator.storage.getDirectory()).getDirectoryHandle('pgw-model-files');
          for await (const dir of top.values()) { try { await dir.getFileHandle(f); return true; } catch (e) { /* not there */ } }
        } catch (e) { /* no store */ }
        return false;
      }, victim);
      check(`corrupted model file is refused, ${mode} (fail closed, clear message, not kept)`,
        !st.ready && st.errors[0] && st.errors[0].code === 'asset_mismatch' && /SHA-256/.test(text) && !kept && srv.stats.frames_up === 0 &&
        (await page.isDisabled('#send')), (st.errors[0] ? st.errors[0].message : 'page became ready') + ` [kept ${kept}, frames ${srv.stats.frames_up}, text ${/SHA-256/.test(text)}]`);
      await page.waitForTimeout(1500);             // let the other download lanes finish their pieces
      srv.options.corruptAsset = null;             // the server is repaired
      const b0 = srv.stats.asset_bytes;
      await page.reload();
      const st2 = await waitReady(page);
      const again = srv.stats.asset_bytes - b0;
      check(`interrupted download resumes, ${mode} (only the missing pieces are fetched)`,
        !!st2.ready && st2.ready.mode === mode && again > 0 && again < manifest.total_bytes && st2.ready.stats.cached_bytes > 0 &&
        st2.ready.stats.download_bytes + st2.ready.stats.cached_bytes === manifest.total_bytes,
        `${r1(again / 1e6)} MB of ${r1(manifest.total_bytes / 1e6)} MB fetched on the second visit`);
      await page.context().close();
      await srv.close();
    }
  },

  // two models on offer: the sign-up screen lets the visitor pick; the pick is used
  async picker(browser) {
    const dir = ASSETS.replace(/\/+$/, '') + '-picker';
    fs.rmSync(dir, { recursive: true, force: true });
    fs.mkdirSync(dir);
    for (const f of fs.readdirSync(ASSETS)) fs.symlinkSync(path.join(ASSETS, f), path.join(dir, f));
    const m = JSON.parse(fs.readFileSync(path.join(ASSETS, 'manifest.json')));
    m.model += '-second';
    fs.writeFileSync(path.join(dir, 'manifest.second.json'), JSON.stringify(m));
    const srv = await startServer({ assets: dir, upstream: arg('upstream'), wasm: arg('wasm'), testHooks: true });
    const page = await open(browser, srv.url + GREEDY);
    await page.waitForSelector('#models:not([hidden])');
    const names = await page.$$eval('#models input', (els) => els.map((e) => [e.value, e.checked, e.disabled]));
    await page.check(`#models input[value="${m.model}"]`);
    fs.mkdirSync(SHOTS, { recursive: true });
    await page.screenshot({ path: path.join(SHOTS, 'signup-models.png') });
    await signup(page, 'picker@example.com');
    const st = await waitReady(page);
    const r = st.ready ? await ask(page, REF.cases[0].turns[0].user) : {};
    check('model picker: two models offered, the first is the default, the picked one runs',
      names.length === 2 && names[0][1] && !names[1][1] && !!st.ready && st.ready.model === m.model && r.turn && sameAsRef(r.turn, REF.cases[0].turns[0]).tokens,
      JSON.stringify(names));
    await page.context().close();
    await srv.close();
    fs.rmSync(dir, { recursive: true, force: true });
  },

  // several rows per decode pass (?rows=N): the same tokens, a schedule that does not follow the drafts, the
  // draft head as one more verified file, and the checks still closed
  async rows(browser, srv) {
    const manifest = JSON.parse(fs.readFileSync(path.join(ASSETS, 'manifest.json')));
    const hasHead = !!manifest.draft;
    // a turn, then its dummy passes; returns the requests the provider saw for it
    const turnAndDrain = async (page, server, text) => {
      const up0 = server.stats.frames_up;
      const d0 = await page.evaluate(() => window.__pgw.drains.length);
      const r = await ask(page, text);
      if (r.turn) await page.waitForFunction((d) => window.__pgw.drains.length > d || window.__pgw.errors.length > 0, d0, { timeout: 20 * 60e3 });
      const drain = await page.evaluate(() => window.__pgw.drains.at(-1));
      return { ...r, drain, requests: server.stats.frames_up - up0 };
    };
    const fixed = (x, trips) => x.turn && x.drain && x.drain.owed === 0 &&
      x.requests === trips * (Math.ceil(x.turn.feed_rows / 48) + x.turn.tokens.length - 1);

    for (const [rows, extra, want] of [[2, '', hasHead ? 'head+lookup' : 'lookup'], [3, '&draft=lookup', 'lookup'], [2, '&stream=1', 'lookup']]) {
      const page = await open(browser, srv.url + GREEDY + '&rows=' + rows + extra);
      const b0 = srv.stats.asset_bytes;
      await signup(page, `rows${rows}${extra.length}@example.com`);
      const st = await waitReady(page);
      const name = `rows=${rows}${extra}`;
      check(`${name}: ready, drafts from ${want}`, !!st.ready && st.ready.rows === rows && st.ready.draft === want, st.ready ? st.ready.draft : st.errors.map((e) => e.message).join(' | '));
      if (!st.ready) { await page.context().close(); continue; }
      if (extra === '' && hasHead) {
        check('rows=2: the draft head is one more model file, downloaded and checked against the manifest',
          st.ready.stats.download_bytes + st.ready.stats.cached_bytes === manifest.total_bytes + manifest.draft.bytes &&
          srv.stats.asset_bytes - b0 >= manifest.draft.bytes, `${manifest.draft.bytes} bytes`);
      }
      let ok = true, sched = true, per = [];
      for (const ci of extra === '&stream=1' ? [1] : [0, 1, 2]) {
        if (ci > 0 && extra !== '&stream=1') await newChat(page);
        for (const ref of REF.cases[ci].turns) {
          const x = await turnAndDrain(page, srv, ref.user);
          const same = x.turn ? sameAsRef(x.turn, ref) : {};
          ok = ok && same.ids && same.tokens && same.logits;
          sched = sched && fixed(x, st.ready.trips_per_token);
          if (x.turn && x.turn.decode) per.push(`${x.turn.tokens.length} tokens in ${x.turn.decode.passes} passes + ${x.drain.passes} dummy`);
          else if (!x.turn) per.push(x.error.message);
        }
      }
      check(`${name}: prompt ids, tokens and first logits equal the native reference`, ok, per.join('; '));
      check(`${name}: one decode pass per generated token, whatever the drafts did (requests seen by the server)`, sched, per.join('; '));
      if (extra === '') {
        // stop in the middle of a sampled answer: the passes that are due still run, then the conversation continues
        await page.goto(srv.url + '?max_tokens=40&rows=2');
        await waitReady(page);
        const up0 = srv.stats.frames_up;
        await page.fill('#input', 'Write a long story about a lighthouse.');
        await page.press('#input', 'Enter');
        await page.waitForFunction(() => document.querySelector('#messages .msg.assistant.pending') && document.querySelector('#messages .msg.assistant.pending').textContent.length > 12);
        await page.click('#stop');
        await page.waitForFunction(() => window.__pgw.drains.length > 0 || window.__pgw.errors.length > 0, null, { timeout: 10 * 60e3 });
        const stopped = await page.evaluate(() => ({ t: window.__pgw.turns.at(-1), d: window.__pgw.drains.at(-1) }));
        const tr = st.ready.trips_per_token, base = stopped.t ? tr * (Math.ceil(stopped.t.feed_rows / 48) + stopped.t.tokens.length - 1) : -1;
        const sent = srv.stats.frames_up - up0;
        const after = await ask(page, 'Thanks. Say goodbye in one short sentence.');
        check('rows=2: stop cancels the answer, the passes that are due still run, the conversation continues',
          stopped.t && stopped.t.finish === 'cancelled' && stopped.d && stopped.d.owed === 0 && sent >= base && sent < base + tr && after.turn && after.turn.text.length > 0,
          stopped.t ? `${stopped.t.tokens.length} tokens, ${sent} requests (${base} for whole passes)` : 'no turn');
      }
      const pr = await problems(page);
      check(`${name}: no CSP violations or console errors`, pr.length === 0, pr.join(' | '));
      await page.context().close();
    }

    // one wrong bit in a reply of a decode pass with drafts, and in a reply of a dummy pass: refused before use
    const ref = REF.cases[1].turns[0];
    const trips = manifest.linears.length / 4;     // one remote linear per layer
    for (const [at, where] of [[trips + 6, 'a decode pass'], [trips * (ref.tokens.length - 1) + 1, 'the last (a dummy) pass']]) {
      const page = await open(browser, srv.url + GREEDY + '&rows=2');
      await signup(page, `tamper+at${at}@example.com`);
      await waitReady(page);
      const r = await ask(page, ref.user);
      await page.waitForFunction(() => window.__pgw.errors.length > 0, null, { timeout: 10 * 60e3 });
      const err = await page.evaluate(() => window.__pgw.errors.at(-1));
      const up0 = srv.stats.frames_up;
      const again = await ask(page, 'hello');
      const whole = where !== 'a decode pass' ? r.turn && sameAsRef(r.turn, ref).tokens : !!r.error;
      check(`rows=2: a tampered reply in ${where} fails closed (not used, visitor told, nothing more sent)`,
        err && err.code === 'integrity' && whole && again.error && again.error.code === 'integrity' && srv.stats.frames_up === up0,
        (err ? err.code : 'no error') + (r.turn ? `; answer of ${r.turn.tokens.length} tokens was complete before` : ''));
      await page.context().close();
    }

    // the draft head with one flipped bit is refused like any model file; a manifest without one still works
    if (hasHead) {
      const bad = await startServer({ assets: ASSETS, upstream: arg('upstream'), wasm: arg('wasm'), testHooks: true, corruptAsset: manifest.draft.pieces[0].file });
      const page = await open(browser, bad.url + GREEDY + '&rows=2');
      await signup(page, 'drafthead@example.com');
      const st = await waitReady(page);
      check('rows=2: a corrupted draft head file is refused (fail closed, nothing runs)',
        !st.ready && st.errors[0] && st.errors[0].code === 'asset_mismatch' && bad.stats.frames_up === 0, st.errors[0] ? st.errors[0].message : 'page became ready');
      await page.context().close();
      await bad.close();
      const dir = ASSETS.replace(/\/+$/, '') + '-nohead';
      fs.rmSync(dir, { recursive: true, force: true });
      fs.mkdirSync(dir);
      for (const f of fs.readdirSync(ASSETS)) if (f !== 'manifest.json') fs.symlinkSync(path.join(ASSETS, f), path.join(dir, f));
      const m = { ...manifest };
      delete m.draft;
      fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(m));
      const plain = await startServer({ assets: dir, upstream: arg('upstream'), wasm: arg('wasm'), testHooks: true });
      const p2 = await open(browser, plain.url + GREEDY + '&rows=2');
      await signup(p2, 'nohead@example.com');
      const st2 = await waitReady(p2);
      const x = st2.ready ? await turnAndDrain(p2, plain, ref.user) : {};
      check('rows=2 with a manifest that lists no draft head: prompt lookup only, same tokens, same schedule',
        !!st2.ready && st2.ready.draft === 'lookup' && x.turn && sameAsRef(x.turn, ref).tokens && fixed(x, st2.ready.trips_per_token));
      await p2.context().close();
      await plain.close();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  },

  // phone width screenshot (not part of the checks)
  async phone(browser, srv) {
    const page = await open(browser, srv.url + GREEDY, { viewport: { width: 390, height: 780 } });
    await page.screenshot({ path: path.join(SHOTS, 'signup-phone.png') });
    await signup(page, 'phone@example.com');
    await waitReady(page);
    await ask(page, REF.cases[1].turns[0].user);
    await page.screenshot({ path: path.join(SHOTS, 'chat-phone.png') });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    check('phone width: no horizontal overflow', !overflow);
    await page.context().close();
  },
};

(async () => {
  const srv = await startServer({ assets: ASSETS, upstream: arg('upstream'), wasm: arg('wasm'), web: arg('web'), testHooks: true });
  const browser = await chromium.launch({ headless: true });
  for (const [name, fn] of Object.entries(scenarios)) {
    if (ONLY && !ONLY.includes(name)) continue;
    console.log('--- ' + name);
    try { await fn(browser, srv); } catch (e) { check(name + ': completed', false, String(e).split('\n')[0]); }
  }
  await browser.close();
  await srv.close();
  const failed = checks.filter((c) => !c.ok);
  console.log(JSON.stringify({ passed: checks.length - failed.length, failed: failed.map((c) => c.name), ...report }, null, 1));
  process.exit(failed.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });

// The page in headless Chromium against the PROVIDER's browser channel (pgw.service.browser_channel on the web
// listener), not the development proxy of tools/devserver.js. Start the service first, see
// docs/operations/browser-client.md, with PGW_BROWSER_CLIENT_DIR=web and PGW_BROWSER_ASSETS_DIR=<assets>.
//
//   node tools/run_provider.js --url http://127.0.0.1:8442/c/ --ref /dev/shm/bc/ref.json [--only main,two_tabs,session,rows]
//   node tools/run_provider.js --url ... --ref ... --only budget     (service started with PGW_BROWSER_ROWS_PER_DAY=40)
//
// Exit code 0 only if every check passed.
const fs = require('fs');
const { chromium } = require('playwright');

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const URL_ = arg('url', 'http://127.0.0.1:8442/c/');
const REF = JSON.parse(fs.readFileSync(arg('ref')));
const ONLY = arg('only', 'main,two_tabs,session,rows').split(',');
const GREEDY = `?temperature=0&max_tokens=${REF.max_tokens}&logits=1`;
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const r1 = (x) => Math.round(x * 10) / 10;
const checks = [];
const report = {};
function check(name, ok, detail) {
  checks.push({ name, ok: !!ok });
  console.log((ok ? 'PASS  ' : 'FAIL  ') + name + (detail ? '  ' + detail : ''));
}
async function open(browser, url) {
  const ctx = await browser.newContext({ viewport: { width: 1100, height: 800 } });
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
async function signup(page, email) { await page.fill('#email', email); await page.click('#start'); }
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
const same = (turn, ref) => ({ ids: eq(turn.prompt_ids, ref.prompt_ids), tokens: eq(turn.tokens, ref.tokens), logits: turn.first_logits_sha256 === ref.logits_sha256[0] });
const problems = async (page) => page.problems.concat(await page.evaluate(() => window.__csp || []));
const stamp = Date.now().toString(36);

const scenarios = {
  async main(browser) {
    const page = await open(browser, URL_ + GREEDY);
    await page.waitForSelector('#signup:not([hidden])');
    const t0 = Date.now();
    await signup(page, `first-${stamp}@example.com`);
    const st = await waitReady(page);
    check('sign-up then model ready through the provider\'s /c/ routes', !!st.ready, st.errors.map((e) => e.message).join(' | '));
    if (!st.ready) return;
    const S = st.ready.stats;
    report.first_visit = { startup_s: r1((Date.now() - t0) / 1e3), download_MB: r1(S.download_bytes / 1e6), cross_origin_isolated: S.isolated };
    check('cross-origin isolated', S.isolated === true);
    check('first visit downloaded every model file', S.download_bytes === S.total_bytes, `${S.download_bytes} bytes`);
    for (const ci of [0, 1]) {
      const ref = REF.cases[ci].turns[0];
      if (ci > 0) await newChat(page);
      const r = await ask(page, ref.user);
      const s = r.turn ? same(r.turn, ref) : {};
      check(`prompt ${ci + 1}: prompt ids, tokens and first logits equal the native reference`, s.ids && s.tokens && s.logits,
        r.turn ? JSON.stringify(r.turn.text) + ' ' + JSON.stringify(s) : r.error.message);
      if (r.turn && r.turn.decode) report.decode = { tok_per_s: r1(r.turn.decode.tok_per_s), trips_per_token: r.turn.decode.trips_per_token };
    }
    await newChat(page);
    let ok = true;
    for (const ref of REF.cases[2].turns) {
      const r = await ask(page, ref.user);
      const s = r.turn ? same(r.turn, ref) : {};
      ok = ok && s.ids && s.tokens && s.logits;
    }
    check('two-turn conversation on the kept cache equals the native reference', ok);
    const pr = await problems(page);
    check('no CSP violations or console errors', pr.length === 0, pr.join(' | '));
    await page.context().close();
  },
  async two_tabs(browser) {
    const ref = REF.cases[1].turns[0];
    const pages = await Promise.all([0, 1].map(() => open(browser, URL_ + GREEDY)));
    await Promise.all(pages.map((p, i) => signup(p, `tab${i}-${stamp}@example.com`)));
    await Promise.all(pages.map(waitReady));
    const rs = await Promise.all(pages.map((p) => ask(p, ref.user)));
    check('two tabs at once: both equal the native reference', rs.every((r) => r.turn && same(r.turn, ref).tokens && same(r.turn, ref).logits),
      rs.map((r) => (r.turn ? r1(r.turn.decode.tok_per_s) + ' tok/s' : r.error.message)).join(', '));
    for (const p of pages) await p.context().close();
  },
  async session(browser) {
    const page = await open(browser, URL_);
    await page.evaluate(() => sessionStorage.setItem('pgw.session', 'not-a-token'));
    await page.reload();
    await page.waitForSelector('#signup:not([hidden])');
    check('an unknown session returns to sign-up', /session has ended/.test(await page.textContent('#signup-error')));
    await signup(page, 'not-an-email');
    check('invalid email is refused on the page', /valid email/.test(await page.textContent('#signup-error')));
    await page.context().close();
  },
  // several rows per decode pass (?rows=2) through the provider's own channel: the same tokens, and the dummy
  // passes that keep one decode pass per generated token have run
  async rows(browser) {
    const ref = REF.cases[1].turns[0];
    const page = await open(browser, URL_ + GREEDY + '&rows=2');
    await signup(page, `rows-${stamp}@example.com`);
    const st = await waitReady(page);
    const r = st.ready ? await ask(page, ref.user) : { error: st.errors[0] };
    if (r.turn) await page.waitForFunction(() => window.__pgw.drains.length > 0 || window.__pgw.errors.length > 0, null, { timeout: 20 * 60e3 });
    const drain = await page.evaluate(() => window.__pgw.drains.at(-1));
    const s = r.turn ? same(r.turn, ref) : {};
    check('?rows=2: prompt ids, tokens and first logits equal the native reference; one decode pass per generated token',
      st.ready && st.ready.rows === 2 && s.ids && s.tokens && s.logits && drain && drain.owed === 0 &&
      r.turn.decode.passes + drain.passes === r.turn.tokens.length - 1,
      r.turn ? `drafts from ${st.ready.draft}: ${r.turn.tokens.length} tokens in ${r.turn.decode.passes} passes + ${drain ? drain.passes : '?'} dummy` : r.error.message);
    const pr = await problems(page);
    check('?rows=2: no CSP violations or console errors', pr.length === 0, pr.join(' | '));
    await page.context().close();
  },
  // needs a service started with a small PGW_BROWSER_ROWS_PER_DAY (40)
  async budget(browser) {
    const page = await open(browser, URL_ + '?temperature=0&max_tokens=24');
    await signup(page, `budget-${stamp}@example.com`);
    await waitReady(page);
    let r = await ask(page, 'Write two sentences about the sea.');
    for (let i = 0; i < 4 && !r.error; i++) r = await ask(page, 'And two more sentences, please.');
    const shown = await page.$$eval('#messages .msg.note.bad', (els) => els.map((e) => e.textContent).join(' '));
    check('daily budget message from the provider is shown', r.error && r.error.code === 'limit' && /allowance/.test(r.error.message) && shown.includes(r.error.message),
      r.error ? r.error.message : 'no error');
    await page.context().close();
  },
};

(async () => {
  const browser = await chromium.launch({ headless: true });
  for (const [name, fn] of Object.entries(scenarios)) {
    if (!ONLY.includes(name)) continue;
    console.log('--- ' + name);
    try { await fn(browser); } catch (e) { check(name + ': completed', false, String(e).split('\n')[0]); }
  }
  await browser.close();
  const failed = checks.filter((c) => !c.ok);
  console.log(JSON.stringify({ passed: checks.length - failed.length, failed: failed.map((c) => c.name), ...report }, null, 1));
  process.exit(failed.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });

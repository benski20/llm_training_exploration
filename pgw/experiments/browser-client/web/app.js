// The page: sign-up, then the chat. All client work happens in worker.js; this file is the interface only.
// The session token is kept in sessionStorage (this tab, until it is closed). Messages are never stored.
const $ = (id) => document.getElementById(id);
const BASE = new URL('./', location.href).href;          // the page lives at <origin>/c/
const TOKEN_KEY = 'pgw.session';
const BUNDLE = ['app.js', 'client.js', 'favicon.svg', 'index.html', 'localworker.js', 'maskworker.js', 'ndm.js', 'pgw_web_core.wasm', 'store.js', 'style.css', 'tokenizer.js', 'worker.js'];
const OPTIONAL = ['ndm.js'];   // fetched and hashed only where /c/config offers the mode without a model download
const MODEL_KEY = 'pgw.model';
const MODE_KEY = 'pgw.mode';
const LARGE = 1.5e9;   // model files above this are kept on disk and streamed (see client.js)
const q = new URLSearchParams(location.search);
const num = (k) => (q.has(k) && q.get(k) !== '' && isFinite(Number(q.get(k))) ? Number(q.get(k)) : undefined);
const MB = (b) => (b / 1e6).toFixed(b < 1e7 ? 1 : 0);

// what automated tests read (everything here is already visible in the page)
const T = (window.__pgw = { state: 'signup', ready: null, turns: [], errors: [], drains: [], bundle_sha256: null, masks: null, mask_waits: 0, mask_failures: 0 });

let worker = null;
let info = null;          // from the worker when it is ready
let turn = null;          // the answer being generated: { id, el, t0 }
let turnSeq = 0;
let sawNetwork = false, netT0 = 0, netBytes0 = 0;
let initFailed = false;

function show(which) {
  $('signup').hidden = which !== 'signup';
  $('chat').hidden = which !== 'chat';
  T.state = which;
}

function getToken() { try { return sessionStorage.getItem(TOKEN_KEY); } catch (e) { return null; } }
function setToken(t) { try { if (t) sessionStorage.setItem(TOKEN_KEY, t); else sessionStorage.removeItem(TOKEN_KEY); } catch (e) { /* memory only */ } }

// ---------------------------------------------------------------- sign-up
function signupError(text) {
  const el = $('signup-error');
  el.textContent = text || '';
  el.hidden = !text;
}

async function signup(ev) {
  ev.preventDefault();
  const email = $('email').value.trim();
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) { signupError('Please enter a valid email address.'); return; }
  $('start').disabled = true;
  signupError('');
  try {
    const res = await fetch(BASE + 'signup', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email }), cache: 'no-store',
    });
    let body = null;
    try { body = await res.json(); } catch (e) { /* not JSON */ }
    if (!res.ok || !body || !body.token) {
      signupError((body && body.message) || 'Sign-up is not available right now. Please try again later.');
      return;
    }
    memoryToken = body.token;
    setToken(body.token);
    const picked = document.querySelector('input[name="model"]:checked');
    chosenModel = picked ? picked.value : null;
    try { if (chosenModel) sessionStorage.setItem(MODEL_KEY, chosenModel); else sessionStorage.removeItem(MODEL_KEY); } catch (e) { /* memory only */ }
    const mode = document.querySelector('input[name="mode"]:checked');
    chosenMode = mode ? mode.value : 'full';
    try { sessionStorage.setItem(MODE_KEY, chosenMode); } catch (e) { /* memory only */ }
    startChat(body.token);
  } catch (e) {
    signupError('The server could not be reached. Check your connection and try again.');
  } finally {
    $('start').disabled = false;
  }
}

const GB = (b) => (b / 1e9).toFixed(1);
function sizeNote(bytes) {
  // an honest notice before the one-time download
  if (bytes <= LARGE) return `${MB(bytes)} MB download on the first visit, kept in this browser afterwards.`;
  return `${GB(bytes)} GB download on the first visit (about ${Math.ceil(bytes / 12.5e6 / 60)} minutes at 100 Mbit/s), kept in this browser afterwards. ` +
    `Needs a desktop computer with ${Math.ceil(bytes * 1.1 / 1e9)} GB of free disk and 8 GB of memory. Every start takes a few minutes, and answers are slower.`;
}

// The mode without a model download, when this server and this model offer it: the bytes the page would fetch
// (from the manifest: the listed small files and the hint files). null: not offered.
function thinOffer(cfg, meta) {
  const m = meta.modes && meta.modes.thin;
  if (!m || !meta.head || !Array.isArray(m.blobs) || !Array.isArray(m.hints) || m.blobs.some((k) => !meta.blobs[k])) return null;
  const double = cfg.ndm_test_double === true;          // the development server's test double (it has no hint files)
  const hints = meta.hints || {};
  const haveHints = m.hints.every((h) => hints[h]);
  if (!(cfg.ndm === true && haveHints) && !double) return null;
  const bytes = m.blobs.reduce((x, k) => x + meta.blobs[k].bytes, 0) + m.hints.reduce((x, h) => x + (hints[h] ? hints[h].bytes : 0), 0);
  return { bytes, double, hints: haveHints };
}

function modeChoice(cfg, metas, models) {
  // offered for the model that is selected; the full download stays the default
  const box = $('modes');
  const picked = document.querySelector('input[name="model"]:checked');
  const i = picked ? Math.max(0, models.findIndex((m) => m.model === picked.value)) : 0;
  const meta = metas[i];
  const offer = thinOffer(cfg, meta);
  box.textContent = '';
  box.hidden = !offer;
  if (!offer) return;
  const L = meta.arch.layers;
  const add = (value, name, text, checked) => {
    const label = document.createElement('label');
    label.className = 'model';
    const input = document.createElement('input');
    input.type = 'radio'; input.name = 'mode'; input.value = value; input.checked = checked;
    const n = document.createElement('span');
    n.className = 'model-name';
    n.textContent = name;
    const note = document.createElement('span');
    note.className = 'model-note';
    note.textContent = text;
    label.append(input, n, note);
    box.appendChild(label);
  };
  add('full', 'Download the model', `${sizeNote(meta.total_bytes)} Fastest: ${L} round trips to our server for each word piece of an answer.`, true);
  add('thin', 'No model download',
    `${MB(offer.bytes)} MB download${offer.hints ? '' : ' (plus hint files, which this test server does not have)'}: none of the model's weights reach this browser. ` +
    `Slower: ${4 * L + 1} round trips for each word piece, and our server has to prepare encrypted masks before and during every answer, which can take minutes. ` +
    'This mode uses a newer part of the design that has not had an independent security review.', false);
}

async function signupNote() {
  // tell the visitor about the one-time download before they start; offer the larger model when there is one
  try {
    const cfg = await (await fetch(BASE + 'config', { cache: 'no-store' })).json();
    const models = Array.isArray(cfg.models) && cfg.models.length ? cfg.models : [cfg];
    const metas = await Promise.all(models.map(async (m) => (await (await fetch(new URL(m.manifest, BASE), { cache: 'no-store' })).json())));
    const sizes = metas.map((m) => m.total_bytes);
    try { modeChoice(cfg, metas, models); } catch (e) { $('modes').hidden = true; }
    $('models').addEventListener('change', () => modeChoice(cfg, metas, models));
    if (models.length === 1) {
      $('signup-note').textContent = 'The model: ' + sizeNote(sizes[0]) + (sizes[0] <= LARGE ? ' Best on a computer with a good connection.' : '');
      return;
    }
    let free = Infinity;
    try { const e = await navigator.storage.estimate(); free = (e.quota || 0) - (e.usage || 0); } catch (e) { /* unknown */ }
    const phone = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
    const box = $('models');
    models.forEach((m, i) => {
      const large = sizes[i] > LARGE;
      const why = !large ? '' : phone ? 'Not available on phones and tablets.' : !navigator.storage || !navigator.storage.getDirectory ? 'This browser cannot store it.'
        : free < sizes[i] * 1.1 ? `This browser offers ${GB(Math.max(0, free))} GB of storage; ${GB(sizes[i] * 1.1)} GB are needed.` : '';
      const label = document.createElement('label');
      label.className = 'model' + (why ? ' off' : '');
      const input = document.createElement('input');
      input.type = 'radio'; input.name = 'model'; input.value = m.model; input.checked = i === 0; input.disabled = !!why;
      const name = document.createElement('span');
      name.className = 'model-name';
      name.textContent = m.model;
      const note = document.createElement('span');
      note.className = 'model-note';
      note.textContent = sizeNote(sizes[i]) + (why ? ' ' + why : '');
      label.append(input, name, note);
      box.appendChild(label);
    });
    box.hidden = false;
  } catch (e) { /* the note is optional */ }
}

// ---------------------------------------------------------------- chat
let memoryToken = null;
let chosenModel = null;
let chosenMode = null;

// The mode without a model download: say what the page is doing about masks, and when an answer waits for them.
function onMasks(m) {
  T.masks = m;
  const el = $('mask-status');
  el.hidden = false;
  if (m.waiting) T.mask_waits++;
  if (m.failed) T.mask_failures++;
  const ready = `${m.left} token position${m.left === 1 ? '' : 's'} ready`;
  if (m.failed) el.textContent = `Masks: our server did not deliver the next batch (${ready}). Trying again${m.retry_ms ? ' in ' + Math.ceil(m.retry_ms / 1000) + ' s' : ''}.`;
  else if (m.preparing) el.textContent = 'Preparing your first message: fetching the public hint files it needs and asking our server for the check values, under encryption. Nothing of the model was fetched before you sent it. This can take minutes.';
  else if (m.waiting) el.textContent = `Waiting for our server to prepare encrypted masks for the next step (${ready}, ${m.wanted} needed). This can take minutes.`;
  else if (m.fetching) el.textContent = `Masks: ${ready}; our server is preparing the next batch.`;
  else el.textContent = `Masks: ${ready}.`;
  el.classList.toggle('waiting', !!m.waiting || !!m.failed);
}

function addMsg(cls, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + cls;
  el.textContent = text;
  const box = $('messages');
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}
const note = (text, bad) => addMsg('note' + (bad ? ' bad' : ''), text);

function setBusy(busy) {
  $('send').hidden = busy;
  $('stop').hidden = !busy;
  $('send').disabled = !info || busy || !$('input').value.trim();
}

function onProgress(p) {
  if (initFailed) return;       // the message of a failed start stays on screen
  const bar = $('bar');
  if (p.phase === 'files') {
    bar.max = p.total;
    bar.value = p.done;
    if (p.network > 0) {
      const now = performance.now();
      if (!sawNetwork) { sawNetwork = true; netT0 = now; netBytes0 = p.network; }
      const rate = (p.network - netBytes0) / Math.max(1, now - netT0) * 1000;   // bytes per second
      const left = rate > 0 && now - netT0 > 1500 ? (p.total - p.done) / rate : NaN;
      const eta = !isFinite(left) ? 'estimating the time left' : left < 90 ? `about ${Math.ceil(left)} s left` : `about ${Math.ceil(left / 60)} min left`;
      const amount = p.total > LARGE ? `${GB(p.done)} of ${GB(p.total)} GB` : `${MB(p.done)} of ${MB(p.total)} MB`;
      $('loading-text').textContent = `Downloading the model, one time only: ${amount}, ${eta}`;
    } else {
      $('loading-text').textContent = p.total > LARGE ? `Checking the model files kept in this browser: ${GB(p.done)} of ${GB(p.total)} GB` : 'Loading the model from this browser';
    }
  } else {
    bar.max = p.total || 1; bar.value = p.total ? p.done : 1;
    $('loading-text').textContent = p.phase === 'source' ? 'Preparing your keys for the encrypted mask service'
      : p.phase === 'checks' ? 'Asking our server for the check values, under encryption' : 'Preparing your key and the checks';
  }
}

function onReady(m) {
  info = m;
  T.ready = m;
  $('loading').hidden = true;
  $('model-name').textContent = m.model;
  $('model-files').textContent = `Model files: ${MB(m.stats.total_bytes)} MB, kept in this browser after the first visit; each file is checked against its SHA-256 before use (manifest ${m.manifest_sha256.slice(0, 16)}…).`;
  $('speed-why').textContent = `Every token of an answer takes ${m.trips_per_token} round trips to the GPU, one after another: this browser encrypts each step, the GPU computes on masked data, and this browser checks and decrypts the result. The speed therefore follows your connection: its delay to our server, and its upload speed.`;
  if (m.mode === 'thin') {
    $('model-files').textContent = `No model weights are in this browser: it downloaded ${MB(m.stats.total_bytes)} MB of small tables${m.stats.hint_bytes ? ' and hint files' : ''}, each checked against its SHA-256 (manifest ${m.manifest_sha256.slice(0, 16)}…).`;
    $('speed-why').textContent = `Every token of an answer takes ${m.trips_per_token} round trips to the GPU, one after another, because this browser holds none of the model: every step is computed there on masked data, and this browser checks and decrypts each result. Our server also has to prepare the masks ahead of time, under encryption; when they are not ready, the answer waits and this page says so.`;
    if (m.ondemand) $('model-files').textContent = `No model weights are in this browser, and nothing derived from them was fetched yet: it downloaded ${MB(m.stats.total_bytes)} MB of small tables. The public hint files are fetched in parts when your first message needs them, each part checked against its SHA-256 (manifest ${m.manifest_sha256.slice(0, 16)}…).`;
    $('mode-note').hidden = false;
    $('mode-note-double').hidden = m.source !== 'test-double';
  }
  $('new-chat').hidden = false;
  setBusy(false);
  $('input').focus();
}

function onToken(m) {
  if (!turn || m.id !== turn.id) return;
  turn.el.textContent = m.text.replace(/�+$/, '');
  if (m.tokens > 1 && m.elapsed_ms > 0) showSpeed((m.tokens - 1) / (m.elapsed_ms / 1000));
  const box = $('messages');
  box.scrollTop = box.scrollHeight;
}

function showSpeed(tps, rt) {
  $('speed').textContent = `Speed: ${tps < 10 ? tps.toFixed(1) : tps.toFixed(0)} tokens/s` + (rt ? `, ${rt < 10 ? rt.toFixed(1) : rt.toFixed(0)} ms per round trip` : '');
}

function endTurn() {
  if (turn) turn.el.classList.remove('pending');
  turn = null;
  setBusy(false);
}

function onDone(m) {
  const r = m.result;
  T.turns.push(r);
  if (turn && m.id === turn.id) {
    turn.el.textContent = r.text;
    if (r.finish === 'cancelled') {
      const s = document.createElement('span');
      s.className = 'meta';
      s.textContent = r.tokens.length ? 'Stopped' : 'Stopped before the first word; this message was not kept';
      turn.el.appendChild(s);
    } else if (r.finish === 'length') {
      const s = document.createElement('span');
      s.className = 'meta';
      s.textContent = 'The answer reached the length limit of the preview';
      turn.el.appendChild(s);
    }
  }
  if (r.decode) showSpeed(r.decode.tok_per_s, r.decode.wait_ms_per_trip);
  endTurn();
}

function onError(m) {
  T.errors.push({ code: m.code, message: m.message, during: m.during, limit: m.limit });
  if (m.code === 'auth') {
    // the session is over: back to the first screen
    setToken(null);
    memoryToken = null;
    if (worker) { worker.terminate(); worker = null; }
    info = null;
    show('signup');
    signupError(m.message);
    return;
  }
  if (m.during === 'init') {
    initFailed = true;
    $('loading-text').textContent = m.message;
    $('loading-text').classList.add('error');
    return;
  }
  if (turn && !turn.el.textContent) turn.el.remove();
  note(m.message, true);
  endTurn();
}

function send(ev) {
  if (ev) ev.preventDefault();
  const text = $('input').value.trim();
  if (!text || !info || turn) return;
  $('input').value = '';
  grow();
  addMsg('user', text);
  const el = addMsg('assistant pending', '');
  turn = { id: ++turnSeq, el };
  setBusy(true);
  const s = info.sampling || {};
  worker.postMessage({ type: 'chat', id: turn.id, text, opts: {
    temperature: num('temperature') ?? s.temperature ?? 0.7, top_p: num('top_p') ?? s.top_p ?? 0.8,
    top_k: num('top_k') ?? s.top_k ?? 0, max_tokens: num('max_tokens'), chunk: num('chunk'),
    keep_first_logits: q.get('logits') === '1',
  } });
}

function grow() {
  const ta = $('input');
  ta.style.height = 'auto';
  ta.style.height = Math.min(ta.scrollHeight + 2, 150) + 'px';
  $('send').disabled = !info || !!turn || !ta.value.trim();
}

function startChat(token) {
  show('chat');
  $('loading').hidden = false;
  $('loading-text').classList.remove('error');
  $('loading-text').textContent = 'Starting';
  $('messages').textContent = '';
  sawNetwork = false;
  initFailed = false;
  worker = new Worker('worker.js', { type: 'module' });
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === 'progress') onProgress(m);
    else if (m.type === 'ready') onReady(m);
    else if (m.type === 'token') onToken(m);
    else if (m.type === 'done') onDone(m);
    else if (m.type === 'error') onError(m);
    else if (m.type === 'drained') T.drains.push(m);
    else if (m.type === 'masks') onMasks(m);
    else if (m.type === 'reset') { $('messages').textContent = ''; note('New chat. The previous conversation was erased from this page.'); }
  };
  worker.onerror = (e) => onError({ code: 'internal', during: info ? 'chat' : 'init',
    message: 'This browser could not run the page (' + (e.message || 'worker error') + '). A recent Chrome, Edge, Firefox or Safari is needed.' });
  $('mask-status').hidden = true;
  worker.postMessage({ type: 'init', token, base: BASE, torchvec: num('torchvec'), model: chosenModel || q.get('model'),
    mode: q.get('mode') || chosenMode || 'full',
    // experiment (NDM.md section 12): with "No model download", fetch nothing of the model before the first message
    ondemand: q.get('hints') === 'demand', ahead: num('ahead'), warm: q.get('warm') === '1',
    stream: q.has('stream') ? q.get('stream') === '1' : undefined, workers: num('workers'), lworkers: num('lworkers'), local: num('local'),
    rows: num('rows'), draft: q.get('draft') });
}

async function bundleHash() {
  // SHA-256 over the lines "<sha256 of file>  <name>\n" of the page's files in name order: the same value as
  //   sha256sum app.js client.js favicon.svg index.html pgw_web_core.wasm style.css tokenizer.js worker.js | sha256sum
  try {
    const hex = async (buf) => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buf))).map((b) => b.toString(16).padStart(2, '0')).join('');
    let lines = '';
    // ndm.js is part of the page only on a server that offers the mode without a model download
    let withSource = false;
    try { const cfg = await (await fetch(BASE + 'config', { cache: 'no-store' })).json(); withSource = cfg.ndm === true || cfg.ndm_test_double === true; } catch (e) { /* without it */ }
    for (const name of BUNDLE) {
      if (OPTIONAL.includes(name) && !withSource) continue;
      const res = await fetch(BASE + (name === 'index.html' ? '' : name));
      if (!res.ok) throw new Error(name);
      lines += (await hex(await res.arrayBuffer())) + '  ' + name + '\n';
    }
    T.bundle_sha256 = await hex(new TextEncoder().encode(lines));
    $('bundle-hash').textContent = T.bundle_sha256;
  } catch (e) {
    $('bundle-hash').textContent = 'could not be computed';
  }
}

$('signup-form').addEventListener('submit', signup);
$('composer').addEventListener('submit', send);
$('input').addEventListener('input', grow);
$('input').addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); send(); }
});
$('stop').addEventListener('click', () => { if (worker) worker.postMessage({ type: 'stop' }); });
$('new-chat').addEventListener('click', () => { if (worker && info && !turn) worker.postMessage({ type: 'new' }); });

const saved = getToken();
try { chosenModel = sessionStorage.getItem(MODEL_KEY); chosenMode = sessionStorage.getItem(MODE_KEY); } catch (e) { /* memory only */ }
if (saved) { memoryToken = saved; startChat(saved); } else { show('signup'); signupNote(); }
bundleHash();

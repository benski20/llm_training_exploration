// The page: sign-up, then the chat. All client work happens in worker.js; this file is the interface only.
// The session token is kept in sessionStorage (this tab, until it is closed). Messages are never stored.
const $ = (id) => document.getElementById(id);
const BASE = new URL('./', location.href).href;          // the page lives at <origin>/c/
const TOKEN_KEY = 'pgw.session';
const BUNDLE = ['app.js', 'client.js', 'favicon.svg', 'index.html', 'pgw_web_core.wasm', 'style.css', 'tokenizer.js', 'worker.js'];
const q = new URLSearchParams(location.search);
const num = (k) => (q.has(k) && q.get(k) !== '' && isFinite(Number(q.get(k))) ? Number(q.get(k)) : undefined);
const MB = (b) => (b / 1e6).toFixed(b < 1e7 ? 1 : 0);

// what automated tests read (everything here is already visible in the page)
const T = (window.__pgw = { state: 'signup', ready: null, turns: [], errors: [], bundle_sha256: null });

let worker = null;
let info = null;          // from the worker when it is ready
let turn = null;          // the answer being generated: { id, el, t0 }
let turnSeq = 0;
let sawNetwork = false, netT0 = 0, netBytes0 = 0;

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
    startChat(body.token);
  } catch (e) {
    signupError('The server could not be reached. Check your connection and try again.');
  } finally {
    $('start').disabled = false;
  }
}

async function signupNote() {
  // tell the visitor about the one-time download before they start
  try {
    const cfg = await (await fetch(BASE + 'config', { cache: 'no-store' })).json();
    const man = await (await fetch(new URL(cfg.manifest, BASE), { cache: 'no-store' })).json();
    $('signup-note').textContent = `The first visit downloads the model files once (about ${MB(man.total_bytes)} MB) and keeps them in this browser. Best on a computer with a good connection.`;
  } catch (e) { /* the note is optional */ }
}

// ---------------------------------------------------------------- chat
let memoryToken = null;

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
      $('loading-text').textContent = `Downloading the model, one time only: ${MB(p.done)} of ${MB(p.total)} MB, ${eta}`;
    } else {
      $('loading-text').textContent = 'Loading the model from this browser';
    }
  } else {
    bar.max = 1; bar.value = 1;
    $('loading-text').textContent = 'Preparing your key and the checks';
  }
}

function onReady(m) {
  info = m;
  T.ready = m;
  $('loading').hidden = true;
  $('model-name').textContent = m.model;
  $('model-files').textContent = `Model files: ${MB(m.stats.total_bytes)} MB, kept in this browser after the first visit; each file is checked against its SHA-256 before use (manifest ${m.manifest_sha256.slice(0, 16)}…).`;
  $('speed-why').textContent = `Every token of an answer takes ${m.trips_per_token} round trips to the GPU, one after another: this browser encrypts each step, the GPU computes on masked data, and this browser checks and decrypts the result. The speed therefore follows your connection: its delay to our server, and its upload speed.`;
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
  worker = new Worker('worker.js', { type: 'module' });
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === 'progress') onProgress(m);
    else if (m.type === 'ready') onReady(m);
    else if (m.type === 'token') onToken(m);
    else if (m.type === 'done') onDone(m);
    else if (m.type === 'error') onError(m);
    else if (m.type === 'reset') { $('messages').textContent = ''; note('New chat. The previous conversation was erased from this page.'); }
  };
  worker.onerror = (e) => onError({ code: 'internal', during: info ? 'chat' : 'init',
    message: 'This browser could not run the page (' + (e.message || 'worker error') + '). A recent Chrome, Edge, Firefox or Safari is needed.' });
  worker.postMessage({ type: 'init', token, base: BASE, torchvec: num('torchvec') });
}

async function bundleHash() {
  // SHA-256 over the lines "<sha256 of file>  <name>\n" of the page's files in name order: the same value as
  //   sha256sum app.js client.js favicon.svg index.html pgw_web_core.wasm style.css tokenizer.js worker.js | sha256sum
  try {
    const hex = async (buf) => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buf))).map((b) => b.toString(16).padStart(2, '0')).join('');
    let lines = '';
    for (const name of BUNDLE) {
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
if (saved) { memoryToken = saved; startChat(saved); } else { show('signup'); signupNote(); }
bundleHash();

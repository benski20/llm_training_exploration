// Local development server for the browser client. NOT the production server: it implements the same contract
// by proxying the compute channel to a locally started provider (development mode, loopback, no credentials).
//
//   POST /c/signup {"email"}            -> {"token", "expires_in", "limits"}   | 400 / 429 {"error", "message"}
//   GET  /c/  /c/<page file>            -> web/ (index.html, app.js, worker.js, client.js, tokenizer.js, style.css,
//                                          favicon.svg, pgw_web_core.wasm)
//   GET  /c/assets/<file>               -> model files (immutable, Range supported); manifest.json is revalidated
//   GET  /c/config                      -> {"model", "ring", "manifest": "/c/assets/manifest.json", "limits"}
//                                          plus, when several models are on offer (every manifest*.json in the assets
//                                          directory): "models": [{"model", "ring", "manifest"}, ...]
//   WS   /c/stream (subprotocol pgw.v1) -> first text frame {"token"}; answer {"ok": true, "limits"} or close 1008;
//                                          then binary frames are the provider's compute channel frames, both ways
//   --rws-double (DEVELOPMENT ONLY): the test double of the remote weight source for the "no model download" mode:
//   GET  /c/ndm.js                      -> tools/rws_double.js (instead of web/ndm.js), /c/config adds "ndm": true and
//                                          "ndm_test_double": true
//   POST /c/dev/rws/<masks|checks|embed> (Authorization: Bearer <session token>) -> tools/rws_double_server.js
// Every /c/ response carries COOP same-origin, COEP require-corp, CORP same-origin and a CSP without inline
// scripts or third-party hosts.
//
//   node tools/devserver.js --assets /dev/shm/bc/assets [--port 8787] [--upstream ws://127.0.0.1:18555/pgw/v1/stream]
//   then open http://127.0.0.1:8787/c/
const http = require('http');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.json': 'application/json', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.bin': 'application/octet-stream' };
const PAGE_FILES = ['index.html', 'app.js', 'worker.js', 'maskworker.js', 'localworker.js', 'store.js', 'client.js', 'tokenizer.js', 'style.css', 'favicon.svg', 'pgw_web_core.wasm',
  'ndm.js'];   // the remote weight source (NDM.md): 404 until it exists; the test double with --rws-double
const CSP = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'; " +
  "style-src 'self'; img-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";
const SECURITY = {
  'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin', 'Content-Security-Policy': CSP,
  'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer',
};
const DEFAULT_LIMITS = { max_prompt_tokens: 256, max_new_tokens: 200, max_context_tokens: 1024, daily_tokens: 20000 };

// ---- a minimal RFC 6455 server side (no dependency) ----
function wsAccept(key) {
  return crypto.createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
}
function wsFrame(opcode, payload) {
  const n = payload.length;
  let head;
  if (n < 126) head = Buffer.from([0x80 | opcode, n]);
  else if (n < 65536) { head = Buffer.alloc(4); head[0] = 0x80 | opcode; head[1] = 126; head.writeUInt16BE(n, 2); }
  else { head = Buffer.alloc(10); head[0] = 0x80 | opcode; head[1] = 127; head.writeBigUInt64BE(BigInt(n), 2); }
  return [head, payload];
}
class WsConn {
  constructor(socket, onMessage, onClose) {
    this.socket = socket; this.onMessage = onMessage; this.onClose = onClose;
    this.chunks = []; this.have = 0; this.parts = []; this.partOp = 0; this.closed = false;
    socket.on('data', (d) => { this.chunks.push(d); this.have += d.length; this.pump(); });
    socket.on('close', () => this.finish());
    socket.on('error', () => this.finish());
  }
  finish() { if (!this.closed) { this.closed = true; this.onClose(); } }
  send(data, text) {
    if (this.closed) return;
    for (const b of wsFrame(text ? 1 : 2, text ? Buffer.from(data) : data)) this.socket.write(b);
  }
  close(code, reason) {
    if (this.closed) return;
    const r = Buffer.from(reason || '');
    const p = Buffer.alloc(2 + r.length);
    p.writeUInt16BE(code, 0); r.copy(p, 2);
    for (const b of wsFrame(8, p)) this.socket.write(b);
    this.socket.end();
    this.finish();
  }
  pump() {
    for (;;) {
      if (this.have < 2) return;
      let buf = this.chunks.length === 1 ? this.chunks[0] : (this.chunks = [Buffer.concat(this.chunks)])[0];
      const fin = buf[0] & 0x80, op = buf[0] & 15, masked = buf[1] & 0x80;
      let n = buf[1] & 127, at = 2;
      if (n === 126) { if (buf.length < 4) return; n = buf.readUInt16BE(2); at = 4; }
      else if (n === 127) { if (buf.length < 10) return; n = Number(buf.readBigUInt64BE(2)); at = 10; }
      if (!masked || n > (256 << 20)) { this.close(1002, 'protocol'); return; }
      if (buf.length < at + 4 + n) return;
      const key = buf.subarray(at, at + 4);
      const payload = Buffer.from(buf.subarray(at + 4, at + 4 + n));
      for (let i = 0; i < n; i++) payload[i] ^= key[i & 3];
      buf = buf.subarray(at + 4 + n);
      this.chunks = buf.length ? [buf] : []; this.have = buf.length;
      if (op === 8) { this.close(1000, ''); return; }
      if (op === 9) { for (const b of wsFrame(10, payload)) this.socket.write(b); continue; }
      if (op === 10) continue;
      if (op !== 0) this.partOp = op;
      this.parts.push(payload);
      if (fin) {
        const whole = this.parts.length === 1 ? this.parts[0] : Buffer.concat(this.parts);
        this.parts = [];
        this.onMessage(whole, this.partOp === 1);
      }
    }
  }
}

function startServer(o) {
  const WEB = o.web || path.join(__dirname, '..', 'web');
  const ASSETS = o.assets;
  const upstream = o.upstream || 'ws://127.0.0.1:18555/pgw/v1/stream';
  const limits = { ...DEFAULT_LIMITS, ...(o.limits || {}) };
  const tokens = new Map();       // token -> { email, expires, hooks }
  const stats = { asset_bytes: 0, asset_requests: 0, manifest_requests: 0, signups: 0, streams: 0, frames_up: 0, frames_down: 0 };
  // DEVELOPMENT ONLY: the test double of the remote weight source (computes from the model files in the clear)
  const double = o.rwsDouble ? require('./rws_double_server.js').createDouble(ASSETS, o.wasm || path.join(WEB, 'pgw_web_core.wasm'), o.rwsThreads) : null;
  if (double) stats.rws = double.stats;
  // every manifest*.json in the assets directory is a model on offer; manifest.json (if present) is the default
  const manifests = () => fs.readdirSync(ASSETS).filter((f) => /^manifest(\..+)?\.json$/.test(f)).sort((a, b) => a.length - b.length || a.localeCompare(b))
    .map((f) => ({ file: f, m: JSON.parse(fs.readFileSync(path.join(ASSETS, f))) }));

  const json = (res, code, body) => {
    const b = Buffer.from(JSON.stringify(body));
    res.writeHead(code, { ...SECURITY, 'Content-Type': 'application/json', 'Content-Length': b.length, 'Cache-Control': 'no-store' });
    res.end(b);
  };
  const file = (req, res, f, cache, mutate, count) => {
    fs.stat(f, (err, st) => {
      if (err || !st.isFile()) { res.writeHead(404, SECURITY); res.end(); return; }
      const head = { ...SECURITY, 'Content-Type': TYPES[path.extname(f)] || 'application/octet-stream', 'Cache-Control': cache, 'Accept-Ranges': 'bytes' };
      let start = 0, end = st.size - 1, code = 200;
      const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
      if (m && (m[1] || m[2])) {
        if (m[1]) { start = Number(m[1]); if (m[2]) end = Math.min(end, Number(m[2])); } else start = Math.max(0, st.size - Number(m[2]));
        if (start > end) { res.writeHead(416, { ...SECURITY, 'Content-Range': `bytes */${st.size}` }); res.end(); return; }
        code = 206; head['Content-Range'] = `bytes ${start}-${end}/${st.size}`;
      }
      head['Content-Length'] = end - start + 1;
      if (count) count(end - start + 1);
      res.writeHead(code, head);
      if (req.method === 'HEAD') { res.end(); return; }
      if (mutate) { const b = fs.readFileSync(f).subarray(start, end + 1); const c = Buffer.from(b); mutate(c); res.end(c); return; }
      fs.createReadStream(f, { start, end }).pipe(res);
    });
  };

  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://x');
    const p = u.pathname;
    if (p === '/' || p === '/c') { res.writeHead(308, { Location: '/c/' }); res.end(); return; }
    if (!p.startsWith('/c/')) { res.writeHead(404); res.end(); return; }
    const rest = p.slice(3);
    if (rest.startsWith('dev/rws/')) {
      const s = tokens.get(String(req.headers.authorization || '').replace(/^Bearer /, ''));
      if (!double || req.method !== 'POST') { res.writeHead(404, SECURITY); res.end(); return; }
      if (!s || s.expires < Date.now()) { res.writeHead(401, SECURITY); res.end(); return; }
      const op = rest.slice(8);
      const chunks = [];
      let size = 0;
      req.on('data', (d) => { chunks.push(d); size += d.length; if (size > (64 << 20)) req.destroy(); });
      req.on('end', async () => {
        const h = s.hooks;
        if (op === 'masks') {
          h.rwsMasks = (h.rwsMasks || 0) + 1;
          // rwsdown+...: the first two mask requests fail (the page must wait, say so, and retry)
          if (h.rwsDown && h.rwsMasks <= 2) { res.writeHead(503, SECURITY); res.end(); return; }
        }
        try {
          const payload = await double.handle(op, Buffer.concat(chunks));
          const digest = crypto.createHash('sha256').update(payload).digest();
          // rwsbad+...: one wrong bit in the second mask reply (rwsbad+at<N>: in the Nth), after the digest was
          // made: the page double's verification fails, as the real source's would
          if (op === 'masks' && h.rwsBad && h.rwsMasks === (h.rwsBadAt || 2)) payload[payload.length >> 1] ^= 1;
          if (o.rwsDelayMs) await new Promise((r) => setTimeout(r, o.rwsDelayMs));
          res.writeHead(200, { ...SECURITY, 'Content-Type': 'application/octet-stream', 'Content-Length': payload.length + 32, 'Cache-Control': 'no-store' });
          res.write(payload);
          res.end(digest);
        } catch (e) {
          res.writeHead(e && e.status ? e.status : 500, SECURITY); res.end();
        }
      });
      return;
    }
    if (rest === 'signup') {
      if (req.method !== 'POST') { json(res, 405, { error: 'method_not_allowed', message: 'Use POST.' }); return; }
      let body = '';
      req.on('data', (d) => { body += d; if (body.length > 4096) req.destroy(); });
      req.on('end', () => {
        let email = '';
        try { email = String(JSON.parse(body).email || '').trim(); } catch (e) { /* invalid */ }
        if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email) || email.length > 254) {
          json(res, 400, { error: 'invalid_email', message: 'Please enter a valid email address.' }); return;
        }
        if (o.testHooks && email.startsWith('busy+')) {
          json(res, 429, { error: 'too_many_signups', message: 'Too many sign-ups from your network right now. Please try again in a few minutes.' }); return;
        }
        const token = crypto.randomBytes(24).toString('base64url');
        // tamper+...: one wrong bit in the first large reply; tamper+at<N>...: in the first large reply from reply N on
        const hooks = o.testHooks ? { tamper: email.startsWith('tamper+'), tamperAt: Number((/^tamper\+at(\d+)/.exec(email) || [0, 0])[1]),
          budget: email.startsWith('budget+') ? 150 : 0,
          rwsDown: email.startsWith('rwsdown+'), rwsBad: email.startsWith('rwsbad+'), rwsBadAt: Number((/^rwsbad\+at(\d+)/.exec(email) || [0, 0])[1]) } : {};
        tokens.set(token, { email, expires: Date.now() + 3600e3, hooks });
        stats.signups++;
        json(res, 200, { token, expires_in: 3600, limits });
      });
      return;
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') { res.writeHead(405, SECURITY); res.end(); return; }
    if (rest === 'config') {
      const all = manifests().map((x) => ({ model: x.m.model, ring: x.m.ring, manifest: '/c/assets/' + x.file }));
      json(res, 200, { ...all[0], limits, ...(all.length > 1 ? { models: all } : {}), ...(double ? { ndm: true, ndm_test_double: true } : {}) }); return;
    }
    if (rest.startsWith('assets/')) {
      const name = path.basename(rest);
      if (/^manifest(\..+)?\.json$/.test(name)) { stats.manifest_requests++; file(req, res, path.join(ASSETS, name), 'no-cache'); return; }
      stats.asset_requests++;
      const bad = o.corruptAsset && name.startsWith(o.corruptAsset);
      file(req, res, path.join(ASSETS, name), 'public, max-age=31536000, immutable', bad ? (b) => { b[b.length >> 1] ^= 1; } : null,
        (n) => { stats.asset_bytes += n; });
      return;
    }
    const name = rest === '' ? 'index.html' : rest;
    if (!PAGE_FILES.includes(name)) { res.writeHead(404, SECURITY); res.end(); return; }
    file(req, res, name === 'pgw_web_core.wasm' && o.wasm ? o.wasm : name === 'ndm.js' && double ? path.join(__dirname, 'rws_double.js') : path.join(WEB, name), 'no-cache');
  });

  server.on('upgrade', (req, socket) => {
    const u = new URL(req.url, 'http://x');
    const origin = req.headers.origin;
    const protos = String(req.headers['sec-websocket-protocol'] || '').split(',').map((s) => s.trim());
    if (u.pathname !== '/c/stream' || !req.headers['sec-websocket-key'] || !protos.includes('pgw.v1') ||
        (origin && new URL(origin).host !== req.headers.host)) {
      socket.end('HTTP/1.1 400 Bad Request\r\n\r\n'); return;
    }
    socket.setNoDelay(true);
    socket.write('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n' +
      `Sec-WebSocket-Accept: ${wsAccept(req.headers['sec-websocket-key'])}\r\nSec-WebSocket-Protocol: pgw.v1\r\n\r\n`);
    let up = null, session = null, frames = 0, tampered = false;
    const conn = new WsConn(socket, (data, isText) => {
      if (!session) {
        let token = null;
        try { token = JSON.parse(data.toString()).token; } catch (e) { /* invalid */ }
        const s = isText && tokens.get(token);
        if (!s || s.expires < Date.now()) { conn.close(1008, 'unauthorized'); return; }
        session = s;
        stats.streams++;
        up = new WebSocket(upstream);
        up.binaryType = 'arraybuffer';
        up.onopen = () => conn.send(JSON.stringify({ ok: true, limits }), true);
        up.onmessage = (ev) => {
          if (typeof ev.data === 'string') return;
          const b = Buffer.from(ev.data);
          stats.frames_down++;
          session.down = (session.down || 0) + 1;
          if (session.hooks.tamper && !tampered && b.length > 4096 && session.down >= session.hooks.tamperAt) { b[b.length >> 1] ^= 1; tampered = true; } // an active provider returning one wrong bit
          conn.send(b, false);
        };
        up.onclose = () => conn.close(1011, 'upstream closed');
        up.onerror = () => conn.close(1011, 'upstream error');
        return;
      }
      if (isText || !up || up.readyState !== 1) return;
      frames++;
      stats.frames_up++;
      if (session.hooks.budget && frames > session.hooks.budget) {
        conn.send(JSON.stringify({ error: 'daily_budget', message: "You have used today's allowance for this preview. It starts again tomorrow." }), true);
        conn.close(1008, 'daily_budget');
        return;
      }
      up.send(data);
    }, () => { if (up) { try { up.close(); } catch (e) { /* closed */ } } });
  });

  return new Promise((resolve) => {
    server.listen(o.port || 0, o.host || '127.0.0.1', () => {
      const port = server.address().port;
      resolve({ options: o, server, port, url: `http://127.0.0.1:${port}/c/`, stats, tokens, limits, close: () => new Promise((r) => { if (double) double.close(); server.closeAllConnections(); server.close(r); }) });
    });
  });
}

module.exports = { startServer, CSP, PAGE_FILES };

if (require.main === module) {
  const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
  if (!arg('assets')) { console.error('usage: node tools/devserver.js --assets DIR [--port 8787] [--upstream ws://127.0.0.1:18555/pgw/v1/stream] [--wasm FILE] [--rws-double]'); process.exit(2); }
  startServer({ assets: arg('assets'), port: Number(arg('port', '8787')), upstream: arg('upstream'), wasm: arg('wasm'),
    rwsDouble: process.argv.includes('--rws-double'), testHooks: process.argv.includes('--test-hooks') })
    .then((s) => console.log('development server (not for production): ' + s.url));
}

// Time the page's two heavy kernels at the layer shapes of a larger model, in the committed wasm (V8, one
// thread, random weights): mask making for gate_up (W8 r mod 2^32) and the local linears (W8 xq, int8 x int16).
// No model files needed.   node tools/bench_shapes.js [--hidden 3584 --inter 18944 --layers 28 --kv 512]
const fs = require('fs');
const path = require('path');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : Number(process.argv[i + 1]); };
const H = arg('hidden', 3584), I = arg('inter', 18944), L = arg('layers', 28), KV = arg('kv', 512);

(async () => {
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(__dirname, '..', 'web', 'pgw_web_core.wasm')), {});
  const ex = instance.exports;
  const fill = (ptr, len) => {
    for (let at = 0; at < len; at += 65536) crypto.getRandomValues(new Uint8Array(ex.memory.buffer, ptr + at, Math.min(65536, len - at)));
  };
  const seed = ex.pgw_alloc(32);
  fill(seed, 32);
  ex.pgw_maskgen_init(seed, 4);
  const shapes = { qkv: [H + 2 * KV, H], o: [H, H], gate_up: [2 * I, H], down: [H, I] };
  const out = { shape: { hidden: H, inter: I, layers: L }, ms_per_layer: {} };
  for (const [name, [m, n]] of Object.entries(shapes)) {
    const w = ex.pgw_alloc(m * n);
    fill(w, m * n);
    if (name === 'gate_up') {
      const rows = 4, r = ex.pgw_alloc(rows * n * 4), wr = ex.pgw_alloc(rows * m * 4);
      ex.pgw_maskgen(2, rows, m, n, w, r, wr);
      const t = performance.now();
      ex.pgw_maskgen(2, rows, m, n, w, r, wr);
      out.ms_per_layer.gate_up_mask_row = (performance.now() - t) / rows;
    } else {
      const xq = ex.pgw_alloc(n * 2), y = ex.pgw_alloc(m * 4);
      const x = new Int16Array(ex.memory.buffer, xq, n);
      for (let i = 0; i < n; i++) x[i] = ((i * 2654435761) % 4095) - 2047;
      ex.pgw_w8_xq(w, m, n, xq, 1, y);
      const t = performance.now();
      for (let k = 0; k < 3; k++) ex.pgw_w8_xq(w, m, n, xq, 1, y);
      out.ms_per_layer['local_' + name] = (performance.now() - t) / 3;
    }
    ex.pgw_free(w, m * n);
  }
  const p = out.ms_per_layer;
  out.per_token_one_thread = {
    mask_slot_ms: Math.round(p.gate_up_mask_row * L),
    local_linears_ms: Math.round((p.local_qkv + p.local_o + p.local_down) * L),
    mask_slot_GMAC_per_s: +(2 * I * H * L / (p.gate_up_mask_row * L) / 1e6).toFixed(2),
    local_GMAC_per_s: +(((2 * H + 2 * KV) * H + H * I) * L / ((p.local_qkv + p.local_o + p.local_down) * L) / 1e6).toFixed(2),
  };
  for (const k of Object.keys(p)) p[k] = +p[k].toFixed(2);
  console.log(JSON.stringify(out, null, 1));
})();

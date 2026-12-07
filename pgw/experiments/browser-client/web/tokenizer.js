// Byte-level BPE for the Qwen2.5 tokenizer.json (HF `tokenizers` format), in the page: NFC, the GPT-2 style
// split pattern, ByteLevel bytes -> symbols, BPE merges by rank, added (special) tokens matched first.
// Spike quality: checked against the native tokenizer on the test prompts (ids must be equal), not a
// general reimplementation of `tokenizers`.

const SPLIT = /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

function byteTable() {
  // GPT-2 bytes_to_unicode
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  }
  const enc = new Array(256), dec = new Map();
  bs.forEach((b, i) => { enc[b] = String.fromCodePoint(cs[i]); dec.set(enc[b], b); });
  return { enc, dec };
}

export class Tokenizer {
  constructor(json) {
    this.vocab = new Map(Object.entries(json.model.vocab));
    this.idToTok = new Map();
    for (const [t, i] of this.vocab) this.idToTok.set(i, t);
    this.rank = new Map();
    json.model.merges.forEach((m, i) => this.rank.set(Array.isArray(m) ? m.join(' ') : m, i));
    this.added = json.added_tokens.slice().sort((a, b) => b.content.length - a.content.length);
    this.addedById = new Map(this.added.map((a) => [a.id, a]));
    const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    this.addedRe = new RegExp('(' + this.added.map((a) => esc(a.content)).join('|') + ')', 'g');
    this.addedId = new Map(this.added.map((a) => [a.content, a.id]));
    this.bytes = byteTable();
    this.cache = new Map();
    this.te = new TextEncoder();
  }

  bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = Infinity, at = -1;
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = this.rank.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (at < 0) break;
      const a = parts[at], b = parts[at + 1], out = [];
      for (let i = 0; i < parts.length; i++) {
        if (i + 1 < parts.length && parts[i] === a && parts[i + 1] === b) { out.push(a + b); i++; } else out.push(parts[i]);
      }
      parts = out;
    }
    const ids = parts.map((p) => {
      const id = this.vocab.get(p);
      if (id === undefined) throw new Error('token not in vocabulary');
      return id;
    });
    this.cache.set(word, ids);
    return ids;
  }

  encode(text) {
    const ids = [];
    for (const seg of text.split(this.addedRe)) {
      if (!seg) continue;
      const sp = this.addedId.get(seg);
      if (sp !== undefined) { ids.push(sp); continue; }
      for (const m of seg.normalize('NFC').matchAll(SPLIT)) {
        let w = '';
        for (const b of this.te.encode(m[0])) w += this.bytes.enc[b];
        for (const id of this.bpe(w)) ids.push(id);
      }
    }
    return ids;
  }

  decode(ids) {
    const out = [];
    for (const id of ids) {
      const a = this.addedById.get(id);
      if (a) { if (!a.special) for (const b of this.te.encode(a.content)) out.push(b); continue; }
      const t = this.idToTok.get(id);
      if (t === undefined) continue;
      for (const ch of t) out.push(this.bytes.dec.get(ch));
    }
    return new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(out));
  }
}

// Qwen2.5-Instruct chat template (ChatML with the model's default system prompt), one user turn.
export function chatPrompt(user, system = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.') {
  return `<|im_start|>system\n${system}<|im_end|>\n<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n`;
}

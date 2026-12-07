// Model files on this device, outside WebAssembly memory: one file per verified piece in the browser's
// origin-private file system (OPFS). Used for models too large to hold in memory (and with ?stream=1 for any
// model). A piece is written only after its SHA-256 matched the manifest; an interrupted download resumes
// with the pieces already there. Works in dedicated workers only (synchronous access handles for writing).

export function storageAvailable() {
  return typeof navigator !== 'undefined' && !!navigator.storage && !!navigator.storage.getDirectory;
}

export class PieceStore {
  static async open(fingerprint) {
    const root = await navigator.storage.getDirectory();
    const top = await root.getDirectoryHandle('pgw-model-files', { create: true });
    const s = new PieceStore();
    s.dir = await top.getDirectoryHandle(fingerprint.slice(0, 32), { create: true });
    return s;
  }

  // The stored piece as a Blob (not read yet), or null when it is missing or has the wrong size.
  async blob(piece) {
    try {
      const f = await (await this.dir.getFileHandle(piece.file)).getFile();
      return f.size === piece.bytes ? f : null;
    } catch (e) { return null; }
  }

  async put(piece, buf) {
    const fh = await this.dir.getFileHandle(piece.file, { create: true });
    const h = await fh.createSyncAccessHandle();
    try {
      h.truncate(0);
      let at = 0;
      while (at < buf.length) at += h.write(buf.subarray(at), { at });
      h.flush();
    } finally { h.close(); }
  }

  async remove(name) { await this.dir.removeEntry(name).catch(() => {}); }

  // Drop files that the manifest does not list (older versions of this model).
  async prune(keep) {
    for await (const name of this.dir.keys()) if (!keep.has(name)) await this.remove(name);
  }
}

// Random access to one blob of the manifest (a list of pieces) through the store.
export class BlobReader {
  constructor(store, blob) {
    this.store = store;
    this.pieces = blob.pieces;
    this.bytes = blob.bytes;
    this.starts = [];
    let off = 0;
    for (const p of blob.pieces) { this.starts.push(off); off += p.bytes; }
    this.files = new Map();
  }

  async file(i) {
    let f = this.files.get(i);
    if (!f) {
      f = await this.store.blob(this.pieces[i]);
      if (!f) throw new Error('a model file is missing from this browser');
      this.files.set(i, f);
    }
    return f;
  }

  // Copy bytes [off, off + len) into `into` (a Uint8Array view, e.g. of WebAssembly memory, taken by the
  // caller AFTER this resolves is not possible: so this returns the parts and the caller copies).
  async read(off, len) {
    if (off < 0 || off + len > this.bytes) throw new Error('read outside the model file');
    const parts = [];
    let i = 0;
    while (i + 1 < this.starts.length && this.starts[i + 1] <= off) i++;
    let at = off;
    const end = off + len;
    while (at < end) {
      const f = await this.file(i);
      const a = at - this.starts[i];
      const b = Math.min(f.size, end - this.starts[i]);
      parts.push(new Uint8Array(await f.slice(a, b).arrayBuffer()));
      at += b - a;
      i++;
    }
    return parts;
  }
}

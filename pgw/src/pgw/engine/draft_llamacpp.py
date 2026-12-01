"""Optional llama.cpp draft-model backend for speculative decoding.

The client runs a small plaintext *draft* model (Qwen2.5-0.5B-Instruct, same vocabulary as the
Qwen2.5-7B target) to propose tokens that the target then verifies exactly, so the draft's numerics
need not match anything: a quantized GGUF run by llama.cpp on the CPU is enough, and is much lighter
than a torch fp32 copy of the model.

This module is self-contained and only imports ``llama_cpp`` (``pip install "pgw-sdk[llamacpp]"``)
when a drafter is built. It works on token ids only: contexts are evaluated as ids and never
re-tokenized, so the target tokenizer stays the single source of truth.

The GGUF file is pinned by sha256 and checked at load (fail closed). :data:`Q8_0_SHA256` is the
default; pass ``expected_sha256`` for another quantization (see :data:`KNOWN_GGUF_SHA256`).
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pgw.core.errors import ConfigError

__all__ = [
    "KNOWN_GGUF_SHA256",
    "Q4_K_M_SHA256",
    "Q8_0_SHA256",
    "LlamaCppDrafter",
    "draft_cpus",
    "draft_threads",
    "file_sha256",
    "pinned",
]

#: sha256 of ``qwen2.5-0.5b-instruct-q8_0.gguf`` from ``Qwen/Qwen2.5-0.5B-Instruct-GGUF`` (675,710,816 bytes).
Q8_0_SHA256 = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
#: sha256 of ``qwen2.5-0.5b-instruct-q4_k_m.gguf`` from the same repository (491,400,032 bytes).
Q4_K_M_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
KNOWN_GGUF_SHA256: dict[str, str] = {
    "qwen2.5-0.5b-instruct-q8_0.gguf": Q8_0_SHA256,
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": Q4_K_M_SHA256,
}



def draft_cpus() -> tuple[int, ...]:
    """``PGW_DRAFT_CPUS`` (unset: no pinning): the CPUs the draft model's threads run on, e.g. ``"12-15"`` or
    ``"12,13,28,29"``. Give the draft model cores the mask factory (``PGW_MASK_THREADS`` / its own CPU list) and
    the decode thread do not use: llama.cpp's threads busy-wait between operations, so on shared cores every
    draft step and every round trip beside it slows down. Linux only; ignored elsewhere. CPUs this process may
    not use are dropped."""
    raw = os.environ.get("PGW_DRAFT_CPUS", "").strip()
    if not raw or not hasattr(os, "sched_setaffinity"):
        return ()
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        try:
            a, b = int(lo), int(hi) if hi else int(lo)
        except ValueError:
            raise ConfigError(f"PGW_DRAFT_CPUS: {raw!r} is not a CPU list such as '12-15' or '4,5,6'") from None
        if a < 0 or b < a or b >= 4096:
            raise ConfigError(f"PGW_DRAFT_CPUS: {raw!r} is not a CPU list such as '12-15' or '4,5,6'")
        out.extend(range(a, b + 1))
    allowed = os.sched_getaffinity(0)
    return tuple(sorted({c for c in out if c in allowed}))


def draft_threads(default: int) -> int:
    """Threads of the draft model: ``PGW_DRAFT_THREADS``, else one per CPU of ``PGW_DRAFT_CPUS``, else
    ``default``."""
    raw = os.environ.get("PGW_DRAFT_THREADS", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError:
            raise ConfigError(f"PGW_DRAFT_THREADS must be a whole number of threads, got {raw!r}") from None
        if not 1 <= n <= 256:
            raise ConfigError(f"PGW_DRAFT_THREADS must be in [1, 256], got {n}")
        return n
    cpus = draft_cpus()
    return len(cpus) if cpus else int(default)


@contextlib.contextmanager
def pinned(cpus: Sequence[int]) -> Iterator[None]:
    """Run the block with the calling thread restricted to ``cpus`` (nothing when empty): threads created inside
    it (llama.cpp starts its workers from the calling thread) inherit that set. The thread's previous set is
    restored afterwards."""
    if not cpus or not hasattr(os, "sched_setaffinity"):
        yield
        return
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, set(cpus))
    try:
        yield
    finally:
        os.sched_setaffinity(0, before)


_BACKEND_READY = False
_LOG_CB: Any = None  # keeps the ctypes log callback alive


def _quiet_log(level: int, text: bytes, user_data: Any) -> None:
    del level, text, user_data


def _import_llama_cpp() -> Any:
    try:
        import llama_cpp
        from llama_cpp import _internals
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ConfigError(
            "the llama.cpp draft backend needs llama-cpp-python: pip install 'pgw-sdk[llamacpp]' "
            "(CPU wheels: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu)"
        ) from e
    global _BACKEND_READY
    if not _BACKEND_READY:
        global _LOG_CB
        if os.environ.get("PGW_LLAMACPP_VERBOSE") != "1":
            _LOG_CB = llama_cpp.llama_log_callback(_quiet_log)
            llama_cpp.llama_log_set(_LOG_CB, ctypes.c_void_p(0))
        llama_cpp.llama_backend_init()
        _BACKEND_READY = True
    return llama_cpp, _internals


def file_sha256(path: str | os.PathLike[str], chunk: int = 1 << 22) -> str:
    """Hex sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class LlamaCppDrafter:
    """Greedy draft proposals from a GGUF model run by llama.cpp, with incremental KV reuse.

    The drafter remembers which token ids its KV cache holds. ``propose(context_ids, k)`` evaluates
    only the part of ``context_ids`` past the longest common prefix with that cache (so a growing
    context, or one that keeps an accepted prefix of earlier proposals, costs only the new tokens),
    then decodes ``k`` greedy tokens. Proposals are restricted to ids below ``vocab_limit`` (the
    target tokenizer's size) so a padded GGUF vocabulary never yields an id the target cannot use.

    Not thread-safe: one drafter serves one sequence at a time.
    """

    def __init__(self, llama_cpp: Any, internals: Any, model: Any, ctx: Any, *, n_ctx: int, n_batch: int,
                 n_seq: int, vocab_limit: int | None) -> None:
        self._L = llama_cpp
        #: CPUs the model's threads run on (``PGW_DRAFT_CPUS``; empty: wherever the scheduler puts them).
        self.cpus: tuple[int, ...] = draft_cpus()
        self._model = model
        self._ctx = ctx
        self._batch = internals.LlamaBatch(n_tokens=n_batch, embd=0, n_seq_max=n_seq, verbose=False)
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.n_seq = n_seq
        self.n_vocab = int(llama_cpp.llama_vocab_n_tokens(model.vocab))
        self.vocab_limit = self.n_vocab if vocab_limit is None else min(int(vocab_limit), self.n_vocab)
        self._ids: list[int] = []  # token ids whose K/V sit in sequence 0, positions 0..len-1
        self._offset = 0  # context index of KV position 0 (non-zero once the context outgrew n_ctx)

    # -- construction -----------------------------------------------------------------------------

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], n_threads: int = 4, n_ctx: int = 4096, *,
                  expected_sha256: str | None = Q8_0_SHA256, n_batch: int = 512, tree_width: int = 1,
                  vocab_limit: int | None = None, use_mmap: bool = False) -> LlamaCppDrafter:
        """Load a GGUF draft model.

        ``expected_sha256`` pins the file (default: the official Qwen2.5-0.5B-Instruct q8_0); a
        mismatch raises :class:`ConfigError` before llama.cpp parses the file. ``None`` skips the
        check (tests only). ``tree_width`` > 1 reserves sequences for :meth:`propose_tree`.

        ``use_mmap`` is off by default: the CPU backend repacks quantized weights into its own
        buffer, so with mmap the file pages *and* the repacked copy both count as resident.
        """
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"draft GGUF not found: {p}")
        if expected_sha256 is not None:
            got = file_sha256(p)
            if got != expected_sha256.lower():
                raise ConfigError(f"draft GGUF {p.name} sha256 {got} does not match the pinned {expected_sha256}")
        if n_threads < 1 or n_ctx < 16 or n_batch < 1 or tree_width < 1:
            raise ConfigError("n_threads, n_ctx, n_batch and tree_width must be positive (n_ctx >= 16)")
        L, internals = _import_llama_cpp()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 0
        mp.use_mmap = use_mmap
        try:
            model = internals.LlamaModel(path_model=str(p), params=mp, verbose=False)
        except ValueError as e:
            raise ConfigError(f"llama.cpp could not load {p.name}: {e}") from e
        cp = L.llama_context_default_params()
        cp.n_ctx = n_ctx
        cp.n_batch = n_batch
        cp.n_ubatch = n_batch
        cp.n_seq_max = tree_width + 1 if tree_width > 1 else 1
        cp.n_threads = n_threads
        cp.n_threads_batch = n_threads
        cp.no_perf = True
        if hasattr(cp, "n_outputs_max"):
            # logits are read for at most one row per sequence: without this the output buffer is
            # n_batch x n_vocab floats (~300 MB at n_batch=512)
            cp.n_outputs_max = int(cp.n_seq_max)
        if hasattr(cp, "kv_unified"):
            cp.kv_unified = True  # all sequences share one n_ctx-sized cache (cheap seq copies)
        try:
            with pinned(draft_cpus()):  # a thread pool created with the context starts on the draft CPUs
                ctx = internals.LlamaContext(model=model, params=cp, verbose=False)
        except ValueError as e:
            raise ConfigError(f"llama.cpp could not create a context for {p.name}: {e}") from e
        return cls(L, internals, model, ctx, n_ctx=n_ctx, n_batch=n_batch, n_seq=int(cp.n_seq_max),
                   vocab_limit=vocab_limit)

    def close(self) -> None:
        self._batch.close()
        self._ctx.close()
        self._model.close()

    # -- state --------------------------------------------------------------------------------------

    @property
    def cached_ids(self) -> list[int]:
        """Token ids currently held in the KV cache (window-relative)."""
        return list(self._ids)

    def reset(self) -> None:
        """Forget the KV cache (e.g. a new conversation)."""
        self._L.llama_memory_clear(self._ctx.memory, True)
        self._ids = []
        self._offset = 0

    def advance(self, context_ids: Sequence[int]) -> None:
        """Bring the KV cache up to ``context_ids`` without proposing (e.g. prefill while the target runs)."""
        self._sync(list(context_ids), reserve=1)

    # -- core ---------------------------------------------------------------------------------------

    def _check_ids(self, ids: Sequence[int]) -> None:
        for t in ids:
            if not 0 <= t < self.n_vocab:
                raise ConfigError(f"token id {t} is outside the draft vocabulary (0..{self.n_vocab - 1})")

    def _truncate(self, keep: int) -> None:
        if keep < len(self._ids):
            self._L.llama_memory_seq_rm(self._ctx.memory, 0, keep, -1)
            del self._ids[keep:]

    def _decode(self, toks: Sequence[int], pos0: int, seq: int = 0) -> None:
        b = self._batch.batch
        n = len(toks)
        b.n_tokens = n
        for i, t in enumerate(toks):
            b.token[i] = t
            b.pos[i] = pos0 + i
            b.n_seq_id[i] = 1
            b.seq_id[i][0] = seq
            b.logits[i] = False
        b.logits[n - 1] = True
        with pinned(self.cpus):
            rc = self._L.llama_decode(self._ctx.ctx, b)
        if rc != 0:
            raise RuntimeError(f"llama_decode returned {rc}")

    def _logits(self, i: int) -> np.ndarray[Any, np.dtype[np.float32]]:
        ptr = self._L.llama_get_logits_ith(self._ctx.ctx, i)
        arr = np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=(self.n_vocab,))
        return arr[: self.vocab_limit]

    def _window(self, ctx: list[int], reserve: int) -> list[int]:
        """Slice of ``ctx`` that fits n_ctx with ``reserve`` free slots; the start moves in n_ctx/2 steps."""
        cap = self.n_ctx - reserve
        if cap < 1:
            raise ConfigError(f"k={reserve} does not fit n_ctx={self.n_ctx}")
        if len(ctx) - self._offset > cap or len(ctx) < self._offset:
            step = max(1, self.n_ctx // 2)
            need = len(ctx) - cap
            start = 0 if need <= 0 else -(-need // step) * step
            start = min(start, len(ctx) - 1)
            if start != self._offset:
                self.reset()
                self._offset = start
        return ctx[self._offset:]

    def _sync(self, ctx: list[int], reserve: int) -> int:
        """Make sequence 0 hold ``ctx`` (windowed); returns the batch row with the last token's logits
        (-1 if nothing had to be evaluated and the cache already ended at ``ctx``'s last token)."""
        if not ctx:
            raise ConfigError("propose needs a non-empty context")
        self._check_ids(ctx)
        win = self._window(ctx, reserve)
        common = 0
        lim = min(len(win), len(self._ids))
        while common < lim and self._ids[common] == win[common]:
            common += 1
        if common == len(win):
            common -= 1  # re-evaluate the last token to get fresh logits for it
        self._truncate(common)
        new = win[common:]
        for i in range(0, len(new), self.n_batch):
            chunk = new[i:i + self.n_batch]
            self._decode(chunk, len(self._ids))
            self._ids.extend(chunk)
        return len(new[(len(new) - 1) // self.n_batch * self.n_batch:]) - 1

    def propose(self, context_ids: Sequence[int], k: int) -> list[int]:
        """Greedy ``k``-token continuation of ``context_ids`` (ids, never text)."""
        if k <= 0:
            return []
        ctx = list(context_ids)
        row = self._sync(ctx, reserve=k)
        out: list[int] = []
        tok = int(np.argmax(self._logits(row)))
        out.append(tok)
        while len(out) < k:
            self._decode([tok], len(self._ids))
            self._ids.append(tok)
            tok = int(np.argmax(self._logits(0)))
            out.append(tok)
        return out

    @staticmethod
    def _top2(lg: np.ndarray[Any, np.dtype[np.float32]]) -> tuple[int, float, int, float]:
        """``(top token, its softmax probability, runner-up, its probability)``; the same work for any logits."""
        a, b = (int(i) for i in np.argpartition(lg, -2)[-2:])
        if lg[a] < lg[b]:
            a, b = b, a
        top = float(lg[a])
        z = float(np.exp(lg - top, dtype=np.float64).sum())
        return a, 1.0 / z, b, float(np.exp(float(lg[b]) - top)) / z

    def propose_scored(self, context_ids: Sequence[int], k: int) -> tuple[list[int], list[tuple[float, int, float]]]:
        """:meth:`propose` with the draft's confidence: per chain token ``(its probability, the runner-up token,
        the runner-up's probability)``. The same ``k`` decode steps; one softmax per step more."""
        if k <= 0:
            return [], []
        ctx = list(context_ids)
        row = self._sync(ctx, reserve=k)
        out: list[int] = []
        scores: list[tuple[float, int, float]] = []
        tok, p, alt, q = self._top2(self._logits(row))
        out.append(tok)
        scores.append((p, alt, q))
        while len(out) < k:
            self._decode([tok], len(self._ids))
            self._ids.append(tok)
            tok, p, alt, q = self._top2(self._logits(0))
            out.append(tok)
            scores.append((p, alt, q))
        return out, scores

    def propose_tree(self, context_ids: Sequence[int], width: int, depth: int) -> list[tuple[int, int]]:
        """A ``width``-branch draft tree: the top-``width`` first tokens, each extended greedily to ``depth``.

        Returns nodes in breadth-first order as ``(parent_index, token)`` with ``parent_index`` -1
        for children of the context. Needs ``from_file(..., tree_width >= width)``.
        """
        if width <= 1:
            chain = self.propose(context_ids, depth)
            return [(i - 1, t) for i, t in enumerate(chain)]
        if width + 1 > self.n_seq:
            raise ConfigError(f"propose_tree width {width} needs from_file(tree_width>={width})")
        if depth <= 0:
            return []
        ctx = list(context_ids)
        row = self._sync(ctx, reserve=depth * width)
        lg = self._logits(row)
        firsts = [int(t) for t in np.argsort(-lg, kind="stable")[:width]]
        nodes: list[tuple[int, int]] = [(-1, t) for t in firsts]
        last = list(range(width))  # node index of each branch's newest token
        mem = self._ctx.memory
        base = len(self._ids)
        for s in range(1, width + 1):
            self._L.llama_memory_seq_rm(mem, s, -1, -1)
            self._L.llama_memory_seq_cp(mem, 0, s, 0, base)
        try:
            cur = firsts
            for d in range(1, depth):
                b = self._batch.batch
                b.n_tokens = width
                for j, t in enumerate(cur):
                    b.token[j] = t
                    b.pos[j] = base + d - 1
                    b.n_seq_id[j] = 1
                    b.seq_id[j][0] = j + 1
                    b.logits[j] = True
                with pinned(self.cpus):
                    rc = self._L.llama_decode(self._ctx.ctx, b)
                if rc != 0:
                    raise RuntimeError(f"llama_decode returned {rc}")
                nxt = [int(np.argmax(self._logits(j))) for j in range(width)]
                for j, t in enumerate(nxt):
                    nodes.append((last[j], t))
                    last[j] = len(nodes) - 1
                cur = nxt
        finally:
            for s in range(1, width + 1):
                self._L.llama_memory_seq_rm(mem, s, -1, -1)
        return nodes

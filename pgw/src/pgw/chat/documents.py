"""Documents attached to chat messages: storage, passages and what of a document goes into the prompt.

An uploaded file is read once (:mod:`pgw.chat.extract`), its text is cut into passages and kept as one JSON file
per document under ``<state_dir>/chat/documents/`` (the directory 0700, files 0600, written atomically), next to
the conversations. **The original file is not kept**: only its name, size, SHA-256 and the extracted text. Like
conversations, documents never leave this machine except as part of a prompt, which the client library masks.

**What of a document the model sees.** A model reads a limited number of tokens, and every prompt token costs
masked compute, so a message has a document budget (:func:`document_budget`). :func:`build_context` puts whole
documents into the prompt when they fit. When they do not, it ranks the passages against the user's message with
BM25 (a lexical score: shared words, weighted by rarity; no embedding model, nothing downloaded) and takes the best
ones that fit, in reading order; when the message shares no word with the documents (``"summarise this"``) it takes
passages from the beginning. The result names exactly what was used (``"9 of 84 passages (pages 2, 5, 9)"``) and
that notice is stored with the message and shown under it: the user is never told the model read something it did
not.

Document ids are ``d_`` + 24 hex digits drawn here; no path is ever built from anything else.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pgw.chat.extract import ExtractError, extract, kind_of

__all__ = ["MAX_ATTACHMENTS", "MAX_DOCUMENTS", "MAX_UPLOAD_BYTES", "PASSAGE_TOKENS", "DiskDocuments",
           "DocumentStore", "MemoryDocuments", "build_context", "document_budget", "estimate_tokens", "ingest",
           "passages_of", "valid_doc_id"]

#: the largest file accepted
MAX_UPLOAD_BYTES = 20 << 20
#: documents one message may carry
MAX_ATTACHMENTS = 8
#: documents kept at once (delete some to add more)
MAX_DOCUMENTS = 2000
#: the size a passage aims for
PASSAGE_TOKENS = 220
#: a document nobody attached to a message is removed after this long
ORPHAN_S = 24 * 3600.0
MAX_NAME = 120
_ID_RE = re.compile(r"d_[0-9a-f]{24}")
_WORD = re.compile(r"\w+", re.UNICODE)
#: words too common to tell passages apart
_STOP = frozenset("a an and are as at be but by do does for from has have how i in is it its of on or that the "
                  "their them there these this to was were what when where which who why will with you your "
                  "der die das und ist ein eine le la les et un une de el los las y".split())

Counter_ = Callable[[str], int]


def valid_doc_id(did: object) -> bool:
    return isinstance(did, str) and _ID_RE.fullmatch(did) is not None


def estimate_tokens(text: str) -> int:
    """A deliberately generous estimate (about 3.3 characters per token) for when no tokenizer is loaded: the
    budget is then under-used rather than exceeded. Figures from it are shown as "about"."""
    return max(1, math.ceil(len(text) / 3.3)) if text else 0


def clean_name(name: str) -> str:
    """The file's base name, without control characters, at most :data:`MAX_NAME` characters."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(ch for ch in base if ord(ch) >= 32 and ord(ch) != 127).strip() or "document"
    if len(base) > MAX_NAME:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: MAX_NAME - len(ext) - 2] + "…." + ext) if dot and len(ext) <= 8 else base[:MAX_NAME]
    return base


def document_budget(context_tokens: int | None, max_tokens: int, configured: int) -> int:
    """Tokens of documents one message may bring: the configured budget, and never more than half of what the
    model's context leaves after the answer (the other half is for the conversation itself)."""
    if not context_tokens:
        return max(0, configured)
    room = (context_tokens - max_tokens) // 2
    return max(0, min(configured, room))


def passages_of(sections: list[dict[str, Any]], count: Counter_, target: int = PASSAGE_TOKENS) -> list[dict[str, Any]]:
    """Cut the extracted sections (pages) into passages of about ``target`` tokens at paragraph, then line, then
    word boundaries. Each passage: ``{"text", "tokens", "page"}`` (``page`` is ``None`` when the format has none)."""
    out: list[dict[str, Any]] = []
    limit_chars = max(200, target * 4)

    def flush(buf: list[str], page: int | None) -> None:
        text = "\n".join(buf).strip()
        if text:
            out.append({"text": text, "tokens": count(text), "page": page})

    for sec in sections:
        page = sec.get("page")
        buf: list[str] = []
        size = 0
        for para in re.split(r"\n\s*\n", str(sec.get("text") or "")):
            para = para.strip()
            if not para:
                continue
            pieces = [para]
            if len(para) > limit_chars:  # a long paragraph: lines, then runs of words
                pieces = []
                for line in para.split("\n"):
                    while len(line) > limit_chars:
                        cut = line.rfind(" ", 0, limit_chars)
                        cut = cut if cut > limit_chars // 2 else limit_chars
                        pieces.append(line[:cut])
                        line = line[cut:].lstrip()
                    if line.strip():
                        pieces.append(line)
            for piece in pieces:
                if buf and size + len(piece) > limit_chars:
                    flush(buf, page)
                    buf, size = [], 0
                buf.append(piece)
                size += len(piece) + 1
        flush(buf, page)
    return out


def ingest(name: str, data: bytes, count: Counter_ | None = None, *, exact: bool = False) -> dict[str, Any]:
    """Read an uploaded file into a document record (not yet stored).

    Args:
        name: The file's name (its extension decides the type).
        data: The file.
        count: Token counter of the model in use (default: :func:`estimate_tokens`).
        exact: ``count`` is the model's tokenizer (the UI then drops the "about").

    Raises:
        ExtractError: type not allowed, too large, protected, empty or unreadable.
    """
    name = clean_name(name)
    kind = kind_of(name)
    if kind is None:
        raise ExtractError("unsupported_type", "this file type is not supported: attach text, Markdown, CSV, JSON, "
                                               "source code, PDF or Word (.docx)")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ExtractError("too_large", f"a file may have at most {MAX_UPLOAD_BYTES >> 20} MB")
    if not data:
        raise ExtractError("no_text", "this file is empty")
    got = extract(kind, data)
    count = count or estimate_tokens
    passages = passages_of(got["sections"], count)
    if not passages:
        raise ExtractError("no_text", "this file has no text")
    now = time.time()
    return {"id": "d_" + secrets.token_hex(12), "name": name, "kind": kind, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "created_at": now, "conversation_id": None,
            "pages": got.get("pages"), "pages_read": got.get("pages_read"), "truncated": bool(got.get("truncated")),
            "note": got.get("note"), "tokens": sum(p["tokens"] for p in passages), "tokens_exact": bool(exact),
            "chars": sum(len(p["text"]) for p in passages), "passages": passages}


def public(doc: dict[str, Any]) -> dict[str, Any]:
    """A document without its text (what lists and upload replies carry)."""
    out = {k: doc.get(k) for k in ("id", "name", "kind", "bytes", "created_at", "conversation_id", "pages",
                                   "pages_read", "truncated", "note", "tokens", "tokens_exact", "chars")}
    out["passages"] = len(doc.get("passages") or [])
    return out


# ---- retrieval ---------------------------------------------------------------------------------------------------
def _terms(text: str) -> list[str]:
    return [w for w in (m.group(0).lower() for m in _WORD.finditer(text)) if len(w) > 1 and w not in _STOP]


def bm25(query: str, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Okapi BM25 score of every text for ``query`` (0.0: no query word occurs in it)."""
    q = set(_terms(query))
    docs = [Counter(_terms(t)) for t in texts]
    if not q or not docs:
        return [0.0] * len(texts)
    n = len(docs)
    lengths = [sum(d.values()) for d in docs]
    avg = (sum(lengths) / n) or 1.0
    scores = [0.0] * n
    for term in q:
        df = sum(1 for d in docs if term in d)
        if not df:
            continue
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            tf = d.get(term, 0)
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / avg))
    return scores


def _pages(ps: list[dict[str, Any]]) -> str:
    """``"pages 2, 5-7"`` of the passages (empty when the format has no pages)."""
    nums = sorted({int(p["page"]) for p in ps if isinstance(p.get("page"), int)})
    if not nums:
        return ""
    runs: list[list[int]] = []
    for n in nums:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    body = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs[:12]) + (", …" if len(runs) > 12 else "")
    return ("page " if len(nums) == 1 else "pages ") + body


def build_context(docs: list[dict[str, Any]], query: str, budget: int,
                  count: Counter_ | None = None) -> tuple[str, list[dict[str, Any]]]:
    """The text that goes in front of the user's message, and what was used of each document.

    ``budget`` covers everything this function adds to the prompt: the passages and the lines that name each
    document around them (counted with ``count``, default :func:`estimate_tokens`).

    Returns ``(context, attachments)``; each attachment is the document's public record plus ``mode`` (``"whole"``,
    ``"passages"``: the best matches for ``query``, ``"beginning"`` or ``"none"``), ``used_passages``,
    ``used_tokens`` and ``notice`` (one sentence for the user, ``None`` when the whole document was used and
    nothing was cut at upload).
    """
    count = count or estimate_tokens
    # the lines around each document and its page marks are part of the prompt too
    frame = sum(count(f'[Document: {d["name"]}]\n[End of document]\n\n') + 4 for d in docs)
    budget = max(0, budget - frame)
    total = sum(int(d.get("tokens") or 0) for d in docs)
    picked: dict[str, list[int]] = {}
    mode: dict[str, str] = {}
    if total <= budget:
        for d in docs:
            picked[d["id"]] = list(range(len(d["passages"])))
            mode[d["id"]] = "whole"
    else:
        flat = [(d["id"], i, p) for d in docs for i, p in enumerate(d["passages"])]
        scores = bm25(query, [p["text"] for _, _, p in flat])
        left = budget
        for d in docs:
            picked[d["id"]] = []
        if any(s > 0 for s in scores):
            order = sorted(range(len(flat)), key=lambda j: (-scores[j], j))
            for j in order:
                did, i, p = flat[j]
                if scores[j] <= 0 or left <= 0:
                    break
                if p["tokens"] <= left:
                    picked[did].append(i)
                    left -= p["tokens"]
            for d in docs:
                picked[d["id"]].sort()
                mode[d["id"]] = "passages" if picked[d["id"]] else "none"
        else:  # nothing in common with the question: the beginning of each document, an equal share each
            share = max(1, budget // max(1, len(docs)))
            for d in docs:
                room = share
                for i, p in enumerate(d["passages"]):
                    if p["tokens"] > room:
                        break
                    picked[d["id"]].append(i)
                    room -= p["tokens"]
                mode[d["id"]] = "beginning" if picked[d["id"]] else "none"
    parts: list[str] = []
    atts: list[dict[str, Any]] = []
    for d in docs:
        idx = picked[d["id"]]
        ps = [d["passages"][i] for i in idx]
        n_all = len(d["passages"])
        m = mode[d["id"]]
        where = _pages(ps)
        if m == "whole":
            notice = d.get("note")
            head = f'[Document: {d["name"]}]'
        elif m == "passages":
            notice = (f"{len(ps)} of {n_all} passages used, the ones closest to your question"
                      + (f" ({where})" if where else "") + ": the whole document does not fit the model's context")
            head = f'[Document: {d["name"]} ({len(ps)} of {n_all} passages, the closest to the question)]'
        elif m == "beginning":
            notice = (f"the first {len(ps)} of {n_all} passages used" + (f" ({where})" if where else "")
                      + ": the whole document does not fit the model's context")
            head = f'[Document: {d["name"]} (the first {len(ps)} of {n_all} passages)]'
        else:
            notice = "not used: it did not fit the model's context next to the other documents"
            head = ""
        if m != "whole" and d.get("note"):
            notice = f"{notice}; {d['note']}"
        if ps:
            body: list[str] = []
            last_page: Any = object()
            for i, p in zip(idx, ps, strict=True):
                if p.get("page") is not None and p.get("page") != last_page:
                    body.append(f"(page {p['page']})")
                    last_page = p.get("page")
                elif m != "whole" and body and i - 1 not in idx:
                    body.append("(…)")
                body.append(p["text"])
            parts.append(head + "\n" + "\n\n".join(body) + "\n[End of document]")
        atts.append({**public(d), "mode": m, "used_passages": len(ps), "used_tokens": sum(p["tokens"] for p in ps),
                     "notice": notice})
    return "\n\n".join(parts), atts


# ---- storage -----------------------------------------------------------------------------------------------------
class DocumentStore:
    """Documents as dicts (:func:`ingest`). Thread-safe."""

    persistent = False

    def __init__(self) -> None:
        self._mu = threading.RLock()
        self._swept = 0.0

    def _load(self, did: str) -> dict[str, Any] | None:
        raise NotImplementedError

    def _save(self, doc: dict[str, Any]) -> None:
        raise NotImplementedError

    def _remove(self, did: str) -> bool:
        raise NotImplementedError

    def _ids(self) -> list[str]:
        raise NotImplementedError

    def add(self, doc: dict[str, Any]) -> dict[str, Any]:
        """Store ``doc``; before that, drop documents no message ever used that are older than a day.

        Raises:
            ExtractError: (``too_many``) :data:`MAX_DOCUMENTS` documents are stored already.
        """
        with self._mu:
            now = time.time()
            if now - self._swept > 3600.0:  # at most hourly: it reads every stored document
                self._swept = now
                for did in self._ids():
                    d = self._load(did)
                    orphan = d is not None and d.get("conversation_id") is None
                    if d is not None and orphan and now - float(d.get("created_at") or 0) > ORPHAN_S:
                        self._remove(did)
            if len(self._ids()) >= MAX_DOCUMENTS:
                raise ExtractError("too_many", "too many documents are stored: delete some conversations first")
            self._save(doc)
            return doc

    def get(self, did: str) -> dict[str, Any] | None:
        if not valid_doc_id(did):
            return None
        with self._mu:
            return self._load(did)

    def attach(self, did: str, conversation_id: str) -> None:
        with self._mu:
            d = self._load(did)
            if d is not None and d.get("conversation_id") != conversation_id:
                d["conversation_id"] = conversation_id
                self._save(d)

    def delete(self, did: str) -> bool:
        if not valid_doc_id(did):
            return False
        with self._mu:
            return self._remove(did)

    def delete_conversation(self, conversation_id: str) -> int:
        with self._mu:
            n = 0
            for did in self._ids():
                d = self._load(did)
                if d is not None and d.get("conversation_id") == conversation_id:
                    n += int(self._remove(did))
            return n

    def delete_all(self) -> int:
        with self._mu:
            return sum(int(self._remove(did)) for did in self._ids())

    def count(self) -> int:
        with self._mu:
            return len(self._ids())


class MemoryDocuments(DocumentStore):
    """Documents in this process's memory only."""

    def __init__(self) -> None:
        super().__init__()
        self._docs: dict[str, dict[str, Any]] = {}

    def _load(self, did: str) -> dict[str, Any] | None:
        d = self._docs.get(did)
        return json.loads(json.dumps(d)) if d is not None else None

    def _save(self, doc: dict[str, Any]) -> None:
        self._docs[doc["id"]] = json.loads(json.dumps(doc))

    def _remove(self, did: str) -> bool:
        return self._docs.pop(did, None) is not None

    def _ids(self) -> list[str]:
        return list(self._docs)


class DiskDocuments(DocumentStore):
    """Documents as 0600 JSON files in a 0700 directory (``<state_dir>/chat/documents``)."""

    persistent = True
    #: the largest document file read back
    MAX_FILE_BYTES = 32 << 20

    def __init__(self, root: Path):
        super().__init__()
        from pgw.sdk.cache import ensure_private_dir

        self.root = ensure_private_dir(Path(root))

    def _path(self, did: str) -> Path:
        if not valid_doc_id(did):
            raise ValueError("invalid document id")
        return self.root / f"{did}.json"

    def _load(self, did: str) -> dict[str, Any] | None:
        path = self._path(did)
        try:
            st = os.lstat(path)
            if not os.path.isfile(path) or os.path.islink(path) or st.st_size > self.MAX_FILE_BYTES:
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("id") != did or not isinstance(data.get("passages"), list):
            return None
        return data

    def _save(self, doc: dict[str, Any]) -> None:
        from pgw.core.fileio import atomic_write_text

        atomic_write_text(self._path(doc["id"]), json.dumps(doc, ensure_ascii=False) + "\n", mode=0o600)

    def _remove(self, did: str) -> bool:
        try:
            self._path(did).unlink()
            return True
        except FileNotFoundError:
            return False

    def _ids(self) -> list[str]:
        out = []
        with contextlib.suppress(OSError):
            out = [f.stem for f in self.root.iterdir() if f.suffix == ".json" and valid_doc_id(f.stem)]
        return out

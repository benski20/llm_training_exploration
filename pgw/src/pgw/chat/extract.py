"""Text extraction from uploaded documents, on the machine that runs the chat and nowhere else.

Supported: plain text and its relatives (Markdown, CSV, JSON, source code, ...), PDF (``pypdf``, pure Python) and
DOCX (a zip of XML, read with the standard library). The type is decided by the file name's extension against an
allow-list (:data:`TEXT_EXTENSIONS`, ``.pdf``, ``.docx``) and confirmed by the content (a PDF must start with
``%PDF-``, a DOCX must be a zip holding ``word/document.xml``, a text file must decode).

**An uploaded file is hostile until proven otherwise.** :func:`extract` therefore does the parsing in a short-lived
child process (:func:`_worker`) that first gives itself a CPU-time limit and an address-space limit, under a
wall-clock timeout of the parent; the child gets the bytes on stdin and returns JSON on stdout. Its environment
holds no setting of the application (no key, no token). Before it parses a byte it seals itself
(:func:`_seal`): its limit on open files is set to zero, so whatever the file makes a parser do, the child can
open no file (the key and the token on the server are files) and make no socket (no network). On Linux a child
that could not seal itself refuses the file. Inside it:

* PDF: at most :data:`MAX_PDF_PAGES` pages are read (the rest are counted and reported, never parsed), encrypted
  files are refused, and ``pypdf``'s own decompression limits apply.
* DOCX: the archive may hold at most :data:`MAX_ZIP_MEMBERS` entries, ``word/document.xml`` at most
  :data:`MAX_DOCX_XML_BYTES` uncompressed (enforced while reading, not taken from the header, so a zip bomb stops
  early), and the XML parser refuses any DTD: without a DTD there are no entities to expand (no "billion laughs")
  and no external entity to fetch.
* Every format: the text kept is capped at :data:`MAX_TEXT_CHARS`.

This module imports only the standard library (and ``pypdf`` inside the PDF branch) so that the child can run it as a
plain script (``python -P extract.py``) without importing the rest of the package.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import PurePosixPath
from typing import Any

__all__ = ["MAX_DOCX_XML_BYTES", "MAX_PDF_PAGES", "MAX_TEXT_CHARS", "MAX_ZIP_MEMBERS", "TEXT_EXTENSIONS",
           "ExtractError", "extract", "extract_local", "kind_of"]

#: pages of a PDF that are read; a longer file is cut there, with a notice
MAX_PDF_PAGES = 400
#: characters of extracted text kept per document
MAX_TEXT_CHARS = 1_500_000
#: entries a DOCX archive may have
MAX_ZIP_MEMBERS = 2000
#: uncompressed size of word/document.xml that is read
MAX_DOCX_XML_BYTES = 48 << 20
#: limits of the child process
WORKER_CPU_S = 30
WORKER_WALL_S = 60.0
WORKER_MEMORY_BYTES = 2 << 30

TEXT_EXTENSIONS = frozenset({
    "txt", "text", "md", "markdown", "rst", "csv", "tsv", "json", "jsonl", "ndjson", "yaml", "yml", "toml", "ini",
    "cfg", "conf", "log", "xml", "html", "htm", "tex", "sql", "py", "js", "mjs", "ts", "tsx", "jsx", "java", "kt",
    "c", "h", "cc", "cpp", "hpp", "cs", "go", "rs", "rb", "php", "sh", "bash", "ps1", "swift", "scala", "r", "m",
    "pl", "lua", "css", "scss", "proto", "tf", "gradle", "properties", "env", "diff", "patch"})


class ExtractError(Exception):
    """The file cannot be used; ``code`` is a short machine name, the message is for the user (no file content)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def kind_of(name: str) -> str | None:
    """``"pdf"``, ``"docx"``, ``"text"`` or ``None`` (a type that is not on the allow-list)."""
    ext = PurePosixPath(name.replace("\\", "/")).suffix.lower().lstrip(".")
    if ext == "pdf":
        return "pdf"
    if ext == "docx":
        return "docx"
    return "text" if ext in TEXT_EXTENSIONS else None


def _clean(text: str) -> str:
    """Drop control characters (keep newline and tab) and normalise line ends."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(ch for ch in text if ch in "\n\t" or (ord(ch) >= 32 and ord(ch) != 127))


def _text(data: bytes) -> dict[str, Any]:
    if data[:3] == b"\xef\xbb\xbf":
        raw, enc = data[3:], "utf-8"
    elif data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        raw, enc = data, "utf-16"
    else:
        raw, enc = data, "utf-8"
    try:
        text = raw.decode(enc)
    except UnicodeDecodeError:
        if b"\x00" in data:
            raise ExtractError("not_text", "this file is not text (it looks like a binary file)") from None
        text = data.decode("cp1252", "replace")  # old exports: every byte maps to something
    if "\x00" in text:
        raise ExtractError("not_text", "this file is not text (it looks like a binary file)")
    text = _clean(text)
    cut = len(text) > MAX_TEXT_CHARS
    return {"sections": [{"label": None, "text": text[:MAX_TEXT_CHARS]}], "pages": None, "pages_read": None,
            "truncated": cut, "note": f"only the first {MAX_TEXT_CHARS:,} characters were read" if cut else None}


def _pdf(data: bytes) -> dict[str, Any]:
    if not data.lstrip()[:5].startswith(b"%PDF-"):
        raise ExtractError("not_pdf", "this file is not a PDF")
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        raise ExtractError("no_pdf_reader", "PDF reading is not installed on this server (pip install pypdf)") from None
    import logging

    logging.getLogger("pypdf").setLevel(logging.CRITICAL)  # its warnings can quote the file
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise ExtractError("encrypted", "this PDF is password-protected; remove the password and attach it again")
        total = len(reader.pages)
    except ExtractError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, RecursionError, OSError, AssertionError) as exc:
        raise ExtractError("bad_pdf", f"this PDF could not be read ({type(exc).__name__})") from None
    sections: list[dict[str, Any]] = []
    chars, read, cut = 0, 0, False
    for i in range(min(total, MAX_PDF_PAGES)):
        try:
            text = _clean(reader.pages[i].extract_text() or "")
        except (PyPdfError, ValueError, KeyError, TypeError, RecursionError, OSError, AssertionError, IndexError,
                AttributeError, ZeroDivisionError):
            text = ""  # one unreadable page does not lose the document
        read = i + 1
        text = text.strip()
        if text:
            if chars + len(text) > MAX_TEXT_CHARS:
                text, cut = text[: MAX_TEXT_CHARS - chars], True
            sections.append({"label": f"page {i + 1}", "page": i + 1, "text": text})
            chars += len(text)
        if cut:
            break
    note = None
    if read < total:
        note = f"the first {read} of {total} pages were read"
    if not sections:
        raise ExtractError("no_text", "this PDF has no text layer (a scan?): there is nothing to read")
    return {"sections": sections, "pages": total, "pages_read": read, "truncated": read < total or cut, "note": note}


class _EnoughError(Exception):
    pass


def _docx(data: bytes) -> dict[str, Any]:
    import zipfile
    from xml.parsers import expat

    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError, OSError):
        raise ExtractError("not_docx", "this file is not a Word document (.docx)") from None
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise ExtractError("bad_docx", "this Word document has too many parts")
        try:
            info = zf.getinfo("word/document.xml")
        except KeyError:
            raise ExtractError("not_docx", "this file is not a Word document (.docx)") from None
        if info.flag_bits & 0x1:
            raise ExtractError("encrypted", "this Word document is password-protected")
        out: list[str] = []
        state = {"chars": 0, "in_t": False, "cell": 0, "cut": False, "gap": False}

        def add(s: str) -> None:
            if state["chars"] + len(s) > MAX_TEXT_CHARS:
                out.append(s[: MAX_TEXT_CHARS - int(state["chars"])])
                state["cut"] = True
                raise _EnoughError
            out.append(s)
            state["chars"] = int(state["chars"]) + len(s)

        def local(name: str) -> str:
            return name.rsplit(" ", 1)[-1]

        def start(name: str, attrs: dict[str, str]) -> None:
            n = local(name)
            if n == "t":
                state["in_t"] = True
            elif n == "tab":
                add("\t")
            elif n in ("br", "cr"):
                add("\n")
            elif n == "tc":
                state["cell"] = int(state["cell"]) + 1

        def end(name: str) -> None:
            n = local(name)
            if n == "t":
                state["in_t"] = False
            elif n == "p":
                if state["cell"]:
                    state["gap"] = True  # a space before the cell's next paragraph, if there is one
                else:
                    add("\n")
            elif n == "tc":
                state["cell"] = max(0, int(state["cell"]) - 1)
                state["gap"] = False
                add(" | ")
            elif n == "tr":
                add("\n")

        def chars(s: str) -> None:
            if state["in_t"]:
                if state["gap"]:
                    state["gap"] = False
                    add(" ")
                add(s)

        def no_dtd(*_a: Any) -> None:
            # a DOCX never has a DTD; without one there is no entity to expand and none to fetch
            raise ExtractError("bad_docx", "this Word document contains a document type declaration; refused")

        parser = expat.ParserCreate(namespace_separator=" ")
        parser.StartElementHandler = start
        parser.EndElementHandler = end
        parser.CharacterDataHandler = chars
        parser.StartDoctypeDeclHandler = no_dtd
        parser.EntityDeclHandler = no_dtd
        parser.buffer_text = True
        read = 0
        try:
            with zf.open(info) as f:
                while True:
                    block = f.read(1 << 16)
                    if not block:
                        parser.Parse(b"", True)
                        break
                    read += len(block)
                    if read > MAX_DOCX_XML_BYTES:  # counted while inflating: the header's size is not trusted
                        raise ExtractError("too_large", "this Word document is too large when unpacked")
                    parser.Parse(block, False)
        except _EnoughError:
            pass
        except ExtractError:
            raise
        except (expat.ExpatError, zipfile.BadZipFile, OSError, ValueError, EOFError, NotImplementedError,
                RuntimeError) as exc:
            raise ExtractError("bad_docx", f"this Word document could not be read ({type(exc).__name__})") from None
    text = _clean("".join(out))
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    if not text:
        raise ExtractError("no_text", "this Word document has no text")
    cut = bool(state["cut"])
    return {"sections": [{"label": None, "text": text}], "pages": None, "pages_read": None, "truncated": cut,
            "note": f"only the first {MAX_TEXT_CHARS:,} characters were read" if cut else None}


def extract_local(kind: str, data: bytes) -> dict[str, Any]:
    """Extract in this process (the child calls this; tests may too). Returns ``{"sections": [{"label", "page"?,
    "text"}], "pages", "pages_read", "truncated", "note"}``.

    Raises:
        ExtractError: the file is not what its name says, is protected, empty or damaged.
    """
    if kind == "pdf":
        return _pdf(data)
    if kind == "docx":
        return _docx(data)
    if kind == "text":
        out = _text(data)
        if not out["sections"][0]["text"].strip():
            raise ExtractError("no_text", "this file is empty")
        return out
    raise ExtractError("unsupported_type", "this file type is not supported")


def _limits() -> None:  # pragma: no cover - runs in the child, before it reads a byte of the file
    import contextlib

    try:
        import resource
    except ImportError:  # not POSIX: the wall-clock timeout of the parent is the limit
        return

    for what, value in ((resource.RLIMIT_CPU, WORKER_CPU_S), (resource.RLIMIT_AS, WORKER_MEMORY_BYTES),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)):
        with contextlib.suppress(ValueError, OSError):  # a lower hard limit is already in force
            resource.setrlimit(what, (value, value))


def _prepare(kind: str) -> None:  # pragma: no cover - runs in the child
    """Import, before the file is looked at, everything its parser may ask for later: a sealed child cannot open
    a file, so a module or a codec that Python would load on first use must be loaded now."""
    import codecs
    import contextlib
    import importlib
    import logging  # noqa: F401 - used by the PDF branch
    import pkgutil
    import socket  # noqa: F401 - the seal's own check

    for name in ("utf-8", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "cp1252", "latin-1", "ascii"):
        codecs.lookup(name)
    for name in ("base64", "binascii", "datetime", "decimal", "hashlib", "linecache", "math", "re", "struct",
                 "tokenize", "traceback", "unicodedata", "warnings", "zlib"):  # what a parser may import on first use
        with contextlib.suppress(ImportError):
            importlib.import_module(name)
    if kind in ("pdf", "docx"):
        import encodings

        # a PDF names the encodings of its own strings; a zip archive's member names are cp437
        for mod in pkgutil.iter_modules(encodings.__path__):
            with contextlib.suppress(Exception):
                importlib.import_module("encodings." + mod.name)
    if kind == "pdf":
        with contextlib.suppress(ImportError):
            import pypdf

            for mod in pkgutil.walk_packages(pypdf.__path__, "pypdf."):
                with contextlib.suppress(Exception):  # a part that needs a package which is not installed
                    importlib.import_module(mod.name)
    elif kind == "docx":
        import zipfile  # noqa: F401
        import zlib  # noqa: F401
        from xml.parsers import expat  # noqa: F401


def _seal() -> bool:  # pragma: no cover - runs in the child
    """From here on this process can get no new file descriptor: it can open no file, make no socket or pipe and
    start no program, and it cannot lift the limit again (it is the hard limit). Returns whether that is in force,
    found out by trying; ``False`` where the platform has no such limit."""
    import contextlib

    try:
        import resource
    except ImportError:
        return False
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    if hasattr(resource, "RLIMIT_NPROC"):
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    for attempt in (_file_fd, _socket_fd):
        try:
            fd = attempt()
        except OSError:
            continue
        os.close(fd)
        return False
    return True


def _file_fd() -> int:  # pragma: no cover - runs in the child
    return os.open(os.devnull, os.O_RDONLY)


def _socket_fd() -> int:  # pragma: no cover - runs in the child
    import socket

    return socket.socket(socket.AF_INET, socket.SOCK_STREAM).detach()


def extract(kind: str, data: bytes, *, timeout_s: float = WORKER_WALL_S) -> dict[str, Any]:
    """Extract ``data`` (a file of kind ``kind``, see :func:`kind_of`) in a resource-limited child process that
    cannot open a file or a socket. The result's ``"sealed"`` says whether that confinement was in force (always
    on Linux, where a child that is not sealed reads nothing).

    Raises:
        ExtractError: as :func:`extract_local`, or ``too_complex`` when the child ran out of time or memory.
    """
    if kind not in ("pdf", "docx", "text"):
        raise ExtractError("unsupported_type", "this file type is not supported")
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "PYTHONPATH",
                                                        "VIRTUAL_ENV", "PYTHONHOME")}
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        # -P: the script's directory is not put on sys.path (its sibling modules must not shadow anything)
        proc = subprocess.run([sys.executable, "-P", os.path.abspath(__file__), kind],  # noqa: S603
                              input=data, capture_output=True, timeout=timeout_s, env=env, check=False)
    except subprocess.TimeoutExpired:
        raise ExtractError("too_complex", "this file took too long to read and was refused") from None
    except OSError as exc:
        raise ExtractError("extract_failed", f"the file could not be read ({type(exc).__name__})") from None
    try:
        out = json.loads(proc.stdout.decode("utf-8")) if proc.returncode == 0 else None
    except (ValueError, UnicodeDecodeError):
        out = None
    if not isinstance(out, dict):
        # killed by a limit (CPU time, memory) or crashed: either way the file is refused, nothing else is affected
        raise ExtractError("too_complex", "this file is too complex to read safely and was refused")
    if out.get("error"):
        err = out["error"]
        raise ExtractError(str(err.get("code") or "extract_failed"), str(err.get("message") or "unreadable file"))
    if sys.platform.startswith("linux") and out.get("sealed") is not True:
        raise ExtractError("extract_failed", "the file was not read: its reader could not be confined")
    return out


def _worker(argv: list[str]) -> int:  # pragma: no cover - runs in the child
    _limits()
    kind = argv[1] if len(argv) > 1 else ""
    _prepare(kind)
    data = sys.stdin.buffer.read()
    sealed = _seal()
    try:
        if not sealed and sys.platform.startswith("linux"):
            raise ExtractError("extract_failed", "the file was not read: its reader could not be confined")
        out = extract_local(kind, data)
        out["sealed"] = sealed
    except ExtractError as exc:
        out = {"error": {"code": exc.code, "message": exc.message}}
    except MemoryError:
        out = {"error": {"code": "too_complex", "message": "this file needs too much memory to read and was refused"}}
    except RecursionError:
        out = {"error": {"code": "too_complex", "message": "this file is nested too deeply and was refused"}}
    sys.stdout.buffer.write(json.dumps(out).encode("utf-8"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_worker(sys.argv))

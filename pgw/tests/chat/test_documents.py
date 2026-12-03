"""Documents attached to chat messages: extraction (text, PDF, DOCX), the limits that keep a hostile file harmless
(zip bombs, decompression bombs, huge page counts, entity expansion, external entities), private storage, and what of
a document reaches the model (whole, the passages closest to the question, or the beginning, always with a notice)."""

from __future__ import annotations

import os
import stat
import time
import zlib
from pathlib import Path

import pytest

from pgw.chat import documents as docs
from pgw.chat import extract as ex
from pgw.chat.extract import ExtractError, extract, extract_local, kind_of
from tests.chat.conftest import MODEL, Running, parse_sse
from tests.chat.files import make_docx, make_pdf

pytest.importorskip("pypdf", reason="PDF reading needs pypdf")


def _upload(r: Running, name: str, data: bytes, **headers: str):  # type: ignore[no-untyped-def]
    from urllib.parse import quote

    h = {**r.h(), "Content-Type": "application/octet-stream", "X-PGW-Filename": quote(name), **headers}
    return r.http.post(f"/api/documents?model={MODEL}", content=data, headers=h, timeout=120)


# ---- types ------------------------------------------------------------------------------------------------------
def test_allow_list_by_extension() -> None:
    assert kind_of("report.PDF") == "pdf" and kind_of("notes.docx") == "docx"
    for name in ("a.txt", "b.md", "c.csv", "d.json", "e.py", "f.ts", "g.sql", "h.yaml", "dir\\x.log", "/p/q.rs"):
        assert kind_of(name) == "text", name
    for name in ("a.exe", "b.zip", "c.doc", "d.xlsx", "e.png", "noext", "f.pdf.exe", ".bashrc", "x.html.gz"):
        assert kind_of(name) is None, name
    with pytest.raises(ExtractError) as e:
        docs.ingest("payload.exe", b"MZ\x90\x00")
    assert e.value.code == "unsupported_type"


def test_text_files_decode_or_are_refused() -> None:
    assert extract("text", "héllo\r\nwörld\n".encode())["sections"][0]["text"] == "héllo\nwörld\n"
    assert extract("text", b"\xef\xbb\xbfwith a bom")["sections"][0]["text"] == "with a bom"
    assert extract("text", "utf sixteen".encode("utf-16"))["sections"][0]["text"] == "utf sixteen"
    assert extract("text", "caf\xe9 au lait".encode("cp1252"))["sections"][0]["text"] == "café au lait"
    assert extract("text", b"a\x07b\x1b[31mc")["sections"][0]["text"] == "ab[31mc"  # control characters dropped
    for binary in (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", b"\x00\x01\x02\x03" * 10):
        with pytest.raises(ExtractError) as e:
            extract("text", binary)
        assert e.value.code == "not_text"
    with pytest.raises(ExtractError) as e:
        extract("text", b"   \n ")
    assert e.value.code == "no_text"


# ---- PDF --------------------------------------------------------------------------------------------------------
def test_pdf_text_page_by_page() -> None:
    got = extract("pdf", make_pdf(["First page\nline two", "Second (page) with \\ marks"], compress=True))
    assert got["pages"] == 2 and got["pages_read"] == 2 and got["truncated"] is False and got["note"] is None
    assert [s["page"] for s in got["sections"]] == [1, 2]
    assert "First page" in got["sections"][0]["text"] and "line two" in got["sections"][0]["text"]
    assert "Second (page) with \\ marks" in got["sections"][1]["text"]


def test_a_file_that_is_not_what_its_name_says_is_refused() -> None:
    for kind, data, code in (("pdf", b"just text, no pdf", "not_pdf"), ("pdf", make_docx(["x"]), "not_pdf"),
                             ("docx", make_pdf(["x"]), "not_docx"), ("docx", b"PK\x03\x04garbage", "not_docx"),
                             ("pdf", b"%PDF-1.4\nnothing else", "bad_pdf")):
        with pytest.raises(ExtractError) as e:
            extract(kind, data)
        assert e.value.code in (code, "bad_pdf", "no_text"), (kind, e.value.code)
    with pytest.raises(ExtractError):
        extract("exe", b"MZ")


def test_encrypted_pdf_is_refused() -> None:
    import io

    from pypdf import PdfReader, PdfWriter

    w = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf(["secret"]))))
    w.encrypt("pw")
    buf = io.BytesIO()
    w.write(buf)
    with pytest.raises(ExtractError) as e:
        extract("pdf", buf.getvalue())
    assert e.value.code == "encrypted"


def test_huge_page_count_is_cut_with_a_notice() -> None:
    n = ex.MAX_PDF_PAGES + 55
    t0 = time.monotonic()
    got = extract("pdf", make_pdf([f"page number {i}" for i in range(n)]))
    assert time.monotonic() - t0 < ex.WORKER_WALL_S
    assert got["pages"] == n and got["pages_read"] == ex.MAX_PDF_PAGES and got["truncated"] is True
    assert got["note"] == f"the first {ex.MAX_PDF_PAGES} of {n} pages were read"
    assert len(got["sections"]) == ex.MAX_PDF_PAGES and "page number 0" in got["sections"][0]["text"]
    doc = docs.ingest("long.pdf", make_pdf([f"page number {i}" for i in range(n)]))
    assert doc["pages"] == n and doc["truncated"] and "pages were read" in doc["note"]


def test_pdf_decompression_bomb_cannot_hurt() -> None:
    """A content stream that inflates to 1 GB: the page is unreadable (pypdf's own output limit, inside a child
    process that also has a memory and a CPU limit), nothing else is affected."""
    bomb = zlib.compress(b"\x00" * (64 << 20), 9)  # 64 MB of zeros in about 64 KB ...
    body = bomb  # ... declared as the page's content
    big = zlib.compressobj(9)
    stream = b"".join(big.compress(b" " * (1 << 20)) for _ in range(1024)) + big.flush()  # 1 GB of spaces, ~1 MB
    t0 = time.monotonic()
    for raw in (body, stream):
        try:
            got = extract("pdf", make_pdf([], raw_streams=[raw]))
            assert sum(len(s["text"]) for s in got["sections"]) <= ex.MAX_TEXT_CHARS
        except ExtractError as e:
            assert e.code in ("no_text", "too_complex", "bad_pdf"), e.code
    assert time.monotonic() - t0 < 2 * ex.WORKER_WALL_S
    assert extract("text", b"still fine")["sections"][0]["text"] == "still fine"  # this process is unharmed


def test_the_reader_is_sealed_on_the_real_path_and_gets_no_secret() -> None:
    """The child that parses an uploaded file can open no file and no socket once it has the bytes (the key and the
    token of an endpoint are files of the same user; the network is a socket away), and its environment holds no
    setting of the application. Checked on the path the server takes, and by trying inside a sealed process."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    from unittest import mock

    if not sys.platform.startswith("linux"):
        pytest.skip("the seal is required on Linux only")
    # the real path: every kind comes back from a child that reported itself sealed
    for kind, data in (("text", b"plain"), ("pdf", make_pdf(["one page"])), ("docx", make_docx(["a paragraph"]))):
        assert extract(kind, data)["sealed"] is True, kind
    # what the child is started with: no variable of the application, whatever this process holds
    secret_env = {"PGW_API_KEY": "pgw_live_SECRETKEYVALUE", "PGW_SERVE_ORIGIN_SECRET_FILE": "/run/x", "AWS_SECRET_ACCESS_KEY":
                  "aws-secret", "HTTPS_PROXY": "http://proxy.invalid"}
    real_run = subprocess.run
    seen: dict[str, object] = {}

    def run(*args: object, **kwargs: object) -> object:
        seen.update(kwargs)
        return real_run(*args, **kwargs)  # type: ignore[call-overload]

    with mock.patch.dict(os.environ, secret_env), mock.patch.object(ex.subprocess, "run", run):
        assert extract("text", b"plain")["sealed"] is True
    env = seen["env"]
    assert isinstance(env, dict) and not set(env) & set(secret_env)
    assert not [k for k in env if k.startswith(("PGW_", "AWS_")) or "PROXY" in k.upper() or "TOKEN" in k.upper()]
    # a child that did not report itself sealed is not believed
    fake = subprocess.CompletedProcess([], 0, stdout=b'{"sections": [{"label": null, "text": "x"}]}', stderr=b"")
    with mock.patch.object(ex.subprocess, "run", lambda *a, **k: fake), pytest.raises(ExtractError) as e:
        extract("text", b"plain")
    assert e.value.code == "extract_failed" and "confined" in e.value.message
    # inside a sealed process: nothing that needs a file descriptor works any more
    secret = Path(os.environ.get("PYTEST_SEAL_FILE", "/etc/hostname"))
    code = f"""
import os, socket, subprocess, sys
sys.path.insert(0, {str(Path(ex.__file__).parent)!r})
import extract
extract._prepare("pdf")
print("sealed", extract._seal())
def tried(name, fn):
    try:
        fn()
        print(name, "WORKED")
    except OSError as exc:
        print(name, "refused", exc.errno)
tried("file", lambda: open({str(secret)!r}).read())
tried("socket", lambda: socket.create_connection(("127.0.0.1", 9), timeout=1))
tried("udp", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
tried("pipe", os.pipe)
tried("program", lambda: subprocess.run(["true"]))
tried("listdir", lambda: os.listdir("/"))
import resource
print("limit", resource.getrlimit(resource.RLIMIT_NOFILE))
sys.stdout.write("stdout still works\\n")
"""
    r = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False, timeout=120)  # noqa: S603
    lines = r.stdout.splitlines()
    assert lines[0] == "sealed True", r.stdout + r.stderr
    assert [ln for ln in lines if "WORKED" in ln] == [] and len([ln for ln in lines if " refused " in ln]) == 6
    assert "limit (0, 0)" in lines and lines[-1] == "stdout still works"


def test_worker_limits_are_enforced_outside_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the parser does, the parent only waits ``timeout_s`` and then refuses the file."""
    with pytest.raises(ExtractError) as e:
        extract("pdf", make_pdf([f"p{i}" for i in range(300)]), timeout_s=0.01)
    assert e.value.code == "too_complex"
    # the child does not inherit secrets of this process's environment
    monkeypatch.setenv("PGW_API_KEY", "pgw_live_secret")
    assert extract("text", b"ok")["sections"][0]["text"] == "ok"
    src = Path(ex.__file__).read_text()
    assert "PGW_API_KEY" not in src and "RLIMIT_AS" in src and "RLIMIT_CPU" in src
    # the module the child runs imports nothing of the package (it must start without it)
    assert "from pgw" not in src and "import pgw" not in src


# ---- DOCX -------------------------------------------------------------------------------------------------------
def test_docx_paragraphs_and_tables() -> None:
    got = extract("docx", make_docx(["Heading", "A paragraph with <angle> & ampersand."],
                                    table=[["Desk", "Limit"], ["Rates", "25"]]))
    text = got["sections"][0]["text"]
    assert text.startswith("Heading\nA paragraph with <angle> & ampersand.")
    assert "Desk | Limit |\nRates | 25 |" in text
    assert got["pages"] is None and got["truncated"] is False


def test_docx_zip_bomb_stops_early() -> None:
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    # 300 MB of padding between elements (no text): stopped by the size cap while inflating
    pad = f"<w:document {w}><w:body>".encode() + b" " * (300 << 20) + b"</w:body></w:document>"
    data = make_docx([], document_xml=pad)
    assert len(data) < 1 << 20
    t0 = time.monotonic()
    with pytest.raises(ExtractError) as e:
        extract("docx", data)
    assert e.value.code == "too_large" and time.monotonic() - t0 < 30
    # 300 MB of text: the text cap ends the parse long before the end
    text = f"<w:document {w}><w:body><w:p><w:r><w:t>".encode() + b"A" * (300 << 20) + b"</w:t></w:r></w:p>"
    got = extract("docx", make_docx([], document_xml=text + b"</w:body></w:document>"))
    assert got["truncated"] is True and len(got["sections"][0]["text"]) == ex.MAX_TEXT_CHARS
    assert "characters were read" in got["note"]


def test_docx_entity_expansion_and_external_entities_are_refused(tmp_path: Path) -> None:
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-FILE-CONTENT")
    laughs = ('<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
              + "".join(f'<!ENTITY lol{i} "{"&lol" + (str(i - 1) if i > 1 else "") + ";"}' * 10 + '">'
                        for i in range(1, 10))
              + f']><w:document {w}><w:body><w:p><w:r><w:t>&lol9;</w:t></w:r></w:p></w:body></w:document>')
    xxe = (f'<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x SYSTEM "file://{secret}">]>'
           f'<w:document {w}><w:body><w:p><w:r><w:t>&x;</w:t></w:r></w:p></w:body></w:document>')
    remote = ('<?xml version="1.0"?><!DOCTYPE d SYSTEM "http://127.0.0.1:9/evil.dtd">'
              f'<w:document {w}><w:body><w:p><w:r><w:t>x</w:t></w:r></w:p></w:body></w:document>')
    for xml in (laughs, xxe, remote):
        for fn in (extract, extract_local):
            with pytest.raises(ExtractError) as e:
                fn("docx", make_docx([], document_xml=xml.encode()))
            assert e.value.code == "bad_docx" and "TOP-SECRET" not in e.value.message


def test_docx_with_too_many_parts_or_broken_xml_is_refused() -> None:
    with pytest.raises(ExtractError) as e:
        extract("docx", make_docx(["x"], extra_members=ex.MAX_ZIP_MEMBERS + 1))
    assert e.value.code == "bad_docx"
    with pytest.raises(ExtractError) as e:
        extract("docx", make_docx([], document_xml=b"<w:document><unclosed>"))
    assert e.value.code == "bad_docx"
    with pytest.raises(ExtractError) as e:
        extract("docx", make_docx(["", " "]))
    assert e.value.code == "no_text"


# ---- passages, retrieval ----------------------------------------------------------------------------------------
def _doc(name: str, pages: list[str]) -> dict:  # type: ignore[type-arg]
    return docs.ingest(name, make_pdf(pages))


def test_passages_keep_pages_and_sizes() -> None:
    long = "\n".join(f"Sentence {i} about nothing in particular, but long enough to fill space." for i in range(200))
    ps = docs.passages_of([{"page": 1, "text": "short one"}, {"page": 2, "text": long}], docs.estimate_tokens)
    assert ps[0] == {"text": "short one", "tokens": docs.estimate_tokens("short one"), "page": 1}
    assert len(ps) > 5 and all(p["page"] == 2 for p in ps[1:])
    assert all(p["tokens"] <= 2 * docs.PASSAGE_TOKENS for p in ps)
    assert "".join(p["text"].replace("\n", "") for p in ps[1:]) == long.replace("\n", "")  # nothing lost
    one_line = "word " * 5000  # no paragraph or line breaks at all
    assert max(p["tokens"] for p in docs.passages_of([{"text": one_line}], docs.estimate_tokens)) <= 2 * docs.PASSAGE_TOKENS


def test_whole_documents_when_they_fit() -> None:
    a = _doc("a.pdf", ["Alpha content on page one.", "Alpha content on page two."])
    b = docs.ingest("b.txt", b"Beta notes.")
    ctx, atts = docs.build_context([a, b], "anything", budget=1000)
    assert [x["mode"] for x in atts] == ["whole", "whole"] and all(x["notice"] is None for x in atts)
    assert ctx.index("[Document: a.pdf]") < ctx.index("(page 1)") < ctx.index("Alpha content on page one.")
    assert "(page 2)" in ctx and ctx.count("[End of document]") == 2 and "Beta notes." in ctx
    assert atts[0]["used_tokens"] == a["tokens"] and "passages" in atts[0] and "text" not in str(atts[0].keys())


def test_passages_closest_to_the_question_when_a_document_is_too_large() -> None:
    pages = [f"Filler paragraph {i} about routine matters of the quarter and ordinary operations." * 6
             for i in range(60)]
    pages[41] = "The zeppelin maintenance contract was awarded to Nordwind for 3.2 million."
    d = _doc("big.pdf", pages)
    budget = 400
    assert d["tokens"] > 10 * budget
    ctx, (att,) = docs.build_context([d], "Who got the zeppelin maintenance contract?", budget)
    assert att["mode"] == "passages" and 0 < att["used_tokens"] <= budget
    assert "Nordwind" in ctx and "(page 42)" in ctx
    assert att["used_passages"] < att["passages"]
    assert att["notice"].startswith(f"{att['used_passages']} of {att['passages']} passages used, the ones closest "
                                    "to your question")
    assert "page" in att["notice"] and "42" in att["notice"] and "does not fit" in att["notice"]
    assert docs.estimate_tokens(ctx) <= budget + 20  # the lines that name the document are inside the budget
    # a budget that the names alone use up leaves nothing, and says so
    _, (none,) = docs.build_context([d], "zeppelin", 5)
    assert none["mode"] == "none" and none["used_tokens"] == 0 and "not used" in none["notice"]


def test_the_beginning_when_the_question_shares_no_word_with_the_document() -> None:
    d = _doc("big.pdf", [f"Chapter {i}. " + "Lorem ipsum dolor sit amet consectetur. " * 30 for i in range(40)])
    ctx, (att,) = docs.build_context([d], "Zusammenfassung bitte", 500)
    assert att["mode"] == "beginning" and 0 < att["used_tokens"] <= 500
    assert att["notice"].startswith(f"the first {att['used_passages']} of {att['passages']} passages used")
    assert "Chapter 0." in ctx and "Chapter 39." not in ctx
    # two large documents share the budget; a document that gets nothing says so
    e = _doc("other.pdf", ["Completely different words: zebra giraffe okapi. " * 200])
    _, atts = docs.build_context([d, e], "Zusammenfassung bitte", 500)
    assert sum(a["used_tokens"] for a in atts) <= 500 and all(a["mode"] in ("beginning", "none") for a in atts)
    _, atts = docs.build_context([d, e], "zebra", 300)
    assert atts[0]["mode"] == "none" and "not used" in atts[0]["notice"] and atts[1]["mode"] == "passages"


def test_bm25_ranks_rare_words_first() -> None:
    texts = ["the limit is the limit", "counterparty limit raised to twenty five", "weather report for tuesday"]
    s = docs.bm25("what is the counterparty limit", texts)
    assert s[1] > s[0] > s[2] == 0.0
    assert docs.bm25("", texts) == [0.0, 0.0, 0.0] and docs.bm25("x", []) == []


def test_budget_follows_the_context_and_the_setting() -> None:
    assert docs.document_budget(32768, 1024, 4000) == 4000
    assert docs.document_budget(2048, 1024, 4000) == 512  # half of what the answer leaves
    assert docs.document_budget(512, 1024, 4000) == 0
    assert docs.document_budget(None, 1024, 4000) == 4000 and docs.document_budget(32768, 1024, 0) == 0


# ---- storage ----------------------------------------------------------------------------------------------------
def test_documents_are_private_files_without_the_original(tmp_path: Path) -> None:
    store = docs.DiskDocuments(tmp_path / "state" / "chat" / "documents")
    raw = make_pdf(["UNIQUE-MARKER in the text"])
    d = store.add(docs.ingest("../../etc/pass\x00wd/My Report.pdf", raw))
    assert d["name"] == "My Report.pdf" and docs.valid_doc_id(d["id"])
    path = store.root / f"{d['id']}.json"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600 and stat.S_IMODE(os.stat(store.root).st_mode) == 0o700
    assert [p.name for p in store.root.iterdir()] == [path.name]  # one file: no copy of the upload
    assert raw[:8] not in path.read_bytes() and "UNIQUE-MARKER" in path.read_text()
    assert store.get(d["id"])["sha256"] == d["sha256"]
    for bad in ("../x", "d_zz", "d_" + "0" * 23, "c_" + "0" * 24, "", None, 5):
        assert store.get(bad) is None and store.delete(bad) is False  # type: ignore[arg-type]
    (store.root / "d_000000000000000000000001.json").symlink_to(path)
    assert store.get("d_000000000000000000000001") is None  # symlinks are not followed
    assert store.delete(d["id"]) is True and store.get(d["id"]) is None and not path.exists()


def test_documents_go_with_their_conversation_and_orphans_expire() -> None:
    store = docs.MemoryDocuments()
    a = store.add(docs.ingest("a.txt", b"alpha"))
    b = store.add(docs.ingest("b.txt", b"beta"))
    c = store.add(docs.ingest("c.txt", b"gamma"))
    store.attach(a["id"], "c_" + "1" * 24)
    store.attach(b["id"], "c_" + "2" * 24)
    assert store.delete_conversation("c_" + "1" * 24) == 1 and store.get(a["id"]) is None and store.count() == 2
    old = store.get(c["id"])
    old["created_at"] -= docs.ORPHAN_S + 10
    store._save(old)
    kept = store.get(b["id"])
    kept["created_at"] -= docs.ORPHAN_S + 10
    store._save(kept)
    store._swept = 0.0
    store.add(docs.ingest("d.txt", b"delta"))
    assert store.get(c["id"]) is None and store.get(b["id"]) is not None  # only what no message used
    assert store.delete_all() == 2 and store.count() == 0


# ---- through the API --------------------------------------------------------------------------------------------
def test_upload_ask_and_delete_through_the_api(running: Running) -> None:
    info = running.http.get("/api/info", headers=running.h()).json()
    assert info["features"]["documents"] is True and {"pdf", "docx", "txt", "md", "csv", "json", "py"} <= set(
        info["documents"]["extensions"])
    assert info["limits"]["max_upload_bytes"] == docs.MAX_UPLOAD_BYTES and info["limits"]["document_tokens"] == 4000
    r = _upload(running, "Risk report.pdf", make_pdf(["The liquidity coverage ratio was 142 percent."]))
    assert r.status_code == 201, r.text
    pdf = r.json()["document"]
    assert pdf["name"] == "Risk report.pdf" and pdf["kind"] == "pdf" and pdf["pages"] == 1 and pdf["tokens"] > 0
    assert r.json()["fits"] is True and r.json()["budget"] == 4000 and "text" not in pdf and "sha256" not in pdf
    r = _upload(running, "notes.docx", make_docx(["The committee approved a limit of 25 million."]))
    docx = r.json()["document"]
    ev = running.chat(message="What was the ratio?", attachments=[pdf["id"], docx["id"]])
    um = ev[0]["user_message"]
    assert um["content"] == "What was the ratio?" and "context" not in um
    assert [a["name"] for a in um["attachments"]] == ["Risk report.pdf", "notes.docx"]
    assert all(a["mode"] == "whole" and a["notice"] is None for a in um["attachments"])
    sent = running.backend.last_messages[-1]["content"]
    assert "liquidity coverage ratio was 142 percent" in sent and "limit of 25 million" in sent
    assert sent.endswith("What was the ratio?") and sent.index("142 percent") < sent.index("What was the ratio?")
    cid = ev[0]["conversation_id"]
    conv = running.http.get(f"/api/conversations/{cid}", headers=running.h()).json()
    assert "context" not in conv["messages"][0] and conv["messages"][0]["attachments"][0]["name"] == "Risk report.pdf"
    assert conv["title"] == "What was the ratio?"  # the title is the user's words, not the document
    # the next turn still carries the documents as they were used
    running.chat(conversation_id=cid, message="And the limit?")
    assert "142 percent" in running.backend.last_messages[0]["content"]
    # regenerate keeps them too; edit replaces the message and its attachments
    running.chat(conversation_id=cid, regenerate=True)
    assert "142 percent" in running.backend.last_messages[0]["content"]
    ev = running.chat(conversation_id=cid, message="Only the limit, please", edit=True, attachments=[docx["id"]])
    msgs = running.http.get(f"/api/conversations/{cid}", headers=running.h()).json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[2]["content"] == "Only the limit, please" and len(msgs[2]["attachments"]) == 1
    # deleting the conversation deletes its documents
    assert running.http.get(f"/api/documents/{pdf['id']}", headers=running.h()).status_code == 200
    running.http.delete(f"/api/conversations/{cid}", headers=running.h())
    assert running.http.get(f"/api/documents/{pdf['id']}", headers=running.h()).status_code == 404
    r = running.http.post("/api/chat", headers=running.h(), json={"model": MODEL, "message": "x",
                                                                 "attachments": [pdf["id"]]})
    assert r.status_code == 404 and "attach it again" in r.json()["error"]["message"]


def test_large_document_is_searched_and_the_notice_is_stored(running: Running) -> None:
    pages = [f"Routine paragraph {i} about ordinary operations of the quarter. " * 8 for i in range(80)]
    pages[57] = "The zeppelin maintenance contract was awarded to Nordwind."
    r = _upload(running, "handbook.pdf", make_pdf(pages))
    d = r.json()
    assert d["fits"] is False and d["document"]["tokens"] > d["budget"]
    ev = running.chat(message="Who got the zeppelin contract?", attachments=[d["document"]["id"]])
    att = ev[0]["user_message"]["attachments"][0]
    assert att["mode"] == "passages" and att["used_tokens"] <= d["budget"] and "closest to your question" in att["notice"]
    sent = running.backend.last_messages[-1]["content"]
    assert "Nordwind" in sent and docs.estimate_tokens(sent) < 2 * d["budget"]
    running.backend.context = 1200  # a small model: the budget shrinks with it
    r = _upload(running, "again.pdf", make_pdf(pages))
    assert r.json()["budget"] == (1200 - 1024) // 2


# ---- the document budget and the stock of encryption masks -------------------------------------------------------
_STOCK = {"stock_slots": 2603, "target_slots": 2475, "capacity_slots": 2603, "admission": "entitled",
          "chunk_slots": 8, "slots_per_s": 18.0, "wait_s": 120.0, "prompt_tokens_max": 2587, "waiting": None}
_PAGES = [f"Routine paragraph {i} about ordinary operations of the quarter. " * 8 for i in range(80)]


def test_the_budget_follows_what_the_mask_stock_can_hold(running: Running) -> None:
    """The owner's case: a 2603-slot stock, 1024 tokens kept for the answer. The chat used to attach 4000 tokens of
    a document and the request was refused with the library's raw sentence; now the budget is what the stock
    admits, and the document's chip says so in plain words."""
    running.backend.mask_stock = dict(_STOCK)
    most = 2603 - 1024 - 24 - 96  # the stock, less the answer, three chunks and the room kept for the question
    info = running.http.get("/api/info", headers=running.h()).json()
    assert info["limits"]["document_tokens"] == most
    assert info["limits"]["document_limit"]["by"] == "store" and info["limits"]["document_limit"]["configured"] == 4000
    pages = list(_PAGES)
    pages[57] = "The zeppelin maintenance contract was awarded to Nordwind."
    d = _upload(running, "handbook.pdf", make_pdf(pages)).json()
    assert d["budget"] == most and d["fits"] is False and d["limit"]["by"] == "store"
    assert d["note"].startswith("A message on this server can bring about 1,459 tokens (roughly 1,100 words)")
    assert "one-time encryption mask" in d["note"] and "2,603" in d["note"] and "mask slots" not in d["note"]
    ev = running.chat(message="Who got the zeppelin contract?", attachments=[d["document"]["id"]])
    assert ev[-1]["type"] == "done"
    att = ev[0]["user_message"]["attachments"][0]
    assert att["mode"] == "passages" and att["used_tokens"] <= most
    assert "closest to your question" in att["notice"] and "one-time encryption mask" in att["notice"]
    assert "the model's context" not in att["notice"]
    sent = running.backend.last_messages[-1]["content"]
    assert "Nordwind" in sent and docs.estimate_tokens(sent) <= 2603 - 1024 - 24  # the whole prompt is admitted
    # a document that fits gets no note; overcommit leaves the answer out of the sum
    small = _upload(running, "small.txt", b"The liquidity coverage ratio was 142 percent.").json()
    assert small["fits"] is True and small["note"] is None
    running.backend.mask_stock = {**_STOCK, "admission": "overcommit"}
    assert _upload(running, "again.pdf", make_pdf(pages)).json()["budget"] == 2587 - 96
    running.backend.mask_stock = None  # no figures (the model is not loaded yet): the context's budget, as before
    r = _upload(running, "third.pdf", make_pdf(pages)).json()
    assert r["budget"] == 4000 and r["note"] is None and r["limit"]["by"] == "context"


_STREAM = {**_STOCK, "admission": "overcommit", "prompt_stream": True, "prompt_stream_rows": 256,
           "prompt_tokens_max": 32767}


def test_with_streamed_prompt_masks_the_context_is_the_document_limit(running: Running) -> None:
    """The same 2603-slot stock with ``PGW_PROMPT_STREAM=1``: the stock no longer bounds a prompt, so the budget
    follows the model's context (half of what the answer leaves), not the stock and not the 4000-token default."""
    running.backend.mask_stock = dict(_STREAM)
    most = (32768 - 1024) // 2
    lim = running.http.get("/api/info", headers=running.h()).json()["limits"]
    assert lim["document_tokens"] == most == 15872
    assert lim["document_limit"]["by"] == "context" and lim["document_limit"]["stream"] is True
    pages = list(_PAGES)
    pages[57] = "The zeppelin maintenance contract was awarded to Nordwind."
    d = _upload(running, "handbook.pdf", make_pdf(pages)).json()
    assert d["budget"] == most and d["limit"]["stream"] is True
    if d["fits"]:  # a long document that goes in whole: the upload says that reading it takes minutes
        assert d["document"]["tokens"] > 4000 and d["note"].startswith("This is a long document (about ")
        assert "several minutes" in d["note"] and "progress is shown" in d["note"]
    small = _upload(running, "small.txt", b"The liquidity coverage ratio was 142 percent.").json()
    assert small["fits"] is True and small["note"] is None
    ev = running.chat(message="Who got the zeppelin contract?", attachments=[d["document"]["id"]])
    att = ev[0]["user_message"]["attachments"][0]
    assert ev[-1]["type"] == "done" and att["used_tokens"] > 2603  # more than the whole stock holds
    assert "Nordwind" in running.backend.last_messages[-1]["content"]
    # a smaller model context bounds it; so does a budget the owner configured
    running.backend.context = 8192
    assert _upload(running, "b.pdf", make_pdf(pages)).json()["budget"] == (8192 - 1024) // 2
    running.backend.context = 32768
    running.server.doc_tokens = 3000
    r = _upload(running, "c.pdf", make_pdf(pages)).json()
    assert r["budget"] == 3000 and r["limit"]["configured"] == 3000
    running.server.doc_tokens = None
    # the first chunk's masks are not there yet: said in plain words, as without streaming
    running.backend.mask_stock = {**_STREAM, "stock_slots": 40, "slots_per_s": None}
    w = _upload(running, "d.pdf", make_pdf(pages)).json()
    assert w["budget"] == 0 and w["note"].startswith("This server cannot read a document right now")
    # without streaming nothing changes: the stock is the limit
    running.backend.mask_stock = {**_STOCK, "admission": "overcommit"}
    assert _upload(running, "e.pdf", make_pdf(pages)).json()["budget"] == 2587 - 96


def test_a_long_prompt_pass_reports_its_progress(running: Running) -> None:
    """While the model reads a long prompt the stream says how far it is: rows done of total, counts only."""
    ev = running.chat(message="/read this")
    kinds = [e["type"] for e in ev]
    prog = [e for e in ev if e["type"] == "progress"]
    assert prog and kinds.index("progress") < kinds.index("delta") and ev[-1]["type"] == "done"
    assert all(set(e) == {"type", "phase", "done", "total"} and e["phase"] == "prompt" for e in prog)
    assert all(e["total"] == 6000 and 0 <= e["done"] <= 6000 for e in prog)
    assert [e["done"] for e in prog] == sorted({e["done"] for e in prog})  # only forward, never the same twice
    last_delta = max(i for i, k in enumerate(kinds) if k == "delta")
    assert max(i for i, k in enumerate(kinds) if k == "progress") < last_delta
    # a short prompt pass (most messages) sends none
    running.backend.read_rows = 100
    assert "progress" not in [e["type"] for e in running.chat(message="/read this")]
    assert "progress" not in [e["type"] for e in running.chat(message="/slow hello")]


def test_while_the_stock_fills_the_chat_says_how_long_a_document_it_takes_right_now(running: Running) -> None:
    running.backend.mask_stock = {**_STOCK, "admission": "overcommit", "capacity_slots": 32896, "stock_slots": 300,
                                  "slots_per_s": 2.0}
    d = _upload(running, "handbook.pdf", make_pdf(_PAGES)).json()
    now = 300 + int(2.0 * 120 * 0.8) - 16 - 96
    assert d["budget"] == now == 380 and d["limit"]["by"] == "masks" and d["limit"]["most"] == 4000
    assert d["note"].startswith("Right now a message can bring about 380 tokens (roughly 300 words) of documents")
    assert "300 of 32,896 are ready." in d["note"] and "it can take about 4,000 tokens" in d["note"]
    assert "In about " in d["note"] and "minutes" in d["note"]
    ev = running.chat(message="Summarise this", attachments=[d["document"]["id"]])
    att = ev[0]["user_message"]["attachments"][0]
    assert ev[-1]["type"] == "done" and att["used_tokens"] <= now and "Right now a message can bring" in att["notice"]
    # the conversation so far takes masks too (no reuse of earlier turns here): less room for the next document
    cid = ev[0]["conversation_id"]
    r = running.http.post("/api/chat", headers=running.h(), json={
        "model": MODEL, "conversation_id": cid, "message": "And this one?", "attachments": [d["document"]["id"]]})
    assert r.status_code == 503 and r.json()["error"]["code"] == "masks_preparing"
    running.backend.reuse = True  # earlier turns are reused: they take no masks again
    ev = running.chat(conversation_id=cid, message="And this one?", attachments=[d["document"]["id"]])
    assert ev[-1]["type"] == "done"


def test_no_masks_yet_refuses_a_document_before_anything_is_stored_or_sent(running: Running) -> None:
    running.backend.mask_stock = {**_STOCK, "admission": "overcommit", "capacity_slots": 32896, "stock_slots": 40,
                                  "slots_per_s": None}
    d = _upload(running, "handbook.pdf", make_pdf(_PAGES))
    assert d.status_code == 201  # the document is read and kept
    note = d.json()["note"]
    assert d.json()["budget"] == 0 and note.startswith("This server cannot read a document right now: the one-time "
                                                         "encryption masks")
    assert "The document is saved; send your message then." in note
    ev = running.chat(message="first")  # a message without a document is not held back by this
    cid = ev[0]["conversation_id"]
    before = running.http.get(f"/api/conversations/{cid}", headers=running.h()).json()["messages"]
    sent = len(running.backend.requests)
    for body in ({"message": "What does it say?"}, {"message": "What does it say?", "edit": True}):
        r = running.http.post("/api/chat", headers=running.h(), json={
            "model": MODEL, "conversation_id": cid, "attachments": [d.json()["document"]["id"]], **body})
        assert r.status_code == 503 and r.json()["error"]["code"] == "masks_preparing"
        assert "cannot read a document right now" in r.json()["error"]["message"]
    after = running.http.get(f"/api/conversations/{cid}", headers=running.h()).json()["messages"]
    assert after == before and len(running.backend.requests) == sent  # nothing stored, dropped or sent


def test_a_request_waiting_for_masks_says_so_with_the_counts(running: Running) -> None:
    running.backend.mask_stock = {**_STOCK, "admission": "overcommit", "capacity_slots": 32896, "stock_slots": 1200,
                                  "waiting": {"needed": 5557, "available": 1200, "since": 1.0}}
    ev = running.chat(message="/slow hello")
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "start" and "waiting" in kinds and kinds.index("waiting") < kinds.index("delta")
    w = next(e for e in ev if e["type"] == "waiting")
    assert w == {"type": "waiting", "for": "masks", "have": 1200, "need": 5557}
    assert ev[-1]["type"] == "done"
    running.backend.mask_stock = dict(_STOCK)  # nothing waits: no such event
    assert "waiting" not in [e["type"] for e in running.chat(message="/slow hello")]
    st = running.http.get(f"/api/status?model={MODEL}", headers=running.h()).json()
    assert "mask_stock" not in st or st["mask_stock"] is None  # the fake backend's status carries none


def test_upload_limits_and_refusals(running: Running, tmp_path: Path) -> None:
    for name, data, status, code in (
            ("tool.exe", b"MZ\x90", 415, "unsupported_type"), ("empty.txt", b"", 422, "no_text"),
            ("fake.pdf", b"not a pdf", 422, "not_pdf"), ("img.txt", b"\x00\x01\x02", 422, "not_text")):
        r = _upload(running, name, data)
        assert (r.status_code, r.json()["error"]["code"]) == (status, code), name
    # too large: refused from the header, before a byte of the body is read
    import socket

    with socket.create_connection(("127.0.0.1", running.server.port), timeout=10) as sock:
        sock.sendall((f"POST /api/documents?model={MODEL} HTTP/1.1\r\nHost: 127.0.0.1:{running.server.port}\r\n"
                      f"Origin: {running.origin}\r\nAuthorization: Bearer {running.server.token}\r\n"
                      "Content-Type: application/octet-stream\r\nX-PGW-Filename: big.txt\r\n"
                      f"Content-Length: {docs.MAX_UPLOAD_BYTES + 1}\r\n\r\n").encode())
        answer = b""
        while chunk := sock.recv(65536):  # the server closes after refusing
            answer += chunk
        answer = answer.decode()
    assert answer.startswith("HTTP/1.1 413") and "20 MB" in answer
    # the guards of every other call apply: token, Origin, content type, a name
    ok = make_pdf(["x"])
    assert _upload(running, "a.pdf", ok, Authorization="Bearer wrong").status_code == 401
    assert _upload(running, "a.pdf", ok, Origin="https://evil.example").status_code == 403
    assert _upload(running, "a.pdf", ok, **{"Content-Type": "multipart/form-data"}).status_code == 415
    assert _upload(running, "", ok).status_code == 400
    assert running.server.documents.count() == 0
    # at most 8 documents on one message, and only ids of this store
    r = running.http.post("/api/chat", headers=running.h(), json={
        "model": MODEL, "message": "x", "attachments": ["d_" + f"{i:024x}" for i in range(9)]})
    assert r.status_code == 400
    r = running.http.post("/api/chat", headers=running.h(), json={"model": MODEL, "message": "x",
                                                                 "attachments": ["../../etc/passwd"]})
    assert r.status_code == 400 and running.backend.requests == []


def test_delete_all_clears_documents_too(running: Running) -> None:
    d = _upload(running, "a.txt", b"some words").json()["document"]
    running.chat(message="hi", attachments=[d["id"]])
    _upload(running, "b.txt", b"never sent")
    assert running.server.documents.count() == 2
    r = running.http.delete("/api/conversations", headers=running.h())
    assert r.json() == {"deleted": 1, "documents": 2} and running.server.documents.count() == 0


def test_conversations_search_rename_and_instructions(running: Running) -> None:
    a = running.chat(message="Tell me about zeppelins")[0]["conversation_id"]
    b = running.chat(message="Something else entirely")[0]["conversation_id"]
    got = running.http.get("/api/conversations?q=ZEPPELIN", headers=running.h()).json()["conversations"]
    assert [c["id"] for c in got] == [a] and got[0]["match"] == "title"
    got = running.http.get("/api/conversations?q=masked", headers=running.h()).json()["conversations"]
    assert {c["id"] for c in got} == {a, b} and got[0]["match"] == "message" and "masked" in got[0]["snippet"]
    assert running.http.get("/api/conversations?q=nothinglikethis", headers=running.h()).json()["conversations"] == []
    r = running.http.post(f"/api/conversations/{a}", headers=running.h(), json={"title": "  Airships  "})
    assert r.json()["title"] == "Airships"
    r = running.http.post(f"/api/conversations/{a}", headers=running.h(), json={"instructions": "Be brief."})
    assert r.json() == {"id": a, "title": "Airships", "instructions": "Be brief."}
    running.chat(conversation_id=a, message="More")
    assert running.backend.last_messages[0] == {"role": "system", "content": "Be brief."}
    assert running.http.get(f"/api/conversations/{a}", headers=running.h()).json()["title"] == "Airships"
    for bad in ({"title": ""}, {"title": 5}, {"instructions": "x" * 8001}):
        assert running.http.post(f"/api/conversations/{a}", headers=running.h(), json=bad).status_code == 400
    assert running.http.post("/api/conversations/c_" + "0" * 24, headers=running.h(),
                             json={"title": "x"}).status_code == 404
    # edit: the last message is replaced, not appended; the first message's title follows unless it was renamed
    ev = running.chat(conversation_id=b, message="A better question", edit=True)
    msgs = running.http.get(f"/api/conversations/{b}", headers=running.h()).json()
    assert [m["content"] for m in msgs["messages"] if m["role"] == "user"] == ["A better question"]
    assert msgs["title"] == "A better question" and ev[0]["title"] == "A better question"
    assert parse_sse("data: {}\n\n") == [{}]

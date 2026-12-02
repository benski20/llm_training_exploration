"""Small PDF and DOCX files made in memory for the chat's document tests (no extra dependency, nothing on disk)."""

from __future__ import annotations

import io
import zipfile
import zlib

__all__ = ["make_docx", "make_pdf"]


def _pdf_string(text: str) -> bytes:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin-1", "replace")


def make_pdf(pages: list[str], *, compress: bool = False, raw_streams: list[bytes] | None = None) -> bytes:
    """A PDF with one page per entry of ``pages`` (each line of an entry is a line of text, Helvetica).
    ``raw_streams``: content streams used as they are (already Flate-compressed) instead of ``pages``."""
    objs: list[bytes] = []
    n = len(raw_streams) if raw_streams is not None else len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    for i in range(n):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>".encode())
        if raw_streams is not None:
            body, flt = raw_streams[i], b" /Filter /FlateDecode"
        else:
            lines = pages[i].split("\n")
            ops = [b"BT /F1 11 Tf 72 720 Td 14 TL"]
            for line in lines:
                ops.append(b"(" + _pdf_string(line) + b") Tj T*")
            ops.append(b"ET")
            body, flt = b"\n".join(ops), b""
            if compress:
                body, flt = zlib.compress(body), b" /Filter /FlateDecode"
        objs.append(b"<< /Length " + str(len(body)).encode() + flt + b" >>\nstream\n" + body + b"\nendstream")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + o + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_TYPES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/>'
          '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.'
          'wordprocessingml.document.main+xml"/></Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
         'officeDocument" Target="word/document.xml"/></Relationships>')


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_docx(paragraphs: list[str], *, table: list[list[str]] | None = None, document_xml: bytes | None = None,
              extra_members: int = 0) -> bytes:
    """A DOCX with the given paragraphs (and an optional table). ``document_xml``: use these bytes as
    ``word/document.xml`` instead (hostile inputs); ``extra_members``: that many more (empty) zip entries."""
    if document_xml is None:
        body = "".join(f'<w:p><w:r><w:t xml:space="preserve">{_esc(p)}</w:t></w:r></w:p>' for p in paragraphs)
        if table:
            rows = "".join("<w:tr>" + "".join(f"<w:tc><w:p><w:r><w:t>{_esc(c)}</w:t></w:r></w:p></w:tc>" for c in r)
                           + "</w:tr>" for r in table)
            body += f"<w:tbl>{rows}</w:tbl>"
        document_xml = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="{_W}">'
                        f"<w:body>{body}</w:body></w:document>").encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _TYPES)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("word/document.xml", document_xml)
        for i in range(extra_members):
            z.writestr(f"word/media/x{i}.bin", b"")
    return out.getvalue()

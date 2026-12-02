"""The product's vocabulary, where a customer reads it: encryption and cryptography, without inflated claims.

The product is encrypted inference in its cryptographic mode: one-time masks are the encryption, the customer's
server keeps them, and every result passes a cryptographic integrity check there. These tests keep the words that
the protocol does not support out of every customer-facing source, and keep the review status (no independent
review yet) next to the places that lead with encryption.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pgw.platform import pages, papers
from pgw.platform.ui import PRODUCT_ONE_LINE, PRODUCT_THREE_LINES, REVIEW_STATUS

PGW_ROOT = Path(__file__).resolve().parents[2]

#: What a customer reads: the platform's pages, papers and drawings, the chat's interface (its sources and the
#: built app), the SDK documentation, the package's page and its one-line description.
SOURCES = sorted(
    [PGW_ROOT / "src/pgw/platform" / n for n in ("pages.py", "papers.py", "ui.py", "diagrams.py")]
    + [p for p in (PGW_ROOT / "chat/src").rglob("*.ts*") if ".test." not in p.name and p.name != "test-setup.ts"]
    + list((PGW_ROOT / "src/pgw/chat/static").rglob("*.js")) + [PGW_ROOT / "src/pgw/chat/static/index.html"]
    + list((PGW_ROOT / "docs/sdk").glob("*.md"))
    + [PGW_ROOT / "README.sdk.md", PGW_ROOT / "pyproject.toml"]
)

#: Claims this protocol does not support (additive one-time masks and a Freivalds check; no independent review).
FORBIDDEN = {
    "end-to-end encrypted": r"end[- ]to[- ]end[- ]encrypt",
    "fully homomorphic / FHE": r"fully[- ]homomorphic|homomorphic encryption|\bFHE\b",
    "zero knowledge": r"zero[- ]knowledge",
    "provably secure": r"provabl[ey][- ](secure|private|safe)",
    "unbreakable": r"unbreakable|uncrackable",
    "military grade": r"(military|bank)[- ]grade",
    "quantum safe": r"quantum[- ](safe|proof|secure|resistant)",
}
#: Places that name such a phrase in order to say that it is NOT claimed. ``(file, text that must surround it)``.
DISCLAIMERS = {
    ("docs/sdk/chat.md", "end-to-end encrypted"): 'We do not describe this as\n"end-to-end encrypted" or "anonymous"',
}


def _rel(p: Path) -> str:
    return p.relative_to(PGW_ROOT).as_posix()


def test_the_customer_facing_sources_exist() -> None:
    names = {_rel(p) for p in SOURCES}
    assert {"README.sdk.md", "docs/sdk/security.md", "docs/sdk/concepts.md", "src/pgw/platform/papers.py",
            "chat/src/lib/privacy.ts", "src/pgw/chat/static/index.html"} <= names
    assert any(n.startswith("src/pgw/chat/static/assets/") and n.endswith(".js") for n in names)


@pytest.mark.parametrize("name", sorted(FORBIDDEN))
def test_no_inflated_cryptographic_claim_in_customer_facing_sources(name: str) -> None:
    pattern = re.compile(FORBIDDEN[name], re.IGNORECASE)
    hits = []
    for p in SOURCES:
        text = p.read_text(encoding="utf-8")
        allowed = DISCLAIMERS.get((_rel(p), name))
        if allowed is not None:
            assert allowed in text, f"{_rel(p)}: the disclaimer changed"
            text = text.replace(allowed, "")
        hits += [(_rel(p), m.group(0)) for m in pattern.finditer(text)]
    assert not hits, hits


def test_audited_and_reviewed_are_only_ever_said_with_a_negation() -> None:
    """The protocol and the implementation have had no independent review: no sentence may say otherwise."""
    # ("audited" alone is also the mask box's word for checking a slot: only the review sense is meant here)
    claim = re.compile(r"\b((externally|independently|security|third-party) (audited|reviewed|verified)"
                       r"|(has|have) (not )?been (\w+ )?(audited|reviewed)|peer[- ]reviewed)\b", re.IGNORECASE)
    negation = re.compile(r"\b(not|no|never|nor|neither|pending|yet)\b|n't", re.IGNORECASE)
    bad = []
    for p in SOURCES:
        if p.suffix == ".js":
            continue  # the built app: its strings are checked in chat/src
        text = " ".join(p.read_text(encoding="utf-8").split())
        for m in claim.finditer(text):
            start = max(text.rfind(". ", 0, m.start()), text.rfind("* ", 0, m.start()), 0)
            end = text.find(". ", m.end())
            sentence = text[start:end if end != -1 else len(text)]
            if not negation.search(sentence):
                bad.append((_rel(p), sentence[-200:]))
    assert not bad, bad


def test_tls_is_not_presented_as_the_products_encryption() -> None:
    concepts = (PGW_ROOT / "docs/sdk/concepts.md").read_text()
    security = (PGW_ROOT / "docs/sdk/security.md").read_text()
    for text in (concepts, security):
        flat = " ".join(text.split())
        assert "transport encryption" in flat.lower() and "credentials" in flat
    body = papers.render(papers.SECURITY, prefix="/platform", signed_in=True)
    assert "Transport encryption" in body and "It is not a key of the encryption" in body
    assert "credentials, not encryption keys" in body


def test_the_vocabulary_is_defined_once_where_the_mechanism_is_explained() -> None:
    concepts = " ".join((PGW_ROOT / "docs/sdk/concepts.md").read_text().split())
    for s in ("encrypted with one-time masks", "one-time-pad encryption over a ring", "the mask is the **key**",
              "cryptographic integrity check", "Cryptographic mode"):
        assert s in concepts, s
    terms = {t for t, _ in papers.SECURITY.glossary}
    assert {"Encryption", "One-time mask", "Cryptographic integrity check", "Key"} <= terms
    body = " ".join(re.sub(r"<[^>]+>", "", papers.render(papers.SECURITY, prefix="/p", signed_in=True)).split())
    assert "one-time-pad encryption over a ring" in body
    # the information-theoretic statement keeps its conditions and its deployed caveat next to it
    assert "for truly uniform masks it is information-theoretic" in body
    assert "computational at the level of that generator" in body and "lattice assumption" in body
    security = " ".join((PGW_ROOT / "docs/sdk/security.md").read_text().split())
    assert "information-theoretic for masks that are uniform and used once" in security
    assert "computational at the level of that generator" in security
    assert "Here confidentiality is computational" in security  # the provider-assisted mask schemes


def test_the_review_status_is_within_reach_of_every_headline() -> None:
    assert "not had an independent security review" in REVIEW_STATUS
    paper = papers.render(papers.SECURITY, prefix="/platform", signed_in=False)
    notice = paper.split('class="paper-notice"', 1)[1].split("</header>", 1)[0]
    assert "No independent security review yet." in notice and "No external audit has been completed" in notice
    signup = pages.signup_page(prefix="/platform")
    assert REVIEW_STATUS in signup and "/platform/resources/security" in signup
    readme = " ".join((PGW_ROOT / "README.sdk.md").read_text().split())
    assert REVIEW_STATUS in readme
    assert readme.index(REVIEW_STATUS) < readme.index("## Install")
    for doc in ("quickstart.md", "concepts.md", "security.md"):
        text = (PGW_ROOT / "docs/sdk" / doc).read_text()
        assert "review" in text.lower() and ("security.md" in text or doc == "security.md"), doc
    assert "No external security audit of PGW has been completed yet." in (PGW_ROOT / "docs/sdk/security.md").read_text()
    chat = (PGW_ROOT / "chat/src/components/PrivacyPanel.tsx").read_text()
    assert "No external audit has been completed yet." in chat


def test_the_product_descriptions_are_the_same_on_the_sign_up_page_and_the_package_page() -> None:
    signup = pages.signup_page(prefix="/platform")
    readme = " ".join((PGW_ROOT / "README.sdk.md").read_text().split())
    assert len(PRODUCT_THREE_LINES) == 3
    for line in (PRODUCT_ONE_LINE, *PRODUCT_THREE_LINES):
        assert line in signup and line in readme, line
    words = " ".join((PRODUCT_ONE_LINE, *PRODUCT_THREE_LINES)).lower()
    for w in ("encrypted", "encrypts", "cryptographic", "keys", "one-time", "metadata"):
        assert w in words, w
    assert readme.index(PRODUCT_ONE_LINE) < readme.index(PRODUCT_THREE_LINES[0]) < readme.index("## Install")

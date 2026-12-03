"""The platform's papers and diagrams: served, traceable to the repository's documents, and carefully worded."""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pgw.platform import PlatformSettings, diagrams, mount_platform, papers
from pgw.platform.app import SECURITY_HEADERS
from pgw.platform.fixtures import FixtureAccounts

PGW_ROOT = Path(__file__).resolve().parents[2]
CSS = (PGW_ROOT / "src/pgw/platform/static/platform.css").read_text()
PAGES = ["/platform/", "/platform/quickstart", "/platform/quickstart?path=need", "/platform/keys",
         "/platform/keys/new", "/platform/models", "/platform/usage", "/platform/requests", "/platform/settings",
         "/platform/chat", "/platform/resources", *(f"/platform/resources/{p.slug}" for p in papers.PAPERS)]
#: Origins a page may link to (never load from): the AWS console, for the launch button.
ALLOWED_LINK_ORIGINS = ("https://console.aws.amazon.com/",)


def make(region: str | None = None, **settings: object) -> TestClient:
    import dataclasses

    accounts = FixtureAccounts()
    if region:
        accounts._org = dataclasses.replace(accounts._org, region=region)
    app = FastAPI()
    mount_platform(app, accounts, PlatformSettings(**settings))  # type: ignore[arg-type]
    return TestClient(app, base_url="https://pgw.test")


@pytest.fixture
def client() -> TestClient:
    c = make()
    assert c.post("/platform/login", data={"token": "demo"}, follow_redirects=False).status_code == 303
    return c


def _text(markup: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", " ", markup))


def _body(paper: papers.Paper) -> str:
    return papers.render(paper, prefix="/platform", signed_in=True)


# ---- routes ----------------------------------------------------------------------------------------------
def test_resources_index_lists_the_papers_and_needs_a_session(client: TestClient) -> None:
    assert make().get("/platform/resources", follow_redirects=False).status_code == 303
    page = client.get("/platform/resources").text
    assert 'class="shell"' in page and 'aria-current="page" title="Resources"' in page
    for p in papers.PAPERS:
        assert f'href="/platform/resources/{p.slug}"' in page and p.title in page and p.date in page
    assert page.count('<figure class="dgm') == 5


def test_papers_are_public_static_pages_with_the_security_headers() -> None:
    c = make()  # no session
    for p in papers.PAPERS:
        r = c.get(f"/platform/resources/{p.slug}")
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store", p.slug
        for k, v in SECURITY_HEADERS.items():
            assert r.headers[k] == v
        assert "set-cookie" not in r.headers
        assert f"<title>{p.title} · PGW</title>" in r.text
        assert 'name="csrf"' not in r.text and "Northwind" not in r.text  # nothing of a customer's, no form
        assert 'href="/platform/login"' in r.text
    assert c.get("/platform/resources/nope").status_code == 404
    assert c.get("/platform/resources/security/x").status_code == 404


def test_papers_are_linked_from_the_overview_the_quickstart_and_the_sign_in(client: TestClient) -> None:
    overview = client.get("/platform/").text
    details = client.get("/platform/quickstart").text.split('id="qs-details"', 1)[1]
    for p in papers.PAPERS:
        assert f'href="/platform/resources/{p.slug}"' in overview
        assert f'href="/platform/resources/{p.slug}"' in details
    top = client.get("/platform/quickstart").text.split('id="qs-details"', 1)[0]
    assert "/resources/" not in top.split('class="content"', 1)[1]  # the two steps gained no text
    assert 'href="/platform/resources/security"' in make().get("/platform/login").text


def test_a_new_organisation_sees_one_next_action() -> None:
    from pgw.platform import pages
    from pgw.platform.client import Org, Principal

    ctx = pages.Ctx(prefix="/platform", principal=Principal(org_id="o", role="admin", name=None, email=None),
                    org=Org("o", "Newco", created_at=0.0), csrf="c", now=1_800_000_000.0)
    page = pages.overview(ctx, rng="30d", usage=[], prev=[], keys=[], recent=None, models=[])
    assert page.count("btn-primary") == 1 and 'href="/platform/quickstart"' in page
    assert "Start with one command" in page and "stats-grid" not in page and "bars-svg" not in page


# ---- structure of a paper --------------------------------------------------------------------------------
@pytest.mark.parametrize("paper", papers.PAPERS, ids=lambda p: p.slug)
def test_paper_structure(paper: papers.Paper) -> None:
    body = _body(paper)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", paper.date) and re.fullmatch(r"\d+\.\d+", paper.version)
    assert paper.title in body and paper.date in body and f"<dd>{paper.version}</dd>" in body
    assert len(paper.summary) > 200 and html_lib.escape(paper.summary, quote=True) in body
    assert 'class="paper-notice"' in body
    # a table of contents whose entries are the numbered sections, in order, ending with the glossary and the box
    toc = re.findall(r'<li><a href="#([a-z-]+)"><span class="toc-n">(\d+)</span>', body)
    ids = re.findall(r'<section class="paper-section" id="([a-z-]+)"', body)
    assert [t[0] for t in toc] == ids and [int(t[1]) for t in toc] == list(range(1, len(ids) + 1))
    assert len(ids) == len(set(ids)) >= 8 and ids[-2:] == ["glossary", "not-claimed"]
    assert len(paper.glossary) >= 5 and body.count("<dt>") >= len(paper.glossary)
    assert "This paper does not claim" in body and len(paper.not_claimed) >= 4
    assert "data-print" in body and "<script>" not in body and "style=" not in body
    for src in paper.sources:  # every named source is a file of the repository
        assert (PGW_ROOT / src.split(" (")[0]).is_file(), src
    # the printed footer carries the paper's own version and date
    footer = f'content: "PGW · {paper.title} · version {paper.version} · {paper.date}";'
    assert footer in CSS and f"@page paper-{paper.slug}" in CSS and f".paper-{paper.slug} {{\n    page: paper-{paper.slug};" in CSS
    assert "counter(page)" in CSS and "counter(pages)" in CSS


def test_section_references_point_at_the_right_sections() -> None:
    body = _body(papers.SECURITY)
    order = re.findall(r'<section class="paper-section" id="([a-z-]+)"', body)
    assert order.index("endpoint") + 1 == 8 and order.index("software") + 1 == 9  # "section 8", "Section 9" in the text
    assert "(section 8)" in body and "Section 9 says" in body


# ---- wording ---------------------------------------------------------------------------------------------
FORBIDDEN = ("provably secure", "zero knowledge", "zero-knowledge", "end-to-end encrypted", "end to end encrypted",
             "military grade", "military-grade", "unbreakable", "bank-grade", "bank grade", "soc 2", "soc2",
             "iso 27001", "iso/iec", "fedramp", "hipaa", "pci dss", "pci-dss", "gdpr compliant", "certified",
             "guarantee", "state of the art", "state-of-the-art", "best-in-class", "world-class", "blazing",
             "seamless", "revolutionary", "!")


def test_no_forbidden_claims_anywhere_on_the_platform(client: TestClient) -> None:
    for path in PAGES:
        text = _text(client.get(path).text.split("<body", 1)[1]).lower()
        for phrase in FORBIDDEN:
            assert phrase not in text, (path, phrase)
    for name in diagrams.__all__:
        text = _text(getattr(diagrams, name)()).lower()
        for phrase in FORBIDDEN:
            assert phrase not in text, (name, phrase)


def test_security_paper_says_what_has_not_been_reviewed_and_what_is_not_defended() -> None:
    body = _text(_body(papers.SECURITY))
    head = body.split("Parties and trust", 2)[1]  # after the contents entry: the top of the sheet
    assert "No independent security review yet." in body.split("1 Parties and trust")[0] or "No independent" in head
    for s in ("No external audit has been completed", "No external security audit of PGW has been completed",
              "pending external review", "A compromised machine on your side", "Traffic analysis of length and timing",
              "The client is proprietary software", "no release has been signed", "Builds are not reproducible",
              "its length in tokens and its timing", "at most 2 -20", "design property",
              "that last hop is not encrypted", "has not been tested yet"):
        assert s in " ".join(body.split()), s
    # still true in the documents the paper quotes
    security_md = (PGW_ROOT / "docs/sdk/security.md").read_text()
    assert "No external security audit of PGW has been completed yet" in security_md
    assert "no release has been signed with a real release key" in security_md
    endpoint_md = " ".join((PGW_ROOT / "docs/sdk/managed-endpoint.md").read_text().split())
    for s in ("releases are not signed", "proprietary licence", "That last hop is not encrypted",
              "launched in a real AWS account three times", "**not been tested yet**", "prefer private",
              "limits on wrong tokens, request rate", "270 GiB", "every 30 seconds",
              "$1.50", "$1.43", "$1.69", "$1.61", "$2.12", "120 seconds", "8 MiB"):
        assert s in endpoint_md, s


def test_deployment_paper_describes_access_as_the_document_does() -> None:
    body = " ".join(_text(_body(papers.DEPLOYMENT)).split())
    for s in ("Access=public", "cloudfront.net", "InternetFacing=yes", "AllowedCidr", "Private (the default)",
              "That last hop is not encrypted", "$1.50", "$2.12", "us-east-2 on 2026-12-01", "270 GiB",
              "every 30 seconds", "120 seconds", "8 MiB", "has not been tested yet", "prefer private"):
        assert s in body, s
    quickstart_md = (PGW_ROOT / "docs/sdk/quickstart.md").read_text()
    assert "glibc 2.34 or newer" in quickstart_md and "3.11, 3.12 or 3.13" in quickstart_md


# ---- numbers ---------------------------------------------------------------------------------------------
def test_every_figure_of_the_performance_paper_is_in_its_source_file() -> None:
    assert len(papers.FIGURES) >= 40
    texts: dict[str, str] = {}
    for value, source in papers.FIGURES:
        text = texts.setdefault(source, (PGW_ROOT / source).read_text())
        assert re.search(r"(?<![\d.])" + re.escape(value) + r"(?![\d])", text), f"{value!r} is not in {source}"
    assert {s for _v, s in papers.FIGURES} >= {"STATUS.md", "benchmarks/results/aws/20261201-32b/README.md",
                                              "benchmarks/results/aws/20261201-useast2-7b/README.md"}


def test_performance_paper_has_no_number_outside_a_traced_figure() -> None:
    body = _body(papers.PERFORMANCE)
    sheet = body.split('<div class="paper-body">', 1)[1]
    assert sheet.count('<span class="fig">') >= 40
    rest = re.sub(r'<span class="fig">[^<]*</span>', " ", sheet)
    rest = re.sub(r'<span class="(sec-n|toc-n)">\d+</span>', " ", rest)  # section numbers
    rest = _text(rest).replace(f"version {papers.PERFORMANCE.version}", " ").replace(papers.PERFORMANCE.date, " ")
    rest = re.sub(r"\b(7B|14B|32B|L40S|us-east-2|Qwen2\.5|20261201-32b|20261201-useast2-7b|2026-12-01 sections|section of 2026-12-01)", " ", rest)
    assert not re.findall(r"\d[\d.,]*", rest), re.findall(r"\S*\d[\d.,]*\S*", rest)
    # the headline rates, with their conditions, as STATUS.md records them
    text = " ".join(_text(sheet).split())
    for s in ("25.7 to 26.1", "14.6", "7.67", "speculation off", "one stream", "One NVIDIA L40S", "32 -vCPU",
              "AWS us-east-2", "2026-12-01", "The target of 10 was not reached", "Estimates."):
        assert s in text, s


# ---- diagrams --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", diagrams.__all__)
def test_diagrams_are_inline_accessible_and_policy_clean(name: str) -> None:
    svg = getattr(diagrams, name)()
    assert svg.count("<svg") == 2 and 'class="dgm-wide"' in svg and 'class="dgm-tall"' in svg  # wide and narrow
    assert svg.count('role="img"') == 2 and svg.count("<title") == 2 and svg.count("<desc") == 2
    for label in re.findall(r'aria-labelledby="([^"]+)"', svg):
        for i in label.split():
            assert svg.count(f'id="{i}"') == 1, i
    assert "<figcaption>" in svg and len(_text(svg.split("<figcaption>")[1])) > 60
    for bad in ("style=", "<style", "<script", "href=", "<image", "url(", "fill=", "stroke=", "http"):
        assert bad not in svg, bad  # colour by class only; nothing external
    for cls in set(re.findall(r'class="(dgm-[a-z-]+)"', svg)):
        assert f".{cls}" in CSS or cls in ("dgm-wide", "dgm-tall"), cls


def test_flow_diagram_states_the_four_stages() -> None:
    text = " ".join(_text(diagrams.request_flow()).split())
    for s in ("Your application", "Your server", "encrypts the data", "Our GPUs", "compute on encrypted data",
              "verifies", "decrypts", "encrypted result", "encrypted data", "Your network", "PGW service"):
        assert s in text or s.replace(" on encrypted data", " on") in text, s


# ---- no external requests --------------------------------------------------------------------------------
def test_pages_reference_no_origin_but_their_own(client: TestClient) -> None:
    launch = make("us-east-2", service_zone_id="use2-az2", package_version="0.1.0",
                  customer_template_url="https://pgw-templates.s3.us-east-2.amazonaws.com/pgw-customer.yaml")
    assert launch.post("/platform/login", data={"token": "demo"}, follow_redirects=False).status_code == 303
    seen_aws = False
    for c in (client, launch):
        for path in PAGES:
            page = c.get(path).text
            # nothing is loaded from anywhere but this origin
            for tag, attr in re.findall(r'<(script|link|img|iframe|source|video|audio|embed|object|use|image)\b[^>]*?'
                                        r'\b(?:src|href|data|xlink:href)="([^"]*)"', page):
                assert attr.startswith("/platform/"), (path, tag, attr)
            assert "@import" not in page and "url(" not in page and "srcset" not in page
            for action in re.findall(r'<form\b[^>]*\baction="([^"]*)"', page):
                assert action.startswith("/platform/"), (path, action)
            # links leave the platform only for the documented AWS console address, and on the Chat page for the
            # chat of the organisation's own endpoints (the addresses those endpoints registered)
            own = {ep.chat_url for ep in FixtureAccounts().sample_endpoints} if path == "/platform/chat" else set()
            for href in re.findall(r'<a\b[^>]*\bhref="([^"]*)"', page):
                if href.startswith(("/platform/", "#")) or href in own:
                    continue
                assert href.startswith(ALLOWED_LINK_ORIGINS), (path, href)
                seen_aws = True
    assert seen_aws
    assert SECURITY_HEADERS["Content-Security-Policy"].startswith(
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; "
        "connect-src 'self'")

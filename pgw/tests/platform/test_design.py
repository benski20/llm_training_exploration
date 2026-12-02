"""The platform's visual system: token contrast (WCAG AA), self-contained assets, light by default."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src/pgw"
CSS = (ROOT / "platform/static/platform.css").read_text()


def _block(selector: str) -> dict[str, str]:
    """The custom properties of the first rule whose selector list is exactly ``selector``."""
    m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert m, selector
    return dict(re.findall(r"(--[a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\s*;", m.group(1)))


LIGHT = _block(':root,\n:root:not([data-theme="dark"])')
DARK = _block(':root[data-theme="dark"]')


def _lum(colour: str) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


SURFACES = ("--bg", "--bg-subtle", "--surface", "--surface-raised", "--surface-hover", "--surface-active")
#: (foreground, backgrounds, minimum ratio): text 4.5:1; outlines of controls and focus rings 3:1 (WCAG 1.4.3, 1.4.11)
PAIRS: list[tuple[str, tuple[str, ...], float]] = [
    ("--fg", SURFACES, 4.5), ("--fg-muted", SURFACES, 4.5), ("--fg-subtle", SURFACES, 4.5),
    ("--accent-fg", SURFACES, 4.5), ("--accent-fg", ("--accent-soft",), 4.5),
    ("--ok", SURFACES, 4.5), ("--warn", SURFACES, 4.5), ("--bad", SURFACES, 4.5),
    ("--ok", ("--ok-soft",), 4.5), ("--warn", ("--warn-soft",), 4.5), ("--bad", ("--bad-soft",), 4.5),
    ("--fg", ("--warn-soft", "--bad-soft", "--accent-soft"), 4.5),
    ("--fg-on-accent", ("--accent-solid", "--accent-hover"), 4.5),
    ("--bg", ("--bad",), 4.5),  # the danger button's label
    ("--line-control", ("--bg", "--surface", "--bg-subtle"), 3.0),
    ("--focus", ("--bg", "--surface", "--bg-subtle"), 3.0),
    ("--chart-1", ("--surface",), 3.0),
]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_token_pairs_meet_wcag_aa(theme: str) -> None:
    tokens = LIGHT if theme == "light" else DARK
    bad = []
    for fg, backgrounds, minimum in PAIRS:
        for bg in backgrounds:
            ratio = contrast(tokens[fg], tokens[bg])
            if ratio < minimum:
                bad.append(f"{theme}: {fg} on {bg} = {ratio:.2f} < {minimum}")
    assert not bad, bad


def test_both_themes_define_the_same_colour_tokens() -> None:
    assert set(DARK) == {k for k in LIGHT if k in DARK} and len(DARK) >= 28
    assert set(LIGHT) >= set(DARK)
    assert LIGHT["--bg"].lower() == "#ffffff" and LIGHT["--surface"].lower() == "#ffffff"  # plain white


def test_light_is_the_default_and_dark_only_by_choice() -> None:
    from pgw.platform.ui import document

    assert '<html lang="en" data-theme="light">' in document(title="t", body="", prefix="/platform")
    # no rule of the platform turns dark on from the device setting alone
    assert "prefers-color-scheme" not in CSS
    theme_js = (ROOT / "platform/static/theme.js").read_text()
    assert 'dark ? "dark" : "light"' in theme_js and '"system"' in theme_js


def test_stylesheet_is_self_contained_and_respects_the_policy() -> None:
    assert "@import" not in CSS and "http://" not in CSS and "https://" not in CSS
    urls = re.findall(r"url\(([^)]+)\)", CSS)
    assert urls
    for u in urls:
        u = u.strip("\"'")
        assert u.startswith("./fonts/") and (ROOT / "design" / u[2:]).is_file(), u
    for lic in ("LICENSE-SourceSerif4.txt", "LICENSE-IBMPlexSans.txt", "LICENSE-IBMPlexMono.txt"):
        assert (ROOT / "design/fonts" / lic).is_file()
    assert not re.search(r"box-shadow:[^;]*\d+px \d+px \d+px", CSS)  # no soft shadows
    for bad in ("backdrop-filter", "blur("):
        assert bad not in CSS


def test_fonts_and_licences_are_served() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from pgw.platform import PlatformSettings, mount_platform
    from pgw.platform.fixtures import FixtureAccounts

    app = FastAPI()
    mount_platform(app, FixtureAccounts(), PlatformSettings())
    c = TestClient(app, base_url="https://pgw.test")
    for u in set(re.findall(r'url\("\./(fonts/[^"]+)"\)', CSS)):
        r = c.get(f"/platform/assets/{u}")
        assert r.status_code == 200 and r.headers["content-type"] == "font/woff2", u
    r = c.get("/platform/assets/fonts/LICENSE-SourceSerif4.txt")
    assert r.status_code == 200 and "SIL OPEN FONT LICENSE" in r.text.upper()

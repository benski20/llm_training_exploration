# HTML/SVG templates: long markup lines are intended.
# ruff: noqa: E501
"""Inline SVG diagrams of the developer platform (static, no customer data).

Five drawings, each in a wide form and a tall form for narrow screens (CSS shows one):

* :func:`request_flow`: how one request travels (application, the customer's server, our GPUs and back);
* :func:`visibility`: what stays with the customer and what the provider sees;
* :func:`two_ways`: the two ways to start (a server the customer has, or one the customer starts);
* :func:`launch_flow`: the launch of a server in the customer's AWS account (key, AWS form, Outputs);
* :func:`public_path`: the three hops of a public endpoint and how each one is protected.

Rules: geometry in attributes only and colour by class (the content security policy allows no ``style``
attribute; ``static/platform.css`` section 7 has the classes, for both themes); no external asset; every drawing has
a ``<title>`` and ``<desc>`` for screen readers and a visible caption that says the same in words. The statements
are those of ``docs/sdk/concepts.md`` and ``docs/sdk/managed-endpoint.md``.
"""

from __future__ import annotations

from pgw.platform.ui import e

__all__ = ["launch_flow", "public_path", "request_flow", "two_ways", "visibility"]

_LOCK = '<rect x="3" y="7" width="10" height="7" rx="1.5"/><path d="M5.2 7V5a2.8 2.8 0 0 1 5.6 0v2"/>'
_EYE = '<path d="M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8s-2.4 4.5-6.5 4.5S1.5 8 1.5 8z"/><circle cx="8" cy="8" r="1.9"/>'


def _text(x: float, y: float, s: str, cls: str = "dgm-s", anchor: str = "start") -> str:
    a = "" if anchor == "start" else f' text-anchor="{anchor}"'
    return f'<text x="{x:g}" y="{y:g}" class="{cls}"{a}>{e(s)}</text>'


def _box(x: float, y: float, w: float, h: float, cls: str = "dgm-box", rx: float = 4) -> str:
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" class="{cls}"/>'


def _arrow(x1: float, y1: float, x2: float, y2: float, *, soft: bool = False) -> str:
    """A straight, axis-aligned arrow from (x1, y1) to (x2, y2)."""
    line, head = ("dgm-line-soft", "dgm-head-soft") if soft else ("dgm-line", "dgm-head")
    s = 4.5
    if y1 == y2:  # horizontal
        d = 1 if x2 > x1 else -1
        pts = f"{x2:g},{y2:g} {x2 - d * 8:g},{y2 - s:g} {x2 - d * 8:g},{y2 + s:g}"
        end = f"{x2 - d * 7:g},{y2:g}"
    else:  # vertical
        d = 1 if y2 > y1 else -1
        pts = f"{x2:g},{y2:g} {x2 - s:g},{y2 - d * 8:g} {x2 + s:g},{y2 - d * 8:g}"
        end = f"{x2:g},{y2 - d * 7:g}"
    return f'<path d="M{x1:g},{y1:g} L{end}" class="{line}"/><polygon points="{pts}" class="{head}"/>'


def _step(x: float, y: float, n: int) -> str:
    return (f'<circle cx="{x:g}" cy="{y:g}" r="8.5" class="dgm-head"/>'
            + _text(x, y + 4, str(n), "dgm-n", "middle"))


def _icon(x: float, y: float, body: str) -> str:
    return f'<g transform="translate({x:g} {y:g})" class="dgm-icon">{body}</g>'


def _svg(cls: str, uid: str, w: int, h: int, title: str, desc: str, body: str) -> str:
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="{uid}-t {uid}-d">'
            f'<title id="{uid}-t">{e(title)}</title><desc id="{uid}-d">{e(desc)}</desc>{body}</svg>')


def _figure(name: str, title: str, desc: str, wide: tuple[int, int, str], tall: tuple[int, int, str],
            caption: str) -> str:
    return (f'<figure class="dgm dgm-{name}">'
            + _svg("dgm-wide", f"dgm-{name}-w", wide[0], wide[1], title, desc, wide[2])
            + _svg("dgm-tall", f"dgm-{name}-n", tall[0], tall[1], title, desc, tall[2])
            + f'<figcaption>{caption}</figcaption></figure>')


# ---- (a) how a request flows ----------------------------------------------------------------------------
_FLOW_TITLE = "How a request flows"
_FLOW_DESC = ("Your application sends a prompt to your server, inside your network. Your server encrypts the data "
              "with one-time masks. Our GPUs compute on the encrypted data and return an encrypted result. Your "
              "server verifies the result, decrypts it and gives your application the answer.")


def request_flow() -> str:
    wide = (
        _box(4, 4, 358, 242, "dgm-zone", 6) + _text(20, 27, "Your network", "dgm-l")
        + _box(438, 4, 158, 242, "dgm-zone-plain", 6) + _text(454, 27, "PGW service", "dgm-l")
        # your application
        + _box(20, 92, 110, 76) + _text(75, 126, "Your", "dgm-t", "middle") + _text(75, 143, "application", "dgm-t", "middle")
        # your server
        + _box(186, 62, 160, 136) + _text(266, 88, "Your server", "dgm-t", "middle")
        + _text(266, 105, "PGW client library", "dgm-s", "middle")
        + '<path d="M202,118 H330" class="dgm-rule"/>'
        + _step(212, 140, 1) + _text(228, 144, "encrypts the data")
        + _step(212, 172, 3) + _text(228, 176, "verifies, decrypts")
        # our GPUs
        + _box(450, 92, 134, 76) + _text(517, 116, "Our GPUs", "dgm-t", "middle")
        + _step(470, 142, 2) + _text(486, 139, "compute on") + _text(486, 154, "encrypted data")
        # arrows
        + _arrow(130, 116, 186, 116) + _text(158, 108, "prompt", "dgm-s", "middle")
        + _arrow(186, 146, 130, 146) + _text(158, 163, "answer", "dgm-s", "middle")
        + _arrow(346, 116, 450, 116) + _text(398, 95, "encrypted", "dgm-s", "middle") + _text(398, 108, "data", "dgm-s", "middle")
        + _arrow(450, 146, 346, 146) + _text(398, 163, "encrypted", "dgm-s", "middle") + _text(398, 176, "result", "dgm-s", "middle")
    )
    tall = (
        _box(4, 4, 332, 326, "dgm-zone", 6) + _text(20, 27, "Your network", "dgm-l")
        + _box(70, 40, 200, 52) + _text(170, 71, "Your application", "dgm-t", "middle")
        + _box(50, 160, 240, 150) + _text(170, 186, "Your server", "dgm-t", "middle")
        + _text(170, 203, "PGW client library", "dgm-s", "middle")
        + '<path d="M66,218 H274" class="dgm-rule"/>'
        + _step(80, 246, 1) + _text(98, 250, "encrypts the data")
        + _step(80, 280, 3) + _text(98, 284, "verifies, then decrypts")
        + _arrow(140, 92, 140, 160) + _text(130, 130, "prompt", "dgm-s", "end")
        + _arrow(200, 160, 200, 92) + _text(210, 130, "answer")
        + _box(4, 396, 332, 120, "dgm-zone-plain", 6) + _text(20, 419, "PGW service", "dgm-l")
        + _box(60, 434, 220, 64) + _text(170, 458, "Our GPUs", "dgm-t", "middle")
        + _step(96, 478, 2) + _text(114, 482, "compute on encrypted data")
        + _arrow(140, 310, 140, 434) + _text(130, 368, "encrypted data", "dgm-s", "end")
        + _arrow(200, 434, 200, 310) + _text(210, 368, "encrypted result")
    )
    return _figure("flow", _FLOW_TITLE, _FLOW_DESC, (600, 250, wide), (340, 520, tall),
                   "Your application talks to your server, inside your network. The server encrypts the data with "
                   "one-time masks (1), our GPUs compute on encrypted data (2), and the server verifies each result "
                   "and decrypts it by removing the mask (3). Prompts and answers are in plain text only on your "
                   "side; the masks, which are the keys, stay there too.")


# ---- (b) what we can and cannot see ---------------------------------------------------------------------
_YOURS = ("Prompts and conversation history", "Answers and token probabilities", "The model's intermediate values",
          "Encryption keys (one-time masks)")
_OURS = ("Encrypted data, random to us", "Which model you use", "How many tokens, and when",
         "Timing and sizes on the network")
_VIS_TITLE = "What we can and cannot see"
_VIS_DESC = ("Readable only by you: " + "; ".join(_YOURS).lower() + ". Visible to PGW: "
             + "; ".join(_OURS).lower() + ".")


def _panel(x: float, y: float, w: float, h: float, label: str, sub: str, rows: tuple[str, ...], icon: str,
           cls: str) -> str:
    out = _box(x, y, w, h, cls, 6) + _text(x + 20, y + 28, label, "dgm-l") + _text(x + 20, y + 47, sub)
    out += f'<path d="M{x + 20:g},{y + 60:g} H{x + w - 20:g}" class="dgm-rule"/>'
    for i, row in enumerate(rows):
        ry = y + 76 + i * 34
        out += _icon(x + 20, ry, icon) + _text(x + 46, ry + 12.5, row, "dgm-t")
    return out


def visibility() -> str:
    wide = (_panel(4, 4, 288, 216, "Stays with you", "Readable only inside your process", _YOURS, _LOCK, "dgm-zone")
            + _panel(308, 4, 288, 216, "What we see", "Needed to run and bill the service", _OURS, _EYE,
                     "dgm-zone-plain"))
    tall = (_panel(4, 4, 332, 216, "Stays with you", "Readable only inside your process", _YOURS, _LOCK, "dgm-zone")
            + _panel(4, 236, 332, 216, "What we see", "Needed to run and bill the service", _OURS, _EYE,
                     "dgm-zone-plain"))
    return _figure("see", _VIS_TITLE, _VIS_DESC, (600, 224, wide), (340, 456, tall),
                   "We see that a request happened, for which model, how long it was and when. We do not see what "
                   "it says.")


# ---- (c) the two ways to start --------------------------------------------------------------------------
_WAYS_TITLE = "Two ways to start"
_WAYS_DESC = ("If you have a server: run one line on it, then use it from your code. If you need a server: start "
              "one next to this service, in your own cloud account, then use it. Both end with a first "
              "encrypted request.")


def _lane(x: float, y: float, label: str, a: tuple[str, str], b: tuple[str, str, str], wa: float, wb: float,
          gap: float) -> str:
    bx = x + wa + gap
    return (_text(x, y, label, "dgm-l")
            + _box(x, y + 12, wa, 56) + _text(x + 16, y + 36, a[0], "dgm-t") + _text(x + 16, y + 54, a[1])
            + _arrow(x + wa, y + 40, bx, y + 40)
            + _box(bx, y + 12, wb, 56) + _text(bx + 16, y + 36, b[0], "dgm-t") + _text(bx + 16, y + 54, b[1], b[2]))


def two_ways() -> str:
    have = (("Run one line on it", "pip install, then pgw setup"), ("Use it", "from pgw import OpenAI", "dgm-m"))
    need = (("Start one next to this service", "in your own cloud account"), ("Use it", "the OpenAI interface", "dgm-s"))
    wide = (
        _lane(4, 14, "I have a server", have[0], have[1], 204, 170, 36)
        + _lane(4, 116, "I need a server", need[0], need[1], 204, 170, 36)
        + '<path d="M414,54 H436 V92 H462" class="dgm-line"/><path d="M414,156 H436 V112 H462" class="dgm-line"/>'
        + '<polygon points="470,92 462,87.5 462,96.5" class="dgm-head"/>'
        + '<polygon points="470,112 462,107.5 462,116.5" class="dgm-head"/>'
        + _box(470, 72, 126, 60, "dgm-box", 30) + _text(533, 98, "First encrypted", "dgm-t", "middle")
        + _text(533, 115, "request", "dgm-t", "middle")
    )

    def stack(y: float, label: str, a: tuple[str, str], b: tuple[str, str, str]) -> str:
        return (_text(4, y, label, "dgm-l")
                + _box(4, y + 12, 332, 54) + _text(20, y + 35, a[0], "dgm-t") + _text(20, y + 53, a[1])
                + _arrow(170, y + 66, 170, y + 96)
                + _box(4, y + 96, 332, 54) + _text(20, y + 119, b[0], "dgm-t") + _text(20, y + 137, b[1], b[2]))

    tall = stack(14, "I have a server", have[0], have[1]) + stack(196, "I need a server", need[0], need[1])
    return _figure("ways", _WAYS_TITLE, _WAYS_DESC, (600, 190, wide), (340, 350, tall),
                   "Either way, the machine that runs the PGW client library, encrypts your data and keeps the "
                   "keys is yours, and it is in the same data center as our GPUs.")


# ---- (d) the launch in AWS: key, form, outputs ----------------------------------------------------------
_LAUNCH_TITLE = "Launch in AWS: three actions"
_LAUNCH_DESC = ("First, on the PGW platform, create an API key; it is shown once. Second, press Launch in AWS: in "
                "the AWS form, paste the key, tick the box and press Create stack. Third, when the stack is "
                "complete, open its Outputs tab: Connect, EndpointUrl and ChatUrl are there.")


def launch_flow() -> str:
    wide = (
        _box(4, 4, 168, 142, "dgm-zone-plain", 6) + _text(16, 26, "PGW platform", "dgm-l")
        + _box(196, 4, 400, 142, "dgm-zone", 6) + _text(208, 26, "Your AWS console", "dgm-l")
        + _box(16, 44, 144, 86) + _step(34, 64, 1) + _text(50, 68.5, "Create API key", "dgm-t")
        + _text(28, 92, "on this platform;") + _text(28, 108, "shown once")
        + _arrow(160, 87, 208, 87)
        + _box(208, 44, 150, 86) + _step(226, 64, 2) + _text(242, 68.5, "Launch in AWS", "dgm-t")
        + _text(220, 90, "paste the key,") + _text(220, 105, "tick the box,") + _text(220, 120, "press Create stack")
        + _arrow(358, 87, 436, 87) + _text(396, 79, "wait", "dgm-s", "middle")
        + _box(436, 44, 148, 86) + _step(454, 64, 3) + _text(470, 68.5, "Open Outputs", "dgm-t")
        + _text(448, 90, "Connect", "dgm-m") + _text(448, 105, "EndpointUrl", "dgm-m") + _text(448, 120, "ChatUrl", "dgm-m")
    )
    tall = (
        _box(4, 4, 332, 92, "dgm-zone-plain", 6) + _text(16, 24, "PGW platform", "dgm-l")
        + _box(16, 32, 308, 52) + _step(36, 51, 1) + _text(54, 55.5, "Create API key", "dgm-t")
        + _text(28, 74, "on this platform; shown once")
        + _box(4, 108, 332, 182, "dgm-zone", 6) + _text(16, 128, "Your AWS console", "dgm-l")
        + _arrow(170, 84, 170, 140)
        + _box(16, 140, 308, 52) + _step(36, 159, 2) + _text(54, 163.5, "Launch in AWS", "dgm-t")
        + _text(28, 182, "paste the key, tick the box, Create stack")
        + _arrow(170, 192, 170, 226) + _text(182, 213, "wait")
        + _box(16, 226, 308, 52) + _step(36, 245, 3) + _text(54, 249.5, "Open Outputs", "dgm-t")
        + _text(28, 268, "Connect · EndpointUrl · ChatUrl", "dgm-m")
    )
    return _figure("launch", _LAUNCH_TITLE, _LAUNCH_DESC, (600, 150, wide), (340, 294, tall),
                   "The stack is complete when its status in the AWS console is CREATE_COMPLETE. That took 6 "
                   "minutes in our launches.")


# ---- (e) a public endpoint: three hops ------------------------------------------------------------------
_PUBLIC_TITLE = "A public endpoint: three hops"
_PUBLIC_DESC = ("Hop 1, from your application anywhere to Amazon CloudFront in your AWS account: HTTPS, TLS 1.2 or "
                "newer, and every request carries your access token. Hop 2, from CloudFront to your server: plain "
                "HTTP inside your VPC, not encrypted in transit. Hop 3, from your server to our GPUs: data "
                "encrypted with one-time masks; we never hold the keys.")
_HOPS = ("HTTPS (TLS 1.2 or newer). Every request carries your access token.",
         "Plain HTTP inside your VPC. This hop is not encrypted in transit.",
         "Encrypted with one-time masks. We never hold the keys.")


def public_path() -> str:
    wide = (
        _text(4, 26, "Anywhere", "dgm-l")
        + _box(150, 4, 300, 136, "dgm-zone", 6) + _text(162, 26, "Your AWS account", "dgm-l")
        + _box(484, 4, 112, 136, "dgm-zone-plain", 6) + _text(496, 26, "PGW service", "dgm-l")
        + _box(4, 56, 104, 60) + _text(56, 82, "Your", "dgm-t", "middle") + _text(56, 99, "application", "dgm-t", "middle")
        + _box(162, 56, 112, 60) + _text(218, 82, "CloudFront", "dgm-t", "middle")
        + _text(218, 99, "HTTPS address", "dgm-s", "middle")
        + _box(326, 56, 112, 60) + _text(382, 82, "Your server", "dgm-t", "middle")
        + _text(382, 99, "keeps the keys", "dgm-s", "middle")
        + _box(496, 56, 88, 60) + _text(540, 91, "Our GPUs", "dgm-t", "middle")
        + _arrow(108, 86, 162, 86) + _step(132, 66, 1)
        + _arrow(274, 86, 326, 86, soft=True) + _step(298, 66, 2)
        + _arrow(438, 86, 496, 86) + _step(465, 66, 3)
        + "".join(_step(14, 168 + 26 * i, i + 1) + _text(32, 172 + 26 * i, hop) for i, hop in enumerate(_HOPS))
    )
    tall = (
        _text(4, 16, "Anywhere", "dgm-l")
        + _box(70, 24, 200, 44) + _text(170, 51, "Your application", "dgm-t", "middle")
        + _box(4, 124, 332, 196, "dgm-zone", 6) + _text(16, 144, "Your AWS account", "dgm-l")
        + _box(4, 372, 332, 84, "dgm-zone-plain", 6) + _text(16, 392, "PGW service", "dgm-l")
        + _arrow(170, 68, 170, 152) + _step(150, 98, 1)
        + _text(184, 94, "HTTPS, TLS 1.2 or newer,") + _text(184, 109, "with your access token")
        + _box(70, 152, 200, 48) + _text(170, 173, "CloudFront", "dgm-t", "middle")
        + _text(170, 190, "HTTPS address", "dgm-s", "middle")
        + _arrow(170, 200, 170, 256, soft=True) + _step(150, 228, 2)
        + _text(184, 224, "plain HTTP inside your") + _text(184, 239, "VPC: not encrypted")
        + _box(70, 256, 200, 48) + _text(170, 277, "Your server", "dgm-t", "middle")
        + _text(170, 294, "keeps the keys", "dgm-s", "middle")
        + _arrow(170, 304, 170, 400) + _step(150, 346, 3)
        + _text(184, 342, "encrypted with") + _text(184, 357, "one-time masks")
        + _box(70, 400, 200, 44) + _text(170, 427, "Our GPUs", "dgm-t", "middle")
    )
    return _figure("public", _PUBLIC_TITLE, _PUBLIC_DESC, (600, 236, wide), (340, 460, tall),
                   "A public endpoint. Hop 2 is the only one that is not encrypted in transit; your server has "
                   "no public address. Answers return the same way.")

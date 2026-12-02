"""The AWS test kit (deploy/aws/awsrun.py demo-up / demo-open / demo-status / demo-down): argument handling, the
state and access files, and the TLS front door (deploy/aws/demo_proxy.py) against local stand-ins. Nothing here
talks to AWS."""

from __future__ import annotations

import http.client
import importlib.util
import json
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

AWS = Path(__file__).resolve().parents[2] / "deploy" / "aws"


def _load(name: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, AWS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


awsrun = _load("awsrun")
proxy = _load("demo_proxy")
check = _load("demo_check")
TOKEN = "t" * 43
CHAT_TOKEN = "c" * 43


# ---- arguments ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("given", "want"), [("52.14.1.7", "52.14.1.7/32"), ("52.14.1.7/32", "52.14.1.7/32"),
                                             (" 52.14.2.0/24 ", "52.14.2.0/24")])
def test_check_cidr_accepts_one_address_or_a_small_range(given: str, want: str) -> None:
    assert awsrun.check_cidr(given) == want


@pytest.mark.parametrize("bad", ["0.0.0.0/0", "52.14.0.0/16", "10.1.2.3/32", "127.0.0.1", "2001:db8::1/128",
                                 "not-an-address", "52.14.1.7/33", "203.0.113.7/32", ""])
def test_check_cidr_refuses_wide_private_or_malformed(bad: str) -> None:
    with pytest.raises(SystemExit):
        awsrun.check_cidr(bad)


def test_demo_up_defaults_open_nothing_and_stay_within_the_quota() -> None:
    a = awsrun.build_parser().parse_args(["demo-up"])
    assert a.allow_cidr == "" and a.gpu_type == "g6e.xlarge" and a.client_type == "c8i.8xlarge"
    assert a.ttl_min == 120 and a.port == 443 and not a.no_wait and not a.hide_token
    assert awsrun.build_parser().parse_args(["demo-open", "--allow-cidr", "52.14.1.7/32"]).fn is awsrun.cmd_demo_open
    with pytest.raises(SystemExit):
        awsrun.build_parser().parse_args(["demo-open"])


def test_kit_provider_settings_and_no_client_tuning() -> None:
    env = awsrun.KIT_SERVICE_ENV
    assert env["PGW_PLATFORM_ENABLED"] == "1" and env["PGW_SERVICE_LANE_PREFETCH"] == "1"
    assert env["PGW_SERVICE_LANE_ZERO_COPY"] == "1" and env["PGW_SERVICE_LANE_READ_SPIN_US"] == "1000"
    demo_sh = (AWS / "jobs" / "demo.sh").read_text()
    code = "\n".join(ln for ln in demo_sh.splitlines() if not ln.lstrip().startswith("#"))
    for var in ("PGW_LANE_SPIN_AUTO_US", "PGW_MASK_THREADS", "PGW_PROFILE", "PGW_PIN", "PGW_SPECULATION",
                "--speculation"):
        assert var not in code, var  # the client runs with what `pgw setup` chose; speculation stays off


def test_cost_and_minutes_left() -> None:
    assert awsrun.kit_cost_per_hour(["g6e.xlarge", "c8i.8xlarge"]) == pytest.approx(3.36)
    launches = [{"role": "demo-g1", "stop_at": 1000.0 + 120 + 90 * 60, "ended": None},
                {"role": "demo-c1", "stop_at": 1000.0 + 120 + 30 * 60, "ended": 1500.0},
                {"role": "c1", "stop_at": 99999.0, "ended": None}]
    assert awsrun.kit_minutes_left(launches, ["demo-g1", "demo-c1"], 1000.0) == {"demo-g1": 90.0, "demo-c1": 0.0}
    assert awsrun.kit_minutes_left(launches, ["demo-g1"], 1e9) == {"demo-g1": 0.0}


# ---- the state file and the access file --------------------------------------------------------------------
def test_state_and_access_files_are_private_and_outside_the_repository(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(awsrun, "STATE_FILE", tmp_path / "aws" / "state-kit.json")
    monkeypatch.delenv("PGW_AWS_DEMO_FILE", raising=False)
    demo = {"port": 443, "model": "qwen2.5-7b-instruct", "allow": ["52.14.1.7/32"],
            "access": {"token": TOKEN, "cert_sha256": "ab" * 32, "public_ip": "52.14.3.9"}}
    st = {"launches": [], "roles": {}, "bundles": 0, "blobs": 0, "demo": demo}
    awsrun.save_state(st)
    assert stat.S_IMODE(awsrun.STATE_FILE.stat().st_mode) == 0o600
    assert awsrun.load_state()["demo"]["access"]["token"] == TOKEN
    path = awsrun.write_access_file(demo)
    assert path.parent == awsrun.STATE_FILE.parent and stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text()
    assert f"https://52.14.3.9/#token={TOKEN}" in text and "https://52.14.3.9/v1" in text
    assert "AB:AB:AB" in text and "52.14.1.7/32" in text and "demo-down" in text
    default = Path(awsrun.__file__).resolve().parents[2]
    real = Path.home() / ".pgw" / "aws"
    assert default not in real.parents  # the default location is the home directory, not the repository


def test_access_text_can_leave_the_token_out_and_names_demo_open() -> None:
    demo = {"port": 8443, "model": "m", "allow": [],
            "access": {"token": TOKEN, "cert_sha256": "cd" * 32, "public_ip": "52.14.3.9"}}
    text = awsrun.access_text(demo, show_token=False)
    assert TOKEN not in text and "https://52.14.3.9:8443/" in text and "demo-open --allow-cidr" in text
    assert TOKEN in awsrun.access_text(demo)


# ---- the front door: pure parts ----------------------------------------------------------------------------
def test_routes() -> None:
    assert proxy.route("/kit/healthz") == "kit"
    assert proxy.route("/v1/chat/completions") == "api" and proxy.route("/v1/models?x=1") == "api"
    assert proxy.route("/healthz") == "api"
    assert proxy.route("/api/chat") == "chat-api" and proxy.route("/api/status?model=m") == "chat-api"
    assert proxy.route("/") == "chat-static" and proxy.route("/assets/app.js") == "chat-static"
    assert proxy.route("/v1x") == "chat-static" and proxy.route("/apix") == "chat-static"
    # the chat that pgw sdk serve itself serves (what a customer's endpoint has)
    assert proxy.route("/chat") == "serve-chat" and proxy.route("/chat/api/login?x=1") == "serve-chat"
    assert proxy.route("/chatx") == "chat-static"


def test_the_endpoints_own_chat_keeps_its_host_origin_and_cookie() -> None:
    hdr = [("Host", "52.14.3.9"), ("Origin", "https://52.14.3.9"), ("Cookie", "pgw_chat_session=abc"),
           ("X-PGW-CSRF", "tok"), ("Connection", "keep-alive"), ("X-Forwarded-Proto", "http"),
           ("Content-Type", "application/json")]
    h = proxy.upstream_headers(hdr, "serve-chat", "127.0.0.1:8000", None)
    assert h == {"Host": "52.14.3.9", "Origin": "https://52.14.3.9", "Cookie": "pgw_chat_session=abc",
                 "X-PGW-CSRF": "tok", "Content-Type": "application/json", "X-Forwarded-Proto": "https"}


def test_bearer_check() -> None:
    assert proxy.bearer_ok(f"Bearer {TOKEN}", TOKEN) and proxy.bearer_ok(f"bearer  {TOKEN} ", TOKEN)
    for bad in (None, "", TOKEN, f"Basic {TOKEN}", f"Bearer {TOKEN}x", "Bearer "):
        assert not proxy.bearer_ok(bad, TOKEN)
    assert not proxy.bearer_ok("Bearer ", "")


def test_chat_token_is_read_from_the_printed_link() -> None:
    log = f"PGW Chat\n  open http://127.0.0.1:8765/#token={'a' * 43}\nrestart\nhttp://127.0.0.1:8765/#token={CHAT_TOKEN}\n"
    assert proxy.chat_token_from(log) == CHAT_TOKEN
    assert proxy.chat_token_from("nothing yet") is None


def test_upstream_headers_swap_the_token_and_the_origin_for_chat() -> None:
    hdr = [("Host", "52.14.3.9"), ("Origin", "https://52.14.3.9"), ("Authorization", f"Bearer {TOKEN}"),
           ("Cookie", "x=1"), ("Connection", "keep-alive"), ("Content-Type", "application/json")]
    h = proxy.upstream_headers(hdr, "chat-api", "127.0.0.1:8765", CHAT_TOKEN)
    assert h == {"Origin": "http://127.0.0.1:8765", "Content-Type": "application/json", "Host": "127.0.0.1:8765",
                 "Authorization": f"Bearer {CHAT_TOKEN}"}
    h = proxy.upstream_headers(hdr, "api", "127.0.0.1:8000", None)
    assert h["Authorization"] == f"Bearer {TOKEN}" and h["Host"] == "127.0.0.1:8000"
    assert h["Origin"] == "https://52.14.3.9" and "Cookie" not in h


def test_rate() -> None:
    r = check.rate(64, 1.0, 4.0)
    assert r["tokens_per_s"] == 16.0 and r["streaming_tokens_per_s"] == 21.0 and r["first_token_s"] == 1.0
    assert check.rate(0, None, 2.0)["tokens_per_s"] is None


# ---- the front door, end to end on localhost ---------------------------------------------------------------
class _Upstream(BaseHTTPRequestHandler):
    """Stands in for `pgw sdk serve` and for PGW Chat: echoes what it was sent, streams on POST."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _seen(self) -> dict[str, Any]:
        return {"path": self.path, "host": self.headers.get("Host"), "origin": self.headers.get("Origin"),
                "auth": self.headers.get("Authorization")}

    def do_GET(self) -> None:
        raw = json.dumps(self._seen()).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.path.startswith("/v1/"):
            for i in range(int(body["max_tokens"])):
                ev = {"choices": [{"delta": {"content": f"w{i} "}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            for ev in ({"type": "start"}, {"type": "delta", "text": "a"}, {"type": "delta", "text": "b"},
                       {"type": "done", "message": {"verified": True, "tokens_per_s": 20.5, "seen": self._seen(),
                                                    "usage": {"completion_tokens": 2}}}):
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
        self.close_connection = True


@pytest.fixture
def door(tmp_path: Path) -> Any:
    up = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    up.daemon_threads = True
    threading.Thread(target=up.serve_forever, daemon=True).start()
    addr = f"127.0.0.1:{up.server_address[1]}"
    link = tmp_path / "chat.log"
    link.write_text(f"open http://127.0.0.1:8765/#token={CHAT_TOKEN}\n")
    cert, key, fp = proxy.ensure_cert(tmp_path / "tls", ["52.14.3.9"])
    assert stat.S_IMODE(key.stat().st_mode) == 0o600 and proxy.ensure_cert(tmp_path / "tls", [])[2] == fp
    srv = proxy.make_proxy("127.0.0.1", 0, token=TOKEN, api=addr, chat=addr, chat_link_file=link, cert=cert, key=key)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"https://127.0.0.1:{srv.server_address[1]}", fp, addr
    srv.shutdown()
    up.shutdown()


def _get(base: str, fp: str, path: str, token: str | None = None) -> tuple[int, Any]:
    conn = check.connect(base, fp, timeout=10)
    try:
        conn.request("GET", path, headers={"Authorization": f"Bearer {token}"} if token else {})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"null")
    finally:
        conn.close()


def test_front_door_needs_the_token_for_both_apis_and_pins_the_certificate(door: Any) -> None:
    base, fp, addr = door
    assert check.health(base, fp) == {"ok": True, "api": True, "chat": True}
    assert check.health(base, "00" * 32)["ok"] is False  # another certificate: refused before anything is sent
    for path in ("/v1/models", "/api/info", "/healthz"):
        assert _get(base, fp, path)[0] == 401
        assert _get(base, fp, path, "wrong" * 9)[0] == 401
    status, seen = _get(base, fp, "/v1/models", TOKEN)
    assert status == 200 and seen == {"path": "/v1/models", "host": addr, "origin": None, "auth": f"Bearer {TOKEN}"}
    status, seen = _get(base, fp, "/api/info", TOKEN)
    assert status == 200 and seen["auth"] == f"Bearer {CHAT_TOKEN}" and seen["host"] == addr
    status, seen = _get(base, fp, "/index.html")  # PGW Chat's static files carry no secret
    assert status == 200 and seen["auth"] is None and seen["host"] == addr


def test_front_door_streams_answers(door: Any) -> None:
    base, fp, _ = door
    r = check.api_speed(base, TOKEN, fp, "m", 20)
    assert r["ok"] and r["tokens"] == 20 and r["status"] == 200
    c = check.chat_speed(base, TOKEN, fp, "m", 64)
    assert c["ok"] and c["verified"] is True and c["app_tokens_per_s"] == 20.5 and c["tokens"] == 2
    assert check.api_speed(base, "wrong" * 9, fp, "m", 4)["status"] == 401


def test_front_door_refuses_a_short_token(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="32"):
        proxy.make_proxy("127.0.0.1", 0, token="short", api="127.0.0.1:1", chat="127.0.0.1:1", chat_link_file=None,
                         cert=None, key=None)


def test_plain_http_health_without_tls(tmp_path: Path) -> None:
    srv = proxy.make_proxy("127.0.0.1", 0, token=TOKEN, api="127.0.0.1:1", chat="127.0.0.1:1", chat_link_file=None,
                           cert=None, key=None)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
        conn.request("GET", "/kit/healthz")
        assert json.loads(conn.getresponse().read()) == {"ok": True, "api": False, "chat": False}
        conn.request("GET", "/api/info", headers={"Authorization": f"Bearer {TOKEN}"})
    finally:
        srv.shutdown()

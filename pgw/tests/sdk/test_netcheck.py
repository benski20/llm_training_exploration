"""Line check (pgw.sdk.netcheck) against a fake provider endpoint: RTT, throughput, grades, interface detection,
advice, the CLI, and that no request goes anywhere but the endpoint (and only zero-filled probe bodies)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from pgw.sdk import netcheck as N


class _Fake:
    def __init__(self, probe: bool = True, budget: int | None = None):
        seen: list[tuple[str, str, bool]] = []
        self.seen = seen
        left = [budget]

        def spent() -> bool:  # the provider's per-address probe budget (429 once spent)
            if left[0] is None:
                return False
            left[0] -= 1
            return left[0] < 0

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                pass

            def do_GET(self) -> None:
                seen.append(("GET", self.path, True))
                if probe and self.path.startswith("/v1/netprobe") and spent():
                    self.send_response(429)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if not probe or not self.path.startswith("/v1/netprobe"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                n = int(self.path.split("bytes=")[1])
                self.send_response(200)
                self.send_header("Content-Length", str(n))
                self.end_headers()
                self.wfile.write(bytes(n))

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(n)
                seen.append(("POST", self.path, body == bytes(n)))
                self.send_response(429 if probe and spent() else 200 if probe else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def test_line_check_with_probe_endpoint() -> None:
    f = _Fake()
    try:
        r = N.line_check(f.url, seconds=0.6, probe_bytes=1 << 20, idle_samples=3)
    finally:
        f.close()
    assert r.probe_endpoint and r.idle_rtt_ms is not None and r.idle_rtt_ms < 100
    assert r.down_mbit and r.down_mbit > 1 and r.up_mbit and r.up_mbit > 1
    assert r.grade in "ABCDF" and r.model_tok_s and r.model_tok_s > 0 and r.advice
    # only the probe path, only zero bodies
    assert f.seen and all(p.startswith("/v1/netprobe") and zero for _m, p, zero in f.seen)
    assert json.dumps(r.as_dict())
    assert "nothing from this check is sent anywhere" in N.format_report(r)


def test_line_check_without_probe_endpoint_and_unreachable() -> None:
    f = _Fake(probe=False)
    try:
        r = N.line_check(f.url, seconds=0.3, idle_samples=2)
    finally:
        f.close()
    assert not r.probe_endpoint and r.down_mbit is None and r.idle_rtt_ms is not None
    assert any("no throughput probe" in a for a in r.advice)
    dead = N.line_check("http://127.0.0.1:1", seconds=0.2, idle_samples=2, timeout=0.5)
    assert dead.idle_rtt_ms is None and dead.grade == "?" and "did not answer" in dead.advice[0]


def test_grades_and_model() -> None:
    assert N.bloat_grade(10, 12) == "A" and N.bloat_grade(10, 30) == "B" and N.bloat_grade(10, 65) == "C"
    assert N.bloat_grade(10, 150) == "D" and N.bloat_grade(10, 400) == "F" and N.bloat_grade(None, 3) == "?"
    # the anchors of docs: 1 Gbit caps 7B near ~6 tok/s at low RTT; 10 Gbit at 0.5 ms ~18
    assert 5 < N.model_tok_s(0.5, 1000, 1000) < 7.5
    assert 16 < N.model_tok_s(0.5, 10_000, 10_000) < 20
    assert N.model_tok_s(20, 1000, 1000) < N.model_tok_s(2, 1000, 1000)


def _report(**kw: Any) -> N.LineReport:
    base: dict[str, Any] = dict(host="h", port=443, interface="wired", idle_rtt_ms=3.0, loaded_down_rtt_ms=4.0,
                                loaded_up_rtt_ms=5.0, down_mbit=1000.0, up_mbit=1000.0, grade="A",
                                probe_endpoint=True, advice=[], model_tok_s=None)
    base.update(kw)
    return N.LineReport(**base)


def test_advice() -> None:
    assert N.advice(_report()) == ["your line is in good shape for this service"]
    a = N.advice(_report(interface="wifi"))
    assert any(x.startswith("you are on Wi-Fi: plug in a cable (est. +") for x in a)
    a = N.advice(_report(loaded_up_rtt_ms=150.0, grade="D", up_mbit=50.0))
    assert any("bufferbloat grade D" in x and "SQM" in x for x in a)
    assert any("upload-limited" in x for x in a) and any("PGW_LANE_PACE_UP_MBIT=48" in x for x in a)
    assert any("GPU site in your metro" in x for x in N.advice(_report(idle_rtt_ms=25.0)))


def test_interface_kind_linux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(N.sys, "platform", "linux")
    route = tmp_path / "route"
    route.write_text("Iface\tDestination\tGateway\nwlan0\t00000000\t0101A8C0\n")
    net = tmp_path / "net"
    (net / "wlan0" / "wireless").mkdir(parents=True)
    assert N.interface_kind(net, route) == "wifi"
    route.write_text("Iface\tDestination\tGateway\neth0\t00000000\t0101A8C0\n")
    (net / "eth0" / "device").mkdir(parents=True)
    assert N.interface_kind(net, route) == "wired"
    route.write_text("Iface\tDestination\tGateway\nwg0\t00000000\t0\n")
    assert N.interface_kind(net, route) == "unknown"
    assert N.interface_kind(net, tmp_path / "missing") == "unknown"  # never raises


def test_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from click.testing import CliRunner

    from pgw.sdk.cli import sdk_group

    f = _Fake()
    try:
        out = CliRunner().invoke(sdk_group, ["netcheck", "--url", f.url, "--seconds", "0.4", "--json"])
    finally:
        f.close()
    assert out.exit_code == 0, out.output
    d = json.loads(out.output)
    assert d["probe_endpoint"] and d["idle_rtt_ms"] is not None
    monkeypatch.delenv("PGW_SERVICE_URL", raising=False)
    monkeypatch.delenv("PGW_BASE_URL", raising=False)
    monkeypatch.delenv("PGW_API_KEY", raising=False)
    assert CliRunner().invoke(sdk_group, ["netcheck"]).exit_code != 0


def test_cli_defaults_to_the_keys_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without --url the line check measures the endpoint named in PGW_API_KEY; the key is never sent or printed."""
    from click.testing import CliRunner

    from pgw.enroll.sdk_key import SDKKey
    from pgw.sdk.cli import sdk_group

    f = _Fake()
    monkeypatch.delenv("PGW_SERVICE_URL", raising=False)
    monkeypatch.delenv("PGW_BASE_URL", raising=False)
    key = SDKKey.new("test", f.url, None).encode()  # unpinned: loopback http only
    monkeypatch.setenv("PGW_API_KEY", key)
    try:
        out = CliRunner().invoke(sdk_group, ["netcheck", "--seconds", "0.3", "--json"])
    finally:
        f.close()
    assert out.exit_code == 0, out.output
    assert json.loads(out.output)["probe_endpoint"] and key not in out.output
    assert {p.split("?")[0] for _, p, _ in f.seen} <= {"/pgw/v1/enroll/ca", "/v1/netprobe"}
    monkeypatch.setenv("PGW_API_KEY", "pgw_test_not-a-key")
    bad = CliRunner().invoke(sdk_group, ["netcheck"])
    # the message names the problem (the key may also be the stored one, so it does not name the variable)
    assert bad.exit_code != 0 and "API key: this is not a PGW SDK key" in bad.output and "not-a-key" not in bad.output


def test_spent_probe_budget_reports_the_rate_so_far() -> None:
    """A fast line spends the endpoint's per-address byte budget early (HTTP 429): the test stops there and reports
    what it measured, instead of claiming the provider has no probe endpoint."""
    f = _Fake(budget=3)
    try:
        p = N._Probe(f.url, None, 3.0)
        assert (p.down(1 << 16, 5.0) or 0) > 0  # three probes, then 429: a rate, well before the 5 s
        f2 = _Fake(budget=0)
        try:
            assert N._Probe(f2.url, None, 3.0).down(1 << 16, 0.3) is None  # refused at once: no endpoint
        finally:
            f2.close()
    finally:
        f.close()

"""RunPod's GraphQL transport (``deploy/runpod/runpod_api.py``, ``PGW_RUNPOD_API=graphql``): the exact operations
and variables of each call, the key only in ``?api_key=`` and redacted everywhere, the REST-shaped replies, the
read-only switch, and the jobs / launch / watchdog cost guards over it. No RunPod call is made: the transport is a
fake."""

from __future__ import annotations

import json
import sys
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

PGW = Path(__file__).resolve().parents[2]
RUNPOD_DIR = PGW / "deploy" / "runpod"
if str(RUNPOD_DIR) not in sys.path:
    sys.path.insert(0, str(RUNPOD_DIR))

import jobs  # noqa: E402
import launch  # noqa: E402
import runpod_api  # noqa: E402

SECRET = "rpa_GQLTEST+/=key_0123456789abcdefghijklmnop"  # noqa: S105 - fake key; '+/=' change when URL-encoded


class FakeGraphQL:
    """RunPod's GraphQL endpoint (and an unreachable REST host): records every request, answers each operation."""

    def __init__(self, *, rest_status: int | None = 502) -> None:
        self.requests: list[dict[str, Any]] = []
        self.rest_status = rest_status
        self.pods: dict[str, dict[str, Any]] = {}
        self.prices = {jobs.H100: 4.39, "NVIDIA A40": 0.59, "NVIDIA L40S": 1.09, "NVIDIA RTX A6000": 0.69}
        self.gpu_stock: str | None = "Low"
        self.cpu_stock: str | None = "High"
        self.echo_key_error = False

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None) -> tuple[int, bytes]:
        if url.startswith(runpod_api.REST_URL):
            assert "Authorization" not in headers and SECRET not in url  # the probe carries no key
            self.requests.append({"rest": (method, url)})
            if self.rest_status is None:
                raise OSError("connection refused")
            return self.rest_status, b"<html>502 Bad Gateway</html>"
        base, _, qs = url.partition("?")
        assert base == runpod_api.GRAPHQL_URL and method == "POST"
        payload = json.loads(body or b"{}")
        self.requests.append({"url": url, "headers": dict(headers), **payload})
        via_header = headers.get("Authorization") == f"Bearer {SECRET}" and not qs  # the proxy-injected form
        if urllib.parse.parse_qs(qs).get("api_key") != [SECRET] and not via_header:
            return 200, json.dumps({"errors": [{"message": "Unauthorized"}]}).encode()
        if self.echo_key_error:
            return 400, json.dumps({"errors": [{"message": f"bad request for {url} key={SECRET}"}]}).encode()
        return 200, json.dumps(self.answer(payload["query"], payload.get("variables") or {})).encode()

    def answer(self, q: str, v: dict[str, Any]) -> dict[str, Any]:
        if q.startswith("query check("):
            return {"errors": [{"message": 'Variable "$x" is never used.'}]}
        if "podFindAndDeployOnDemand" in q or "deployCpuPod(" in q:
            pid = f"gq{len(self.pods) + 1}"
            self.pods[pid] = {"id": pid, "name": v["input"]["name"], "desiredStatus": "RUNNING", "costPerHr": 1.0,
                              "runtime": None, "machine": {"gpuDisplayName": "H100 SXM"}, "input": v["input"]}
            key = "podFindAndDeployOnDemand" if "podFindAndDeployOnDemand" in q else "deployCpuPod"
            return {"data": {key: {"id": pid, "desiredStatus": "RUNNING"}}}
        if "podStop(" in q or "podTerminate(" in q:
            pid = v["input"]["podId"]
            if pid not in self.pods:
                return {"errors": [{"message": "Pod not found"}]}
            if "podStop(" in q:
                self.pods[pid]["desiredStatus"] = "EXITED"
                return {"data": {"podStop": {"id": pid, "desiredStatus": "EXITED"}}}
            self.pods.pop(pid)
            return {"data": {"podTerminate": None}}
        if q.startswith("query pod("):
            p = self.pods.get(v["podId"])
            return {"data": {"pod": {k: x for k, x in p.items() if k != "input"} if p else None}}
        if "myPods" in q:
            return {"data": {"myself": {"pods": [{k: x for k, x in p.items() if k != "input"}
                                                 for p in self.pods.values()]}}}
        if "clientBalance" in q:
            return {"data": {"myself": {"clientBalance": 15, "currentSpendPerHr": 0, "spendLimit": 80}}}
        if "lowestPrice" in q:
            return {"data": {"gpuTypes": [{"id": v["id"], "lowestPrice": {
                "stockStatus": self.gpu_stock, "uninterruptablePrice": self.prices.get(v["id"])}}]}}
        if "gpuTypes" in q:
            return {"data": {"gpuTypes": [{"id": k, "securePrice": p, "communityPrice": p / 2, "memoryInGb": 48}
                                          for k, p in self.prices.items()]}}
        if q.startswith("query cpuStock("):
            n = int(v["s"]["instanceId"].split("-")[1])
            return {"data": {"cpuFlavors": [{"id": v["id"], "ramMultiplier": 2, "specifics": {
                "stockStatus": self.cpu_stock, "securePrice": 0.035 * n}}]}}
        if q.startswith("query cpuStockByDc("):
            return {"data": {a: [{"specifics": {"stockStatus": self.cpu_stock if x["dataCenterId"] == "EUR-IS-1"
                                                else None}}] for a, x in v.items()}}
        if "dataCenters" in q:
            return {"data": {"dataCenters": [
                {"id": "EUR-IS-1", "name": "EUR-IS-1", "location": "Europe", "listed": True,
                 "gpuAvailability": [{"available": True, "stockStatus": "Low", "gpuTypeId": jobs.H100}]},
                {"id": "US-KS-2", "name": "US-KS-2", "location": "United States", "listed": True,
                 "gpuAvailability": []}]}}
        raise AssertionError(f"unexpected GraphQL: {q[:80]}")

    def gql(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if "query" in r]

    def mutations(self) -> list[dict[str, Any]]:
        return [r for r in self.gql() if r["query"].lstrip().startswith("mutation")]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", SECRET)
    monkeypatch.delenv("PGW_RUNPOD_API", raising=False)
    monkeypatch.delenv("PGW_RUNPOD_READ_ONLY", raising=False)
    monkeypatch.delenv("PGW_RUNPOD_CPU_RAM_MULTIPLIER", raising=False)
    monkeypatch.delenv("PGW_RUNPOD_CPU_TEMPLATE", raising=False)


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "state"
    monkeypatch.setattr(jobs.launch, "STATE_DIR", d)
    monkeypatch.setattr(jobs, "STATE_FILE", d / "jobs.json")
    monkeypatch.setattr(jobs.launch, "spawn_watchdog", lambda pod_id, at, terminate: 4242)
    monkeypatch.setattr(jobs.launch, "kill_watchdog", lambda pid: None)
    monkeypatch.setattr(jobs, "upload", lambda *a, **k: 0)
    return d


def _api(fake: FakeGraphQL, **kw: Any) -> runpod_api.RunPodAPI:
    return runpod_api.RunPodAPI(transport=fake, **kw)


def _no_key(fake: FakeGraphQL) -> None:
    """The key appears in no request except as the ``api_key`` query parameter of the GraphQL URL."""
    for r in fake.requests:
        if "rest" in r:
            continue
        assert SECRET not in json.dumps({k: v for k, v in r.items() if k != "url"})
        assert "Authorization" not in r["headers"]
        assert r["url"] == f"{runpod_api.GRAPHQL_URL}?{urllib.parse.urlencode({'api_key': SECRET})}"


# --------------------------------------------------------------------------------------------- transport
def test_auto_mode_picks_graphql_when_rest_is_unreachable(capsys: pytest.CaptureFixture[str]) -> None:
    for rest_status in (502, None):  # the proxy's 502, or no connection at all
        fake = FakeGraphQL(rest_status=rest_status)
        api = _api(fake)
        assert api.mode == "graphql" and api.mode == "graphql"
        assert sum(1 for r in fake.requests if "rest" in r) == 1  # one read-only GET /pods probe
        assert fake.requests[0]["rest"] == ("GET", f"{runpod_api.REST_URL}/pods")
    assert "using its GraphQL API" in capsys.readouterr().err
    reachable = FakeGraphQL(rest_status=200)
    assert _api(reachable).mode == "rest"
    forced = FakeGraphQL(rest_status=200)
    assert _api(forced, mode="graphql").mode == "graphql" and not forced.requests  # forced: no probe
    with pytest.raises(runpod_api.RunPodError, match="PGW_RUNPOD_API"):
        _api(forced, mode="soap")


def test_gpu_pod_create_is_pod_find_and_deploy_with_variables(state: Path) -> None:
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    spec = jobs.gpu_spec("sdk7b", jobs.SESSIONS["sdk7b"], dc="EUR-IS-1", stop_at=1.9e9,
                         env={"PGW_JOB_ROLE": "gpu", "PGW_JOB_PLAN": '[{"kind": "sdk"}]', "QUOTE": 'a"b\\c\n}'})
    pod = api.create_pod(spec, terminate_after=1.9e9 + 480)
    assert pod["id"] == "gq1"
    (r,) = fake.mutations()
    assert r["query"] == runpod_api.GQL["create_gpu"]
    assert r["query"].startswith("mutation deployPod($input: PodFindAndDeployOnDemandInput!) {")
    inp = r["variables"]["input"]
    assert inp["gpuTypeId"] == jobs.H100 and inp["gpuCount"] == 1 and inp["cloudType"] == "SECURE"
    assert inp["dataCenterId"] == "EUR-IS-1" and inp["supportPublicIp"] is True
    assert inp["ports"] == "8888/http,8443/tcp,8444/tcp"
    assert inp["dockerArgs"] == f"bash -c '{jobs.BOOT_CMD}'" and "'" not in jobs.BOOT_CMD
    assert {"key": "QUOTE", "value": 'a"b\\c\n}'} in inp["env"]  # a value with quotes stays a variable
    assert {"key": "PGW_JOB_STOP_AT", "value": "1900000000"} in inp["env"]
    assert inp["allowedCudaVersions"] == jobs.CUDA_VERSIONS and inp["volumeInGb"] == 40
    assert inp["containerDiskInGb"] == 60 and inp["volumeMountPath"] == "/workspace"
    assert inp["terminateAfter"] == "2030-03-17T17:54:40Z"
    assert set(inp) <= {"name", "imageName", "cloudType", "dataCenterId", "gpuTypeId", "gpuCount", "volumeInGb",
                        "volumeMountPath", "allowedCudaVersions", "containerDiskInGb", "supportPublicIp", "ports",
                        "dockerArgs", "env", "terminateAfter"}
    _no_key(fake)


def test_cpu_pod_create_is_deploy_cpu_pod_with_an_instance_id(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    spec = jobs.cpu_spec("sdk7b", jobs.SESSIONS["sdk7b"], dc="EUR-IS-1", stop_at=1e9, env={"A": "1"},
                         flavor="cpu5c")
    api.create_pod(spec)
    (r,) = fake.mutations()
    assert r["query"] == runpod_api.GQL["create_cpu"]
    assert r["query"].startswith("mutation deployCpuPod($input: deployCpuPodInput!) {")
    inp = r["variables"]["input"]
    assert inp["instanceId"] == "cpu5c-32-64" and inp["cloudType"] == "SECURE" and inp["dataCenterId"] == "EUR-IS-1"
    assert inp["templateId"] == "runpod-ubuntu" and inp["ports"] == "8888/http" and inp["containerDiskInGb"] == 70
    assert "gpuTypeId" not in inp and "volumeInGb" not in inp and "terminateAfter" not in inp
    assert runpod_api.cpu_instance_id("cpu3g", 8) == "cpu3g-8-32"
    assert runpod_api.cpu_instance_id("cpu5m", 4) == "cpu5m-4-32"
    monkeypatch.setenv("PGW_RUNPOD_CPU_RAM_MULTIPLIER", "3")
    monkeypatch.setenv("PGW_RUNPOD_CPU_TEMPLATE", "")
    op, inp = runpod_api.graphql_create_input(spec)
    assert op == "create_cpu" and inp["instanceId"] == "cpu5c-32-96" and "templateId" not in inp
    with pytest.raises(runpod_api.RunPodError, match="bad CPU flavour"):
        runpod_api.cpu_instance_id('cpu5c"}', 4)


def test_graphql_refuses_what_it_cannot_do_as_asked() -> None:
    base = {"name": "p", "imageName": "i", "computeType": "GPU", "gpuTypeIds": [jobs.H100], "dataCenterIds": ["X"]}
    for extra, msg in (({"networkVolumeId": "nv1"}, "network volumes need RunPod's REST API"),
                       ({"interruptible": True}, "interruptible"),
                       ({"gpuTypeIds": [jobs.H100, "NVIDIA A40"]}, "exactly one GPU type"),
                       ({"dataCenterIds": ["A", "B"]}, "one data centre"),
                       ({"cloudType": "ALL"}, "SECURE or COMMUNITY"),
                       ({"somethingNew": 1}, "no mapping for somethingNew")):
        with pytest.raises(runpod_api.RunPodError, match=msg):
            runpod_api.graphql_create_input({**base, **extra})
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    with pytest.raises(runpod_api.RunPodError, match="REST API"):
        api.list_network_volumes()
    with pytest.raises(runpod_api.RunPodError, match="REST API"):
        api.create_network_volume("v", 10, "X")
    assert not fake.requests


def test_get_list_stop_terminate_map_to_the_rest_shapes() -> None:
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    pid = api.create_pod({"name": "p", "imageName": "i", "gpuTypeIds": [jobs.H100], "dataCenterIds": ["X"]})["id"]
    fake.pods[pid]["runtime"] = {"ports": [
        {"ip": "10.0.0.2", "isIpPublic": False, "privatePort": 8443, "publicPort": 8443, "type": "tcp"},
        {"ip": "198.51.100.7", "isIpPublic": True, "privatePort": 8443, "publicPort": 41234, "type": "tcp"},
        {"ip": "198.51.100.7", "isIpPublic": True, "privatePort": 8444, "publicPort": 41235, "type": "tcp"},
        {"ip": "100.64.0.1", "isIpPublic": False, "privatePort": 8888, "publicPort": 60000, "type": "http"}]}
    pod = api.get_pod(pid)
    assert pod["publicIp"] == "198.51.100.7" and pod["portMappings"] == {"8443": 41234, "8444": 41235}
    assert pod["desiredStatus"] == "RUNNING" and pod["costPerHr"] == 1.0 and pod["gpuDisplayName"] == "H100 SXM"
    assert "runtime" not in pod and "env" not in pod
    assert launch.wait_for_address(api, pid, timeout_s=60, sleep=lambda s: None) == ("198.51.100.7", 41234, 41235)
    assert [p["id"] for p in api.list_pods()] == [pid]
    q = {r["query"] for r in fake.gql()}
    assert runpod_api.GQL["pod"] in q and runpod_api.GQL["pods"] in q
    assert all("env" not in r["query"].split() for r in fake.gql())  # pod env (tokens) is never read back
    api.stop_pod(pid)
    assert fake.mutations()[-1] == {**fake.mutations()[-1], "query": runpod_api.GQL["stop"],
                                    "variables": {"input": {"podId": pid}}}
    assert api.get_pod(pid)["desiredStatus"] == "EXITED"
    api.terminate_pod(pid)
    assert fake.mutations()[-1]["query"] == runpod_api.GQL["terminate"]
    assert fake.mutations()[-1]["variables"] == {"input": {"podId": pid}}
    with pytest.raises(runpod_api.RunPodError) as ei:
        api.get_pod(pid)
    assert ei.value.status == 404
    with pytest.raises(runpod_api.RunPodError) as ei:
        api.terminate_pod(pid)
    assert ei.value.status == 404
    _no_key(fake)


def test_the_key_is_redacted_everywhere(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    assert SECRET not in repr(api) and "graphql" in repr(api)
    assert urllib.parse.quote(SECRET, safe="") != SECRET  # the URL form differs: both must be redacted
    fake.echo_key_error = True  # the server echoes the URL (encoded key) and the raw key back
    for call in (api.account, api.list_pods, lambda: api.get_pod("x"), lambda: api.stop_pod("x"),
                 lambda: api.create_pod({"name": "p", "imageName": "i", "gpuTypeIds": [jobs.H100]})):
        with pytest.raises(runpod_api.RunPodError) as ei:
            call()
        text = str(ei.value) + repr(ei.value)
        assert SECRET not in text and urllib.parse.quote(SECRET, safe="") not in text
        assert urllib.parse.quote_plus(SECRET) not in text and "<RUNPOD_API_KEY>" in text
        assert ei.value.__cause__ is None and (ei.value.__context__ is None or ei.value.__suppress_context__)

    def broken(method: str, url: str, headers: dict[str, str], body: bytes | None) -> tuple[int, bytes]:
        raise OSError(f"proxy refused {url}")

    with pytest.raises(runpod_api.RunPodError) as ei:
        runpod_api.RunPodAPI(transport=broken, mode="graphql").gpu_prices()
    assert SECRET not in str(ei.value) and urllib.parse.quote_plus(SECRET) not in str(ei.value)
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err


def test_read_only_mode_refuses_every_mutation_before_sending(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGraphQL()
    monkeypatch.setenv("PGW_RUNPOD_READ_ONLY", "1")
    api = _api(fake, mode="graphql")
    spec = {"name": "p", "imageName": "i", "gpuTypeIds": [jobs.H100], "dataCenterIds": ["X"]}
    for call in (lambda: api.create_pod(spec), lambda: api.stop_pod("x"), lambda: api.terminate_pod("x")):
        with pytest.raises(runpod_api.RunPodError, match="read-only"):
            call()
    rest = _api(FakeGraphQL(rest_status=200), mode="rest")
    assert rest.read_only
    for call in (lambda: rest.create_pod(spec), lambda: rest.stop_pod("x"), lambda: rest.terminate_pod("x")):
        with pytest.raises(runpod_api.RunPodError, match="read-only"):
            call()
    assert api.account()["clientBalance"] == 15 and not fake.mutations()


def test_schema_check_is_a_query_that_executes_nothing() -> None:
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    spec = jobs.cpu_spec("sdk7b", jobs.SESSIONS["sdk7b"], dc="EUR-IS-1", stop_at=1e9, env={"Q": 'x"}) { evil }'},
                         flavor="cpu5c")
    assert api.check_create(spec, terminate_after=1e9) == []
    (r,) = fake.gql()
    assert r["query"].startswith("query check($x: deployCpuPodInput = {") and "mutation" not in r["query"]
    assert '"x\\"}) { evil }"' in r["query"]  # the value is a JSON-escaped string literal
    assert 'cloudType: SECURE' in r["query"] and 'instanceId: "cpu5c-32-64"' in r["query"]
    with pytest.raises(runpod_api.RunPodError, match="bad GraphQL field name"):
        runpod_api.graphql_literal({"a b": 1})


def test_stock_prices_and_datacenters_are_read_only_queries() -> None:
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    assert api.gpu_stock(jobs.H100, 1, "EUR-IS-1") == {"stockStatus": "Low", "uninterruptablePrice": 4.39}
    c = api.cpu_specifics("cpu5c", 16, "EUR-IS-1")
    assert c["instanceId"] == "cpu5c-16-32" and c["securePrice"] == pytest.approx(0.56)
    assert api.gpu_prices()["NVIDIA A40"]["securePrice"] == 0.59
    rows = api.datacenters("EUROPE", cpu_instances=("cpu5c-16-32",))
    assert [r["id"] for r in rows] == ["EUR-IS-1"] and rows[0]["region"] == "EUROPE"
    assert rows[0]["cpuAvailability"] == [{"instanceId": "cpu5c-16-32", "stockStatus": "High"}]
    assert not fake.mutations()
    _no_key(fake)


def test_rest_mode_datacenters_falls_back_to_graphql(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeGraphQL(rest_status=200)
    calls: list[str] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None) -> tuple[int, bytes]:
        calls.append(url)
        if url.startswith(runpod_api.CATALOG_URL):
            return 403, b'{"error": "missing scope catalog:read"}'
        return 200, json.dumps(fake.answer(json.loads(body or b"{}")["query"], {})).encode()

    rows = runpod_api.RunPodAPI(transport=transport, mode="rest").datacenters()
    assert {r["id"] for r in rows} == {"EUR-IS-1", "US-KS-2"} and calls[0].startswith(runpod_api.CATALOG_URL)
    assert "using the GraphQL dataCenters query" in capsys.readouterr().err


# ------------------------------------------------------------------------------------- jobs / launch guards
def test_jobs_check_key_in_graphql_mode(state: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeGraphQL()
    assert jobs.main(["check-key"], api_factory=lambda: _api(fake)) == 0
    out = capsys.readouterr().out
    assert "API: graphql" in out and "balance $15" in out and "pods: 0" in out
    assert "price NVIDIA A40" in out and "secure 0.59" in out
    assert not fake.mutations()
    _no_key(fake)


def test_jobs_guards_refuse_before_any_mutation(state: Path) -> None:
    fake = FakeGraphQL()
    with pytest.raises(SystemExit, match="exceeds --max-usd"):  # 4.39 $/h H100 x 2.2 h + client
        jobs.main(["launch", "sdk7b", "--dc", "EUR-IS-1", "--max-usd", "11.5", "--budget-usd", "14"],
                  api_factory=lambda: _api(fake))
    jobs.save_state({"sessions": {"old": {"est_usd": 6.0, "active": False, "pods": {}}}})
    with pytest.raises(SystemExit, match="exceeds --budget-usd"):
        jobs.main(["launch", "sdk7b", "--dc", "EUR-IS-1", "--max-usd", "14", "--budget-usd", "14"],
                  api_factory=lambda: _api(fake))
    fake.prices.pop("NVIDIA RTX A6000")  # no live price: a real launch is refused (the table can be stale)
    with pytest.raises(SystemExit, match="no live Secure price"):
        jobs.main(["launch", "sdk7b", "--dc", "EUR-IS-1", "--max-usd", "14", "--budget-usd", "40",
                   "--gpu", "NVIDIA RTX A6000"], api_factory=lambda: _api(fake))
    fake.gpu_stock = None  # none on offer: refused before the GPU pod would bill alone
    with pytest.raises(SystemExit, match="refused before any pod: no Secure"):
        jobs.main(["launch", "sdk7b", "--dc", "EUR-IS-1", "--max-usd", "14", "--budget-usd", "40",
                   "--gpu", "NVIDIA A40"], api_factory=lambda: _api(fake))
    fake.gpu_stock, fake.cpu_stock = "Low", None
    with pytest.raises(SystemExit, match="no cpu5c-32-64 in EUR-IS-1"):
        jobs.main(["launch", "sdk7b", "--dc", "EUR-IS-1", "--max-usd", "14", "--budget-usd", "40",
                   "--gpu", "NVIDIA A40"], api_factory=lambda: _api(fake))
    assert not fake.mutations()


def test_jobs_launch_with_a_cheaper_gpu_prices_it_live_and_sets_runpods_terminate(
        state: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeGraphQL()
    assert jobs.main(["launch", "sdk7b", "--dc", "EUR-IS-1", "--max-usd", "5", "--budget-usd", "14",
                      "--gpu", "NVIDIA A40", "--client-vcpus", "16"], api_factory=lambda: _api(fake)) == 0
    out = capsys.readouterr().out
    assert "1 x NVIDIA A40 (0.59 $/h, RunPod API)" in out and "16 vCPU cpu5c (0.56 $/h, RunPod API)" in out
    rec = json.loads((state / "jobs.json").read_text())["sessions"]["sdk7b"]
    hours = (rec["ttl_min"] + launch.WATCHDOG_GRACE_MIN) / 60
    assert rec["price_h"] == 0.59 and (0.59 + 0.56) * hours < rec["est_usd"] < (0.59 + 0.56) * hours + 0.1
    gpu, cpu = fake.mutations()
    assert gpu["variables"]["input"]["gpuTypeId"] == "NVIDIA A40" and gpu["variables"]["input"]["cloudType"] == "SECURE"
    assert cpu["variables"]["input"]["instanceId"] == "cpu5c-16-32"
    want = runpod_api._iso(launch.runpod_terminate_at(rec["stop_at"]))
    assert gpu["variables"]["input"]["terminateAfter"] == want == cpu["variables"]["input"]["terminateAfter"]
    # status and stop run over GraphQL too; stop --terminate ends both pods
    assert jobs.main(["status", "sdk7b"], api_factory=lambda: _api(fake)) == 0
    assert jobs.main(["stop", "sdk7b", "--terminate"], api_factory=lambda: _api(fake)) == 0
    assert not fake.pods and [m["query"] for m in fake.mutations()[2:]] == [runpod_api.GQL["terminate"]] * 2
    assert jobs.main(["teardown-check"], api_factory=lambda: _api(fake)) == 0
    _no_key(fake)


def test_jobs_dry_run_is_read_only_with_live_prices(state: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeGraphQL()
    made: list[runpod_api.RunPodAPI] = []

    def factory() -> runpod_api.RunPodAPI:
        made.append(_api(fake))
        return made[-1]

    assert jobs.main(["launch", "sdk7b", "--dc", "EUR-IS-1", "--max-usd", "5", "--budget-usd", "14",
                      "--gpu", "NVIDIA L40S", "--client-vcpus", "16", "--dry-run"], api_factory=factory) == 0
    out = capsys.readouterr().out
    assert made[0].read_only and "NVIDIA L40S (1.09 $/h, RunPod API)" in out
    assert "stock: 1 x NVIDIA L40S Secure in EUR-IS-1: Low" in out and "stock: client cpu cpu5c-16-32" in out
    assert out.count("GraphQL schema check of ") == 2 and "OK" in out and "nothing created, nothing spent" in out
    assert not fake.mutations() and not (state / "jobs.json").exists()


def test_watchdog_terminates_over_graphql() -> None:
    fake = FakeGraphQL()
    api = _api(fake)
    pid = api.create_pod({"name": "p", "imageName": "i", "gpuTypeIds": [jobs.H100], "dataCenterIds": ["X"]})["id"]
    now = [0.0]

    def sleep(s: float) -> None:
        now[0] += s

    assert launch.run_watchdog(api, pid, 60.0, terminate=True, sleep=sleep, clock=lambda: now[0]) == "terminated"
    assert not fake.pods and fake.mutations()[-1]["query"] == runpod_api.GQL["terminate"]
    assert launch.run_watchdog(api, pid, 0.0, terminate=True, sleep=sleep, clock=lambda: now[0]) == "gone"


def test_launch_py_network_volume_fails_clearly_over_graphql(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch, "STATE_DIR", tmp_path / "state")
    fake = FakeGraphQL()
    with pytest.raises(runpod_api.RunPodError, match="network volumes need RunPod's REST API"):
        launch.main(["--dc", "EUR-IS-1", "--gpu", "NVIDIA L40S", "--ttl-min", "30", "--max-usd", "3",
                     "--network-volume", "packs", "--image", "img"], api_factory=lambda: _api(fake))
    assert not fake.mutations()


def test_a_proxy_injected_key_never_goes_in_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """PGW_RUNPOD_KEY_VIA_PROXY=1: the environment's egress proxy adds the real key as a header; the placeholder
    RUNPOD_API_KEY goes only in the Authorization header (which the proxy replaces), never in the URL."""
    monkeypatch.setenv("PGW_RUNPOD_KEY_VIA_PROXY", "1")
    fake = FakeGraphQL()
    api = _api(fake, mode="graphql")
    api.list_pods()
    reqs = fake.gql()
    assert reqs and all(r["url"] == runpod_api.GRAPHQL_URL for r in reqs)
    assert all(r["headers"]["Authorization"] == f"Bearer {SECRET}" for r in reqs)

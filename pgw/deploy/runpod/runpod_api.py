"""Minimal RunPod API client: REST v1 or GraphQL for pods, REST for network volumes, GraphQL for prices. Stdlib only.

Two transports for the same calls, chosen by ``PGW_RUNPOD_API`` (``auto``, the default; ``rest``; ``graphql``):

* ``rest``: ``rest.runpod.io/v1`` (docs.runpod.io/api-reference); the key goes in the ``Authorization`` header.
* ``graphql``: ``api.runpod.io/graphql`` only; the key goes only in the URL query parameter ``?api_key=`` (from a
  session whose egress proxy does not pass an ``Authorization`` header to RunPod, and that cannot reach
  ``rest.runpod.io`` at all). Pods are created with ``podFindAndDeployOnDemand`` (GPU) / ``deployCpuPod`` (CPU),
  stopped with ``podStop`` and terminated with ``podTerminate``, the operations RunPod's own Python SDK used; every
  value travels as a GraphQL variable (no text is spliced into a query). Network volumes are refused here.
* ``auto``: one ``GET /pods`` probe without the key on first use; ``graphql`` if it gets no answer from RunPod (a
  connection error or a proxy's 502 / 503 / 504), else ``rest`` (RunPod's own 401 counts as an answer).
* Code inside a pod (``pod_job.py``, ``pod_boot.py``: the TTL self-stop with the pod-scoped key RunPod injects)
  keeps calling REST directly; it runs in RunPod's network, which reaches ``rest.runpod.io``.

Both transports return the REST shapes the callers use (``id``, ``desiredStatus``, ``costPerHr``, ``publicIp``,
``portMappings`` {"8443": 41234}, ...). The API key never appears in a message, a ``repr``, a log line or an
exception (:meth:`RunPodAPI._redact`, which also covers its URL-encoded form). ``PGW_RUNPOD_READ_ONLY=1`` (or
``read_only=True``) refuses every create / stop / terminate before anything is sent. ``transport`` is injectable:
tests replace it with a fake and make no network call.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

__all__ = ["CATALOG_URL", "CPU_RAM_MULTIPLIER", "GQL", "GRAPHQL_URL", "REST_URL", "RunPodAPI", "RunPodError",
           "cpu_instance_id", "graphql_create_input"]

REST_URL = "https://rest.runpod.io/v1"
CATALOG_URL = "https://api.runpod.io/v2/catalog/datacenters"
GRAPHQL_URL = "https://api.runpod.io/graphql"
MODES = ("auto", "rest", "graphql")
#: GiB of memory per vCPU of a CPU flavour, by the flavour's last letter (``cpuFlavors { ramMultiplier }``,
#: 2026-11: cpu3c / cpu5c 2, cpu3g / cpu5g 4, cpu3m / cpu5m 8). ``PGW_RUNPOD_CPU_RAM_MULTIPLIER`` overrides it.
CPU_RAM_MULTIPLIER = {"c": 2, "g": 4, "m": 8}
#: The template RunPod's SDK gave every ``deployCpuPod`` (``PGW_RUNPOD_CPU_TEMPLATE`` overrides it; empty: none).
CPU_TEMPLATE = "runpod-ubuntu"

#: The GraphQL operations (RunPod SDK 1.7.9 operations; the input type names are the schema's).
_POD_FIELDS = ("id name desiredStatus costPerHr imageName gpuCount vcpuCount memoryInGb containerDiskInGb "
               "volumeInGb volumeMountPath machineId podType ports uptimeSeconds lastStatusChange "
               "runtime { ports { ip isIpPublic privatePort publicPort type } } machine { gpuDisplayName }")
GQL = {
    "create_gpu": ("mutation deployPod($input: PodFindAndDeployOnDemandInput!) { "
                   "podFindAndDeployOnDemand(input: $input) { id desiredStatus imageName machineId costPerHr } }"),
    "create_cpu": ("mutation deployCpuPod($input: deployCpuPodInput!) { "
                   "deployCpuPod(input: $input) { id desiredStatus imageName machineId costPerHr } }"),
    "stop": "mutation stopPod($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }",
    "terminate": "mutation terminatePod($input: PodTerminateInput!) { podTerminate(input: $input) }",
    "pod": "query pod($podId: String!) { pod(input: {podId: $podId}) { " + _POD_FIELDS + " } }",
    "pods": "query myPods { myself { pods { " + _POD_FIELDS + " } } }",
    "account": "query { myself { clientBalance currentSpendPerHr spendLimit } }",
    "prices": "query { gpuTypes { id displayName memoryInGb securePrice communityPrice } }",
    "datacenters": ("query { dataCenters { id name location listed storageSupport "
                    "gpuAvailability { available stockStatus gpuTypeId } } }"),
    "gpu_stock": ("query gpuStock($id: String, $n: Int!, $dc: String) { gpuTypes(input: {id: $id}) { id securePrice "
                  "lowestPrice(input: {gpuCount: $n, secureCloud: true, dataCenterId: $dc}) "
                  "{ stockStatus uninterruptablePrice } } }"),
    "cpu_specifics": ("query cpuStock($id: String, $s: SpecificsInput) { cpuFlavors(input: {id: $id, isSls: false}) "
                      "{ id ramMultiplier specifics(input: $s) { stockStatus securePrice } } }"),
}
#: The schema's input types, for :meth:`RunPodAPI.check_create` (a read-only validation of a create's input).
_CREATE_TYPES = {"create_gpu": "PodFindAndDeployOnDemandInput", "create_cpu": "deployCpuPodInput"}
_MUTATIONS = ("create_gpu", "create_cpu", "stop", "terminate")
_PROXY_STATUSES = (502, 503, 504)

#: ``transport(method, url, headers, body_bytes | None) -> (status, body_bytes)``
Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, bytes]]


class RunPodError(RuntimeError):
    """A RunPod API call failed (message without the API key). ``status`` 404: the pod / object is gone."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _urllib_transport(method: str, url: str, headers: dict[str, str], body: bytes | None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers)  # noqa: S310 - https RunPod URLs
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - fixed https RunPod URLs
            return int(r.status), r.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() or b""


def cpu_instance_id(flavor: str, vcpus: int, ram_multiplier: int | None = None) -> str:
    """``deployCpuPod``'s ``instanceId``: ``<flavor>-<vCPUs>-<GiB>`` (``cpu5c`` x 32 -> ``cpu5c-32-64``; RunPod's SDK
    names ``cpu3c-2-4`` / ``cpu5c-8-16``). The GiB per vCPU: ``ram_multiplier``, ``PGW_RUNPOD_CPU_RAM_MULTIPLIER``,
    else :data:`CPU_RAM_MULTIPLIER` by the flavour's last letter."""
    if not re.fullmatch(r"[a-z0-9]+", flavor or ""):
        raise RunPodError(f"bad CPU flavour {flavor!r}")
    env = os.environ.get("PGW_RUNPOD_CPU_RAM_MULTIPLIER")
    mult = ram_multiplier or (int(env) if env else CPU_RAM_MULTIPLIER.get(flavor[-1]))
    if not mult or int(vcpus) < 1:
        raise RunPodError(f"no memory size for CPU flavour {flavor!r}: set PGW_RUNPOD_CPU_RAM_MULTIPLIER")
    return f"{flavor}-{int(vcpus)}-{int(vcpus) * int(mult)}"


def _iso(ts: float) -> str:
    return _dt.datetime.fromtimestamp(float(ts), _dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def graphql_create_input(spec: dict[str, Any], *, terminate_after: float | None = None) -> tuple[str, dict[str, Any]]:
    """The REST ``POST /pods`` body ``spec`` as ``(operation, GraphQL input)``: ``create_gpu``
    (``PodFindAndDeployOnDemandInput``) or ``create_cpu`` (``deployCpuPodInput``). ``dockerStartCmd`` ->
    ``dockerArgs`` (shell-quoted), ``ports`` list -> ``"a/tcp,b/http"``, ``env`` dict -> ``[{key, value}]``,
    ``gpuTypeIds[0]`` -> ``gpuTypeId``, ``dataCenterIds[0]`` -> ``dataCenterId``, ``cpuFlavorIds[0]`` +
    ``vcpuCount`` -> ``instanceId``. ``terminate_after`` (epoch s): RunPod's own ``terminateAfter``. Refuses what the
    GraphQL path cannot do as asked (a network volume, an interruptible pod, several GPU types or data centres)."""
    spec = dict(spec)
    known = {"name", "imageName", "computeType", "gpuTypeIds", "gpuCount", "cloudType", "dataCenterIds",
             "containerDiskInGb", "volumeInGb", "volumeMountPath", "ports", "supportPublicIp", "dockerStartCmd",
             "interruptible", "allowedCudaVersions", "env", "cpuFlavorIds", "vcpuCount", "containerRegistryAuthId",
             "networkVolumeId", "instanceId", "globalNetworking"}
    unknown = sorted(set(spec) - known)
    if unknown:
        raise RunPodError(f"GraphQL pod create: no mapping for {', '.join(unknown)}")
    if spec.get("networkVolumeId"):
        raise RunPodError("network volumes need RunPod's REST API (PGW_RUNPOD_API=rest from a network that reaches "
                          "rest.runpod.io); the GraphQL path creates pods with a pod volume only")
    if spec.get("interruptible"):
        raise RunPodError("interruptible (spot) pods are not created through the GraphQL path")
    gpu = spec.get("computeType", "GPU" if spec.get("gpuTypeIds") else "CPU") == "GPU"
    inp: dict[str, Any] = {"name": str(spec.get("name") or "pgw"), "imageName": str(spec["imageName"])}
    cloud = str(spec.get("cloudType") or "SECURE")
    if cloud not in ("SECURE", "COMMUNITY"):
        raise RunPodError(f"cloudType {cloud!r}: SECURE or COMMUNITY")
    inp["cloudType"] = cloud
    dcs = list(spec.get("dataCenterIds") or [])
    if len(dcs) > 1:
        raise RunPodError("the GraphQL path takes one data centre (dataCenterIds has several)")
    if dcs:
        inp["dataCenterId"] = str(dcs[0])
    if gpu:
        gpus = list(spec.get("gpuTypeIds") or [])
        if len(gpus) != 1:
            raise RunPodError("the GraphQL path takes exactly one GPU type (gpuTypeIds)")
        inp["gpuTypeId"] = str(gpus[0])
        inp["gpuCount"] = int(spec.get("gpuCount") or 1)
        for k in ("volumeInGb", "volumeMountPath", "allowedCudaVersions"):
            if spec.get(k) is not None:
                inp[k] = spec[k]
    else:
        if spec.get("instanceId"):
            inp["instanceId"] = str(spec["instanceId"])
        else:
            flavors = list(spec.get("cpuFlavorIds") or [])
            if len(flavors) != 1 or not spec.get("vcpuCount"):
                raise RunPodError("a CPU pod needs one cpuFlavorIds entry and vcpuCount (or instanceId)")
            inp["instanceId"] = cpu_instance_id(str(flavors[0]), int(spec["vcpuCount"]))
        template = os.environ.get("PGW_RUNPOD_CPU_TEMPLATE", CPU_TEMPLATE)
        if template:
            inp["templateId"] = template
        if spec.get("volumeMountPath") is not None:
            inp["volumeMountPath"] = spec["volumeMountPath"]
    if spec.get("containerDiskInGb") is not None:
        inp["containerDiskInGb"] = int(spec["containerDiskInGb"])
    if spec.get("supportPublicIp") is not None:
        inp["supportPublicIp"] = bool(spec["supportPublicIp"])
    if spec.get("globalNetworking"):  # REST ``globalNetworking``; a private ``<pod id>.runpod.internal`` address
        inp["globalNetwork"] = True
    if spec.get("ports"):
        ports = spec["ports"]
        inp["ports"] = ",".join(str(p).strip() for p in ports) if isinstance(ports, list) else str(ports)
    if spec.get("dockerStartCmd"):
        cmd = spec["dockerStartCmd"]
        inp["dockerArgs"] = shlex.join([str(c) for c in cmd]) if isinstance(cmd, list) else str(cmd)
    if spec.get("env"):
        inp["env"] = [{"key": str(k), "value": str(v)} for k, v in dict(spec["env"]).items()]
    if spec.get("containerRegistryAuthId"):
        inp["containerRegistryAuthId"] = str(spec["containerRegistryAuthId"])
    if terminate_after is not None:
        inp["terminateAfter"] = _iso(terminate_after)
    return ("create_gpu" if gpu else "create_cpu"), inp


def graphql_literal(value: Any, *, enums: frozenset[str] = frozenset({"cloudType"}), key: str = "") -> str:
    """``value`` as a GraphQL input literal (strings JSON-escaped, which GraphQL's string syntax accepts; ``enums``
    keys bare). Used only for :meth:`RunPodAPI.check_create`'s read-only schema validation."""
    if isinstance(value, dict):
        for k in value:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)):
                raise RunPodError(f"bad GraphQL field name {k!r}")
        return "{" + ", ".join(f"{k}: {graphql_literal(v, enums=enums, key=k)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(graphql_literal(v, enums=enums) for v in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, int | float):
        return json.dumps(value)
    if key in enums:
        if not re.fullmatch(r"[A-Z_]+", str(value)):
            raise RunPodError(f"bad enum value {value!r}")
        return str(value)
    return json.dumps(str(value), ensure_ascii=True)


def _not_found(msg: str) -> bool:
    m = msg.lower()
    return "not found" in m or "does not exist" in m or "no pod" in m


def rest_pod(p: dict[str, Any]) -> dict[str, Any]:
    """A GraphQL ``Pod`` in the REST shape: ``publicIp`` and ``portMappings`` ({"8443": 41234}) from
    ``runtime.ports`` (public TCP ports), the rest of the fields as they are (no ``env``: it holds secrets)."""
    out = {k: v for k, v in p.items() if k not in ("runtime", "machine", "env")}
    ports = [x for x in ((p.get("runtime") or {}).get("ports") or []) if isinstance(x, dict)]
    public = [x for x in ports if x.get("isIpPublic")]
    out["publicIp"] = next((str(x["ip"]) for x in public if x.get("ip")), None)
    out["portMappings"] = {str(x["privatePort"]): int(x["publicPort"]) for x in public
                           if x.get("privatePort") is not None and x.get("publicPort") is not None
                           and str(x.get("type") or "tcp").lower() == "tcp"}
    if isinstance(p.get("machine"), dict):
        out["gpuDisplayName"] = p["machine"].get("gpuDisplayName")
    return out


class RunPodAPI:
    """RunPod pods, network volumes, prices and stock.

    Args:
        api_key: Default ``RUNPOD_API_KEY`` from the environment.
        transport: HTTP transport (tests).
        mode: ``auto`` / ``rest`` / ``graphql``; default ``PGW_RUNPOD_API`` or ``auto``.
        read_only: Refuse creates, stops and terminates before sending; default ``PGW_RUNPOD_READ_ONLY=1``.
    """

    def __init__(self, api_key: str | None = None, *, transport: Transport | None = None, mode: str | None = None,
                 read_only: bool | None = None):
        key = api_key if api_key is not None else os.environ.get("RUNPOD_API_KEY", "")
        if not key.strip():
            raise RunPodError("RUNPOD_API_KEY is not set (create one at runpod.io > Settings > API Keys and export it; "
                              "it is never printed)")
        self._key = key.strip()
        self._transport = transport or _urllib_transport
        m = (mode or os.environ.get("PGW_RUNPOD_API") or "auto").strip().lower()
        if m not in MODES:
            raise RunPodError(f"PGW_RUNPOD_API={m!r}: one of {', '.join(MODES)}")
        self._mode: str | None = None if m == "auto" else m
        self.read_only = (os.environ.get("PGW_RUNPOD_READ_ONLY") == "1") if read_only is None else bool(read_only)

    def __repr__(self) -> str:
        return f"RunPodAPI(key=<hidden>, mode={self._mode or 'auto'}{', read-only' if self.read_only else ''})"

    def _redact(self, text: str) -> str:
        if not self._key:
            return text
        for form in {self._key, urllib.parse.quote(self._key, safe=""), urllib.parse.quote_plus(self._key)}:
            text = text.replace(form, "<RUNPOD_API_KEY>")
        return text

    # ---- transport ----------------------------------------------------------------------------------
    @property
    def mode(self) -> str:
        """``rest`` or ``graphql`` (``auto`` probes ``GET /pods`` once, without the key)."""
        if self._mode is None:
            why = ""
            try:
                status, _ = self._transport("GET", f"{REST_URL}/pods", {"Accept": "application/json",  # no key:
                                            "User-Agent": "pgw-runpod-launcher"}, None)  # 401 = reachable
                if status in _PROXY_STATUSES:
                    why = f"HTTP {status}"
            except OSError as exc:
                why = type(exc).__name__
            self._mode = "graphql" if why else "rest"
            if why:
                print(f"note: RunPod's REST API is not reachable ({why}); using its GraphQL API", file=sys.stderr)
        return self._mode

    def _rest_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "Accept": "application/json",
                "User-Agent": "pgw-runpod-launcher"}

    def _send(self, method: str, url: str, headers: dict[str, str], payload: Any, shown: str) -> Any:
        body = None
        if payload is not None:
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        try:
            status, raw = self._transport(method, url, headers, body)
        except OSError as exc:
            raise RunPodError(self._redact(f"{method} {shown}: {type(exc).__name__}: {exc}")) from None
        text = raw.decode("utf-8", "replace") if raw else ""
        if not 200 <= status < 300:
            raise RunPodError(self._redact(f"{method} {shown} -> HTTP {status}: {text[:500]}"), status)
        if not text.strip():
            return None
        try:
            return json.loads(text)
        except ValueError as exc:
            raise RunPodError(self._redact(f"{method} {shown}: not JSON: {text[:200]}"), status) from exc

    def _call(self, method: str, url: str, payload: Any = None) -> Any:
        """A REST call (key in the ``Authorization`` header)."""
        return self._send(method, url, self._rest_headers(), payload, url)

    def _gql(self, op: str, variables: dict[str, Any] | None = None, *, query: str | None = None) -> dict[str, Any]:
        """A GraphQL operation (``GQL[op]``); returns ``data``. In ``graphql`` mode the key goes only in
        ``?api_key=``, else in the header. GraphQL ``errors`` raise (404 when they say not found)."""
        if op in _MUTATIONS and self.read_only:
            raise RunPodError(f"read-only mode (PGW_RUNPOD_READ_ONLY): refused {op}")
        payload: dict[str, Any] = {"query": query or GQL[op]}
        if variables:
            payload["variables"] = variables
        if self.mode == "graphql" and os.environ.get("PGW_RUNPOD_KEY_VIA_PROXY") == "1":
            # the session's egress proxy injects the real key as an Authorization header (an environment network
            # secret for api.runpod.io); RUNPOD_API_KEY is a placeholder and is never put in the URL
            url, headers = GRAPHQL_URL, self._rest_headers()
        elif self.mode == "graphql":
            url = f"{GRAPHQL_URL}?{urllib.parse.urlencode({'api_key': self._key})}"
            headers = {"Accept": "application/json", "User-Agent": "pgw-runpod-launcher"}
        else:
            url, headers = GRAPHQL_URL, self._rest_headers()
        out = self._send("POST", url, headers, payload, f"{GRAPHQL_URL} ({op})")
        if not isinstance(out, dict):
            raise RunPodError(f"GraphQL {op}: no JSON object in the reply")
        if out.get("errors"):
            msgs = "; ".join(str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in out["errors"])
            raise RunPodError(self._redact(f"GraphQL {op}: {msgs[:500]}"), 404 if _not_found(msgs) else None)
        return out.get("data") or {}

    # ---- pods ---------------------------------------------------------------------------------------
    def create_pod(self, spec: dict[str, Any], *, terminate_after: float | None = None) -> dict[str, Any]:
        """Create a pod from a REST ``POST /pods`` body (:func:`launch.pod_spec`, :func:`jobs.gpu_spec`). Returns the
        pod (``id``, ...). ``terminate_after`` (epoch s, GraphQL only): RunPod terminates the pod then itself."""
        if self.mode == "graphql":
            op, inp = graphql_create_input(spec, terminate_after=terminate_after)
            if self.read_only:
                raise RunPodError(f"read-only mode (PGW_RUNPOD_READ_ONLY): refused {op}")
            data = self._gql(op, {"input": inp})
            out = data.get("podFindAndDeployOnDemand" if op == "create_gpu" else "deployCpuPod")
        else:
            if self.read_only:
                raise RunPodError("read-only mode (PGW_RUNPOD_READ_ONLY): refused POST /pods")
            out = self._call("POST", f"{REST_URL}/pods", spec)
        if not isinstance(out, dict) or not out.get("id"):
            raise RunPodError(f"pod creation returned no id: {self._redact(json.dumps(out)[:300])}")
        return out

    def check_create(self, spec: dict[str, Any], *, terminate_after: float | None = None) -> list[str]:
        """Read-only: RunPod's schema validates the GraphQL input of this create (sent as the default value of an
        unused variable of a ``query``, so nothing executes). Returns the schema's complaints ([] = valid)."""
        op, inp = graphql_create_input(spec, terminate_after=terminate_after)
        q = f"query check($x: {_CREATE_TYPES[op]} = {graphql_literal(inp)}) {{ myself {{ id }} }}"
        try:
            self._gql("check", query=q)
        except RunPodError as exc:
            msgs = [m.strip() for m in str(exc).split(":", 1)[-1].split(";")]
            return [m for m in msgs if m and "is never used" not in m]
        return []

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        """``desiredStatus``, ``publicIp``, ``portMappings`` ({"8443": 41234}), ``costPerHr``... (404: gone)."""
        if self.mode == "graphql":
            pod = self._gql("pod", {"podId": str(pod_id)}).get("pod")
            if not isinstance(pod, dict):
                raise RunPodError(f"pod {pod_id} not found", 404)
            return rest_pod(pod)
        out = self._call("GET", f"{REST_URL}/pods/{pod_id}")
        return out if isinstance(out, dict) else {}

    def list_pods(self) -> list[dict[str, Any]]:
        if self.mode == "graphql":
            pods = (self._gql("pods").get("myself") or {}).get("pods") or []
            return [rest_pod(p) for p in pods if isinstance(p, dict)]
        out = self._call("GET", f"{REST_URL}/pods")
        return out if isinstance(out, list) else []

    def stop_pod(self, pod_id: str) -> None:
        """The GPU is released; the pod's volume disk keeps (and bills a little)."""
        if self.mode == "graphql":
            self._gql("stop", {"input": {"podId": str(pod_id)}})
            return
        if self.read_only:
            raise RunPodError("read-only mode (PGW_RUNPOD_READ_ONLY): refused stop")
        self._call("POST", f"{REST_URL}/pods/{pod_id}/stop", {})

    def terminate_pod(self, pod_id: str) -> None:
        """Gone, including its container and pod volume (a network volume stays)."""
        if self.mode == "graphql":
            self._gql("terminate", {"input": {"podId": str(pod_id)}})
            return
        if self.read_only:
            raise RunPodError("read-only mode (PGW_RUNPOD_READ_ONLY): refused terminate")
        self._call("DELETE", f"{REST_URL}/pods/{pod_id}")

    # ---- network volumes (REST only) ----------------------------------------------------------------
    def _rest_only(self, what: str) -> None:
        if self.mode == "graphql":
            raise RunPodError(f"{what} need RunPod's REST API (rest.runpod.io is not reachable from here, or "
                              "PGW_RUNPOD_API=graphql); use a pod volume, or run from a network that reaches it")

    def list_network_volumes(self) -> list[dict[str, Any]]:
        self._rest_only("network volumes")
        out = self._call("GET", f"{REST_URL}/networkvolumes")
        return out if isinstance(out, list) else []

    def create_network_volume(self, name: str, size_gb: int, data_center_id: str) -> dict[str, Any]:
        self._rest_only("network volumes")
        if self.read_only:
            raise RunPodError("read-only mode (PGW_RUNPOD_READ_ONLY): refused network volume creation")
        out = self._call("POST", f"{REST_URL}/networkvolumes",
                         {"name": name, "size": int(size_gb), "dataCenterId": data_center_id})
        if not isinstance(out, dict) or not out.get("id"):
            raise RunPodError("network volume creation returned no id")
        return out

    # ---- account (read-only) --------------------------------------------------------------------------
    def account(self) -> dict[str, Any]:
        """``{"clientBalance", "currentSpendPerHr", "spendLimit"}`` (USD; GraphQL ``myself``). Read-only."""
        try:
            me = self._gql("account").get("myself") or {}
        except RunPodError as exc:
            raise RunPodError(f"account query refused: {exc}", exc.status) from None
        return dict(me) if isinstance(me, dict) else {}

    # ---- data centres and stock (read-only) ------------------------------------------------------------
    def datacenters(self, regions: str | None = None, *, cpu_instances: tuple[str, ...] = ()) -> list[dict[str, Any]]:
        """Every data centre with its region and GPU / CPU availability. Read-only. REST mode: the catalog
        (``GET /v2/catalog/datacenters``, the key needs ``catalog:read``), with the GraphQL ``dataCenters`` query
        as the fallback; GraphQL mode: that query (``cpuAvailability``: those of ``cpu_instances`` in stock)."""
        if self.mode == "rest":
            q = "?include=GPU_AVAILABILITY,CPU_AVAILABILITY" + (f"&regions={regions}" if regions else "")
            try:
                out = self._call("GET", CATALOG_URL + q)
                if isinstance(out, dict):
                    out = out.get("dataCenters") or out.get("data") or out.get("items") or []
                return [r for r in out if isinstance(r, dict)] if isinstance(out, list) else []
            except RunPodError as exc:
                print(f"note: data-centre catalog not available ({exc}); using the GraphQL dataCenters query",
                      file=sys.stderr)
        want = {r.strip().upper() for r in (regions or "").split(",") if r.strip()}
        rows = []
        for dc in self._gql("datacenters").get("dataCenters") or []:
            if not isinstance(dc, dict) or not dc.get("id"):
                continue
            region = _region(str(dc["id"]))
            if want and region not in want:
                continue
            rows.append({"id": dc["id"], "name": dc.get("name") or dc["id"], "region": region,
                         "location": dc.get("location"), "listed": dc.get("listed"),
                         "gpuAvailability": [g for g in dc.get("gpuAvailability") or [] if isinstance(g, dict)],
                         "cpuAvailability": []})
        for inst in cpu_instances:
            stock = self.cpu_stock_by_dc(inst, [r["id"] for r in rows])
            for r in rows:
                if stock.get(r["id"]):
                    r["cpuAvailability"].append({"instanceId": inst, "stockStatus": stock[r["id"]]})
        return rows

    def cpu_stock_by_dc(self, instance_id: str, dcs: list[str]) -> dict[str, str | None]:
        """``{dc: stockStatus or None}`` of a CPU instance (``cpu5c-16-32``) in each of ``dcs``: one aliased query."""
        if not dcs:
            return {}
        flavor = instance_id.split("-", 1)[0]
        aliases = {f"d{i}": dc for i, dc in enumerate(dcs)}
        q = ("query cpuStockByDc(" + ", ".join(f"${a}: SpecificsInput" for a in aliases) + ") { "
             + " ".join(f"{a}: cpuFlavors(input: {{id: {json.dumps(flavor)}, isSls: false}}) "
                        f"{{ specifics(input: ${a}) {{ stockStatus }} }}" for a in aliases) + " }")
        data = self._gql("cpu_stock", {a: {"dataCenterId": dc, "instanceId": instance_id, "isSls": False}
                                       for a, dc in aliases.items()}, query=q)
        out: dict[str, str | None] = {}
        for a, dc in aliases.items():
            rows = data.get(a) or []
            spec = (rows[0].get("specifics") or {}) if rows and isinstance(rows[0], dict) else {}
            out[dc] = spec.get("stockStatus")
        return out

    def gpu_stock(self, gpu: str, gpu_count: int, dc: str) -> dict[str, Any]:
        """Secure Cloud ``{"stockStatus", "uninterruptablePrice"}`` of ``gpu_count`` x ``gpu`` in ``dc``
        (``stockStatus`` None: none on offer there). Read-only."""
        rows = self._gql("gpu_stock", {"id": gpu, "n": int(gpu_count), "dc": dc}).get("gpuTypes") or []
        row = rows[0] if rows and isinstance(rows[0], dict) else {}
        return dict(row.get("lowestPrice") or {"stockStatus": None})

    def cpu_specifics(self, flavor: str, vcpus: int, dc: str) -> dict[str, Any]:
        """``{"instanceId", "stockStatus", "securePrice" (USD per pod-hour), "ramMultiplier"}`` of a CPU pod of
        ``vcpus`` x ``flavor`` in ``dc``. Read-only."""
        inst = cpu_instance_id(flavor, vcpus)
        rows = self._gql("cpu_specifics", {"id": flavor, "s": {"dataCenterId": dc, "instanceId": inst,
                                                                "isSls": False}}).get("cpuFlavors") or []
        row = rows[0] if rows and isinstance(rows[0], dict) else {}
        spec = row.get("specifics") or {}
        return {"instanceId": inst, "stockStatus": spec.get("stockStatus"), "securePrice": spec.get("securePrice"),
                "ramMultiplier": row.get("ramMultiplier")}

    # ---- prices -------------------------------------------------------------------------------------
    def gpu_prices(self) -> dict[str, dict[str, Any]]:
        """``{gpu type id: {"displayName", "memoryInGb", "securePrice", "communityPrice"}}`` (USD per GPU-hour)."""
        rows = self._gql("prices").get("gpuTypes") or []
        return {r["id"]: r for r in rows if isinstance(r, dict) and r.get("id")}


def _region(dc: str) -> str:
    head = dc.split("-", 1)[0].upper()
    return {"US": "NORTH_AMERICA", "CA": "NORTH_AMERICA", "EU": "EUROPE", "EUR": "EUROPE"}.get(head, "APAC")

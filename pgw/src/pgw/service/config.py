"""Compute service settings (env prefix ``PGW_SERVICE_``).

Examples::

    PGW_SERVICE_PACKS='["/srv/packs/qwen2.5-7b"]'
    PGW_SERVICE_DEVICES='["cuda:0","cuda:1"]'  PGW_SERVICE_PLACEMENT=by_layer
    PGW_SERVICE_TOKENS_FILE=/etc/pgw/tenants.txt
    PGW_SERVICE_TLS__CERT_FILE=/etc/pgw/tls/server.pem PGW_SERVICE_TLS__KEY_FILE=/etc/pgw/tls/server.key
    PGW_SERVICE_TLS__CA_FILE=/etc/pgw/tls/clients-ca.pem PGW_SERVICE_TLS__REQUIRE_CLIENT_CERT=true
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import SettingsConfigDict

from pgw.core.errors import PGWError
from pgw.core.ring import RingParams
from pgw.core.settings import PGWSettings, TLSConfig

__all__ = ["PENDING_SPEED_SETTINGS", "ServiceSettings"]

#: Chat-speed settings of :class:`ServiceSettings` whose implementation has not landed yet, with the
#: work package that builds it. A value other than the default (today's behaviour) is refused while the
#: field is listed; the implementing package removes its entry.
PENDING_SPEED_SETTINGS: dict[str, str] = {}


class ServiceSettings(PGWSettings):
    """Compute service configuration."""

    model_config = SettingsConfigDict(
        env_prefix="PGW_SERVICE_", env_nested_delimiter="__", extra="ignore", frozen=True
    )

    # ---- listener ------------------------------------------------------------------------
    host: str = "0.0.0.0"  # noqa: S104 - service is meant to listen on all interfaces
    port: int = Field(8443, ge=0, le=65535)
    metrics_port: int | None = Field(
        None, ge=0, le=65535, description="Serve /metrics on a separate plain-HTTP port (recommended)"
    )
    metrics_host: str = "127.0.0.1"
    # ---- the web listener (browsers: the developer platform) ---------------------------------
    # A TLS server that verifies client certificates sends a certificate request in every handshake, and a
    # browser answers one by searching the user's certificate stores (Chrome on macOS: a system dialog asking
    # for an administrator password for the System keychain). The web listener serves the platform with the
    # same server certificate and TLS policy and never sends that request; SDK clients stay on ``port``.
    web_listener: bool | None = Field(
        None,
        description="Serve the developer platform on its own TLS listener (web_port) that never asks for a client "
        "certificate, so browsers never prompt for one. None (default) = on when the platform is mounted "
        "(PGW_PLATFORM_ENABLED=1) and the main listener verifies client certificates (tls.ca_file); nothing "
        "changes otherwise. true = on whenever the platform is mounted and TLS is on; false = off (browsers then "
        "reach the platform on the main port and are asked for a certificate)",
    )
    web_port: int = Field(
        8442, ge=0, le=65535,
        description="Port of the web listener (the server certificate and key of the main listener, no client CA). "
        "It serves the platform only: every other path is refused with 421. Open it to the people who use the "
        "platform",
    )
    web_host: str | None = Field(None, description="Bind address of the web listener (default: host)")
    web_public_url: str | None = Field(
        None,
        description="Base URL browsers use to reach the web listener (https://host:port), written into sign-up "
        "links. Default: public_url with web_port. SDK keys and enrollment codes always carry public_url",
    )
    metrics_on_main_port: bool = Field(
        False,
        description="Also expose /metrics on the main listener. Off by default: the metrics carry per-tenant "
        "series (request counts, rows, bytes, latency) that other tenants must not read",
    )
    workers_keep_alive_s: float = Field(75.0, gt=0, description="HTTP keep-alive timeout")
    server: Literal["hypercorn", "uvicorn"] = Field(
        "uvicorn",
        description="HTTP server of the main listener. 'uvicorn' (default): HTTP/1.1 (httptools) with the "
        "`websockets` framing for the /pgw/v1/stream channel, which ComputeClient uses by default (lowest per-call "
        "overhead). 'hypercorn': HTTP/2 + HTTP/1.1, for HTTP-only clients that want HTTP/2 multiplexing (its "
        "pure-Python WebSocket framing costs more per stream frame). Both publish verified mTLS identities",
    )
    tls: TLSConfig = TLSConfig()

    # ---- models and devices --------------------------------------------------------------
    packs: list[Path] = Field(default_factory=list, description="Model pack directories to serve")
    verify_packs: Literal["full", "fingerprint"] = Field(
        "full", description="Pack verification at startup ('full' hashes every linear shard)"
    )
    rings: list[str] = Field(default_factory=lambda: ["K32A12C27", "K40A12", "K48A20", "K32A8"])
    device: str = Field("auto", description="Single device: auto|cpu|cuda|cuda:i (used when devices is empty)")
    devices: list[str] = Field(
        default_factory=list, description="Devices for multi-GPU placement, e.g. ['cuda:0','cuda:1']"
    )
    tp_devices: list[str] = Field(
        default_factory=list,
        description="Output-row tensor parallel (opt-in): split every linear's int8 weight by output rows over "
        "these devices in this order (e.g. ['cuda:0','cuda:1','cuda:2','cuda:3']); a trip's masked input is "
        "broadcast, each GPU computes its row slice and the slices are gathered in order into the same reply "
        "bytes as on one device. `devices` and `placement` are ignored when set. Empty (default) = off",
    )
    placement: Literal["single", "by_layer"] = Field(
        "by_layer", description="How linears are spread over `devices` (contiguous layer ranges by bytes)"
    )
    row_shard: str = Field(
        "0/1",
        description="Row split over several providers (opt-in): 'i/n' = this service loads only output-row "
        "slice i of n of every int8 weight (boundaries from the row count and n alone, pgw.core.rowsplit) and "
        "computes that slice of every product. A client sends each trip's masked input to all n providers and "
        "puts the replies together in row order; it must name the shard it expects ('PGW-Row-Shard: i/n') on "
        "every compute, stream and lane/open request, and a request naming another layout is refused. "
        "Provider-assisted mask generation and the fused schedule are not served by a shard. '0/1' (default) = "
        "the whole model",
    )
    backend: Literal["auto", "cuda_int8", "cpu_int8", "cpu_f64", "cpu_f32"] = "auto"
    masked_head: Literal["off", "also", "only"] = Field(
        "off", description="The LM head as a masked linear (opt-in; pgw.engine.masked_head): 'off' (default); 'also' "
        "= every pack is also served under its derived masked-head fingerprint (SHA-256('pgw/v1/masked-lm-head' || "
        "fingerprint)), the layers' kernels shared, plus one linear '<num_layers>.lm_head' of shape (vocab, hidden): "
        "the pack's plain head (hash-checked) quantized per row to int8 by this service. 'only' = the derived entry "
        "alone. The service sees one more masked call per pass, of public shape; gateways opt in with "
        "head_mode = 'provider_int8'. Needs the pack's plain head tensor (lm_head, or embed_tokens when tied)",
    )
    cache_float_weights: bool = Field(True, description="CPU float backends keep float weight copies")
    warmup: bool = Field(True, description="Run one dummy product per linear at startup")
    cuda_graphs: bool = Field(
        False,
        description="CUDA devices: replay captured CUDA graphs for small calls (rows * K/8 <= the largest of "
        "`cuda_graph_buckets`), one graph per (linear, K, bucket), captured at warm-up or on first use and checked "
        "against the eager result. "
        "Off by default: capture is unreliable on some torch builds (2.11 + T4). "
        "Falls back to eager per shape if a capture fails. No effect on CPU",
    )
    triton_gemv: bool = Field(
        True,
        description="CUDA devices: serve calls with K <= 32 and at most 16 rows (decode, speculative verify) with the "
        "fused Triton ring GEMV (one kernel, wrapping 32-bit integer arithmetic, bit-identical results). Used only "
        "if triton imports and a startup self-check against the digit-GEMM path passes on the device; the first call "
        "per (linear, K, rows) is cross-checked too. false = always use the digit-GEMM path. No effect on CPU",
    )
    cuda_graph_buckets: list[int] = Field(
        default_factory=lambda: [32, 64, 128],
        description="Padded GEMM row counts that get a CUDA graph (multiples of 32). With K=32 (4 byte planes) "
        "32/64/128 cover up to 8/16/32 rows",
    )

    # ---- batching / scheduling -----------------------------------------------------------
    batch_window_ms: float = Field(
        0.0, ge=0,
        description="Extra wait to coalesce rows for one linear. 0 (default) = no idle wait: a batch is sent to its "
        "device queue at once and keeps accepting rows until a worker picks it up, so batching still happens "
        "under load without adding latency to every round trip.",
    )
    max_batch_rows: int = Field(4096, gt=0)
    cpu_workers: int = Field(2, gt=0, description="Concurrent kernel executions on the CPU device")
    gpu_workers_per_device: int = Field(1, gt=0, description="Concurrent kernel executions per GPU")
    max_queued_rows: int = Field(1 << 20, gt=0, description="Above this many queued rows, reply 'unavailable'")
    batch_inline_max_rows: int = Field(
        8, ge=0,
        description="Run batches of at most this many rows (decode and speculative-verify calls) directly on the "
        "event loop when their device is completely idle: saves the kernel pool's two thread hand-offs (measured "
        "0.2-0.4 ms per call) at the cost of blocking the loop for that kernel's time. A busy device always queues "
        "and coalesces in the pool. 0 = always use the pool",
    )
    codec_offload_bytes: int = Field(
        1 << 20, ge=0, description="Payloads above this size are (un)packed in a worker thread"
    )

    # ---- limits / admission --------------------------------------------------------------
    max_request_bytes: int = Field(256 << 20, gt=4096)
    max_items: int = Field(256, gt=0)
    max_rows_per_item: int = Field(8192, gt=0)
    stream_channel: bool = Field(
        True, description="Serve the persistent WebSocket compute channel /pgw/v1/stream (lower per-call overhead "
        "than one HTTP request per call; same authentication, limits and checks)",
    )
    max_inflight_requests: int = Field(256, gt=0, description="Above this, reply 'unavailable'")
    max_inflight_bytes: int = Field(
        1 << 30, gt=0,
        description="Request-body bytes buffered at once across all connections; checked against Content-Length "
        "before a body is read (a refused request gets 'unavailable' + Retry-After, nothing is buffered)",
    )
    max_deadline_s: float | None = Field(120.0, gt=0, description="Server-side cap on compute time per request")
    tenant_max_inflight: int | None = Field(None, gt=0, description="Per-tenant concurrent request cap")
    tenant_rows_per_s: float | None = Field(None, gt=0, description="Per-tenant row rate (token bucket)")
    tenant_burst_rows: int | None = Field(None, gt=0, description="Token bucket size (default: 2 s of rate)")
    retry_after_s: float = Field(1.0, ge=0, description="Retry-After hint for 'unavailable' replies")

    # ---- auth ----------------------------------------------------------------------------
    tokens_file: Path | None = Field(None, description="Tenant tokens: lines 'tenant_id:sha256(token)'")
    mtls_tenants_file: Path | None = Field(
        None, description="Client certificate subjects: lines 'tenant_id:<subject or CN>'"
    )
    trusted_client_cert_header: str | None = Field(
        None,
        description="Header carrying the verified client-cert subject from a TLS-terminating proxy. "
        "Only set when every request passes through that proxy.",
    )
    allow_unauthenticated: bool = Field(False, description="Dev only")
    require_client_cert_for_compute: bool | None = Field(
        None,
        description="Compute and model calls need a verified client certificate mapped to the token's tenant; a "
        "token alone gets 403 unless it was issued token-only (enrolled without a CSR, or 'pgw service token create "
        "--token-only'). The TLS layer keeps client certificates optional so enrollment, renewal and probes work "
        "without one. Off unless set to true (None = off; it never turns on implicitly). When on, needs verifiable "
        "client certificates (tls.ca_file or trusted_client_cert_header) and mtls_tenants_file (so the "
        "certificate-to-tenant mappings written at enrollment survive restarts)",
    )
    trusted_client_cert_pem_header: str | None = Field(
        None,
        description="Header carrying the verified client certificate itself (URL-encoded PEM, e.g. nginx "
        "$ssl_client_escaped_cert) from the TLS-terminating proxy that sets trusted_client_cert_header. Certificate "
        "renewal behind such a proxy needs it (the renewed certificate must be the one presented in the handshake). "
        "Only set when every request passes through that proxy.",
    )
    tokens_reload_interval_s: float = Field(
        2.0, gt=0, description="How often (at most) tokens_file is checked for changes (revocations take effect "
        "and channels of revoked tokens close within this interval)",
    )

    # ---- provisioning (pgw.service.provision: /pgw/v1/provision/...) --------------------------
    provision: bool = Field(
        False, description="Serve /pgw/v1/provision/... to authenticated tenants: the public, non-secret artifacts "
        "of the served packs (manifest, plain tensors, scales/biases, tokenizer, int8 weights) and pks-v3 hint "
        "operands H = W8 A for customer-chosen seeds (the client verifies them; pgw.provision). Off by default; the "
        "pack directories must hold the plain tensors and tokenizer files",
    )
    provision_max_jobs: int = Field(4, ge=1, description="Concurrent hint jobs (all tenants; 2 per tenant)")
    provision_job_ttl_s: float = Field(6 * 3600.0, gt=0, description="Idle hint jobs expire after this")
    provision_chunk_mb: int = Field(8, ge=1, le=64, description="Artifact chunk size (MiB)")

    # ---- enrollment (pgw service enroll ..., POST /pgw/v1/enroll) --------------------------
    enrollment_file: Path | None = Field(
        None, description="Enrollment records (JSON, 0600; only hashes of the code secrets). Setting it enables "
        "POST /pgw/v1/enroll; needs tokens_file and public_url",
    )
    public_url: str | None = Field(
        None, description="Base URL gateways use to reach this service (https), written into enrollment codes",
    )
    endpoints: list[dict[str, object]] | None = Field(
        None, description="Region routing (docs/sdk/wan.md): the provider endpoints an enrolled client may use, "
        "written into the SDK enrollment response: a list of {region, url (https://host:port), models (pack "
        "fingerprints; empty = all), priority}. Every endpoint must present a certificate from the same CA as this "
        "service and accept this deployment's credentials (shared accounts / client-issuing CA). None = this "
        "service only",
    )
    endpoint_directory_key: str | None = Field(
        None, description="Signed endpoint directory (docs/operations/placement.md): the Ed25519 public key (64 hex "
        "digits) of the placement controller's directory signing key. Set: new SDK keys pin it (key format 2) and "
        "the SDK enrollment response carries it. None = no signed directory (version-1 keys, unchanged)",
    )
    endpoint_directory_file: Path | None = Field(
        None, description="The current signed endpoint directory, written by the placement controller, served "
        "verbatim at GET /pgw/v1/endpoints/directory to authenticated clients (re-read when it changes)",
    )
    demand_reports: bool = Field(
        False, description="Accept content-free demand reports (POST /pgw/v1/placement/report: model, endpoint "
        "label, RTT bucket, peak streams; pgw.placement.telemetry) and aggregate them per hour; the source address "
        "is mapped to a coarse region and dropped",
    )
    demand_regions_file: Path | None = Field(
        None, description="JSON object {CIDR prefix: region label} for the demand reports' coarse region (e.g. a "
        "GeoIP database cut at /20 or coarser); unknown addresses count as 'unknown'",
    )
    demand_k_min: int = Field(5, ge=2, description="Demand aggregates with fewer installations are suppressed")
    demand_retention_days: float = Field(30.0, gt=0, le=400, description="Demand aggregates are deleted after this")
    demand_export_token_sha256: list[str] | None = Field(
        None, description="SHA-256 (hex) of the bearer token(s) of the placement controller for GET "
        "/pgw/v1/placement/aggregates (none = the aggregates are not exported)",
    )
    enrollment_ca_file: Path | None = Field(
        None, description="PEM certificate of the CA that issued this service's TLS certificate. Its SHA-256 goes "
        "into enrollment codes (gateways pin it on first contact) and enrolled gateways receive it as service CA",
    )
    enrollment_audit_file: Path | None = Field(
        None, description="Append-only JSON-lines audit of enrollment attempts (never secrets or tokens; default: "
        "<enrollment_file>.audit.jsonl)",
    )
    enrollment_rate_limit_per_minute: int = Field(
        10, ge=1, description="Failed enrollment and certificate-renewal attempts per client IP per minute (behind a "
        "reverse proxy set PGW_TRUSTED_PROXY_CIDRS); at most 300 failures per minute from all addresses together",
    )
    client_issuing_ca_cert_file: Path | None = Field(
        None, description="Optional CA certificate (PEM) used to sign gateway client certificates at enrollment "
        "(when the gateway sends a CSR). Needs client_issuing_ca_key_file",
    )
    client_issuing_ca_key_file: Path | None = Field(
        None, description="Private key (PEM, 0600) of client_issuing_ca_cert_file",
    )
    client_cert_validity_days: float = Field(
        30.0, gt=0, le=397, description="Lifetime of client certificates signed at enrollment",
    )

    # ---- accounts: organisations, SDK keys, usage (pgw.service.accounts) -------------------
    accounts_db: Path | None = Field(
        None, description="SQLite database (WAL, 0600) of organisations, SDK keys, installations, usage and the "
        "audit log. Setting it enables POST /pgw/v1/sdk/enroll and GET /pgw/v1/sdk/usage (SDK keys, managed with "
        "'pgw service keys ...'); needs tokens_file and public_url (and enrollment_ca_file for an https URL)",
    )
    sdk_key_env: str = Field("live", pattern=r"^[a-z][a-z0-9]{0,15}$",
                             description="Environment label written into new SDK keys (pgw_<env>_...)")
    accounts_admin_api: bool = Field(
        False, description="Serve the accounts admin API under /pgw/v1/admin (organisations, keys, usage, audit; "
        "admin bearer tokens only). Off by default",
    )
    accounts_admin_token_sha256: list[str] = Field(
        default_factory=list, description="SHA-256 (hex) of bootstrap admin tokens (global scope) for the admin API; "
        "the tokens themselves are never stored. Tokens made with 'pgw service admin-token create' live in the "
        "database instead",
    )
    accounts_refresh_s: float = Field(
        2.0, gt=0, le=60, description="How often keys, revocations and quotas are re-read from accounts_db (a key "
        "revoked by another process is refused within this interval)",
    )
    accounts_flush_s: float = Field(5.0, gt=0, le=300, description="How often metered usage is written to accounts_db")
    accounts_request_log_days: int = Field(
        30, ge=0, le=400, description="Days the content-free request log (time, key, model, token counts, latency, "
        "status, the client's integrity verdict; reported by the client library, never any content) is kept; "
        "0 = do not record it",
    )
    accounts_report_records_per_s: float = Field(
        20.0, gt=0, description="Request records per second one SDK key may report (POST /pgw/v1/sdk/report; burst "
        "4096): bounds how fast one tenant can grow the request log; more is refused with 429 and the client keeps "
        "the records for its next send",
    )
    sdk_enrolls_per_key_per_hour: int = Field(
        60, ge=1, description="Successful POST /pgw/v1/sdk/enroll calls per SDK key per hour (each one makes a new "
        "installation); failed attempts are limited per address by enrollment_rate_limit_per_minute",
    )

    # ---- trip lane (chat-speed plan; WP-A0 scaffold) ----------------------------------------
    # Every default is today's behaviour; a value other than the default is refused while the field is
    # listed in PENDING_SPEED_SETTINGS (not built yet).
    lane: Literal["off", "uds", "tcp"] = Field(
        "off", description="Native trip lane next to the stream channel (binary header, same masked bytes, CUDA-graph "
        "replay for rows 1..lane_max_rows). 'off' (default) = no lane; 'uds' = a Unix domain socket at lane_socket "
        "(peer credentials checked); 'tcp' = lane_port on the service's host address, TLS 1.3 only with the service's "
        "own certificate (tls.cert_file / tls.key_file, unencrypted key); client certificates are verified against "
        "tls.ca_file (required with tls.require_client_cert) and a ticket asked for with a client certificate opens "
        "only a connection presenting that certificate",
    )
    lane_socket: Path | None = Field(None, description="Unix domain socket path of the lane (lane = 'uds')")
    lane_port: int | None = Field(None, ge=0, le=65535, description="TCP port of the lane (lane = 'tcp'; 0 = any "
                                  "free port, announced in each ticket)")
    lane_advertised_port: int | None = Field(
        None, ge=1, le=65535,
        description="Port written into lane tickets instead of the listening lane_port, for hosts that publish the "
        "lane through a port mapping (RunPod, Docker -p): clients connect to the service URL's host "
        "on this port. None (default) = the listening port",
    )
    lane_max_rows: int = Field(
        8, ge=1, le=8, description="Largest rows per item the lane serves; bigger calls use the stream channel",
    )
    lane_stripes: int = Field(
        0, ge=0, le=8, description="Striping of the TCP lane (lane = 'tcp'), opt-in: the most TLS connections one "
        "lane session's message bodies may be carried over at once, for network paths that limit each TCP "
        "connection (AWS outside a placement group: about 5 Gbit/s per flow). 0 or 1 (default) = no striping; "
        "'on' = 4; 2..8 = that many. The ticket then offers it and a client that asks (PGW_LANE_STRIPES / "
        "lane_stripes) opens that many connections per session, each its own TLS 1.3 connection with the same "
        "certificate checks, joined with a secret sent inside the session's first connection; each counts against "
        "max_inflight_requests connections. The bytes of every message are unchanged and how a body is cut "
        "depends on its length alone; clients that do not ask are served on one connection as before",
    )
    latency_profile: Literal["auto", "on", "off"] = Field(
        "auto", description="Low-latency machine settings of the trip lane, applied at start by 'pgw service serve' "
        "(timing only; nothing on the wire changes): the lane polls a connection for its next request for 1000 us "
        "before blocking (PGW_SERVICE_LANE_READ_SPIN_US, when that variable is not set; one busy core per "
        "connection while it answers), the CPUs' idle states are held at 0 (/dev/cpu_dma_latency; needs root, "
        "reported once when not permitted), the interrupt coalescing of the default route's network card is turned "
        "off (more interrupts under bulk traffic) and sockets busy-poll for 50 us (net.core.busy_read / busy_poll; "
        "kernel CPU time while a socket waits); the last two need root or CAP_NET_ADMIN (either one in effect is "
        "enough), keep their previous values and their holders in /run/pgw/net-tune.json (put back when the service "
        "stops and no other pgw process holds them, and by 'off'), and have the client's switches "
        "(PGW_NIC_COALESCE=0, PGW_BUSY_POLL=0, PGW_BUSY_POLL_US). A service that is not root logs one line with the "
        "root command to run once on the host ('sudo pgw sdk hold-idle --install') and /readyz shows "
        "latency_profile.network. 'auto' (default) = when a lane is configured (lane != 'off'): the idle-state "
        "hold and the network settings on any host (they use no CPU at rest), the lane's poll only on a host with "
        "at least 8 CPUs; 'on' = everything, always; 'off' = never (the previous behaviour)",
    )

    # ---- bulk maskgen channel (pgw.hemask.bulk) -------------------------------------------
    maskgen_bulk_port: int | None = Field(
        None, ge=0, le=65535, description="Port of the bulk maskgen channel: the /pgw/v1/maskgen messages over "
        "threaded TLS sockets (same certificate, authentication, admission and GPU path; several times the HTTP "
        "route's throughput for encrypted mask generation). Off (None) by default. Plain TCP only when the main "
        "listener has no TLS and binds a loopback address",
    )
    maskgen_bulk_max_conns: int = Field(16, ge=1, le=1024, description="Open bulk maskgen connections at most")

    # ---- lifecycle / misc ----------------------------------------------------------------
    drain_timeout_s: float = Field(30.0, ge=0, description="Max wait for in-flight work on shutdown")
    metrics_enabled: bool = True
    server_name: str = "pgw-service"

    @field_validator("lane_stripes", mode="before")
    @classmethod
    def _lane_stripes_words(cls, v: Any) -> Any:
        if isinstance(v, str):
            w = v.strip().lower()
            if w in ("", "off", "false", "no"):
                return 0
            if w in ("on", "true", "yes"):
                return 4
        return v

    @field_validator("row_shard")
    @classmethod
    def _row_shard(cls, v: str) -> str:
        from pgw.core.rowsplit import format_row_shard, parse_row_shard

        return format_row_shard(parse_row_shard(v))

    @field_validator("rings")
    @classmethod
    def _valid_rings(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for name in v:
            try:
                p = RingParams.from_name(name)
            except PGWError as exc:
                raise ValueError(exc.message) from exc
            if p.name not in out:
                out.append(p.name)
        if not out:
            raise ValueError("at least one ring must be served")
        return out

    @field_validator("endpoint_directory_key")
    @classmethod
    def _directory_key(cls, v: str | None) -> str | None:
        if v is None:
            return None
        from pgw.sdk.directory import load_public_key

        return load_public_key(v).hex()

    @field_validator("endpoints")
    @classmethod
    def _endpoints(cls, v: list[dict[str, object]] | None) -> list[dict[str, object]] | None:
        if v is None:
            return None
        from pgw.sdk.regions import parse_endpoints

        parse_endpoints(v)  # the client's own validation: refuse a list every client would refuse
        return v

    @field_validator("cuda_graph_buckets")
    @classmethod
    def _valid_buckets(cls, v: list[int]) -> list[int]:
        from pgw.service.gpu_exec import validate_buckets

        try:
            return list(validate_buckets(v))
        except PGWError as exc:
            raise ValueError(exc.message) from exc

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.tls.require_client_cert and (not self.tls.enabled or self.tls.ca_file is None):
            raise ValueError("tls.require_client_cert needs tls.cert_file, tls.key_file and tls.ca_file")
        if (
            self.mtls_tenants_file is not None
            and not self.trusted_client_cert_header
            and (not self.tls.enabled or self.tls.ca_file is None)
        ):
            raise ValueError(
                "mtls_tenants_file needs verified client certificates: set tls.cert_file, tls.key_file and "
                "tls.ca_file (native mTLS) or trusted_client_cert_header (TLS-terminating proxy)"
            )
        if (
            self.require_client_cert_for_compute
            and not self.trusted_client_cert_header
            and (not self.tls.enabled or self.tls.ca_file is None)
        ):
            raise ValueError("require_client_cert_for_compute needs verified client certificates: set "
                             "tls.cert_file, tls.key_file and tls.ca_file, or trusted_client_cert_header")
        if self.require_client_cert_for_compute and self.mtls_tenants_file is None:
            raise ValueError("require_client_cert_for_compute needs mtls_tenants_file: without it the "
                             "certificate-to-tenant mappings made at enrollment are lost on restart and every "
                             "enrolled gateway's compute calls are refused")
        if self.trusted_client_cert_pem_header and not self.trusted_client_cert_header:
            raise ValueError("trusted_client_cert_pem_header needs trusted_client_cert_header (the same proxy)")
        if (self.client_issuing_ca_cert_file is None) != (self.client_issuing_ca_key_file is None):
            raise ValueError("client_issuing_ca_cert_file and client_issuing_ca_key_file must be set together")
        if self.public_url is not None:
            from pgw.enroll.code import validate_service_url

            try:
                validate_service_url(self.public_url)
            except PGWError as exc:
                raise ValueError(f"public_url: {exc.message}") from exc
        if self.enrollment_file is not None:
            if self.tokens_file is None:
                raise ValueError("enrollment_file needs tokens_file (enrolled gateways get a tenant token)")
            if self.public_url is None:
                raise ValueError("enrollment_file needs public_url (the URL written into enrollment codes)")
            if self.public_url.startswith("https://") and self.enrollment_ca_file is None:
                raise ValueError("enrollment_file with an https public_url needs enrollment_ca_file (the CA "
                                 "gateways pin on first contact)")
        if self.accounts_db is not None:
            if self.tokens_file is None:
                raise ValueError("accounts_db needs tokens_file (SDK installations get a tenant token)")
            if self.public_url is None:
                raise ValueError("accounts_db needs public_url (the URL written into SDK keys)")
            if self.public_url.startswith("https://") and self.enrollment_ca_file is None:
                raise ValueError("accounts_db with an https public_url needs enrollment_ca_file (the CA SDK keys pin)")
        import re as _re

        for h in self.accounts_admin_token_sha256:
            if not _re.fullmatch(r"[0-9a-f]{64}", h):
                raise ValueError("accounts_admin_token_sha256 entries must be 64 lowercase hex digits")
        if self.accounts_admin_api and self.accounts_db is None:
            raise ValueError("accounts_admin_api needs accounts_db")
        if self.metrics_port is not None and self.metrics_port == self.port and self.port != 0:
            raise ValueError("metrics_port must differ from port")
        if self.web_public_url is not None:
            from pgw.enroll.code import validate_service_url

            try:
                validate_service_url(self.web_public_url)
            except PGWError as exc:
                raise ValueError(f"web_public_url: {exc.message}") from exc
        if self.web_listener is not False and self.web_port != 0:
            # with web_listener unset the listener may never start: only a clash the operator wrote is an error
            taken = {"port": self.port, "metrics_port": self.metrics_port, "maskgen_bulk_port": self.maskgen_bulk_port,
                     "lane_port": self.lane_port if self.lane == "tcp" else None}
            clash = [k for k, v in taken.items() if v == self.web_port]
            if clash and (self.web_listener or "web_port" in self.model_fields_set):
                raise ValueError(f"web_port must differ from {clash[0]}")
        for name, package in PENDING_SPEED_SETTINGS.items():
            value = getattr(self, name)
            if value != type(self).model_fields[name].default:
                raise ValueError(f"{name}={value!r} is not available in this build (pending {package}); "
                                 "leave it at its default")
        if self.maskgen_bulk_port is not None:
            if self.maskgen_bulk_port == self.port and self.port != 0:
                raise ValueError("maskgen_bulk_port must differ from port")
            if not self.tls.enabled and self.host.strip("[]") not in ("127.0.0.1", "::1", "localhost"):
                raise ValueError("maskgen_bulk_port without TLS is only allowed on a loopback host")
        if self.lane == "uds" and self.lane_socket is None:
            raise ValueError("lane = 'uds' needs lane_socket")
        if self.lane == "tcp":
            if self.lane_port is None:
                raise ValueError("lane = 'tcp' needs lane_port")
            if not self.tls.enabled:
                raise ValueError("lane = 'tcp' needs TLS (tls.cert_file and tls.key_file): the lane is never plain TCP")
            if self.lane_port == self.port and self.port != 0:
                raise ValueError("lane_port must differ from port")
        return self

    def web_listener_on(self, platform_mounted: bool) -> bool:
        """Whether the web listener runs: the platform is mounted, TLS is on, and either ``web_listener`` is true
        or (unset) the main listener verifies client certificates, i.e. sends a certificate request."""
        if not platform_mounted or not self.tls.enabled or self.web_listener is False:
            return False
        return bool(self.web_listener) or self.tls.ca_file is not None

    def web_base_url(self, platform_mounted: bool = True) -> str | None:
        """The address browsers use: ``web_public_url``; else ``public_url`` with ``web_port`` when the web listener
        runs; else ``public_url`` (the platform is on the main listener)."""
        if self.web_public_url:
            return self.web_public_url.rstrip("/")
        if self.public_url is None:
            return None
        if not self.web_listener_on(platform_mounted) or self.web_port == 0:
            return self.public_url.rstrip("/")
        from urllib.parse import urlsplit

        u = urlsplit(self.public_url)
        host = f"[{u.hostname}]" if ":" in (u.hostname or "") else (u.hostname or "")
        return f"{u.scheme}://{host}:{self.web_port}{u.path}".rstrip("/")

    @property
    def compute_requires_client_cert(self) -> bool:
        """Effective ``require_client_cert_for_compute``: on only when explicitly set to true."""
        return bool(self.require_client_cert_for_compute)

    @property
    def ring_params(self) -> list[RingParams]:
        """Parsed served rings."""
        return [RingParams.from_name(r) for r in self.rings]

    @property
    def device_list(self) -> list[str]:
        """Devices used for placement (``devices`` or ``[device]``)."""
        return list(self.devices) if self.devices else [self.device]

"""Wiring helpers: settings -> packs, generators, sink and scheduler (used by the CLI and services)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Literal

from pgw.core.errors import ConfigError
from pgw.factory.config import FactorySettings
from pgw.factory.generator import MaskGenerator
from pgw.factory.governor import Throttle
from pgw.factory.scheduler import FactoryScheduler
from pgw.factory.sinks import ExportSink, StoreSink, load_recipient_public_key

__all__ = [
    "build_generators", "build_scheduler", "build_sink", "key_provider_from_settings", "open_packs", "open_store",
    "watch_client_cert",
]

log = logging.getLogger(__name__)


def key_provider_from_settings(ms: Any) -> Any:
    """Construct the KEK provider configured in :class:`pgw.maskstore.MaskStoreSettings`."""
    from pgw.maskstore import keys

    kind = ms.key_provider
    if kind == "file":
        if ms.key_file is None:
            raise ConfigError("PGW_MASKSTORE_KEY_FILE is required for the 'file' key provider")
        return keys.FileKeyProvider(ms.key_file)
    if kind == "env":
        return keys.EnvKeyProvider(ms.key_env_var)
    if kind == "pkcs11":
        if not (ms.pkcs11_module and ms.pkcs11_token_label and ms.pkcs11_key_label):
            raise ConfigError("pkcs11 key provider needs module, token label and key label")
        return keys.Pkcs11KeyProvider(ms.pkcs11_module, ms.pkcs11_token_label, ms.pkcs11_key_label,
                                      pin=os.environ.get("PGW_MASKSTORE_PKCS11_PIN"))
    if kind == "kms":
        if not ms.kms_key_uri:
            raise ConfigError("kms key provider needs PGW_MASKSTORE_KMS_KEY_URI")
        return keys.KmsKeyProvider(ms.kms_key_uri)
    raise ConfigError(f"unknown key provider {kind!r}")  # pragma: no cover - pydantic validates


def open_store(store_settings: Any = None, **overrides: Any) -> Any:
    """Open the customer's :class:`pgw.maskstore.MaskStore` from ``PGW_MASKSTORE_*`` (+ overrides)."""
    from pgw.maskstore import MaskStore, MaskStoreSettings

    ms = store_settings if store_settings is not None else MaskStoreSettings(**overrides)
    if store_settings is not None and overrides:
        ms = ms.model_copy(update=overrides)
    return MaskStore(ms, key_provider_from_settings(ms))


def open_packs(settings: FactorySettings) -> list[Any]:
    """Open every configured pack with ``components=("linears",)`` and full verification (``masked_head``: wrapped
    in :class:`pgw.engine.masked_head.MaskedHeadPack`, whose head is derived from the hash-checked plain head)."""
    from pgw.modelpack import ModelPack

    packs = []
    # fused2 folds the norm gains into its weights: it needs the pack's plain tensors too
    comps: tuple[Literal["linears"]] | None = (
        None if getattr(settings, "schedule", "standard") == "fused2" else ("linears",))
    stream = getattr(settings, "factory_weights", "pack") == "stream"
    for p in settings.all_pack_paths:
        if stream:  # the weight-free gateway pack: every byte checked against the pin; W8 comes per pass
            from pgw.provision.pack import GatewayPack

            pack: Any = GatewayPack.open_gateway(p, verify="full", expected_fingerprint=settings.pack_fingerprint)
        else:
            pack = ModelPack.open(p, verify="full", components=comps,
                                  expected_fingerprint=getattr(settings, "pack_fingerprint", None))
        if getattr(settings, "masked_head", False):
            from pgw.engine.masked_head import MaskedHeadPack

            base_fp = pack.short_fingerprint
            pack = MaskedHeadPack(pack)
            log.info("factory: masked LM head on: masks for %s (derived from %s)", pack.short_fingerprint, base_fp)
        log.info("factory loaded pack %s (%s) from %s", pack.name, pack.short_fingerprint, Path(p).name)
        packs.append(pack)
    return packs


def build_generators(settings: FactorySettings, packs: list[Any], throttle: Throttle | None = None, *,
                     worker_index: int = 0, workers: int = 1) -> dict[tuple[str, str], MaskGenerator]:
    """One :class:`MaskGenerator` per ``(pack, ring)``. Rings a pack cannot decode are rejected.

    ``worker_index``/``workers``: position in a :mod:`pgw.factory.fleet` (which compute service of
    ``he_service_urls`` this worker starts on).

    ``schedule = "fused2"``: one :class:`pgw.factory.fused2_gen.Fused2MaskGenerator` per ``(pack, ring)`` instead
    (fused2 pair-mask segments under the fused2 lane fingerprint), see :func:`build_fused2_generators`."""
    if getattr(settings, "schedule", "standard") == "fused2":
        return build_fused2_generators(settings, packs, worker_index=worker_index, workers=workers)
    gens: dict[tuple[str, str], MaskGenerator] = {}
    for pack in packs:
        for ring in settings.ring_names:
            remote = (build_he_backend(settings, pack, ring, worker_index=worker_index, workers=workers)
                      if settings.he_urls else None)
            stream = getattr(settings, "factory_weights", "pack") == "stream"
            g = MaskGenerator(pack, ring, device=settings.device, backend=settings.backend, throttle=throttle,
                              pipeline=settings.pipeline, memory_fraction=settings.gpu_memory_fraction,
                              self_check_rows=settings.self_check_rows, remote=remote,
                              gpu_prng=None if settings.gpu_prng == "auto" else bool(settings.gpu_prng),
                              skip_kinds=settings.skip_kinds,
                              check_field=None if settings.effective_check_field == "ring"
                              else settings.effective_check_field,
                              weights="stream" if stream else "pack")
            if stream:
                g.attach_check_source(build_check_stock(settings, pack, g))
            if g.key in gens:
                raise ConfigError(f"duplicate pack/ring {pack.name}/{ring}")
            gens[g.key] = g
    if settings.mask_service:  # bit-exact start-up check on the device; refuses to start on a mismatch
        from pgw.factory.mask_service import prepare_mask_service

        prepare_mask_service(settings, gens)
    return gens


def check_stock_root(settings: FactorySettings) -> Path:
    """The weight-free factory's stock directory (``check_stock_dir``, else
    ``<state_dir or store root>/check-stock``)."""
    if settings.check_stock_dir is not None:
        return Path(settings.check_stock_dir)
    if settings.state_dir is not None:
        return Path(settings.state_dir) / "check-stock"
    from pgw.maskstore import MaskStoreSettings

    return Path(MaskStoreSettings().root) / "check-stock"


def weight_source_factory(settings: FactorySettings, pack: Any) -> Any:
    """``() -> StreamedWeights`` for one pass of a weight-free factory (``weights_source``; every source untrusted,
    every tensor checked against the gateway pack's pinned manifest)."""
    from pgw.provision.client import weight_source

    gpack = getattr(pack, "base", pack)  # MaskedHeadPack -> the gateway pack (the head comes from its plain head)
    kind = settings.weights_source
    if kind == "dir":
        return lambda: weight_source(gpack, full_dir=settings.weights_dir)
    if kind == "hf":
        work = check_stock_root(settings) / f".hf-{os.getpid()}"
        return lambda: weight_source(gpack, hf_repo=settings.weights_hf_repo, hf_revision=settings.weights_hf_revision,
                                     work_dir=work)
    from pgw.provision.session import ProvisionSession

    url = settings.he_urls[0]
    tok = Path(settings.he_token_file).read_text().strip() if settings.he_token_file is not None else None

    def open_provider() -> Any:
        ps = ProvisionSession(base_url=url, token=tok, ca_file=settings.he_ca_file,
                              client_cert_file=settings.he_client_cert_file,
                              client_key_file=settings.he_client_key_file, timeout_s=settings.he_timeout_s)
        src = weight_source(gpack, session=ps)
        src._on_close = ps.close  # the session belongs to this pass
        return src

    return open_provider


def build_check_stock(settings: FactorySettings, pack: Any, gen: MaskGenerator) -> Any:
    """The :class:`pgw.factory.checkstock.CheckStock` of one weight-free generator: under the mask store's KEK
    provider, sized by ``check_stock_*``, refilled from ``weights_source``. Starts the first pass in the background
    when the stock is below its low-water marks."""
    from pgw.factory.checkstock import CheckStock
    from pgw.maskstore import MaskStoreSettings

    kp = key_provider_from_settings(MaskStoreSettings())
    checks = settings.checks if settings.checks is not None else gen.checks_for()
    seg_lw, prv_lw = settings.stock_low_water
    root = check_stock_root(settings) / f"{gen.fingerprint[:16]}-{gen.ring.name}"
    stock = CheckStock(root, kp, fingerprint=gen.fingerprint, ring=gen.ring, check_field=gen.check_field,
                       checks=checks, linears=gen.stock_linears(), source=weight_source_factory(settings, pack),
                       target_segments=settings.check_stock_segments, low_water_segments=seg_lw,
                       target_private=settings.check_stock_private, low_water_private=prv_lw,
                       wait_s=settings.check_stock_wait_s)
    c = stock.counts()
    log.info("factory: weight-free (factory_weights=stream): check stock %s holds %d segment set(s) and %d private "
             "set(s); W8 from %s per pass", root, c["segment"], c["private"], settings.weights_source)
    stock.maybe_refill()
    return stock


def build_fused2_generators(settings: FactorySettings, packs: list[Any], *, worker_index: int = 0,
                            workers: int = 1) -> dict[tuple[str, str], Any]:
    """fused2 generators (opt-in): the public fused2 weights of each pack (derived like the gateway's and the
    service's, ``fused2_migrate_bits``, or ``fused2_weights_path``), keyed by ``(fused2 lane fingerprint, ring)``.
    Plain CPU / GPU products, or with ``he_service_url`` the encrypted factory by digit decomposition
    (:mod:`pgw.factory.fused2_he`). ``mask_service``: the bit-exact start-up check before the first segment."""
    from pgw.engine.fused2 import Fused2Weights, migration_multipliers
    from pgw.factory.fused2_gen import Fused2MaskGenerator
    from pgw.service.fused2_lane import fused2_fingerprint

    gens: dict[tuple[str, str], Any] = {}
    vpath = getattr(settings, "fused2_variant_path", None)
    if vpath is not None and len(packs) != 1:
        raise ConfigError("fused2_variant_path serves one pack only")
    for pack in packs:
        if vpath is not None:  # a model variant: the hybrid tables (head folded, sigma off like the base's)
            from pgw.modelpack.variant import hybrid_weights, load_variant

            _v, sur = load_variant(vpath, base_fingerprint=str(pack.fingerprint))
            w = hybrid_weights(pack, sur, head=bool(getattr(settings, "fused2_head", False)),
                               bits=int(settings.fused2_migrate_bits), sigma=False,
                               cache_dir=getattr(settings, "fused2_tables_cache_dir", None))
        elif settings.fused2_weights_path is not None:
            w = Fused2Weights.load(settings.fused2_weights_path)
            if str(w.fingerprint) != str(pack.fingerprint):
                raise ConfigError("fused2_weights_path holds weights of another pack")
        else:
            bits = int(settings.fused2_migrate_bits)
            # sigma=False: masks and check vectors use w8 and hmul only (no SVDs per factory worker)
            head = bool(getattr(settings, "fused2_head", False))
            from pgw.modelpack.fused2_weights import derive_fused2_weights

            w = derive_fused2_weights(pack, multipliers=migration_multipliers(pack, bits, head=head) if bits else None,
                                      sigma=False, head=head, cache_dir=getattr(settings, "fused2_tables_cache_dir",
                                                                                None))
        for ring in settings.ring_names:
            fp = fused2_fingerprint(w, ring)
            want = getattr(settings, "fused2_expect_fingerprint", None)
            if want and fp != str(want).lower():
                raise ConfigError(f"fused2 factory: the tables derived here give lane fingerprint {fp[:12]}, but the "
                                  f"gateway reserves masks under {str(want)[:12]} (another model, variant or "
                                  "migration setting): refusing to make masks nobody can use")
            he = None
            if settings.he_urls:
                from pgw.core.ring import RingParams
                from pgw.factory.fused2_he import build_fused2_he

                he = build_fused2_he(settings, w, fp, RingParams.from_name(ring).k, worker_index=worker_index,
                                     workers=workers)
            dev = "cpu" if he is not None else settings.device
            g = Fused2MaskGenerator(w, ring, device=dev, backend=settings.backend if he is None else "auto",
                                    lane_fingerprint=fp, he=he, pack=pack,
                                    self_check_rows=settings.self_check_rows or 2,
                                    chunk_rows=int(settings.chunk_slots or 64))
            if g.key in gens:
                raise ConfigError(f"duplicate pack/ring {pack.name}/{ring}")
            gens[g.key] = g
            log.info("factory: fused2 masks for %s (lane %s, %s, %s)", pack.short_fingerprint, fp[:12], ring,
                     "encrypted digit split" if he is not None else g.device)
    if settings.mask_service:
        from pgw.factory.mask_service import prepare_mask_service

        prepare_mask_service(settings, gens)
    else:
        for g in gens.values():
            g.startup_check(rows=2, linears=8)  # products and p61 words vs independent references, once
    return gens


def build_he_backend(settings: FactorySettings, pack: Any, ring: str, *, worker_index: int = 0,
                     workers: int = 1) -> Any:
    """Encrypted mask generation for ``pack``: W8.r from the provider on MLWE ciphertexts (pgw.hemask).

    Builds the one-time hint W8.A locally on first use (minutes for 7B on CPU), then reuses it. With
    several ``he_service_urls`` the provider calls are sharded by segment
    (:class:`pgw.factory.fleet.SegmentShardedRemote`).
    """
    from pydantic import SecretStr

    from pgw.core.ring import RingParams
    from pgw.hemask.backend import HEMaskBackend, HintStore
    from pgw.hemask.client import RemoteMulmod64
    from pgw.wire import ClientConfig, ComputeClient

    urls = settings.he_urls
    assert urls
    token = None
    if settings.he_token_file is not None:
        token = SecretStr(Path(settings.he_token_file).read_text().strip())
    # The gateway's enrolled client certificate, when configured: a service that requires mTLS for compute
    # refuses the token alone.
    clients = [ComputeClient(ClientConfig(base_url=url, token=token, ca_file=settings.he_ca_file,
                                          client_cert_file=settings.he_client_cert_file,
                                          client_key_file=settings.he_client_key_file,
                                          request_timeout_s=settings.he_timeout_s,
                                          max_request_bytes=1 << 30)) for url in urls]
    if settings.he_client_cert_file is not None and settings.he_client_key_file is not None:
        watch_client_cert(settings.he_client_cert_file, settings.he_client_key_file)
    hint_root = settings.he_hint_dir or Path(settings.state_dir or ".") / "hemask"
    if getattr(settings, "he_scheme", "mlwe") == "pks-v3":
        return _build_pks_backend(settings, pack, ring, clients, Path(hint_root))
    from pgw.hemask.lwe import HEParams

    q_bits = HEParams(k=RingParams.from_name(ring).k, rank=settings.he_rank).q
    hints = HintStore.open_or_build(Path(hint_root), pack, settings.he_rank, q_bits)
    out = {s.id.key: s.out_features for s in pack.linear_specs()}
    he_params = HEParams(k=RingParams.from_name(ring).k, rank=settings.he_rank)
    norms = (getattr(hints, "meta", None) or {}).get("row_norms") if settings.he_wire_v2 else None
    # the bulk channel is per service: only with a single service URL
    bulk = build_bulk_client(settings, token) if len(urls) == 1 else None
    remotes = [RemoteMulmod64(c, pack.fingerprint, out, timeout_s=settings.he_timeout_s, q_bits=q_bits,
                              params=he_params if norms else None, row_norms=norms, wire_v2=settings.he_wire_v2,
                              bulk=bulk, bulk_split=settings.he_bulk_split)
               for c in clients]
    remote: Any = remotes[0]
    if len(remotes) > 1:
        from pgw.factory.fleet import SegmentShardedRemote

        remote = SegmentShardedRemote(remotes, start=worker_index, rotate=workers < len(remotes), names=urls)
    log.info("factory: encrypted mask generation for %s via %s (rank %d, hint %.2f GB)",
             pack.short_fingerprint, ", ".join(urls), settings.he_rank, hints.nbytes / 1e9)
    return HEMaskBackend(pack, RingParams.from_name(ring), hints, remote, groups_per_call=settings.he_groups_per_call,
                         max_inflight=settings.he_max_inflight, encrypt=settings.he_encrypt,
                         pipeline_depth=settings.he_pipeline_depth, decrypt=settings.he_decrypt,
                         hint_ntt_bytes=int(settings.he_hint_ntt_gb * 1e9))


def _build_pks_backend(settings: FactorySettings, pack: Any, ring: str, clients: list[Any], hint_root: Path) -> Any:
    """The pks-v3 backend (opt-in, acknowledged in the settings validator): compact hint built locally on first
    use from the pack and customer-chosen seeds, wire v3 to one compute service."""
    from pgw.core.ring import RingParams
    from pgw.hemask.pks_backend import PKSHintStore, PKSMaskBackend, RemotePKS, linear_keys

    if len(clients) != 1:
        raise ConfigError("he_scheme='pks-v3' supports one compute service (he_service_url)")
    skip = frozenset(settings.skip_kinds)
    mac_key = None
    key_file = getattr(settings, "he_hint_key_file", None)
    if key_file is not None:  # authenticates the hint store's meta.json (seeds, row norms, digests)
        from pgw.maskstore.keys import _read_key_file, write_key_file

        if not Path(key_file).exists():
            write_key_file(key_file)
            log.info("factory: created the hint key %s (keep it outside the hint directory)", key_file)
        mac_key = _read_key_file(Path(key_file))
    if getattr(settings, "he_hint_source", "local") in ("provider", "auto"):
        _provider_hint(settings, pack, hint_root, mac_key, linear_keys(pack, skip))
    try:
        store = PKSHintStore.open_or_build(hint_root, pack, only=linear_keys(pack, skip), mac_key=mac_key)
    except ConfigError as exc:
        if getattr(settings, "factory_weights", "pack") != "stream":
            raise
        # no W8 here to build a hint from: it is built at provisioning (provision(hint=...), pgw sdk prepare)
        raise ConfigError(f"factory_weights='stream' needs a complete pks-v3 hint store under {hint_root}, built at "
                          "provisioning from the streamed weights (the factory keeps no W8 to build it); "
                          f"re-provision the model ({exc.message})") from exc
    out = {s.id.key: s.out_features for s in pack.linear_specs()}
    remote = RemotePKS.http(clients[0], pack.fingerprint, out, store.a_seed, timeout_s=settings.he_timeout_s)
    log.info("factory: encrypted mask generation for %s via %s (scheme pks-v3, compact hint %.2f GB)",
             pack.short_fingerprint, settings.he_urls[0], store.nbytes / 1e9)
    return PKSMaskBackend(pack, RingParams.from_name(ring), store, remote, groups_per_call=settings.he_groups_per_call,
                          skip_kinds=skip)


def _provider_hint(settings: FactorySettings, pack: Any, hint_root: Path, mac_key: bytes | None,
                   keys: set[str]) -> None:
    """``he_hint_source = "provider"``: make sure a complete hint store exists, built from the provider's verified
    ``H`` (:func:`pgw.provision.client.ensure_provider_hint`) before any reply secret exists. Fails start-up with a
    clear :class:`ConfigError` when the provider cannot serve it (never a silent local build)."""
    from pgw.core.errors import IntegrityError, PGWError, ServiceUnavailableError
    from pgw.provision.client import ensure_provider_hint
    from pgw.provision.session import ProvisionSession

    if mac_key is None:
        raise ConfigError("he_hint_source='provider' needs he_hint_key_file (the store's metadata is authenticated)")
    url = settings.he_urls[0]
    token = Path(settings.he_token_file).read_text().strip() if settings.he_token_file is not None else None
    specs = {s.id.key: (int(s.out_features), int(s.in_features)) for s in pack.linear_specs() if s.id.key in keys}
    weights = {k: pack.load_linear(k).w8 for k in specs}
    ps = ProvisionSession(base_url=url, token=token, ca_file=settings.he_ca_file,
                          client_cert_file=settings.he_client_cert_file, client_key_file=settings.he_client_key_file,
                          timeout_s=max(60.0, float(settings.he_timeout_s)))
    try:
        ensure_provider_hint(hint_root, str(pack.fingerprint), specs, weights, ps, mac_key=mac_key,
                             auto=getattr(settings, "he_hint_source", "local") == "auto")
    except (IntegrityError, ServiceUnavailableError):
        raise  # a failed check (nothing stored), or the provider briefly unreachable (the factory retries)
    except PGWError as exc:
        raise ConfigError(f"he_hint_source='provider': the provider at {url} could not build the pks-v3 hint "
                          f"operand for {str(pack.fingerprint)[:12]} ({exc.message}); it must serve provisioning "
                          "(provision = true) and, for the fused schedule, fused2 maskgen; or use hint='local'"
                          ) from exc
    finally:
        ps.close()


def build_bulk_client(settings: FactorySettings, token: Any = None) -> Any:
    """:class:`pgw.hemask.bulk.BulkMaskgenClient` for ``he_bulk_port`` (``None`` when unset)."""
    if settings.he_bulk_port is None or settings.he_service_url is None:
        return None
    from urllib.parse import urlsplit

    from pgw.hemask.bulk import BulkMaskgenClient
    from pgw.wire import ClientConfig
    from pgw.wire.client import build_ssl_context

    url = urlsplit(settings.he_service_url)
    host = url.hostname or "127.0.0.1"
    ctx = None
    if url.scheme == "https":
        cfg = ClientConfig(base_url=settings.he_service_url, ca_file=settings.he_ca_file,
                           client_cert_file=settings.he_client_cert_file, client_key_file=settings.he_client_key_file)
        ctx = build_ssl_context(cfg)  # registered: renewed client certificates reach new connections
        ctx.set_alpn_protocols(["pgw-maskgen-bulk"])
    elif host not in ("127.0.0.1", "::1", "localhost"):
        raise ConfigError("he_bulk_port with a plain-http service URL is only allowed on a loopback host")
    auth = f"Bearer {token.get_secret_value()}" if token is not None else None
    log.info("factory: maskgen bulk channel %s:%d (tls=%s, split %d)", host, settings.he_bulk_port, ctx is not None,
             settings.he_bulk_split)
    return BulkMaskgenClient(host, settings.he_bulk_port, ssl_context=ctx, server_hostname=host if ctx else None,
                             authorization=auth, timeout_s=settings.he_timeout_s,
                             max_conns=max(4, 4 * settings.he_bulk_split))


_WATCHED: dict[tuple[str, str], threading.Thread] = {}
_WATCH_LOCK = threading.Lock()


def watch_client_cert(cert_file: Path, key_file: Path, *, interval_s: float = 60.0,
                      stop: threading.Event | None = None) -> threading.Thread:
    """Reload a client certificate pair into this process's compute clients when the files change.

    The gateway renews its client certificate in place (same paths) in its own process; the factory is a
    separate process, so it polls the files (modification time and size) and calls
    :func:`pgw.wire.client.reload_client_cert` on a change. One watcher per pair per process.
    """
    key = (str(Path(cert_file).resolve()), str(Path(key_file).resolve()))
    with _WATCH_LOCK:
        t = _WATCHED.get(key)
        if t is not None and t.is_alive():
            return t
        ev = stop or threading.Event()

        def stamp() -> tuple[tuple[int, int], ...] | None:
            try:
                return tuple((os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in key)
            except OSError:
                return None

        def run() -> None:
            from pgw.wire.client import reload_client_cert

            last = stamp()
            while not ev.wait(interval_s):
                cur = stamp()
                if cur is None or cur == last:
                    continue
                try:
                    reload_client_cert(Path(key[0]), Path(key[1]))
                    last = cur
                    log.info("factory: loaded the renewed client certificate %s", Path(key[0]).name)
                except ConfigError as exc:  # e.g. between the key and the certificate rename: retry next time
                    log.warning("factory: cannot load the renewed client certificate yet: %s", exc.message)

        t = threading.Thread(target=run, name="pgw-factory-cert-watch", daemon=True)
        _WATCHED[key] = t
        t.start()
        return t


def build_sink(settings: FactorySettings, store: Any = None) -> Any:
    """The configured output: :class:`StoreSink` (default) or :class:`ExportSink`."""
    if settings.output == "export":
        if settings.recipient_public_key_file is None:
            raise ConfigError("output='export' needs PGW_FACTORY_RECIPIENT_PUBLIC_KEY_FILE")
        assert settings.export_dir is not None
        signing_key = None
        if settings.partner_signing_key_file is not None:
            from pgw.maskstore.partner import PartnerSigningKey

            signing_key = PartnerSigningKey(settings.partner_signing_key_file)
        return ExportSink(settings.export_dir, load_recipient_public_key(settings.recipient_public_key_file),
                          signing_key=signing_key, destination_store_id=settings.destination_store_id)
    return StoreSink(store if store is not None else open_store())


def build_scheduler(settings: FactorySettings, store: Any = None, *, metrics: Any = None) -> FactoryScheduler:
    """Packs + generators + sink + scheduler with a shared throttle."""
    from pgw.factory.pacing import attach_gate

    throttle = Throttle(settings.max_slots_per_hour, settings.duty_cycle)
    attach_gate(throttle, settings)
    packs = open_packs(settings)
    gens = build_generators(settings, packs, throttle)
    return FactoryScheduler(settings, build_sink(settings, store), gens, throttle=throttle, metrics=metrics)

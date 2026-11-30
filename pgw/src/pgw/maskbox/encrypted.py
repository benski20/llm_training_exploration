"""The mask box's default mask source: the encrypted factory with the provider's GPUs (no GPU at the customer).

This is exactly what a laptop's background factory does (:mod:`pgw.sdk.factory`: ``FactoryPlan`` -> ``PGW_FACTORY_*``
-> :func:`pgw.factory.runtime.build_generators`), run on the box for many laptops: the box enrolls with the
provider as a client of the customer's own SDK key (its own installation: ``<state>/provider-cache``, its own client
certificate), provisions each model it is asked for with the library's provisioner (pinned fingerprints, the
factory pack, the pks-v3 hint: see :func:`box_hint_source`), and
makes ``pks-v3`` masks: the box encrypts ``r`` and the provider's GPUs compute the heavy products on ciphertexts
(``/pgw/v1/maskgen``); the box decrypts, self-checks every product against private check vectors and writes the
segment. The provider sees only ciphertexts; the box holds the pks-v3 secret keys and the masks.

The client certificate is renewed at two thirds of its lifetime (``POST /pgw/v1/enroll/renew``, reloaded into the
live TLS contexts); an expired one (the box was off) is replaced by enrolling again, after which the lanes are
rebuilt.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from pgw.core.errors import ConfigError
from pgw.maskbox.common import LaneSpec

__all__ = ["ProviderSource", "box_hint_source"]

log = logging.getLogger(__name__)

_ENV_LOCK = threading.Lock()


def box_hint_source(hint: str, fused: bool) -> str:
    """Where the box takes a missing pks-v3 hint from: ``"local"`` or ``"provider"``.

    ``hint="auto"`` on the fused schedule is the SDK's ``"provider"`` (the provider's verified ``H``) for laptops,
    whose CPUs are weak. A mask box is a multi-core CPU machine, and on a CPU with an exact int8 GEMM (AMX / VNNI:
    :func:`pgw.core.ringmm.cpu_int8_available`) the local ``W8 A`` GEMM costs about as much CPU as the client-side
    check of the provider's ``H`` (``benchmarks/provision_hint_bench.py`` at 7B on an AMX box: GEMM 447 CPU-s, the
    check of ``H`` 610 CPU-s, the same switch and key switch after either) while the provider path also streams
    44 GB of ``H`` to the box (the live 16-vCPU box spent 15 of its 20 first-start minutes on that stream). So the
    box builds locally there and asks the provider only on CPUs without an exact int8 GEMM, where the local GEMM is
    many times the check. ``"local"`` / ``"provider"`` force the choice."""
    from pgw.sdk.engine import _hint_source

    if hint == "auto" and fused:
        from pgw.core.ringmm import cpu_int8_available

        return "local" if cpu_int8_available() else "provider"
    return _hint_source(hint, fused, "pks-v3")


class ProviderSource:
    """The box's provider session, provisioning and encrypted generators (see the module docstring).

    Args:
        api_key: The customer's SDK key (``pgw_...``).
        state_dir: The box's state directory (the provider cache lives under it).
        hint: As the client's ``hint`` option (``auto``: local on the standard schedule, the provider's verified
            ``H`` on the fused one).
        provisioner: Tests: a :class:`pgw.sdk.provisioning.Provisioner` instead of the provider's.
        threads: CPU threads of each process making segments (the factory plan's ``threads``).
    """

    def __init__(self, api_key: str, state_dir: Path, *, hint: str = "auto", provisioner: Any = None,
                 threads: int = 0, enroll_transport: Any = None):
        from pgw.sdk.cache import CacheLayout
        from pgw.sdk.keys import parse_key

        self.key = parse_key(api_key)
        self.layout = CacheLayout(Path(state_dir) / "provider-cache", Path(state_dir) / "provider-state")
        self.hint = hint
        self.threads = int(threads)
        self._provisioner = provisioner
        self._transport = enroll_transport
        self.session: Any = None
        self._mu = threading.Lock()
        self.generation = 0  # bumped when the session was enrolled again (lanes rebuild)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- session ------------------------------------------------------------------------------------------------
    def ensure_session(self, *, force: bool = False) -> Any:
        from pgw.sdk.session import ensure_session

        with self._mu:
            if self.session is None or force:
                self.layout.ensure()
                self.session = ensure_session(self.key, self.layout, force=force, transport=self._transport,
                                              timeout_s=60.0, client_name="pgw-maskbox")
                if force:
                    self.generation += 1
            return self.session

    def start(self) -> ProviderSource:
        """Enroll now (a wrong or revoked key fails the box's start with a clear error) and keep the certificate."""
        self.ensure_session()
        self._thread = threading.Thread(target=self._cert_loop, name="pgw-maskbox-cert", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _cert_loop(self) -> None:
        from pgw.wire.client import client_cert_validity

        failures = 0
        while not self._stop.is_set():
            s = self.session
            if s is None or s.client_cert_file is None or not s.service_url.startswith("https://"):
                return
            w = client_cert_validity(s.client_cert_file)
            due = None if w is None else w[0] + (w[1] - w[0]) * 2.0 / 3.0
            if due is None or time.time() < due:
                self._stop.wait(600.0 if due is None else max(1.0, min(due - time.time(), 600.0)))
                continue
            try:
                self._renew(s, w)
                failures = 0
            except Exception as exc:
                failures += 1
                log.warning("mask box: client certificate renewal failed (attempt %d): %s", failures,
                            getattr(exc, "message", None) or type(exc).__name__)
                self._stop.wait(min(600.0, 15.0 * 2 ** min(failures, 6)))

    def _renew(self, s: Any, w: tuple[float, float] | None) -> None:
        from pgw.enroll.client import renew_client_cert

        if w is not None and time.time() < w[1] - 60.0:
            renew_client_cert(s.service_url, s.token().get_secret_value(), s.client_cert_file, s.client_key_file,
                              ca_file=s.ca_file, timeout_s=30.0, reload=True)
            log.info("mask box: renewed the provider client certificate")
            return
        self.ensure_session(force=True)
        log.warning("mask box: the provider client certificate had expired; enrolled again (lanes rebuild)")

    # ---- lanes --------------------------------------------------------------------------------------------------
    def cannot_serve(self, spec: LaneSpec) -> str | None:
        if not spec.model:
            return "the laptop did not name its model (an encrypted lane is provisioned by model name)"
        return None

    def settings(self, spec: LaneSpec, *, state_dir: Path, segment_slots: int, chunk_slots: int | None,
                 factory_id: str, progress: Any = None) -> Any:
        """Provision ``spec.model`` and return the :class:`pgw.factory.config.FactorySettings` of its encrypted
        factory: the laptop's own factory plan (:func:`pgw.sdk.factory.factory_env`) with the box's paths."""
        from pgw.factory.config import FactorySettings
        from pgw.sdk.engine import _accepts, fused_pack_path
        from pgw.sdk.factory import FactoryPlan, factory_env
        from pgw.sdk.provisioning import ProviderProvisioner, adapt

        session = self.ensure_session()
        entry = session.model_entry(spec.model)
        if entry is None:
            session = self.ensure_session(force=True)
            entry = session.model_entry(spec.model)
        if entry is None:
            raise ConfigError(f"the provider does not serve {spec.model!r} to the mask box's SDK key")
        want = spec.variant_fingerprint or spec.pack_fingerprint
        if str(entry["fingerprint"]).lower() != want:
            raise ConfigError(f"the provider serves {spec.model!r} as {str(entry['fingerprint'])[:12]} to the box, "
                              f"but the laptop runs {want[:12]}")
        prov_fn = self._provisioner
        if prov_fn is None:
            from pgw.sdk.options import SDKOptions

            prov_fn = ProviderProvisioner.from_options(SDKOptions(hint=self.hint))  # type: ignore[arg-type]
        fused = spec.schedule == "fused2"
        kw: dict[str, Any] = {"session": session, "cache_dir": self.layout.models_dir, "progress": progress}
        if _accepts(prov_fn, "masked_head"):  # the hint store covers the head linear only when asked
            kw["masked_head"] = bool(spec.masked_head)
        prov = adapt(prov_fn(spec.model, **kw), model=spec.model)
        if prov.fingerprint != want:
            raise ConfigError(f"provisioned {spec.model!r} as {prov.fingerprint[:12]}, not {want[:12]}")
        fp16 = prov.fingerprint[:16]
        sdir = self.layout.session_state_dir(self.key.key_id_hex)
        state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        plan = FactoryPlan(
            model=spec.model, pack_path=fused_pack_path(prov) if fused else (prov.factory_pack_path or prov.pack_path),
            ring=spec.ring, state_dir=state_dir, store_root=state_dir / "unused-store",
            kek_file=state_dir / "unused.kek", counter_file=state_dir / "unused.counter", scheme="pks-v3",
            check_field="ring" if fused else spec.check_field, masked_head=bool(spec.masked_head), workers=1,
            threads=max(1, self.threads), nice=0, target_slots=segment_slots, low_water_slots=segment_slots,
            segment_slots=segment_slots, first_segment_slots=segment_slots, service_url=session.service_url,
            token_file=session.token_file, ca_file=session.ca_file, client_cert_file=session.client_cert_file,
            client_key_file=session.client_key_file,
            hint_dir=(self.layout.models_dir / fp16 / "hint-fused" if fused else
                      prov.hint_dir or (self.layout.models_dir / fp16 / "hint")),
            hint_key_file=prov.hint_key_file or (sdir / "pks-hint.key"),
            pack_fingerprint=getattr(prov, "base_fingerprint", None) or prov.fingerprint,
            variant_path=getattr(prov, "variant_path", None),
            tables_cache_dir=(self.layout.models_dir / str(getattr(prov, "base_fingerprint", None)
                                                            or prov.fingerprint)[:16] / "fused-tables"
                              if fused else None),
            hint_source=box_hint_source(self.hint, fused), store_fingerprint=spec.fingerprint,
            schedule="fused2" if fused else "standard")
        env = {k: v for k, v in factory_env(plan).items() if k.startswith("PGW_FACTORY_")}
        env["PGW_FACTORY_FACTORY_ID"] = factory_id
        if chunk_slots is not None:
            env["PGW_FACTORY_CHUNK_SLOTS"] = str(int(chunk_slots))
        for k in ("PGW_FACTORY_DEMAND_FILE", "PGW_FACTORY_FIRST_SEGMENT_SLOTS"):
            env.pop(k, None)
        with _ENV_LOCK:  # FactorySettings reads PGW_FACTORY_* from the environment: exactly these, nothing else
            saved = {k: v for k, v in os.environ.items() if k.startswith("PGW_FACTORY_")}
            try:
                for k in saved:
                    del os.environ[k]
                os.environ.update(env)
                return FactorySettings()
            finally:
                for k in env:
                    os.environ.pop(k, None)
                os.environ.update(saved)

"""The client library's link to a customer mask box (``mask_box=`` / ``PGW_MASK_BOX`` / ``pgw sdk join-mask-box``).

With a mask box the library runs no mask factory of its own: one :class:`MaskBoxLink` per mask store (per API key)

* pairs once (:func:`pgw.maskbox.client.pair`): the box's certificate is pinned by the pairing string, the
  per-laptop token and the box's Ed25519 signing key are kept in ``<state>/sessions/<key>/maskbox.json`` (0600), and
  the signing key becomes the store's trusted partner key (segments are HPKE-sealed to the store's recipient key
  ``maskbox-recipient.key``, 0600, and bound to the store id);
* registers one lane per model as models become ready (what the gateway reserves under: fingerprint, ring, check
  format, masked head, schedule, variant);
* pulls in a daemon thread (``pgw-sdk-maskbox``): every audited, imported segment goes into the local encrypted
  store; a lane is pulled while its stock is below the target (the same target as the local factory's).

Several processes sharing the store: the one holding ``<factory dir>/maskbox.lock`` pulls (the others' lanes are
registered with the box by them too, and imported by whichever process pulls next with the lane registered).

Failures are explicit. The box unreachable: the status says so (``status()["mask_box"]``, ``pgw sdk status``) and a
request that finds the stock empty fails at once with a clear :class:`pgw.sdk.errors.APIConnectionError` (unless
``mask_box_fallback="local"``). A segment that fails the audit (:mod:`pgw.maskbox.audit`) or its signature check
*quarantines* the box: nothing more is pulled from it (persisted; cleared by joining again).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

from pgw.core.errors import ConfigError, IntegrityError
from pgw.maskbox.common import BoxHTTP, BoxHTTPError, LaneSpec, PairingString, sha256_hex

__all__ = ["JOIN_FILE", "MaskBoxLink", "joined_mask_box", "write_joined"]

log = logging.getLogger(__name__)

#: ``<state root>/mask-box``: the pairing string stored by ``pgw sdk join-mask-box`` (0600).
JOIN_FILE = "mask-box"
STATUS_FILE = "maskbox-status.json"


def joined_mask_box(state_root: Path) -> str | None:
    """The pairing string ``pgw sdk join-mask-box`` stored under ``state_root`` (None: not joined)."""
    try:
        text = (Path(state_root) / JOIN_FILE).read_text().strip()
    except OSError:
        return None
    return text or None


def write_joined(state_root: Path, pairing: str) -> Path:
    """Store a pairing string (validated) for every later client of this user (0600)."""
    from pgw.core.fileio import atomic_write_text
    from pgw.sdk.cache import ensure_private_dir

    PairingString.parse(pairing)
    root = ensure_private_dir(Path(state_root))
    p = root / JOIN_FILE
    atomic_write_text(p, pairing.strip() + "\n", mode=0o600)
    return p


class MaskBoxLink:
    """One mask store's link to its mask box (see the module docstring).

    Args:
        pairing: The pairing string (parsed).
        state_file: ``maskbox.json`` (pairing result; 0600).
        store: The open :class:`pgw.maskstore.MaskStore` (its recipient key pair set).
        work_dir: Private directory for the inbox, the lock and the public status file.
        audit: ``"full"`` / ``"sample"`` (:mod:`pgw.maskbox.audit`).
        poll_s: Seconds between pull rounds while nothing is wanted.
    """

    def __init__(self, pairing: PairingString, *, state_file: Path, store: Any, work_dir: Path,
                 audit: str = "full", poll_s: float = 2.0, name: str | None = None):
        from pgw.sdk.cache import HeldLock, ensure_private_dir

        self.pairing = pairing
        self.state_file = Path(state_file)
        self.store = store
        self.work = ensure_private_dir(Path(work_dir))
        self.inbox = self.work / "maskbox-inbox"
        self.audit_mode = audit
        self.poll_s = float(poll_s)
        self.name = name or socket.gethostname()
        self._lock = HeldLock(self.work / "maskbox.lock")
        self._mu = threading.Lock()
        self._lanes: dict[str, LaneSpec] = {}
        self._targets: dict[str, int] = {}
        self._per_token: dict[str, int] = {}
        self._auditors: dict[str, Any] = {}
        self._registered: set[str] = set()
        self._box_lanes: dict[str, dict[str, Any]] = {}
        self._skip: set[str] = set()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        # ---- public status ----
        self.reachable: bool | None = None
        self.last_ok_at: float | None = None
        self.down_since: float | None = None
        self.last_error: str | None = None
        self.pair_error: str | None = None
        self.imported_segments = 0
        self.imported_slots = 0
        self.audited_slots = 0
        self.audit_s = 0.0
        self.last_import_at: float | None = None
        self.refused: list[dict[str, Any]] = []
        self.state = self._load_state()

    # ---- pairing state ------------------------------------------------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        try:
            st = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(st, dict) or st.get("pairing_sha256") != sha256_hex(self.pairing.format()):
            return {}  # another pairing string: pair again with it
        return st

    def _save_state(self) -> None:
        from pgw.core.fileio import atomic_write_text

        atomic_write_text(self.state_file, json.dumps(self.state, indent=1) + "\n", mode=0o600)

    @property
    def paired(self) -> bool:
        return bool(self.state.get("token"))

    @property
    def quarantined(self) -> dict[str, Any] | None:
        q = self.state.get("quarantined")
        return q if isinstance(q, dict) else None

    def trusted_key(self) -> bytes | None:
        """The box's signing public key (raw 32 bytes) once paired."""
        import base64

        k = self.state.get("signing_public_key")
        return base64.b64decode(k) if k else None

    def _trust(self) -> None:
        from pgw.maskstore.partner import TrustedPartners

        key = self.trusted_key()
        if key is not None:
            self.store.trusted_partners = TrustedPartners([key])

    def _pair(self) -> None:
        import base64

        from pgw.maskbox.client import pair

        rec = getattr(self.store, "recipient", None)
        if rec is None:
            raise ConfigError("the mask store has no recipient key pair (mask_box needs one)")
        with self._mu:
            lanes = list(self._lanes.values())
        try:
            res = pair(self.pairing, store_id=str(self.store.store_id), recipient_public=rec.public_bytes(),
                       name=self.name, lanes=lanes)
        except BoxHTTPError as exc:
            if exc.status in (401, 403):
                self.pair_error = (f"the mask box at {self.pairing.address} refused the pairing code ({exc.message}); "
                                   "ask your administrator for a new one and run 'pgw sdk join-mask-box <code>'")
            raise
        self.state = {"pairing_sha256": sha256_hex(self.pairing.format()), "address": self.pairing.address,
                      "pin": self.pairing.pin, "laptop_id": res.laptop_id, "token": res.token, "box_id": res.box_id,
                      "signing_public_key": base64.b64encode(res.signing_public_key).decode(),
                      "signing_key_id": res.signing_key_id, "paired_at": time.time()}
        self._save_state()
        self.pair_error = None
        with self._mu:
            self._registered |= {ln.key for ln in lanes}
        log.info("mask box: paired with %s (box %s, laptop %s)", self.pairing.address, res.box_id, res.laptop_id)

    # ---- lanes --------------------------------------------------------------------------------------------------
    def add_lane(self, spec: LaneSpec, *, target_slots: int, auditor: Any = None, slots_per_token: int = 1) -> None:
        """Ask the box for this lane's masks and pull them up to ``target_slots`` in the store."""
        with self._mu:
            self._lanes[spec.key] = spec
            self._targets[spec.key] = max(1, int(target_slots))
            self._per_token[spec.key] = max(1, int(slots_per_token))
            if auditor is not None:
                self._auditors[spec.key] = auditor
        self._wake.set()

    def want(self, spec_key: str | None = None) -> None:
        """A request waits for masks: pull now."""
        self._wake.set()

    def _stock(self, spec: LaneSpec) -> int:
        try:
            return int(sum(int(i.slots_available) for i in self.store.inventory(spec.fingerprint, spec.ring)))
        except Exception:
            return 0

    # ---- the thread ---------------------------------------------------------------------------------------------
    def start(self) -> MaskBoxLink:
        if self._thread is None:
            self._trust()
            self._thread = threading.Thread(target=self._run, name="pgw-sdk-maskbox", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout_s: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None:
            t.join(timeout=timeout_s)
        self._lock.release()
        self._write_status()

    @property
    def owner(self) -> bool:
        return self._lock.held

    def _run(self) -> None:
        backoff = self.poll_s
        while not self._stop.is_set():
            busy = False
            if self.quarantined is not None or (self.pair_error and not self.paired):
                self._write_status()
                self._wake.wait(max(5.0, self.poll_s))
                self._wake.clear()
                continue
            if not self._lock.try_acquire():  # another process of this store pulls
                self._wake.wait(self.poll_s)
                self._wake.clear()
                continue
            try:
                busy = self._round()
                self._ok()
                backoff = self.poll_s
            except IntegrityError as exc:
                self._quarantine(exc)
            except Exception as exc:
                self._fail(exc)
                backoff = min(30.0, max(self.poll_s, backoff * 2))
            self._write_status()
            if not busy:
                self._wake.wait(backoff)
                self._wake.clear()

    def _client(self) -> BoxHTTP:
        return BoxHTTP.from_pairing(self.pairing, token=str(self.state.get("token") or ""), timeout_s=60.0)

    def _round(self) -> bool:
        """Pair if needed, register new lanes, refresh the box's lane status, pull. True: imported something."""
        from pgw.maskbox.client import pull_round

        if not self.paired:
            self._pair()
            self._trust()
        c = self._client()
        with self._mu:
            todo = [ln for k, ln in self._lanes.items() if k not in self._registered]
        for ln in todo:
            try:
                c.json("POST", "/lanes", {"lane": ln.to_dict()})
            except BoxHTTPError as exc:
                if exc.status == 401:  # the box forgot us (revoked or its state was reset): pair again next round
                    self.state = {}
                    self._registered.clear()
                raise
            self._registered.add(ln.key)
        st = c.json("GET", "/status")
        if isinstance(st, dict) and isinstance(st.get("lanes"), dict):
            self._box_lanes = {str(k): v for k, v in st["lanes"].items() if isinstance(v, dict)}
        with self._mu:
            lanes = {(ln.fingerprint, ln.ring.upper()): ln for ln in self._lanes.values()}
            targets = dict(self._targets)
        if not lanes:
            return False
        res = pull_round(c, self.inbox, lanes=lanes, stock=self._stock, target=lambda ln: targets[ln.key],
                         import_one=self._import, audit_one=self._audit, verify_sig=self._verify_sig,
                         skip=self._skip, per_token=lambda ln: self._per_token.get(ln.key, 1))
        got = False
        for r in res:
            if r.ok:
                got = True
                self.imported_segments += 1
                self.imported_slots += r.slots
                self.audit_s += r.audit_s
                self.last_import_at = time.time()
            elif r.error and r.code != "mask_reuse":
                self._skip.add(r.name)
                self.refused.append({"file": r.name, "error": r.error[:300], "at": time.time()})
                self.refused = self.refused[-10:]
                log.error("mask box: segment %s refused: %s", r.name, r.error)
        return got and any(self._stock(ln) < targets[ln.key] for ln in lanes.values())

    def _verify_sig(self, path: Path) -> None:
        from pgw.maskstore.format import SegmentFile
        from pgw.maskstore.partner import read_signature

        tp = getattr(self.store, "trusted_partners", None)
        if not tp:
            raise IntegrityError("mask box: no trusted signing key (pair first)")
        with SegmentFile(path) as src:
            tp.verify(src.header_raw, src.header.segment_id, read_signature(path))

    def _audit(self, spec: LaneSpec, path: Path) -> dict[str, Any]:
        aud = self._auditors.get(spec.key)
        if aud is None:
            return {"seconds": 0.0}
        res: dict[str, Any] = aud.audit(path, self.store.recipient)
        self.audited_slots += int(res.get("audited_slots") or 0)
        return res

    def _import(self, path: Path) -> str:
        return str(self.store.import_segment(path))

    # ---- health -------------------------------------------------------------------------------------------------
    def _ok(self) -> None:
        self.reachable, self.last_ok_at, self.down_since, self.last_error = True, time.time(), None, None

    def _fail(self, exc: BaseException) -> None:
        msg = getattr(exc, "message", None) or str(exc) or type(exc).__name__
        if self.reachable is not False:
            log.warning("mask box at %s: %s", self.pairing.address, msg)
        self.reachable = False
        self.down_since = self.down_since or time.time()
        self.last_error = msg[:500]

    def _quarantine(self, exc: IntegrityError) -> None:
        self.state["quarantined"] = {"at": time.time(), "reason": exc.message[:500],
                                     "details": {k: str(v)[:80] for k, v in (exc.details or {}).items()}}
        with contextlib.suppress(Exception):
            self._save_state()
        log.error("mask box at %s QUARANTINED: %s. Nothing more is pulled from it; investigate the box, then join "
                  "again (pgw sdk join-mask-box) to clear this", self.pairing.address, exc.message)

    def trouble(self, spec_key: str | None = None) -> str | None:
        """Why the box cannot deliver right now (None: it can, as far as this process knows)."""
        q = self.quarantined
        if q is not None:
            return (f"the mask box at {self.pairing.address} is quarantined: a segment it sent failed this laptop's "
                    f"audit ({q.get('reason')}); nothing more is taken from it (join again after investigating: "
                    "pgw sdk join-mask-box)")
        if self.pair_error and not self.paired:
            return self.pair_error
        if self.reachable is False:
            down = time.time() - (self.down_since or time.time())
            return (f"the mask box at {self.pairing.address} is unreachable (for {down:.0f}s: {self.last_error})")
        lane = self._box_lanes.get(spec_key or "") if spec_key else None
        if lane is not None and lane.get("status") == "failed":
            return f"the mask box at {self.pairing.address} cannot make this model's masks: {lane.get('error')}"
        return None

    def lane_state(self, spec_key: str) -> dict[str, Any]:
        """Public state of one lane: the box's view (status, rate, outbox) and this laptop's pulls."""
        box = dict(self._box_lanes.get(spec_key) or {})
        spec = self._lanes.get(spec_key)
        return {"box_status": box.get("status"), "box_error": box.get("error"),
                "box_outbox_slots": box.get("outbox_slots"), "box_slots_per_s": box.get("slots_per_s"),
                "local_slots": self._stock(spec) if spec is not None else None,
                "target_slots": self._targets.get(spec_key), "slots_per_token": self._per_token.get(spec_key, 1)}

    def public(self) -> dict[str, Any]:
        """Status for ``status()`` / ``pgw sdk status`` (no token, no secret)."""
        return {"address": self.pairing.address, "pin": self.pairing.pin[:16], "paired": self.paired,
                "box_id": self.state.get("box_id"), "laptop_id": self.state.get("laptop_id"),
                "signing_key_id": self.state.get("signing_key_id"), "owner": self.owner,
                "reachable": self.reachable, "last_ok_at": self.last_ok_at, "down_since": self.down_since,
                "last_error": self.last_error, "pair_error": self.pair_error, "quarantined": self.quarantined,
                "imported_segments": self.imported_segments, "imported_slots": self.imported_slots,
                "audit": {"mode": self.audit_mode, "audited_slots": self.audited_slots,
                          "seconds": round(self.audit_s, 3)},
                "last_import_at": self.last_import_at, "refused": list(self.refused),
                "lanes": {k: {"model": ln.model, **self.lane_state(k)} for k, ln in list(self._lanes.items())},
                "updated_at": time.time(), "pid": os.getpid()}

    def _write_status(self) -> None:
        from pgw.core.fileio import atomic_write_text

        if self.owner or self._thread is None:
            with contextlib.suppress(Exception):
                atomic_write_text(self.work / STATUS_FILE, json.dumps(self.public(), indent=1, default=str) + "\n",
                                  mode=0o600)

"""Where generated segments go: a local :class:`pgw.maskstore.MaskStore`, or export files for a customer.

``StoreSink``
    Customer-run factory writing straight into the customer's store. Inventory is the store's
    unconsumed slots, so consumption by the gateway drives refills.
``RingSink``
    Embedded factory filling the gateway's in-memory mask rings (:mod:`pgw.maskstore.ringbuf`).
    Ring segments are never written to a file, the store or an export.
``ExportSink``
    Independent partner factory (SPEC 7.7). Segment DEKs are HPKE-sealed to the customer's X25519
    public key (``kek_id = "hpke:<key id>"``), so the partner cannot decrypt its own output once the
    DEK is gone. Finished segments land in ``<export_dir>/outbox/``; the delivery channel (sftp,
    object storage sync, ...) removes delivered files. Inventory is the undelivered slots in the
    outbox, so the scheduler keeps a buffer of ready segments.

Both expose the same small protocol used by :class:`pgw.factory.FactoryScheduler`.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import logging
import os
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pgw.core.errors import ConfigError, MaskStoreError
from pgw.core.ring import RingParams
from pgw.core.types import LinearSpec

__all__ = [
    "ExportSink",
    "RecipientWrapProvider",
    "RingSink",
    "SegmentFileInfo",
    "SegmentSink",
    "StoreSink",
    "load_recipient_public_key",
    "read_segment_header",
    "validate_recipient_public_key",
]

log = logging.getLogger(__name__)

_MAGIC = b"PGWMASK1"
_SUFFIX = ".pgwm"
_SIG_SUFFIX = ".sig"  # pgw.maskstore.partner.SIGNATURE_SUFFIX
_MAX_HEADER = 16 << 20


@runtime_checkable
class SegmentSink(Protocol):
    """Destination of generated segments (see module docstring)."""

    kind: str

    def available_slots(self, fingerprint: str, ring: RingParams) -> int:
        """Slots ready for use (store) or awaiting delivery (export) for ``(fingerprint, ring)``."""
        ...

    def writer(
        self,
        fingerprint: str,
        ring: RingParams,
        specs: Sequence[LinearSpec],
        *,
        slots: int,
        seed: bytes,
        checks: int = 2,
        chunk_slots: int = 256,
        factory_id: str = "local",
        destination: str | None = None,
    ) -> Any:
        """A :class:`pgw.maskstore.SegmentWriter`-compatible writer for a new segment."""
        ...


# ---- segment header reading (public, unencrypted part of the format; SPEC 7.2) -------------------
@dataclass(frozen=True)
class SegmentFileInfo:
    """Header fields of a segment file relevant for inventory."""

    path: Path
    segment_id: str
    fingerprint: str
    ring: str
    slots: int
    kek_id: str
    size: int


def read_segment_header(path: str | Path) -> dict[str, Any]:
    """Parse the plaintext header JSON of a ``*.pgwm`` file (no decryption, no AEAD check).

    Raises:
        MaskStoreError: bad magic or malformed header.
    """
    p = Path(path)
    try:
        with p.open("rb") as f:
            magic = f.read(8)
            if magic != _MAGIC:
                raise MaskStoreError(f"{p.name}: not a PGW segment (bad magic)")
            raw = f.read(4)
            if len(raw) != 4:
                raise MaskStoreError(f"{p.name}: truncated header length")
            (hlen,) = struct.unpack("<I", raw)
            if not 0 < hlen <= _MAX_HEADER:
                raise MaskStoreError(f"{p.name}: implausible header length {hlen}")
            body = f.read(hlen)
            if len(body) != hlen:
                raise MaskStoreError(f"{p.name}: truncated header")
        hdr = json.loads(body)
        if not isinstance(hdr, dict):
            raise MaskStoreError(f"{p.name}: header is not an object")
        return hdr
    except OSError as exc:
        raise MaskStoreError(f"cannot read segment {p.name}: {exc}") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise MaskStoreError(f"{p.name}: malformed header JSON") from exc


def _segment_info(path: Path) -> SegmentFileInfo:
    h = read_segment_header(path)
    try:
        return SegmentFileInfo(
            path, str(h["segment_id"]), str(h["fingerprint"]), str(h["ring"]).upper(), int(h["slots"]),
            str(h.get("kek_id", "")), path.stat().st_size,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise MaskStoreError(f"{path.name}: header misses required fields") from exc


# ---- local store ---------------------------------------------------------------------------------
class StoreSink:
    """Adapter around a :class:`pgw.maskstore.MaskStore` (customer-run factory).

    Args:
        store: The mask store.
        seeds: Optional :class:`pgw.maskstore.ringbuf.SeedRegistry` shared with the in-memory rings:
            every store segment's seed is claimed there first, so one seed can never land in both
            tiers (the store's own seed table only knows store segments).
    """

    kind = "store"

    def __init__(self, store: Any, *, seeds: Any = None):
        self.store = store
        self.seeds = seeds

    def available_slots(self, fingerprint: str, ring: RingParams) -> int:
        """Unconsumed slots in the store."""
        invs = self.store.inventory(fingerprint, ring)
        return sum(int(i.slots_available) for i in invs if i.fingerprint == fingerprint and i.ring.upper() == ring.name)

    def writer(self, fingerprint: str, ring: RingParams, specs: Sequence[LinearSpec], **kw: Any) -> Any:
        """Delegate to :meth:`MaskStore.writer` (after claiming the seed in the shared registry, if any)."""
        seed = kw.get("seed")
        if self.seeds is not None and seed is not None:
            from pgw.maskstore.ringbuf import seed_digest

            self.seeds.claim(seed_digest(seed), "store")
        return self.store.writer(fingerprint, ring, specs, **kw)

    def add_low_water_listener(self, fn: Callable[[Any], None]) -> None:
        """Forward to the store if it supports listeners."""
        add = getattr(self.store, "add_low_water_listener", None)
        if add is None:
            return
        try:
            add(fn)
        except NotImplementedError:  # pragma: no cover - store without listeners
            log.debug("store does not support low-water listeners; polling only")

    def default_levels(self) -> tuple[int, int] | None:
        """``(low_water_slots, target_slots)`` from the store's settings, if exposed."""
        st = getattr(self.store, "settings", None)
        if st is None or not hasattr(st, "low_water_slots"):
            return None
        return int(st.low_water_slots), int(st.target_slots)

    def stored_bytes(self) -> int:
        """Bytes of segment files the store currently holds (active + awaiting shredding)."""
        return sum(int(i.bytes_on_disk or 0) for i in self.store.inventory())

    def state_dir(self) -> Path | None:
        """The store root (factory state lives next to the store)."""
        st = getattr(self.store, "settings", None)
        root = getattr(st, "root", None) or getattr(self.store, "root", None)
        return Path(root) if root is not None else None


# ---- in-memory ring (embedded factory) -----------------------------------------------------------
def store_knows_seed(store: Any, digest: str) -> bool:
    """True if ``store``'s seed table holds ``digest`` (``SHA-256`` seed id; read-only query).

    Uses the store's public ``has_seed(digest)`` when it has one; otherwise queries the store's
    ``segments`` table under its process lock. Fails closed: a store that offers neither (its
    internals changed) raises :class:`MaskStoreError` instead of answering "unknown seed".
    """
    has_seed = getattr(store, "has_seed", None)
    if callable(has_seed):
        return bool(has_seed(digest))
    lock = getattr(store, "_lock", None)
    conn = getattr(store, "conn", None)
    if lock is None or conn is None or not hasattr(lock, "hold"):
        raise MaskStoreError("cannot check the mask store's seed table (store API changed): refusing the seed")
    try:
        with lock.hold():
            row = conn.execute("SELECT 1 FROM segments WHERE seed_hash=?", (digest,)).fetchone()
    except Exception as exc:  # sqlite3.Error, schema drift, ...
        raise MaskStoreError(f"cannot check the mask store's seed table ({type(exc).__name__}): refusing the seed") \
            from exc
    return row is not None


class RingSink:
    """Writes segments into the gateway's in-memory mask rings (design §5.1).

    Args:
        source: A :class:`pgw.maskstore.tiered.TieredMaskSource` (or anything with ``ring_for``).
        store: Optional disk store whose seed table is checked too (seeds never repeat across tiers).

    No path leads from a ring slab to a file: there is no ``export_segment``, ``recover`` or
    ``state_dir``. :meth:`writer` raises :class:`pgw.maskstore.ringbuf.RingFull` when no slab is free,
    which the scheduler treats as "re-plan", not as an error.
    """

    kind = "ring"

    def __init__(self, source: Any, *, store: Any = None):
        self.source = source
        self.store = store

    def ring(self, fingerprint: str, ring: RingParams) -> Any:
        """The open :class:`MaskRing` of ``(fingerprint, ring)``, or ``None``."""
        fn = getattr(self.source, "ring_for", None)
        if fn is not None:
            return fn(fingerprint, ring)
        mr = dict(self.source).get((fingerprint, ring.name))
        return None if mr is None or mr.closed else mr

    def has_ring(self, fingerprint: str, ring: RingParams) -> bool:
        return self.ring(fingerprint, ring) is not None

    def available_slots(self, fingerprint: str, ring: RingParams) -> int:
        """Unreserved slots in the ring (0 without a ring)."""
        mr = self.ring(fingerprint, ring)
        return 0 if mr is None else int(mr.available)

    def levels(self, fingerprint: str, ring: RingParams) -> tuple[int, int, int, int] | None:
        """``(available, capacity_slots, free_slabs, segment_slots)`` or ``None`` without a ring."""
        mr = self.ring(fingerprint, ring)
        if mr is None:
            return None
        c = mr.counts()
        return int(c["available_slots"]), int(mr.capacity_slots), int(c["free_slabs"]), int(mr.segment_slots)

    def writer(self, fingerprint: str, ring: RingParams, specs: Sequence[LinearSpec], **kw: Any) -> Any:
        """A :class:`pgw.maskstore.ringbuf.RingSegmentWriter` on a free slab.

        Raises:
            ConfigError: no ring for this model (or a ``destination``, wrong specs, too many slots).
            MaskReuseError: the seed is known to the store or was used before in this process.
            RingFull: no free slab right now.
        """
        if kw.get("destination") is not None:
            raise ConfigError("ring segments are never exported (destination is not allowed)")
        mr = self.ring(fingerprint, ring)
        if mr is None:
            raise ConfigError(f"no in-memory mask ring for {fingerprint[:12]}/{ring.name}")
        seed = kw.get("seed")
        if seed is not None and self.store is not None:
            from pgw.core.errors import MaskReuseError
            from pgw.maskstore.ringbuf import seed_digest

            if store_knows_seed(self.store, seed_digest(seed)):
                raise MaskReuseError("this seed is already registered in the disk store (mask reuse)")
        return mr.writer(fingerprint, ring, specs, **kw)

    def add_free_listener(self, fn: Callable[[], None]) -> None:
        """Call ``fn()`` whenever a slab of any (current or future) ring becomes free."""
        add = getattr(self.source, "add_ring_listener", None)
        if add is not None:
            add(lambda mr: mr.add_free_listener(fn))
            return
        for mr in dict(self.source).values():
            mr.add_free_listener(fn)

    def default_levels(self) -> tuple[int, int] | None:
        return None


# ---- partner export ------------------------------------------------------------------------------
def validate_recipient_public_key(key: bytes) -> bytes:
    """Check that ``key`` is a usable X25519 public key (32 bytes, not a small-order point).

    Sealing a DEK to a small-order point yields an all-zero shared secret, i.e. a DEK anyone
    could open, so such keys are rejected here instead of failing late (or silently) in HPKE.

    Raises:
        ConfigError: malformed or weak key.
    """
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

    if len(key) != 32:
        raise ConfigError("recipient public key must be 32 bytes (X25519)")
    try:
        pub = X25519PublicKey.from_public_bytes(bytes(key))
        X25519PrivateKey.generate().exchange(pub)  # raises on small-order points (all-zero secret)
    except ValueError as exc:
        raise ConfigError("recipient public key is not a valid X25519 public key (small-order point?)") from exc
    return bytes(key)


def load_recipient_public_key(path: str | Path) -> bytes:
    """Read a customer's X25519 public key: 32 raw bytes, or 64 hex chars, or base64 text.

    Raises:
        ConfigError: unreadable file, wrong encoding/length, or a weak (small-order) key.
    """
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read recipient public key {p.name}: {exc.strerror}") from exc
    if len(data) == 32:
        return validate_recipient_public_key(data)
    text = data.decode("ascii", errors="strict").strip() if data.isascii() else ""
    for decode in (bytes.fromhex, base64.b64decode):
        try:
            key = decode(text)
        except (ValueError, binascii.Error):
            continue
        if len(key) == 32:
            return validate_recipient_public_key(key)
    raise ConfigError(f"{p.name}: expected a 32-byte X25519 public key (raw, hex or base64)")


def _key_provider_base() -> Any:
    from pgw.maskstore.keys import KeyProvider

    return KeyProvider


class RecipientWrapProvider:
    """Wrap-only key provider: seals each segment DEK to a customer's X25519 key with HPKE.

    The partner holds no KEK, so after a segment is written the partner itself cannot decrypt it.
    Instances are also registered as :class:`pgw.maskstore.KeyProvider` subclasses.
    """

    def __init__(self, recipient_public: bytes):
        self._pub = validate_recipient_public_key(bytes(recipient_public))
        self._key_id = hashlib.sha256(self._pub).hexdigest()[:16]

    @property
    def kek_id(self) -> str:
        """``hpke:<first 16 hex of SHA-256(public key)>``."""
        return f"hpke:{self._key_id}"

    def wrap(self, dek: bytes) -> Any:
        """HPKE-seal ``dek`` to the recipient."""
        from pgw.maskstore.keys import WrappedKey, hpke_wrap_for_recipient

        wk = hpke_wrap_for_recipient(dek, self._pub)
        return wk if wk.kek_id == self.kek_id else WrappedKey(self.kek_id, wk.wrapped)

    def unwrap(self, wrapped: Any) -> bytes:
        """Never possible on the partner side."""
        raise MaskStoreError("export provider cannot unwrap: segments are sealed to the customer")

    def monotonic_counter(self) -> int | None:
        """Unsupported."""
        return None

    def increment_counter(self) -> int | None:
        """Unsupported."""
        return None


def _register_provider() -> None:
    try:
        _key_provider_base().register(RecipientWrapProvider)
    except Exception:  # pragma: no cover - maskstore import problems are reported on use
        log.debug("could not register RecipientWrapProvider as KeyProvider")


_register_provider()


class _ExportWriter:
    """Wraps a staging-store writer; on commit moves the finished file into the outbox."""

    def __init__(self, sink: ExportSink, inner: Any):
        self._sink = sink
        self._inner = inner

    def write_linear(self, lid: Any, wr: Any, uw: Any) -> None:
        self._inner.write_linear(lid, wr, uw)

    def commit(self) -> str:
        seg_id = str(self._inner.commit())
        self._sink._publish(seg_id)
        return seg_id

    def abort(self) -> None:
        self._inner.abort()

    def __enter__(self) -> _ExportWriter:
        return self

    def __exit__(self, et: Any, ev: Any, tb: Any) -> None:
        if et is None:
            self.commit()
        else:
            self.abort()


class ExportSink:
    """Partner-factory output: HPKE-sealed segment files in ``<export_dir>/outbox``.

    Segments are produced by a private *staging* mask store under ``<export_dir>/.staging`` whose
    key provider is :class:`RecipientWrapProvider`, then moved atomically (same filesystem) into
    the outbox. Files in the outbox are complete and immutable; delivery removes them.

    Args:
        export_dir: Output directory.
        recipient_public: Customer X25519 public key (32 bytes).
        store_factory: ``(root, key_provider) -> MaskStore``; default ``MaskStore.open``.
        signing_key: Partner Ed25519 key (:class:`pgw.maskstore.PartnerSigningKey`). When set, every
            exported segment gets a ``<file>.pgwm.sig`` sidecar (SPEC 7.7) so the customer can enforce
            ``PGW_MASKSTORE_TRUSTED_PARTNER_KEYS``. The sidecar is placed in the outbox *before* the
            segment, so a delivered segment always has its signature next to it; deliver both files.
        destination_store_id: Store id of the customer store the segments are for. Recorded in each
            (signed) header; customer stores refuse segments without it or meant for another store.
        staging_dir: The private staging store (default ``<export_dir>/.staging``). Several processes may
            publish into one outbox, each with its OWN staging directory (the mask box's workers): a staging
            store and its crash recovery belong to one writer process.
    """

    kind = "export"

    def __init__(
        self,
        export_dir: str | Path,
        recipient_public: bytes,
        *,
        store_factory: Callable[[Path, Any], Any] | None = None,
        signing_key: Any = None,
        destination_store_id: str | None = None,
        staging_dir: str | Path | None = None,
    ):
        self.export_dir = Path(export_dir)
        self.signing_key = signing_key
        self.destination_store_id = destination_store_id
        if destination_store_id is None:
            log.warning(
                "partner export without a destination store id: customer stores refuse such segments by default "
                "(set PGW_FACTORY_DESTINATION_STORE_ID to the customer's 'pgw maskstore status' store_id)"
            )
        if signing_key is None:
            log.warning(
                "partner export without a signing key: customers cannot verify which factory produced the "
                "segments (set PGW_FACTORY_PARTNER_SIGNING_KEY_FILE)"
            )
        self.outbox = self.export_dir / "outbox"
        self.staging_root = Path(staging_dir) if staging_dir is not None else self.export_dir / ".staging"
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.provider = RecipientWrapProvider(recipient_public)
        if store_factory is None:
            from pgw.maskstore import MaskStore

            def store_factory(root: Path, kp: Any) -> Any:
                # staging only holds segments between commit and export: no low-water alerts
                # Wrap-only HPKE provider: no MAC journal is possible, and nothing in staging is ever
                # reservable (segments only pass through to the outbox), so no rollback witness is needed.
                return MaskStore.open(root, kp, low_water_slots=0, allow_no_rollback_witness=True)

        self._staging = store_factory(self.staging_root, self.provider)

    @property
    def kek_id(self) -> str:
        """Recipient key id recorded in every exported header."""
        return self.provider.kek_id

    def segments(self) -> list[SegmentFileInfo]:
        """Undelivered segments in the outbox (unreadable files are skipped with a warning)."""
        out: list[SegmentFileInfo] = []
        for p in sorted(self.outbox.rglob(f"*{_SUFFIX}")):
            try:
                out.append(_segment_info(p))
            except MaskStoreError as exc:
                log.warning("ignoring outbox file %s: %s", p.name, exc.message)
        return out

    def available_slots(self, fingerprint: str, ring: RingParams) -> int:
        """Undelivered slots for ``(fingerprint, ring)``."""
        return sum(s.slots for s in self.segments() if s.fingerprint == fingerprint and s.ring == ring.name)

    def writer(self, fingerprint: str, ring: RingParams, specs: Sequence[LinearSpec], **kw: Any) -> _ExportWriter:
        """Writer whose commit publishes into the outbox."""
        if self.destination_store_id is not None:
            kw.setdefault("destination", self.destination_store_id)
        return _ExportWriter(self, self._staging.writer(fingerprint, ring, specs, **kw))

    def _sign_into_outbox(self, seg_id: str) -> Path | None:
        """Sign the staged segment and move the sidecar into the outbox (before the segment itself)."""
        if self.signing_key is None:
            return None
        from pgw.maskstore.partner import sign_segment

        hits = list(self.staging_root.rglob(f"{seg_id}{_SUFFIX}"))
        if len(hits) != 1:
            raise MaskStoreError(f"exported segment {seg_id} not found in staging", details={"hits": len(hits)})
        sig = sign_segment(hits[0], self.signing_key)
        out = self.outbox / sig.name
        os.replace(sig, out)
        _fsync_dir(self.outbox)
        return out

    def _publish(self, seg_id: str) -> Path:
        sig = self._sign_into_outbox(seg_id)
        try:
            dest = self._move_to_outbox(seg_id)
        except BaseException:
            if sig is not None:
                sig.unlink(missing_ok=True)
            raise
        if sig is not None and sig.name != dest.name + _SIG_SUFFIX:
            os.replace(sig, dest.with_name(dest.name + _SIG_SUFFIX))
            _fsync_dir(self.outbox)
        return dest

    def _sign_published(self, dest: Path) -> None:
        """Recovery: sign an outbox segment that has no sidecar yet (e.g. key added after a crash)."""
        if self.signing_key is None or dest.with_name(dest.name + _SIG_SUFFIX).exists():
            return
        from pgw.maskstore.partner import sign_segment

        sign_segment(dest, self.signing_key)
        log.warning("signed outbox segment %s that had no signature", dest.name)

    def _move_to_outbox(self, seg_id: str) -> Path:
        exporter = getattr(self._staging, "export_segment", None)
        if exporter is not None:  # preferred if the store offers it (see INTERFACE_NOTES)
            dest = Path(exporter(seg_id, self.outbox))
        else:
            hits = list(self.staging_root.rglob(f"{seg_id}{_SUFFIX}"))
            if len(hits) != 1:
                raise MaskStoreError(f"exported segment {seg_id} not found in staging", details={"hits": len(hits)})
            dest = self.outbox / hits[0].name
            os.replace(hits[0], dest)
            _fsync_dir(self.outbox)
        info = _segment_info(dest)
        if info.kek_id != self.kek_id:
            dest.unlink(missing_ok=True)
            dest.with_name(dest.name + _SIG_SUFFIX).unlink(missing_ok=True)
            raise MaskStoreError(
                f"exported segment {seg_id} is not sealed to the recipient key",
                details={"kek_id": info.kek_id, "expected": self.kek_id},
            )
        log.info("exported segment %s (%d slots, %.1f MB) to outbox", seg_id, info.slots, info.size / 1e6)
        return dest

    def recover(self) -> list[str]:
        """Crash recovery (call at factory start-up, under the factory lock); return published ids.

        * Deletes partial staging files of interrupted writes (``cleanup_partials``).
        * Publishes segments that were committed in staging but not moved to the outbox before a
          crash. They are sealed to the recipient and were never used, so publishing is safe;
          ``export_segment`` refuses anything already exported or touched (no duplicates).
        """
        cleanup = getattr(self._staging, "cleanup_partials", None)
        if callable(cleanup):
            removed = cleanup()
            if removed:
                log.warning("removed %d partial staging file(s) from an interrupted run", len(removed))
        published: list[str] = []
        for p in sorted(self.staging_root.rglob(f"*{_SUFFIX}")):
            try:
                seg_id = _segment_info(p).segment_id
                self._publish(seg_id)
            except MaskStoreError as exc:
                log.warning("staging segment %s left in place: %s", p.name, exc.message)
                continue
            published.append(seg_id)
        if published:
            log.warning("published %d segment(s) stranded in staging by an interrupted run", len(published))
        for p in sorted(self.outbox.rglob(f"*{_SUFFIX}")):
            try:
                self._sign_published(p)
            except MaskStoreError as exc:
                log.warning("cannot sign outbox segment %s: %s", p.name, exc.message)
        return published

    def default_levels(self) -> tuple[int, int] | None:
        """No store-provided levels; the factory settings decide."""
        return None

    def stored_bytes(self) -> int:
        """Bytes of segment files in the outbox and staging area (awaiting delivery)."""
        total = 0
        for p in self.export_dir.rglob(f"*{_SUFFIX}*"):
            with contextlib.suppress(OSError):
                if p.is_file():
                    total += p.stat().st_size
        return total

    def state_dir(self) -> Path:
        """Factory state lives in the export directory."""
        return self.export_dir


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover
        pass
    finally:
        os.close(fd)

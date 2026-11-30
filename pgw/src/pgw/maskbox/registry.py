"""The box's pairing codes and paired laptops (``<state>/registry.json``, 0600, under a file lock).

Nothing secret is stored: a pairing code is kept as the SHA-256 of its secret, a laptop as the SHA-256 of its
bearer token (both secrets have 192 bits of entropy, so a plain hash is enough). Comparisons are constant-time
(:func:`hmac.compare_digest` on the digests). The server and the admin commands (``pgw maskbox pairing-code``,
``pgw maskbox laptops``) are separate processes: every change is a read-modify-write under ``registry.lock``.

A pairing code has a use limit (``max_uses``: how many laptops may pair with it), an expiry and can be revoked;
a laptop record has its mask store's id and HPKE recipient key (where its segments are sealed to), the lanes it
asked for, and can be revoked (its token stops working at once and its outbox is deleted by the server).
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hmac
import json
import os
import re
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pgw.core.errors import AuthError, ConfigError
from pgw.maskbox.common import LaneSpec, new_secret, sha256_hex

__all__ = ["TOKEN_PREFIX", "PairingCode", "Registry", "parse_duration"]

TOKEN_PREFIX = "pgwmbt1"  # noqa: S105 - a public prefix, not a secret
_ID = re.compile(r"^[0-9a-f]{16}$")
#: Lanes one laptop may register (models x schedules).
MAX_LANES = 16


def parse_duration(text: str | None) -> float | None:
    """``"7d"`` / ``"12h"`` / ``"30m"`` / ``"90s"`` / ``"never"`` -> seconds (None: never)."""
    if text is None or str(text).strip().lower() in ("", "never", "0"):
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhdw]?)\s*", str(text).lower())
    if not m:
        raise ConfigError(f"bad duration {text!r} (e.g. 7d, 12h, 30m)")
    mult = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}[m.group(2)]
    return float(m.group(1)) * mult


@dataclass(frozen=True)
class PairingCode:
    """A freshly created code: ``secret`` is shown once (the registry keeps its hash only)."""

    id: str
    secret: str
    expires_at: float | None
    max_uses: int


class Registry:
    """Pairing codes and laptops of one box (see the module docstring)."""

    def __init__(self, state_dir: Path):
        self.root = Path(state_dir)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root / "registry.json"
        self._lock_path = self.root / "registry.lock"

    # ---- storage --------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            doc = self._read()
            before = json.dumps(doc, sort_keys=True)
            yield doc
            if json.dumps(doc, sort_keys=True) != before:
                self._write(doc)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read(self) -> dict[str, Any]:
        try:
            doc = json.loads(self.path.read_text())
        except FileNotFoundError:
            doc = {}
        except ValueError as exc:
            raise ConfigError(f"mask box registry {self.path} is damaged") from exc
        if not isinstance(doc, dict):
            raise ConfigError(f"mask box registry {self.path} is damaged")
        doc.setdefault("version", 1)
        doc.setdefault("box_id", uuid.uuid4().hex[:16])
        doc.setdefault("codes", {})
        doc.setdefault("laptops", {})
        return doc

    def _write(self, doc: dict[str, Any]) -> None:
        from pgw.maskstore.counters import atomic_write

        atomic_write(self.path, json.dumps(doc, indent=1, sort_keys=True).encode(), mode=0o600)

    def snapshot(self) -> dict[str, Any]:
        """The registry as stored (hashes only; read under the lock)."""
        with self._locked() as doc:
            return dict(json.loads(json.dumps(doc)))

    @property
    def box_id(self) -> str:
        with self._locked() as doc:
            return str(doc["box_id"])

    # ---- pairing codes --------------------------------------------------------------------------------------
    def create_code(self, *, max_uses: int = 1, expires_in_s: float | None = 7 * 86400.0,
                    note: str = "") -> PairingCode:
        """A new pairing code (its secret is returned once)."""
        if not 1 <= int(max_uses) <= 100000:
            raise ConfigError("max_uses must be between 1 and 100000")
        secret = new_secret(24)
        cid = uuid.uuid4().hex[:16]
        now = time.time()
        exp = now + float(expires_in_s) if expires_in_s else None
        with self._locked() as doc:
            doc["codes"][cid] = {"secret_sha256": sha256_hex(secret), "created_at": now, "expires_at": exp,
                                 "max_uses": int(max_uses), "uses": 0, "revoked": False, "note": str(note)[:200]}
        return PairingCode(cid, secret, exp, int(max_uses))

    def revoke_code(self, code_id: str) -> None:
        with self._locked() as doc:
            rec = doc["codes"].get(code_id)
            if rec is None:
                raise ConfigError(f"no pairing code {code_id!r}")
            rec["revoked"] = True

    def list_codes(self) -> list[dict[str, Any]]:
        """Public view of every code (no hashes)."""
        now = time.time()
        out = []
        with self._locked() as doc:
            for cid, r in sorted(doc["codes"].items(), key=lambda kv: kv[1].get("created_at", 0)):
                state = ("revoked" if r.get("revoked") else
                         "expired" if r.get("expires_at") and now > float(r["expires_at"]) else
                         "used up" if int(r.get("uses", 0)) >= int(r.get("max_uses", 1)) else "active")
                out.append({"id": cid, "state": state, "uses": r.get("uses", 0), "max_uses": r.get("max_uses"),
                            "created_at": r.get("created_at"), "expires_at": r.get("expires_at"),
                            "note": r.get("note", "")})
        return out

    # ---- laptops --------------------------------------------------------------------------------------------
    def pair(self, secret: str, *, store_id: str, recipient_public: bytes, name: str = "",
             lanes: list[LaneSpec] | None = None) -> tuple[str, str]:
        """Consume one use of the code whose secret is ``secret`` and register a laptop; returns ``(laptop id,
        bearer token)``. A store that paired before is re-registered (new token, old one invalid, same outbox).

        Raises:
            AuthError: unknown, revoked, expired or used-up code (one message for all: no oracle).
            ConfigError: malformed store id or recipient key.
        """
        from pgw.factory.sinks import validate_recipient_public_key

        if not re.fullmatch(r"[0-9a-f]{8,64}", str(store_id)):
            raise ConfigError("store_id must be the mask store's hex id")
        validate_recipient_public_key(bytes(recipient_public))
        digest = sha256_hex(str(secret))
        now = time.time()
        with self._locked() as doc:
            hit = None
            for cid, r in doc["codes"].items():  # every code compared, constant time each: no early exit
                if hmac.compare_digest(str(r.get("secret_sha256", "")), digest):
                    hit = cid
            rec = doc["codes"].get(hit) if hit is not None else None
            if (rec is None or rec.get("revoked") or (rec.get("expires_at") and now > float(rec["expires_at"]))
                    or int(rec.get("uses", 0)) >= int(rec.get("max_uses", 1))):
                raise AuthError("mask box pairing refused: the pairing code is unknown, revoked, expired or used up "
                                "(ask your administrator for a new one: pgw maskbox pairing-code)")
            rec["uses"] = int(rec.get("uses", 0)) + 1
            lid = next((k for k, v in doc["laptops"].items() if v.get("store_id") == store_id
                        and not v.get("revoked")), None) or uuid.uuid4().hex[:16]
            token = f"{TOKEN_PREFIX}.{lid}.{new_secret(24)}"
            old = doc["laptops"].get(lid, {})
            doc["laptops"][lid] = {
                "token_sha256": sha256_hex(token), "store_id": store_id,
                "recipient_public": base64.b64encode(bytes(recipient_public)).decode(), "name": str(name)[:100],
                "created_at": old.get("created_at", now), "paired_at": now, "code_id": hit, "revoked": False,
                "lanes": old.get("lanes", {}),
            }
            for lane in lanes or []:
                self._add_lane(doc["laptops"][lid], lane)
        return lid, token

    @staticmethod
    def _add_lane(rec: dict[str, Any], lane: LaneSpec) -> None:
        lanes = rec.setdefault("lanes", {})
        if lane.key not in lanes and len(lanes) >= MAX_LANES:
            raise ConfigError(f"a laptop may register at most {MAX_LANES} lanes")
        lanes[lane.key] = lane.to_dict()

    def authenticate(self, authorization: str | None) -> tuple[str, dict[str, Any]]:
        """``Authorization: Bearer <token>`` -> ``(laptop id, record)``.

        Raises:
            AuthError: missing, malformed, unknown or revoked token (one message).
        """
        bad = AuthError("mask box: unknown or revoked laptop token (pair again: pgw sdk join-mask-box)")
        tok = (authorization or "")[7:].strip() if (authorization or "").startswith("Bearer ") else ""
        parts = tok.split(".")
        if len(parts) != 3 or parts[0] != TOKEN_PREFIX or not _ID.match(parts[1]):
            raise bad
        digest = sha256_hex(tok)
        doc = self._read_cached()
        rec = doc["laptops"].get(parts[1])
        want = str(rec.get("token_sha256", "")) if rec else "0" * 64
        if not hmac.compare_digest(want, digest) or rec is None or rec.get("revoked"):
            raise bad
        return parts[1], rec

    def add_lane(self, laptop_id: str, lane: LaneSpec) -> None:
        with self._locked() as doc:
            rec = doc["laptops"].get(laptop_id)
            if rec is None or rec.get("revoked"):
                raise AuthError("mask box: laptop revoked")
            self._add_lane(rec, lane)

    def revoke_laptop(self, laptop_id: str) -> None:
        with self._locked() as doc:
            rec = doc["laptops"].get(laptop_id)
            if rec is None:
                raise ConfigError(f"no laptop {laptop_id!r}")
            rec["revoked"] = True
            rec["token_sha256"] = ""

    def laptops(self, *, include_revoked: bool = False) -> dict[str, dict[str, Any]]:
        """Laptop records (no token hashes)."""
        doc = self._read_cached()
        out = {}
        for lid, r in doc["laptops"].items():
            if r.get("revoked") and not include_revoked:
                continue
            out[lid] = {k: v for k, v in r.items() if k != "token_sha256"}
        return out

    # the server reads the registry on every request: re-parse only when the file changed
    _cache: tuple[tuple[int, int, int], dict[str, Any]] | None = None

    def _read_cached(self) -> dict[str, Any]:
        try:
            st = self.path.stat()
            stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            return self._read()
        c = self._cache
        if c is not None and c[0] == stamp:
            return c[1]
        doc = self._read()
        self._cache = (stamp, doc)
        return doc

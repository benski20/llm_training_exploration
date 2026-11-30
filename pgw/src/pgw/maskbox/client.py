"""The laptop side of a mask box: pairing, lane registration and one pull round (transport and import).

:func:`pair` presents the pairing secret once (over the pinned TLS connection) with the mask store's id and HPKE
recipient public key; the box answers with a per-laptop bearer token and its Ed25519 signing public key, which the
laptop then trusts as the (only) partner key of its store. :func:`pull_round` is the courier's puller
(:func:`pgw.factory.courier.pull_once`) over that connection: list, download segment and signature into a private
inbox, verify the signature against the box's key, audit (:mod:`pgw.maskbox.audit`), import with the store's own
checks (signature, destination store id, every chunk's AEAD, soundness, mask reuse), and only then delete the remote
copy. Back-pressure: a lane is pulled only while the store holds fewer than its target slots.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pgw.core.errors import IntegrityError
from pgw.maskbox.common import BoxHTTP, BoxHTTPError, LaneSpec, PairingString

__all__ = ["BoxPairing", "PulledSegment", "pair", "pull_round"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BoxPairing:
    """The result of pairing (``token`` is secret: kept in a 0600 file)."""

    laptop_id: str
    token: str
    box_id: str
    signing_public_key: bytes
    signing_key_id: str


def pair(p: PairingString, *, store_id: str, recipient_public: bytes, name: str = "",
         lanes: list[LaneSpec] | None = None, timeout_s: float = 30.0) -> BoxPairing:
    """Pair this mask store with the box of ``p``.

    Raises:
        IntegrityError: the box's certificate does not match the pin.
        BoxHTTPError: the box refused (HTTP 401: the code is unknown, revoked, expired or used up).
        OSError: the box cannot be reached.
    """
    from pgw.maskstore.partner import partner_key_id

    c = BoxHTTP.from_pairing(p, timeout_s=timeout_s)
    r = c.json("POST", "/pair", {"secret": p.secret, "store_id": store_id,
                                 "recipient_public": base64.b64encode(recipient_public).decode(), "name": name[:100],
                                 "lanes": [ln.to_dict() for ln in lanes or []]})
    try:
        key = base64.b64decode(str(r["signing_public_key"]), validate=True)
        out = BoxPairing(str(r["laptop_id"]), str(r["token"]), str(r["box_id"]), key, str(r["signing_key_id"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise IntegrityError("the mask box sent a malformed pairing reply") from exc
    if len(key) != 32 or partner_key_id(key) != out.signing_key_id:
        raise IntegrityError("the mask box's signing key does not match its key id")
    return out


@dataclass
class PulledSegment:
    """One pulled segment's outcome (public values)."""

    name: str
    lane: str | None
    ok: bool
    slots: int = 0
    segment_id: str | None = None
    error: str | None = None
    code: str | None = None
    skipped: str | None = None
    audit_s: float = 0.0


def pull_round(c: BoxHTTP, inbox: Path, *, lanes: dict[tuple[str, str], LaneSpec], stock: Callable[[LaneSpec], int],
               target: Callable[[LaneSpec], int], import_one: Callable[[Path], str],
               audit_one: Callable[[LaneSpec, Path], dict[str, Any]] | None = None,
               verify_sig: Callable[[Path], None] | None = None, max_segments: int = 64,
               skip: set[str] | None = None, per_token: Callable[[LaneSpec], int] | None = None
               ) -> list[PulledSegment]:
    """Pull, audit and import what the box offers for ``lanes`` (``(fingerprint, ring) -> lane``) while the store
    stock of each lane is below its target; see the module docstring.

    ``stock(lane)`` / ``target(lane)``: the store's available slots and the target. ``verify_sig(path)``: the partner
    signature check (before the file is decrypted for the audit). ``import_one(path)``: imports (raises on refusal).

    Raises:
        IntegrityError: an audit or signature failure (the box must not be trusted any further).
        OSError / BoxHTTPError: the box cannot be reached or listed.
    """
    from pgw.factory.courier import _NAME, _SIG, _SUFFIX

    inbox.mkdir(parents=True, exist_ok=True, mode=0o700)
    have = {ln.key: int(stock(ln)) for ln in lanes.values()}
    # what the box schedules by: this store's stock, its target, and the mask slots one token takes here
    report = {ln.key: {"have": have[ln.key], "target": int(target(ln)),
                       "per_token": int(per_token(ln)) if per_token is not None else 1} for ln in lanes.values()}
    offered = c.json("GET", "/outbox", headers={"X-PGW-Stock": json.dumps(report, separators=(",", ":"))})
    segs = offered.get("segments") if isinstance(offered, dict) else None
    out: list[PulledSegment] = []
    for seg in segs or []:
        if len(out) >= max_segments:
            break
        name, sig = str(seg.get("name", "")), str(seg.get("sig", ""))
        if not (_NAME.match(name) and _NAME.match(sig) and sig == name + _SIG and name.endswith(_SUFFIX)):
            out.append(PulledSegment(name[:80], None, False, error="bad name offered"))
            continue
        if skip is not None and name in skip:
            continue  # refused before (reported once; the box's operator must look at it)
        lane = lanes.get((str(seg.get("fingerprint", "")), str(seg.get("ring", "")).upper()))
        if lane is None:
            continue  # another model of this store (pulled by the process that runs it)
        if have[lane.key] >= target(lane):
            continue  # back-pressure: the store is full for this lane
        local, lsig = inbox / name, inbox / sig
        try:
            c.download(f"/outbox/{urllib.parse.quote(sig)}", lsig)
            c.download(f"/outbox/{urllib.parse.quote(name)}", local)
        except (OSError, BoxHTTPError) as exc:
            for p in (local, lsig):
                p.unlink(missing_ok=True)
            out.append(PulledSegment(name, lane.key, False, error=f"download failed: {exc}"))
            continue
        res = PulledSegment(name, lane.key, False, slots=int(seg.get("slots") or 0))
        try:
            if verify_sig is not None:
                verify_sig(local)
            if audit_one is not None:
                res.audit_s = float(audit_one(lane, local).get("seconds", 0.0))
            res.segment_id = import_one(local)
            res.ok = True
            have[lane.key] += res.slots
        except IntegrityError:
            for p in (local, lsig):
                p.unlink(missing_ok=True)
            raise
        except Exception as exc:
            res.error = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"
            res.code = str(getattr(exc, "code", "")) or None
        finally:
            for p in (local, lsig, local.with_name(local.name + ".imported")):
                with contextlib.suppress(OSError):
                    if p.exists():
                        _shred(p)
        if res.ok or res.code == "mask_reuse":
            try:
                c.json("DELETE", f"/outbox/{urllib.parse.quote(name)}")
            except (OSError, BoxHTTPError) as exc:  # imported; the next round retries the delete
                log.warning("mask box: imported %s but the remote delete failed: %s", name, exc)
        out.append(res)
    return out


def _shred(p: Path) -> None:
    """Delete a local copy of a sealed segment (it is sealed to this store, but never leave copies behind)."""
    with contextlib.suppress(OSError):
        os.unlink(p)

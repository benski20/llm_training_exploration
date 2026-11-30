"""The customer mask box: a customer-owned machine that makes the one-time masks of every laptop.

A mask box (``pgw maskbox serve``) runs the plain ``W8 r mod 2^K`` factory of :mod:`pgw.factory.mask_service` (GPU,
or CPU with an explicit opt-in) from the **public** int8 weights, for every laptop paired with it, and hands each
laptop its masks over a small HTTPS API: segments HPKE-sealed to that laptop's mask store, Ed25519-signed by the box
and bound to that one store (the partner export of SPEC 7.7, :class:`pgw.factory.sinks.ExportSink`), in a
per-laptop outbox with the courier's list / get / delete semantics (:mod:`pgw.factory.courier`).

Laptops (the client library, ``mask_box=`` / ``PGW_MASK_BOX``) pair once with a one-string pairing code
(``pgw maskbox pairing-code``), pin the box's self-signed certificate by its SHA-256, pull segments into their own
encrypted mask store and run no mask factory of their own. Every segment is audited on the laptop with randomness
the box never sees before it is imported (:mod:`pgw.maskbox.audit`).

Modules: :mod:`pgw.maskbox.common` (pairing string, lane spec, certificate and pinned HTTPS client),
:mod:`pgw.maskbox.registry` (pairing codes and laptops, hashed at rest), :mod:`pgw.maskbox.server` (the box),
:mod:`pgw.maskbox.client` (pairing and the puller's transport), :mod:`pgw.maskbox.audit` (the laptop's check of a
segment), :mod:`pgw.maskbox.cli` (``pgw maskbox``).
"""

from __future__ import annotations

from pgw.maskbox.common import PAIRING_PREFIX, LaneSpec, PairingString

__all__ = ["PAIRING_PREFIX", "LaneSpec", "PairingString"]

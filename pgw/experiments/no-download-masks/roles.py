"""The three parties of the prototype, kept apart so that it is visible who holds what.

``Client`` has no attribute and no method that takes weights. It gets shapes, the public hints (checked
against pinned SHA-256 digests) and the provider's replies. UNREVIEWED DESIGN, experiment only.
"""

from __future__ import annotations

import time
from collections import defaultdict

import nd_masks as nd
import numpy as np

from pgw.core.errors import IntegrityError


class Provider:
    """Holds the int8 weights and the switched operand ``hs`` of every linear (public data, 32 KB per row)."""

    def __init__(self, weights: dict[str, np.ndarray], fingerprint: str, lay: nd.Layout):
        self.lay = lay
        self.a_seed, self.ks_seed = nd.public_seeds(fingerprint)
        self.w8 = weights
        self.seconds: dict[str, float] = defaultdict(float)
        t0 = time.perf_counter()
        self.hs = {lid: nd.switched_operand(w, nd.ring_rows(self.a_seed, w.shape[1], lid, lay), lay)
                   for lid, w in weights.items()}
        self.seconds["setup: hs = switch(W8 A), once per model"] += time.perf_counter() - t0

    def publish_hints(self) -> dict[str, np.ndarray]:
        """What a publisher does once per model (anyone with the public weights can redo and compare)."""
        t0 = time.perf_counter()
        k_hat = nd.ks_a(self.ks_seed, self.lay)
        hints = {lid: nd.build_hint(hs, k_hat, self.lay) for lid, hs in self.hs.items()}
        self.seconds["setup: public hint, once per model"] += time.perf_counter() - t0
        return hints

    def maskgen(self, linear: str, b_cols: np.ndarray, beta_hat: np.ndarray) -> np.ndarray:
        """One mask request: ciphertext bodies in, 36-bit reply values out."""
        t0 = time.perf_counter()
        y = nd.provider_gemm(self.w8[linear], b_cols)
        t1 = time.perf_counter()
        c0r = nd.provider_reply(y, self.hs[linear], beta_hat, self.lay)
        self.seconds["maskgen: GEMM W8 b"] += t1 - t0
        self.seconds["maskgen: switch, pack, key switch"] += time.perf_counter() - t1
        return c0r

    def linear(self, linear: str, x_hat: np.ndarray) -> np.ndarray:
        """The online product of today's protocol: ``W8 x_hat mod 2^32`` on a masked row."""
        return (self.w8[linear].astype(np.int64) @ np.asarray(x_hat, dtype=np.int64)) & 0xFFFFFFFF


class Client:
    """Holds the pinned public hints and its own secrets. No weights."""

    def __init__(self, shapes: dict[str, tuple[int, int]], hints: dict[str, np.ndarray], pins: dict[str, str],
                 fingerprint: str, lay: nd.Layout):
        self.lay = lay
        self.shapes = shapes  # linear id -> (out_features, in_features)
        self.seconds: dict[str, float] = defaultdict(float)
        t0 = time.perf_counter()
        for lid, hint in hints.items():
            if nd.hint_digest(hint) != pins[lid]:
                raise IntegrityError(f"hint of {lid} does not match its pinned digest: not used")
        self.hints = hints
        self.a_seed, ks_seed = nd.public_seeds(fingerprint)
        self.k_hat = nd.ks_a(ks_seed, lay)
        self.a_ring = {lid: nd.ring_rows(self.a_seed, n, lid, lay) for lid, (_m, n) in shapes.items()}
        self.seconds["setup: hash hints, expand public seeds"] += time.perf_counter() - t0

    def new_group(self) -> nd.GroupKey:
        t0 = time.perf_counter()
        key = nd.group_keygen(self.k_hat, self.lay)
        self.seconds["group: keys and reply key"] += time.perf_counter() - t0
        return key

    def request(self, linear: str, r: np.ndarray, key: nd.GroupKey) -> np.ndarray:
        t0 = time.perf_counter()
        b = nd.client_encrypt(r, self.a_ring[linear], key, linear, self.lay)
        self.seconds["masks: encrypt r"] += time.perf_counter() - t0
        return b

    def finish(self, linear: str, c0r: np.ndarray, key: nd.GroupKey) -> np.ndarray:
        t0 = time.perf_counter()
        masks = nd.client_decrypt(c0r, self.hints[linear], key, self.lay)
        self.seconds["masks: decrypt"] += time.perf_counter() - t0
        return masks

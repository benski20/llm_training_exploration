"""``pgw sdk prepare``: a model's one-time client setup ahead of the first request.

What the first request of a model otherwise waits for, done now, with progress, on every core, resumable:

1. enrollment of the API key (as the client does on first use);
2. the gateway's weight-free pack and the factory pack (the int8 weights, streamed from the provider and checked
   against the pinned fingerprint's manifest, SHA-256 per tensor); with ``factory_weights="stream"`` no factory pack
   (the weights are streamed for the hint and dropped; the factory's first check-stock pass streams them again);
3. with pks-v3 (``mask_scheme="pks-v3"``, or ``"auto"`` on the fused schedule) and ``hint="local"``, the pks-v3
   compact hint, built from the same weights while each linear is in memory (one pass over the weights; native
   kernels on every core: :mod:`pgw.hemask.hint_gemm`). Plain masks (the standard schedule's ``"auto"``) need none;
4. with plain masks, a **ready supply**: the model is started once and its background mask factory makes a small
   stock (:func:`pgw.sdk.options.starter_stock_slots`: one typical request of 256 prompt + 256 answer tokens, times
   ``spec_rows`` with speculation; capped at the stock target), so the first chat does not wait for masks. The stock
   stays in the mask store; every client of the same key and cache uses it and refills it in the background.
   ``stock_slots`` (``--stock-slots``) sets another size, ``0`` skips it. The encrypted schemes skip it unless asked
   (their stock needs the provider's mask generation and much more time).

An interrupted run continues where it stopped: the factory pack keeps a partial directory with the objects written
(the final full verification hashes every byte against the manifest), the hint keeps ``<store>.partial`` whose state
(seeds, per-linear SHA-256 and row norm) is authenticated with HMAC-SHA256 under the cache's hint key
(:class:`pgw.hemask.pks_backend.HintBuild`). The store becomes usable only when complete. A client started later
with the same cache picks the prepared hint up (:func:`pgw.provision.client.find_prepared_hint`) instead of building
it in the background factory.

**Run setup on a big box once, copy the cache.** The hint depends only on the public weights and two public seeds the
customer draws, so a large host the customer controls can prepare a model and the cache can be copied to the
application hosts: ``<cache>/models/<fingerprint[:16]>/`` (``pack``, ``factory-pack``, ``hints``) and
``<cache>/keys/pks-hint.key``. On the target the client opens the store only if ``meta.json`` verifies under that key
(HMAC-SHA256 over the seeds, the row norms that drive the noise refusal and every hint file's SHA-256), and the
factory re-hashes every hint file against those digests when it opens the store; the packs are verified against the
pinned fingerprint as always. The hint key authenticates, it does not encrypt (nothing in the cache needs secrecy
from the provider: the seeds are public); copy it over a channel you trust and keep it 0600, like the cache. Without
the key on the target, a copied store is ignored and the factory builds its own hint.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pgw.core.errors import ConfigError

__all__ = ["prepare"]


def prepare(model: str, *, api_key: str | None = None, options: Any = None, provisioner: Any = None,
            progress: Callable[[str], None] | None = None, enroll_transport: Any = None,
            build_hint: bool | None = None, stock_slots: int | None = None,
            stock_timeout_s: float | None = None) -> dict[str, Any]:
    """Prepare ``model`` under the client's cache (see the module docstring); returns a summary (paths, sizes,
    seconds; no secrets).

    Args:
        model: A supported model name (``qwen2.5-7b-instruct``).
        api_key: The SDK key (default ``PGW_API_KEY``).
        options: :class:`pgw.sdk.options.SDKOptions` (default: from the environment).
        provisioner: A :class:`pgw.sdk.provisioning.ProviderProvisioner` (default: the options' one).
        progress: Called with short progress lines (stage and counts; no secrets).
        build_hint: Build the pks-v3 hint now (default: when the options use pks-v3 with ``hint="local"``).
        stock_slots: Mask slots to have in stock before returning (default: :func:`pgw.sdk.options.starter_stock_slots`
            with plain masks, 0 with the encrypted schemes; capped at the stock target; 0: none).
        stock_timeout_s: How long to wait for that stock (default ``ready_timeout_s``).
    """
    from pgw.sdk.engine import Engine
    from pgw.sdk.keys import parse_key
    from pgw.sdk.options import SDKOptions, canonical_model, variant_base
    from pgw.sdk.provisioning import ProviderProvisioner

    name = canonical_model(model)
    opts = options if options is not None else SDKOptions.from_env()
    from pgw.sdk.credentials import resolve_key

    api_key = resolve_key(api_key, opts.state_dir)
    key = parse_key(api_key)
    prov = provisioner if provisioner is not None else ProviderProvisioner.from_options(opts)
    if not hasattr(prov, "prepare"):
        raise ConfigError("this provisioner has no prepare step (pgw sdk prepare needs the provider provisioner)")
    if build_hint is None:
        build_hint = opts.scheme == "pks-v3" and getattr(prov, "hint", "local") == "local"
    if stock_slots is not None and int(stock_slots) < 0:
        raise ConfigError("stock_slots must be >= 0")
    if not opts.factory or opts.mask_box is not None:
        stock_slots = 0  # no local factory (factory=False, or the masks come from a mask box)
    eng = Engine(key, opts, provisioner=prov, enroll_transport=enroll_transport)
    t0 = time.perf_counter()

    async def run() -> tuple[Any, bool]:
        session = await eng.ensure_session()
        entry = session.model_entry(name)
        if entry is None:
            session = await eng.ensure_session(force=True)
            entry = session.model_entry(name)
        if entry is None:
            raise ConfigError(f"the provider does not serve model {name!r} to this API key")
        eng.layout.ensure()
        masked = await eng._decide_masked_head(session, str(entry["fingerprint"]).lower())
        res = await asyncio.to_thread(prov.prepare, name, session=session, cache_dir=eng.layout.models_dir,
                                      progress=progress, masked_head=masked, build_hint=bool(build_hint))
        return res, masked

    stock: dict[str, Any] = {}
    try:
        res, masked = eng.call(run())
        want = stock_slots
        if want is None:  # -1: the starter stock, if the model's factory makes plain masks (decided at its start)
            fused = variant_base(name) is not None or opts.schedule == "fused"
            want = -1 if opts.scheme_for(fused) == "plain" else 0
        if want != 0:
            timeout = float(stock_timeout_s if stock_timeout_s is not None else opts.ready_timeout_s)
            stock = eng.call(_fill_stock(eng, name, int(want), timeout, progress))
    finally:
        eng.close()
    out: dict[str, Any] = {"model": name, "fingerprint": res.fingerprint, "masked_head": masked,
                           "pack": str(res.pack_path), "factory_pack": str(res.factory_pack_path or ""),
                           "hint_dir": str(res.hint_dir) if res.hint_dir else None, "source": res.source,
                           "factory_weights": getattr(res, "factory_weights", "pack"),
                           "seconds": round(time.perf_counter() - t0, 1), "mask_scheme": opts.scheme,
                           "stock_slots": stock.get("available", 0), "stock_target_slots": stock.get("want", 0),
                           "stock_seconds": stock.get("seconds")}
    for k in ("pack", "factory_pack", "hint_dir"):
        p = out[k]
        if p:
            out[k + "_bytes"] = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    return out


async def _fill_stock(eng: Any, name: str, want: int, timeout_s: float,
                      progress: Callable[[str], None] | None) -> dict[str, Any]:
    """Start ``name`` (its runtime and background mask factory, as a first request would) and wait until the mask
    stock holds ``want`` slots (``-1``: :func:`pgw.sdk.options.starter_stock_slots`), capped at the factory's target.
    Fails with a clear error when the factory fails, stalls or the time is up; the stock made so far is kept."""
    from pgw.sdk.engine import _health_of
    from pgw.sdk.errors import NotReadyError
    from pgw.sdk.factory import describe_setup
    from pgw.sdk.options import starter_stock_slots

    t0 = time.monotonic()
    deadline = t0 + max(1.0, timeout_s)
    h = await eng.ensure_model(name)
    if h.state != "ready":
        try:
            await asyncio.wait_for(h.ready_event.wait(), timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError as exc:
            raise NotReadyError(f"model {name!r} did not start within {timeout_s:.0f}s"
                                f"{': ' + h.error if h.error else ''}") from exc
    rt, fac = h.runtime, h.factory
    if fac is None:
        raise ConfigError(f"the mask factory of {name!r} did not start (see the log); no stock was made")
    if want < 0:
        if fac.plan.scheme != "plain":
            return {}  # schedule="auto" picked the fused schedule (encrypted masks): no ready supply by default
        rows = int(eng.options.spec_rows) if eng._spec_mode(name) != "off" else 1
        want = starter_stock_slots(rows)
    want = min(int(want), int(fac.plan.target_slots))
    last = -1.0
    while True:
        avail = int(await asyncio.to_thread(rt._available_slots))
        now = time.monotonic()
        if progress is not None and (now - last >= 2.0 or avail >= want):
            last = now
            setup = describe_setup(_health_of(fac)) if avail == 0 else None
            rate = avail / (now - t0) if now > t0 and avail else 0.0
            progress(f"masks: {avail}/{want} slots in stock" + (f" ({rate:.1f} slots/s)" if rate else "")
                     + (f"; {setup}" if setup else ""))
        if avail >= want:
            return {"available": avail, "want": want, "seconds": round(time.monotonic() - t0, 1)}
        hl = _health_of(fac)
        if fac.owner and fac.failures >= 3 and fac.last_error:
            raise ConfigError(f"the mask factory of {name!r} keeps failing: {fac.last_error} ({avail} of {want} "
                              "slots made; see factory.log under the cache's factory directory)")
        if hl.get("stalled") or hl.get("halted"):
            raise NotReadyError(f"the mask factory of {name!r} stopped making progress: "
                                f"{str(hl.get('stalled') or 'halted')[:300]} ({avail} of {want} slots made)")
        if now > deadline:
            raise NotReadyError(f"{avail} of {want} mask slots made for {name!r} in {timeout_s:.0f}s; the stock made "
                                "so far is kept and the client refills it in the background (raise --stock-timeout "
                                "or lower --stock-slots)")
        await asyncio.sleep(0.5)

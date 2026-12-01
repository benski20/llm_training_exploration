"""Provisioning: what the in-process gateway and its background mask factory need from the provider.

The default provisioner is :class:`ProviderProvisioner`, a thin layer over :func:`pgw.provision.client.provision`
(``docs/sdk/CONTRACT.md``, appendix A5) that adds what the client library decides:

* **Fingerprint pins.** The provider's catalog alone is never trusted. Every supported model has a pin
  (:data:`PINNED_MODELS`): the public Hugging Face checkpoint (repository and commit) and, where it was derived for
  this release, the expected pack fingerprint (``pgw pack <repo> --revision <commit> --name <model>`` with the default
  packing parameters). A provider serving another fingerprint is refused before anything is downloaded. For a model
  whose fingerprint is not baked in, the first provisioning re-derives the pack from the pinned public checkpoint
  (``source="hf"``) and requires the provider's fingerprint to match; the result is remembered in the cache
  (``public-check.json``) and the derived pack is reused. ``SDKOptions.model_fingerprints`` adds or replaces pins
  (custom packs); a replaced pin is the caller's explicit decision.
* **Hint.** ``hint="local"`` (default): the background mask factory builds the pks-v3 hint itself from the
  fingerprint-checked int8 weights (one-time: about 10-16 CPU-minutes at 7B with AMX / AVX-512 VNNI, then cached),
  unless :meth:`ProviderProvisioner.prepare` (``pgw sdk prepare``) built it ahead of time in the same pass as the
  factory pack; a prepared store is used when its ``meta.json`` verifies under the cache's hint key.
  ``hint="provider"`` (opt-in): the provider computes the expensive part for client-chosen seeds and the client
  accepts it only after a >= 40-bit check against the same weights (see :mod:`pgw.provision.client`); it streams
  about 44 GB at 7B.
* **Factory pack.** The gateway reads the weight-free pack (``pack_path``); the background factory needs the int8
  weights (its private check vectors ``v W8``, and the hint with ``hint="local"``), so they are kept once as a full
  pack next to it (``factory_pack_path``; about 6.5 GB at 7B, streamed from the provider and checked against the
  fingerprint). With ``factory_weights="stream"`` (opt-in) no factory pack is kept: the hint is built during
  provisioning from the streamed, checked weights, and the factory pre-draws its check material from a weight pass
  of its own whenever its stock runs low (:mod:`pgw.factory.checkstock`); a factory pack left by an earlier
  ``"pack"`` setup is deleted.

A provisioner is any callable ``provision(model, *, session, cache_dir, progress) -> object`` whose result
:func:`adapt` reads (``fingerprint``, ``pack_path``/``pack_dir``/``path``, optional ``hint_dir``/``hint_root``,
``hint_key_file``, ``factory_pack_path``/``factory_pack_dir``, ``name``, ``source``). A provisioner that also
accepts ``masked_head=`` gets the engine's decision. :class:`LocalPackProvisioner` serves full packs already on disk
(tests, air-gapped installs).
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pgw.core.errors import ConfigError, FingerprintMismatchError

__all__ = [
    "PINNED_MODELS",
    "LocalPackProvisioner",
    "ModelPin",
    "ProviderProvisioner",
    "Provisioned",
    "Provisioner",
    "adapt",
    "default_provisioner",
]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPin:
    """What a supported model must be: its public checkpoint and, when known, its pack fingerprint.

    Attributes:
        hf_repo: Hugging Face repository of the public checkpoint.
        revision: Commit of that repository (the pack records it; packing is deterministic for it).
        fingerprint: Expected pack fingerprint (``pgw pack hf_repo --revision revision --name <model>``, default
            parameters), or ``None``: derived from the public checkpoint on first use and cross-checked.
    """

    hf_repo: str
    revision: str
    fingerprint: str | None = None
    #: A model variant (``pgw.modelpack.variant``): its base model (whose own pin checks the base pack), and the
    #: fingerprint above is the variant's (bound to the base pack's and the surrogate tables'); ``label`` is shown
    #: in model lists. ``quality``: measured against the base (informational).
    variant_of: str | None = None
    label: str | None = None
    quality: tuple[tuple[str, float], ...] = ()


#: The release's pins: every model's pack fingerprint (pack format 2: bfloat16 embeddings / head), derived with
#: ``scripts/pin_model_fingerprints.py`` (the repository's pack tool on the public checkpoints at these commits). All
#: four on a Kaggle CPU kernel (2026-11-26, results/kaggle/sdk-pins-format2), 0.5B and 1.5B also on the integration
#: box (identical); the same run reproduced each format-1 pin (2026-11-25) and checked the format-1 and format-2
#: packs load bit-identical float32 tensors. 14B / 32B / 72B (pinned ahead of ``SUPPORTED_MODELS``, so their first
#: use needs no checkpoint either): one Kaggle CPU kernel each (2026-11-26, results/kaggle/sdk-pins-{14b,32b,72b}) with
#: the shard-wise packer (:mod:`pgw.modelpack.shardwise`, hash only; byte-identical to ``pack_checkpoint``, at 14B
#: also written, verified in full and compared file by file with ``pack_checkpoint`` on the whole checkpoint). A pin
#: without a fingerprint (a future model) is checked by re-deriving the pack from the public checkpoint on first
#: provisioning (shard by shard). The commits are the provider's (deploy/runpod/pod_boot.MODELS) where it has the
#: model; 14B and 72B: the hub's main at derivation time.
PINNED_MODELS: dict[str, ModelPin] = {
    "qwen2.5-0.5b-instruct": ModelPin("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775",
                                      "d773a502fb976d45070332cbd4222ee30bc971d14c7f9c56a317805c230c0b44"),
    "qwen2.5-1.5b-instruct": ModelPin("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                                      "3d198de49e61c32b43150c237c0fad0f1ec062f0a355df75d64706bbac8d70d9"),
    "qwen2.5-3b-instruct": ModelPin("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1",
                                    "0ec0b8b24b2bc59632d9530e1bfd749b082c101f82c5ff819f8e8c5ff4d8d752"),
    "qwen2.5-7b-instruct": ModelPin("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
                                    "f7c6fb4f5f8fbc5e4149972c07afdc749de8e5f9adc604d30edb7eb94b834b67"),
    # A model variant of the 7B (pgw.modelpack.variant; deploy/variants/qwen2.5-7b-instruct-fast): 7 of its 28 layers
    # converted to one provider trip by closed-form tables (stale attention + refit down, form TD, no training;
    # Kaggle kernel pgw-surrogate-7b v4). The fingerprint binds the 7B pack's pin above and every table's SHA-256.
    # Measured against the 7B (harness of research/reviews/parallel-conversion.md): chat top-1 agreement 0.931,
    # MMLU 0.702 vs 0.723 (-2.2 points), FineWeb perplexity +3.3 %, 50 instead of 57 trips per pass (49 instead
    # of 56 with layer 0's input local, the client's fused schedule). It is BELOW the usual release bar (chat
    # top-1 >= 0.95, MMLU within ~1 point, perplexity within ~+3 %) and ships by product decision, for its speed,
    # as an OPT-IN: since 2026-12-01 the default 7B of the quickstart, the platform and `pgw setup` is the base
    # model (it works out of the box; the variant's first-use setup was not finished after 33 minutes in the
    # same-data-centre run, pgw.sdk.firstuse, and it needs a 48 GB GPU on the provider).
    "qwen2.5-7b-instruct-fast": ModelPin(
        "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
        "cb5c301482ffbbe0c0f70974002f53379bbe656da84832eaca942996ce75ef45", variant_of="qwen2.5-7b-instruct",
        label="faster (50 instead of 57 round trips per token), slightly different answers than Qwen2.5 7B",
        quality=(("chat_top1", 0.931), ("mmlu", 0.702), ("mmlu_base", 0.723), ("ppl_rel", 0.033))),
    "qwen2.5-14b-instruct": ModelPin("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
                                     "d4afbe77ff07ee3e0b9fc2f1c2074930e2f8acfd358b73d3e4cdc5329c34c0b4"),
    "qwen2.5-32b-instruct": ModelPin("Qwen/Qwen2.5-32B-Instruct", "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
                                     "a4cf6ba9ac2b654fdd8a14b850a792772d7f3f918d671b0b6a124b01020dd372"),
    "qwen2.5-72b-instruct": ModelPin("Qwen/Qwen2.5-72B-Instruct", "495f39366efef23836d0cfae4fbe635880d2be31",
                                     "5e8001c02d7903a66f56d01f99890d56bff3bc5373eeaa451b80ceb0b98ab02f"),
}


@runtime_checkable
class Provisioner(Protocol):
    """``provision(model, *, session, cache_dir, progress) -> object`` (see the module docstring)."""

    def __call__(self, model: str, *, session: Any, cache_dir: Path,
                 progress: Callable[[str], None] | None = None) -> Any:  # pragma: no cover - protocol
        ...


@dataclass(frozen=True)
class Provisioned:
    """The normalized result of a provisioning call."""

    name: str
    fingerprint: str
    pack_path: Path
    hint_dir: Path | None = None
    hint_key_file: Path | None = None
    source: str = "provider"
    #: full pack (int8 weights) for the background factory; ``None``: ``pack_path`` is a full pack
    factory_pack_path: Path | None = None
    #: ``"stream"``: ``pack_path`` is the weight-free gateway pack and the factory streams ``W8`` per stock pass
    factory_weights: str = "pack"
    #: the pinned public checkpoint (the factory's ``factory_weights_source="hf"``)
    hf_repo: str | None = None
    hf_revision: str | None = None
    #: a model variant: its verified directory (variant.json + surrogate tables) on top of ``pack_path`` (the
    #: base pack); ``fingerprint`` is then the variant's
    variant_path: Path | None = None
    base_fingerprint: str | None = None


def _first(obj: Any, *names: str) -> Any:
    for n in names:
        v = obj.get(n) if isinstance(obj, Mapping) else getattr(obj, n, None)
        if v is not None:
            return v
    return None


def adapt(obj: Any, *, model: str) -> Provisioned:
    """Read a provisioning result (object or mapping) into :class:`Provisioned`.

    Raises:
        ConfigError: no fingerprint or no pack directory.
    """
    if isinstance(obj, Provisioned):
        return obj
    fp = _first(obj, "fingerprint", "pack_fingerprint")
    pack = _first(obj, "pack_path", "pack_dir", "path")
    if fp is None or pack is None:
        raise ConfigError(f"provisioning of {model!r} returned no fingerprint or pack directory")
    hint = _first(obj, "hint_dir", "hint_root")
    if hint is None:
        store = _first(obj, "hint_store", "hints")
        hint = getattr(store, "root", None) if store is not None else None
    key = _first(obj, "hint_key_file")
    fpack = _first(obj, "factory_pack_path", "factory_pack_dir")
    fp = str(fp).strip().lower()
    if len(fp) != 64 or any(c not in "0123456789abcdef" for c in fp):
        raise ConfigError(f"provisioning of {model!r} returned an invalid fingerprint")
    return Provisioned(name=str(_first(obj, "name") or model), fingerprint=fp, pack_path=Path(pack),
                       hint_dir=Path(hint) if hint is not None else None,
                       hint_key_file=Path(key) if key is not None else None,
                       source=str(_first(obj, "source") or "provider"),
                       factory_pack_path=Path(fpack) if fpack is not None else None)


def _progress_text(ev: Any) -> str:
    if not isinstance(ev, Mapping):
        return str(ev)
    stage, done, total, unit = ev.get("stage"), ev.get("done", 0), ev.get("total", 0), ev.get("unit", "")
    if unit == "bytes" and total:
        return f"{stage}: {done / 1e6:.1f} / {total / 1e6:.1f} MB"
    if total:
        return f"{stage}: {done} / {total} {unit}"
    return str(stage)


class ProviderProvisioner:
    """The default provisioner: :func:`pgw.provision.client.provision` with the library's pins and hint choice.

    Args:
        hint: ``"local"`` (default) or ``"provider"`` (see the module docstring).
        fingerprints: Extra or replacement pins ``{model: fingerprint}`` (``SDKOptions.model_fingerprints``).
        pins: The release pins (default :data:`PINNED_MODELS`).
        timeout_s: HTTP timeout of one provisioning request.
        pks_hint: The client uses pks-v3 (``SDKOptions.scheme``): with ``False`` (plain or mlwe masks) no pks-v3 hint
            is fetched from the provider, built or looked up (it would be unused: tens of GB or CPU-minutes).
    """

    def __init__(self, *, hint: Literal["local", "provider"] = "local",
                 fingerprints: Mapping[str, str] | None = None, pins: Mapping[str, ModelPin] | None = None,
                 timeout_s: float = 600.0, factory_weights: Literal["pack", "stream"] = "pack",
                 pks_hint: bool = True):
        if hint not in ("local", "provider"):
            raise ConfigError("hint must be 'local' or 'provider'")
        if factory_weights not in ("pack", "stream"):
            raise ConfigError("factory_weights must be 'pack' or 'stream'")
        self.hint = hint
        self.factory_weights = factory_weights
        self.pks_hint = bool(pks_hint) or factory_weights == "stream"
        self.fingerprints = {k.lower(): str(v).lower() for k, v in (fingerprints or {}).items()}
        self.pins = dict(PINNED_MODELS if pins is None else pins)
        self.timeout_s = timeout_s

    @classmethod
    def from_options(cls, options: Any) -> ProviderProvisioner:
        """The provisioner for :class:`pgw.sdk.options.SDKOptions` (``hint``, ``model_fingerprints``)."""
        h = getattr(options, "hint", "auto")
        # "auto": the standard schedule's hint is built locally (as before); the fused schedule's own hint is the
        # factory's (FactoryPlan.hint_source), whatever this provisioner does with the base pack's
        return cls(hint="provider" if h == "provider" else "local",
                   fingerprints=getattr(options, "model_fingerprints", None) or None,
                   timeout_s=max(60.0, float(getattr(options, "timeout_s", 600.0))),
                   factory_weights=getattr(options, "factory_weights", "pack"),
                   pks_hint=str(getattr(options, "scheme", "pks-v3")) == "pks-v3")

    def expected_fingerprint(self, model: str) -> str | None:
        """The pinned fingerprint of ``model`` (an explicit option first, then the release pin)."""
        m = model.lower()
        if m in self.fingerprints:
            return self.fingerprints[m]
        pin = self.pins.get(m)
        return pin.fingerprint if pin is not None else None

    def __call__(self, model: str, *, session: Any, cache_dir: Path,
                 progress: Callable[[str], None] | None = None, masked_head: bool = False) -> Provisioned:
        """Provision ``model`` (blocking; the engine runs it in a worker thread).

        With ``hint="local"`` a complete hint store prepared ahead of time (:meth:`prepare`, ``pgw sdk prepare``;
        here or on another host whose cache was copied) is handed to the factory when its ``meta.json`` verifies
        under the cache's hint key (:func:`pgw.provision.client.find_prepared_hint`); otherwise the factory builds the
        hint on first use, as before.

        Raises:
            FingerprintMismatchError: the provider serves another pack than the pin (or than the public checkpoint).
            IntegrityError: an artifact, a weight or a provider hint operand failed its check.
            ConfigError / ModelNotFoundError / ServiceUnavailableError (from :func:`pgw.provision.client.provision`).
        """
        return self._provision(model, session=session, cache_dir=cache_dir, progress=progress,
                               masked_head=masked_head)

    def prepare(self, model: str, *, session: Any, cache_dir: Path, progress: Callable[[str], None] | None = None,
                masked_head: bool = False, build_hint: bool = True) -> Provisioned:
        """The one-time setup of ``model`` ahead of the first request (``pgw sdk prepare``): artifacts, the factory
        pack and, with ``hint="local"`` and ``build_hint``, the pks-v3 hint, built in one pass over the weights on
        every core and resumable after an interruption (:func:`pgw.provision.client.provision` with ``resume``)."""
        return self._provision(model, session=session, cache_dir=cache_dir, progress=progress,
                               masked_head=masked_head, build_hint=build_hint, resume=True)

    def _provision(self, model: str, *, session: Any, cache_dir: Path, progress: Callable[[str], None] | None,
                   masked_head: bool, build_hint: bool = False, resume: bool = False) -> Provisioned:
        pin = self.pins.get(model.lower())
        if pin is not None and pin.variant_of:
            return self._provision_variant(model, pin, session=session, cache_dir=cache_dir, progress=progress,
                                           build_hint=build_hint, resume=resume)
        return self._provision_base(model, session=session, cache_dir=cache_dir, progress=progress,
                                    masked_head=masked_head, build_hint=build_hint, resume=resume,
                                    base_hint=self.pks_hint)

    def _provision_variant(self, model: str, pin: ModelPin, *, session: Any, cache_dir: Path,
                           progress: Callable[[str], None] | None, build_hint: bool, resume: bool) -> Provisioned:
        """A model variant: its base model's artifacts (checked against the base's own pin, as for the base), then
        the variant's tables from the provider, verified against this release's variant pin (which binds the base
        pack's fingerprint and every table's SHA-256). Fails closed; a variant never stands in for its base."""
        import dataclasses
        import hashlib

        from pgw.core.errors import IntegrityError
        from pgw.core.fingerprint import validate_fingerprint
        from pgw.modelpack.variant import VARIANT_FILES, load_variant

        entry = session.model_entry(model) if session is not None else None
        if not entry:
            raise ConfigError(f"the provider's enrollment does not list model {model!r}")
        served = validate_fingerprint(str(entry["fingerprint"]).lower())
        expected = self.fingerprints.get(model.lower()) or pin.fingerprint
        if expected is None:
            raise ConfigError(f"model variant {model!r} has no fingerprint pin")
        if served != expected:
            raise FingerprintMismatchError(
                f"the provider serves {model!r} as {served[:12]}, but this library pins {expected[:12]}; refusing it",
                details={"model": model})
        base_name = str(pin.variant_of)
        # no base-pack hint: a variant runs the fused schedule, whose factory uses its own hint over the fused2
        # linears (hint-fused); a base hint would cost the full local build or ~44 GB of H at 7B for nothing
        base = self._provision_base(base_name, session=session, cache_dir=cache_dir, progress=progress,
                                    masked_head=False, build_hint=False, resume=resume, base_hint=False)
        root = Path(cache_dir)
        root = root if root.name == "models" else root / "models"
        vdir = root / expected[:16] / "variant"
        v = None
        if vdir.is_dir():
            try:
                v, _s = load_variant(vdir, base_fingerprint=base.fingerprint, expected_fingerprint=expected)
            except Exception as exc:  # a damaged or stale cache copy: fetched again below, verified the same way
                log.warning("model variant %s: cached tables refused (%s); fetching them again", model,
                            getattr(exc, "message", type(exc).__name__))
        if v is None:
            import shutil

            shutil.rmtree(vdir, ignore_errors=True)
            tmp = vdir.with_name("variant.part")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True, mode=0o700)
            with session.http_client(timeout_s=self.timeout_s) as c:
                for name in VARIANT_FILES:
                    if progress is not None:
                        progress(f"model variant tables: {name}")
                    with c.stream("GET", f"/pgw/v1/provision/variants/{expected}/{name}") as r:
                        if r.status_code != 200:
                            raise ConfigError(f"the provider did not hand out {model!r}'s tables "
                                              f"(HTTP {r.status_code})")
                        hs = hashlib.sha256()
                        with (tmp / name).open("wb") as out:  # streamed: GBs at 7B
                            for chunk in r.iter_bytes(4 << 20):
                                hs.update(chunk)
                                out.write(chunk)
                        got = r.headers.get("PGW-Sha256")
                    if got is not None and got != hs.hexdigest():
                        raise IntegrityError(f"model variant {model!r}: {name} was damaged in transit")
            v, _s = load_variant(tmp, base_fingerprint=base.fingerprint, expected_fingerprint=expected)
            tmp.rename(vdir)
        if v.name != model.lower():
            raise IntegrityError(f"model variant tables of {v.name!r}, not {model!r}")
        return dataclasses.replace(base, name=model, fingerprint=expected, variant_path=vdir,
                                   base_fingerprint=base.fingerprint, source=base.source + "+variant")

    def _provision_base(self, model: str, *, session: Any, cache_dir: Path, progress: Callable[[str], None] | None,
                        masked_head: bool, build_hint: bool = False, resume: bool = False,
                        base_hint: bool = True) -> Provisioned:
        from pgw.core.fingerprint import validate_fingerprint
        from pgw.provision.client import provision
        from pgw.provision.session import ProvisionSession

        entry = session.model_entry(model) if session is not None else None
        if not entry:
            raise ConfigError(f"the provider's enrollment does not list model {model!r}")
        served = validate_fingerprint(str(entry["fingerprint"]).lower())
        expected = self.expected_fingerprint(model)
        pin = self.pins.get(model.lower())
        if expected is not None and served != expected:
            raise FingerprintMismatchError(
                f"the provider serves {model!r} as pack {served[:12]}, but this library pins {expected[:12]} "
                "(a different checkpoint or packing); refusing it", details={"model": model})
        if expected is None:
            if pin is None:
                raise ConfigError(f"no fingerprint pin for model {model!r}: pass model_fingerprints={{...}}")
            for k, want in (("hf_repo", pin.hf_repo), ("revision", pin.revision)):
                got = entry.get(k)
                if got is not None and str(got) != want:
                    raise FingerprintMismatchError(
                        f"the provider packs {model!r} from {k} {str(got)[:48]!r}, not the pinned {want[:48]!r}",
                        details={"model": model})
        root = Path(cache_dir)
        root = root.parent if root.name == "models" else root  # provision() keeps models/ and keys/ under it

        def say(ev: Any) -> None:
            if progress is not None:
                progress(_progress_text(ev))

        ps = ProvisionSession(base_url=session.service_url, token=session.token().get_secret_value(),
                              ca_file=session.ca_file, client_cert_file=session.client_cert_file,
                              client_key_file=session.client_key_file, timeout_s=self.timeout_s)
        hint: Literal["provider", "local", "none"] = "provider" if self.hint == "provider" and base_hint else "none"
        stream = self.factory_weights == "stream"
        if (build_hint or stream) and self.hint == "local" and base_hint:
            # prepare: the fused, resumable build now (else: the factory on first use). Weight-free factory: always
            # now, from the weights streamed for it (the factory keeps none to build it from)
            hint = "local"
        source = "provider"
        kw: dict[str, Any] = {"session": ps, "cache_dir": root, "progress": say, "expected_fingerprint": served,
                              "masked_head": masked_head, "factory_pack": not stream}
        if resume:
            kw["resume"] = True
        try:
            if expected is None and not self._public_check_ok(root, served, pin):
                assert pin is not None
                log.info("provisioning %s: deriving the pack from the public checkpoint %s@%s to check the "
                         "provider's fingerprint (first use only)", model, pin.hf_repo, pin.revision[:12])
                pm = provision(model, hint=hint, source="hf", hf_repo=pin.hf_repo, hf_revision=pin.revision,
                               hf_name=model, **kw)
                self._record_public_check(root, served, pin)
                source = "provider+public-check"
            else:
                pm = provision(model, hint=hint, **kw)
        finally:
            ps.close()
        try:
            has_hint = pm.hint_store is not None
            hint_dir, key_file = (pm.hint_root, pm.hint_key_file) if has_hint else (None, None)
            if not has_hint and self.hint == "local" and base_hint:
                from pgw.provision.client import find_prepared_hint

                found = find_prepared_hint(root, pm.fingerprint, masked_head=masked_head)
                if found is not None:
                    hint_dir, key_file = found
                    source += "+prepared-hint"
            if stream:
                from pgw.provision.client import FACTORY_PACK_DIR

                old = Path(pm.pack_dir).parent / FACTORY_PACK_DIR
                if old.is_dir():  # left by an earlier factory_weights="pack" setup: the point is not to keep it
                    import shutil

                    log.info("factory_weights='stream': deleting the factory pack %s (%.2f GB)", old,
                             sum(f.stat().st_size for f in old.rglob("*") if f.is_file()) / 1e9)
                    shutil.rmtree(old, ignore_errors=True)
                source += "+stream"
            return Provisioned(name=model, fingerprint=pm.fingerprint, pack_path=pm.pack_dir, hint_dir=hint_dir,
                               hint_key_file=key_file, source=source,
                               factory_pack_path=None if stream else pm.factory_pack_dir,
                               factory_weights=self.factory_weights,
                               hf_repo=pin.hf_repo if pin is not None else None,
                               hf_revision=pin.revision if pin is not None else None)
        finally:
            pm.close()  # the factory opens the hint store itself

    @staticmethod
    def _check_file(root: Path, fp: str) -> Path:
        return root / "models" / fp[:16] / "public-check.json"

    def _public_check_ok(self, root: Path, fp: str, pin: ModelPin | None) -> bool:
        if pin is None:
            return False
        try:
            d = json.loads(self._check_file(root, fp).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return bool(d.get("fingerprint") == fp and d.get("hf_repo") == pin.hf_repo
                    and d.get("revision") == pin.revision)

    def _record_public_check(self, root: Path, fp: str, pin: ModelPin) -> None:
        from pgw.core.fileio import atomic_write_text

        with contextlib.suppress(OSError):
            atomic_write_text(self._check_file(root, fp), json.dumps(
                {"fingerprint": fp, "hf_repo": pin.hf_repo, "revision": pin.revision, "checked_at": time.time()})
                + "\n", mode=0o600)


def default_provisioner(options: Any = None) -> Provisioner:
    """The default provisioner for ``options`` (:class:`ProviderProvisioner`)."""
    return ProviderProvisioner.from_options(options) if options is not None else ProviderProvisioner()


class LocalPackProvisioner:
    """Provisioning from model packs already on this host (the existing local pack and hint code paths).

    Args:
        packs: ``{model name: pack directory}``. The pack is checked against the provider's fingerprint for the
            model (``session.model_entry(model)``) with a full verification.
        hint_dirs: Optional ``{model name: pks-v3 hint root}``; without one the factory builds the hint locally.
    """

    def __init__(self, packs: Mapping[str, Path | str], hint_dirs: Mapping[str, Path | str] | None = None,
                 variants: Mapping[str, Path | str] | None = None, pins: Mapping[str, ModelPin] | None = None):
        self.packs = {k.lower(): Path(v) for k, v in packs.items()}
        self.hint_dirs = {k.lower(): Path(v) for k, v in (hint_dirs or {}).items()}
        #: ``{variant name: variant directory}`` on this host, checked against the variant pin of ``pins``
        self.variants = {k.lower(): Path(v) for k, v in (variants or {}).items()}
        self.pins = dict(PINNED_MODELS if pins is None else pins)

    def __call__(self, model: str, *, session: Any, cache_dir: Path,
                 progress: Callable[[str], None] | None = None) -> Provisioned:
        from pgw.modelpack import ModelPack

        pin = self.pins.get(model.lower())
        if pin is not None and pin.variant_of:  # a model variant: the base's local pack + the pinned tables
            import dataclasses

            from pgw.modelpack.variant import load_variant

            vdir = self.variants.get(model.lower())
            if vdir is None or not pin.fingerprint:
                raise ConfigError(f"no local tables or no pin for model variant {model!r}")
            entry = session.model_entry(model) if session is not None else None
            if entry is not None and str(entry["fingerprint"]).lower() != pin.fingerprint:
                raise FingerprintMismatchError(f"the provider serves {model!r} as {str(entry['fingerprint'])[:12]}, "
                                               f"but this library pins {pin.fingerprint[:12]}; refusing it")
            base = self(str(pin.variant_of), session=session, cache_dir=cache_dir, progress=progress)
            v, _s = load_variant(vdir, base_fingerprint=base.fingerprint, expected_fingerprint=pin.fingerprint)
            return dataclasses.replace(base, name=model, fingerprint=v.fingerprint, variant_path=vdir,
                                       base_fingerprint=base.fingerprint, source="local+variant")
        path = self.packs.get(model.lower())
        if path is None:
            raise ConfigError(f"no local pack for model {model!r}")
        entry = session.model_entry(model) if session is not None else None
        expected = str(entry["fingerprint"]) if entry else None
        if progress is not None:
            progress(f"verifying the local pack for {model}")
        with ModelPack.open(path, verify="full", expected_fingerprint=expected) as p:
            fp = p.fingerprint
        return Provisioned(name=model, fingerprint=fp, pack_path=path, hint_dir=self.hint_dirs.get(model.lower()),
                           source="local")

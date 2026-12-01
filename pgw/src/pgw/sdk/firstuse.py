"""First-use setup time per model, from measurements (``pgw setup`` prints one line of it; the docs quote it).

The time from an empty machine to the first answer: the download of the model's public data, any one-time mask
setup, and the first masks. Every figure below is a measurement with its date and machine, or is marked as an
estimate from one; nothing here is a promise for another machine or link.

* ``qwen2.5-7b-instruct`` (standard schedule, plain local masks): RunPod EUR-IS-1, 2026-12-01
  (``benchmarks/results/runpod/20261201-colo7b``): a 16-vCPU client in the provider's data centre held 904 mask
  slots 2.3 minutes after a cold start, the 6.5 GB download included. There is no one-time mask setup.
* ``qwen2.5-7b-instruct-fast`` (fused schedule, provider-assisted ``pks-v3`` masks), same night: the weights and
  the variant's tables took about 2 minutes to download, deriving the fused tables and connecting 2.6 more (16
  vCPUs; about 4 minutes on 4), and the one-time mask setup had not finished 28 minutes after it began, when the
  run ended: 33 minutes in all, with no answer. Since then the setup takes its expensive part from the provider or
  computes it on the client, whichever is measured to be faster on the first two layers, and the provider prepares
  it with a fifth of the host work per block. Measured on this repository's 4-vCPU AMX build machine with
  synthetic layers of the 7B's shapes (``benchmarks/results/fused_setup``): 3.2 minutes for the whole one-time
  mask setup computed on the client. That path has not been timed against a live service, and the first
  encrypted masks after it have never been measured in a same-data-centre run.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FIRST_USE", "FirstUse", "first_use_note"]


@dataclass(frozen=True)
class FirstUse:
    """First-use setup of one model. ``seconds``: the measured total (``None``: never measured to the end);
    ``at_least_s``: a measured lower bound of a run that did not finish; ``estimate_s``: the sum of the measured
    parts where the whole was not measured; ``note``: the one line ``pgw setup`` prints."""

    seconds: float | None
    note: str
    at_least_s: float | None = None
    estimate_s: float | None = None


#: Measured parts of the fused variant's first use (seconds): download of weights and tables (live, 16 vCPUs, same
#: data centre: the client's log), fused table derivation and connecting (live: the provider logged the client's
#: hint request 277 s after the client started), the one-time mask setup computed on the client (4 AMX vCPUs,
#: synthetic layers of the 7B's shapes: benchmarks/results/fused_setup).
FAST_DOWNLOAD_S = 120.0
FAST_TABLES_S = 157.0
FAST_HINT_LOCAL_S = 190.0

FIRST_USE: dict[str, FirstUse] = {
    "qwen2.5-7b-instruct": FirstUse(
        140.0,
        "first use: about 2 to 3 minutes, download included, and no one-time mask setup (measured 2026-12-01: a "
        "16-vCPU server in the provider's data centre held 904 mask slots 2.3 minutes after a cold start)"),
    "qwen2.5-7b-instruct-fast": FirstUse(
        None,
        "first use: long. Measured 2026-12-01 on a 16-vCPU server in the provider's data centre: not ready after 33 "
        "minutes. With the setup changes made since, the measured parts add up to about 8 minutes (download 2, "
        "tables 3, one-time mask setup 3 on 4 AMX cores) plus the first encrypted masks, which are not measured; "
        "the whole has not been timed against a live service. qwen2.5-7b-instruct needs none of this",
        at_least_s=33 * 60.0, estimate_s=FAST_DOWNLOAD_S + FAST_TABLES_S + FAST_HINT_LOCAL_S),
}


def first_use_note(model: str) -> str:
    """The one-line note for ``model`` (a model without a measurement says so)."""
    fu = FIRST_USE.get(str(model).lower())
    if fu is None:
        return ("first use: not measured for this model (a download of its public data, then masks made on this "
                "machine; smaller models are faster than the 7B's 2 to 3 minutes)")
    return fu.note

#!/usr/bin/env python3
"""Wire, provider and client costs per row of the closed-form parallel conversion forms (stdlib only).

Numbers for ``research/reviews/parallel-conversion.md`` (section "closed-form surrogates"). Shapes from each
checkpoint's public ``config.json``. Ring K56C53 (fused schedules): 7 bytes per element. Per layer and row:

* sequential layer (fused2, 2 trips): up ``2d + nq + I`` (R, a; R, m), down ``2d + 2I + nq + 2nk`` (H, gate_up;
  H, next qkv);
* parallel layer, plain or G / GD surrogate (1 trip): up ``d + nq + I`` (R, [a | m]), down ``d + nq + 2nk + 2I``
  (H, next [qkv ; gate_up]): the surrogate's matrices have the shapes of the ones they replace;
* Gprev (+ the previous token's attention output of the layer as masked input): up + ``d``; provider + ``2I x d``;
  one more mask product per slot (``G_prev r_e``);
* S (stale attention: the client's attention of layer l+1 from the current token's q/k/v on ``h_l``): up + ``nq``
  (the stale output) + ``d`` (the mask carrier of ``W_o a_stale``), down + ``nq + 2nk`` (the stale q/k/v one trip
  ahead) + ``d`` (``W_o a_stale`` for the client's rms); provider + ``d x nq + d x (nq + 2nk)``.

Run: ``python research/reviews/parallel_surrogate_numbers.py``.
"""

from __future__ import annotations

RING_BYTES = 7  # K56

#: name: (layers, d, I, heads, kv heads, head dim)
MODELS = {
    "Qwen2.5-0.5B": (24, 896, 4864, 14, 2, 64),
    "Qwen2.5-1.5B": (28, 1536, 8960, 12, 2, 128),
    "Qwen2.5-3B": (36, 2048, 11008, 16, 2, 128),
    "Qwen3-1.7B": (28, 2048, 6144, 16, 8, 128),
    "Qwen3-4B": (36, 2560, 9728, 32, 8, 128),
}


def per_layer(d: int, inter: int, nq: int, nk: int) -> dict[str, tuple[int, int, int]]:
    """(up elements, down elements, provider weights) per layer and row for each layer form."""
    w_layer = d * (nq + 2 * nk) + nq * d + 3 * d * inter
    seq = (2 * d + nq + inter, 2 * d + 2 * inter + nq + 2 * nk, w_layer)
    par = (d + nq + inter, d + nq + 2 * nk + 2 * inter, w_layer)
    gprev = (par[0] + d, par[1], w_layer + 2 * inter * d)
    stale = (par[0] + nq + d, par[1] + nq + 2 * nk + d, w_layer + d * nq + d * (nq + 2 * nk))
    return {"sequential (2 trips)": seq, "parallel / G / GD (1 trip)": par, "Gprev (1 trip)": gprev,
            "S stale attention (1 trip)": stale}


def main() -> None:
    for name, (L, d, inter, nh, nkv, hd) in MODELS.items():
        nq, nk = nh * hd, nkv * hd
        forms = per_layer(d, inter, nq, nk)
        seq = forms["sequential (2 trips)"]
        print(f"{name}: L={L} d={d} I={inter} nq={nq} nk={nk}")
        for f, (up, down, w) in forms.items():
            print(f"  {f:28s} up {up:6d} el ({up * RING_BYTES / 1024:6.1f} KiB)  down {down:6d} el "
                  f"({down * RING_BYTES / 1024:6.1f} KiB)  vs sequential up {up / seq[0]:.3f}x down "
                  f"{down / seq[1]:.3f}x  provider weights {w / seq[2]:.3f}x")
        tot_seq = L * (seq[0] + seq[1]) * RING_BYTES
        par = forms["parallel / G / GD (1 trip)"]
        tot_par = L * (par[0] + par[1]) * RING_BYTES
        print(f"  per token-row, all layers: sequential {tot_seq / 2**20:.2f} MiB, all converted (G/GD) "
              f"{tot_par / 2**20:.2f} MiB ({tot_par / tot_seq:.3f}x); trips {2 * L + 1} -> {L + 1}")


if __name__ == "__main__":
    main()

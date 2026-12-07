# No-download masks: prototype (2026-12-07)

**Unreviewed design, experiment only.** Nothing here is used by the SDK, the service or the browser client.
Design, sizes, security argument and open questions: [`docs/research/no-download-masks.md`](../../docs/research/no-download-masks.md).

A client that never reads the int8 weights `W8` gets the mask products `W8 r mod 2^32` from the provider,
which sees ciphertexts only, and checks them without the weights. The algebra is pks-v3's
(`src/pgw/hemask/pks.py`) with public seeds, a public hash-pinned hint, a group size `d` that is a parameter
(64 here; pks-v3: 256) and one key per group for all linears.

## Result (measured, 4 shared vCPUs, numpy reference, no GPU)

One real decoder layer of Qwen2.5-0.5B (layer 0: `qkv`, `o`, `gate_up`, `down`; 12,672 output rows), one group
of 64 slots = 50 token positions + 14 check slots (`results/layer0_d64.json`):

* **811,008 mask values, all equal to `W8 r mod 2^32` computed directly.** The client object holds the public
  hints (checked against pinned SHA-256 digests), the shapes and its own secrets, nothing else.
* The check values `B W8` of a secret basis (for the online Freivalds check) come out exact through the same
  path on the transposed weights and pass the weight-free cross-check.

| | this layer and group | per token position, 24 layers |
|---|---|---|
| upload: ciphertext bodies | 3.38 MB | 1.62 MB |
| upload: reply key (once per group, serves all layers) | 7.08 MB | 0.14 MB |
| reply | 3.65 MB | 1.75 MB |
| hint (once per model, public, pinned) | 4.87 MB | 116.8 MB for the model |
| provider time: GEMM / switch, pack, key switch | 0.50 s / 35.4 s | 17 s |
| client time: keys / encrypt / decrypt / check slots | 0.58 s / 0.39 s / 0.26 s / 0.008 s | 0.33 s |
| publisher, once per model: operand / hint | 23 s / 37 s | about 24 min |

Read the times with care. They are of a numpy reference: it recomputes the transform of the whole key-switch
operand on every request (35 of the provider's 36 seconds) and has no native kernel. The repository's native
pks-v3 kernels (256 slots) need 74 ms of provider CPU and 7.3 ms of client CPU per slot at 0.5B
(`benchmarks/results/he-masks-20261203/README.md`). The estimate for a GPU provider, with its inputs, is in the
design note, section 8: 10-20 ms per position at 0.5B, 50-110 ms at 7B. **Not measured.** Per position the
bytes are above the design note's table because the 14 check slots here share one 64-slot group.

Proven by this prototype: exactness on real weights and shapes, the byte counts, and the behaviour of the
tamper cases below on one linear. Not proven: any security property, any speed on a GPU or in a browser,
anything at 7B.

## Files

| file | what |
|---|---|
| `nd_masks.py` | the scheme with `d` as a parameter. Layout-independent parts are imported from `pgw.hemask.pks` |
| `roles.py` | `Provider` (holds `W8`) and `Client` (cannot: no method or attribute takes weights), with timers |
| `run_layer.py` | one real layer end to end, bytes, times, extrapolation; `--transposed` adds the check values |
| `sizes.py` | the arithmetic of the design note's tables for 0.5B and 7B (no pack needed) |
| `test_nd_masks.py` | tests, 35 s here |
| `results/layer0_d64.json` | the run above |

## Run

```bash
cd pgw && export PYTHONPATH=$PWD/src:$PWD/experiments/no-download-masks
python -m pytest experiments/no-download-masks -q            # 8 tests, about 35 s
python experiments/no-download-masks/run_layer.py --layer 0 --slots 64 --real 50 --transposed \
    --out experiments/no-download-masks/results/layer0_d64.json   # about 4 minutes, 2 GB of memory
python experiments/no-download-masks/sizes.py
```

The real-weight tests read `/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct` (`PGW_ND_PACK` overrides) and
are skipped without it. `pytest` from this directory's parent needs both entries of `PYTHONPATH`.

## What the tests show

1. At 256 slots per group, hint, reply key, provider reply and decryption equal pks-v3's functions bit for bit.
2. Layouts with 16, 32 and 128 slots are exact on random weights.
3. Real rows of all four linears of layer 0, one group key: every mask equals `W8 r`; the check slots pass.
4. Tampering:
   * an exact shift of one mask entry (the pks-v3 review's F1) is refused by the check slots;
   * a provider that computes with one changed weight, consistently, produces noise against the pinned hint
     and the group is refused;
   * the same reply decrypted with a hint supplied by that provider gives exactly the product with the changed
     weight and passes the check slots: a client that does not pin the hint is fooled;
   * a hint with one flipped bit is refused before use.
5. Check values without weights: `B W8` for a secret basis from transposed products, the cross-check against
   verified masks, an online masked product accepted, a flipped bit in it refused.
6. The noise budget holds for the rows and columns of real 0.5B layers at 16 to 256 slots per group.

## Limits

* numpy reference speed; the provider's operand is rebuilt per request instead of being stored in transform
  form; no wire format, no network.
* In-process parties. The client/provider split is by object, not by process.
* The transposed run uses the 64-slot layout; the design proposes 16 slots there (smaller hint, larger key).
* Embedding lookup, remote head, public high bits of the upload and 7B are arithmetic only.
* Randomness comes from the repository's seed expander with fresh OS seeds; constant-time behaviour was not
  looked at.

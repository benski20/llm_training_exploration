# Row split: one model on several providers

A decode token reads every int8 weight of the model once on the provider's GPU. On a GPU whose memory rate is
the limit, that read is the GPU's whole share of the token: an L40S reads about 0.75 TB/s and Qwen2.5-32B has
30.5 GB of int8 weights, so the GPU share is about 40 ms per token whatever else is tuned.

The row split divides that read over `n` providers. Each provider holds a contiguous slice of the **output
rows** of every weight. Your process sends the masked input of each round trip to all of them at the same time
and puts the replies together in row order. Each GPU reads `1/n` of the weight bytes per token.

It is opt-in. The default is one provider, and nothing changes for it.

## How it works

For a weight `W8` with `m` output rows, provider `i` of `n` holds rows `m0_i` to `m1_i` and computes

    y_i = W8[m0_i:m1_i] (x + r)  mod 2^K

for the masked input `x + r` it receives. The reply of one provider with the whole weight is the `y_i` in
order, so your process places reply `i` at columns `m0_i` to `m1_i` of the buffer that the single reply would
fill. From there on nothing knows about the split: the result is unmasked with `W r`, the integrity check runs
over the whole result, and the non-linear steps follow. Masks, the mask factory and the check vectors are the
same as with one provider, and the answers are bit-identical.

The boundaries depend on the row count and `n` alone (`pgw.core.rowsplit.shard_bounds`): balanced, and at
multiples of 16 rows whenever every provider still gets rows. Both sides compute them; they are never sent.
With two providers, Qwen2.5-32B's `gate_up` weight splits exactly into `gate` on one provider and `up` on the
other. The masked LM head is split like every other weight.

## Privacy

The row split does not change what a provider learns.

* **Each provider receives what the single provider receives.** Every provider gets the same request: the same
  request id, weight name, row count and masked input `x + r`, under the same single-use mask. Nothing is sent
  to one provider that is not sent to all.
* **Providers that compare notes learn nothing more.** They hold identical inputs, so `n` providers together
  hold exactly what one holds alone. Each mask is still used once: sending one masked value to several
  receivers is not a reuse, because no second value is ever masked with it.
* **No mask, plaintext or check vector goes to any provider.** `r`, `W r` and the check vectors stay in your
  process, as before.
* **Credentials stay with their provider.** Each provider has its own certificate authority, pinned by its own
  API key. Your process enrolls with each one separately and keeps one bearer token, one client certificate
  and one set of lane tickets per provider. A provider's token, certificate and tickets are sent to that
  provider only, and a lane ticket is single-use and bound to the connection it opens.
* **What a provider additionally knows is public.** It knows that it holds slice `i` of `n`: two numbers that
  its operator configured.

One difference in metadata: each provider sees your connection and the timing of your requests, as the single
provider does. With providers run by different operators, more parties see that metadata.

## Integrity

The integrity check is unchanged and still covers every value. It runs in your process over the assembled
result of each round trip, before that result is used. A wrong value from any one provider fails the check for
the whole round trip, exactly as a wrong value from the single provider does, and the request fails with
`integrity_check_failed`.

The failure of any provider (a refusal, a closed connection, a timeout) fails the round trip in the same way
as the failure of the single provider. No partial reply is ever used.

A provider answers only clients that expect its layout. Your process names the slice it expects from each
provider on every request (`PGW-Row-Shard: i/n`); a provider refuses a request that names another slice or
another count, and a provider holding a slice refuses a client that expects the whole result. A mix-up between
layouts would also be caught by the integrity check; the refusal catches it earlier and says what is wrong.

## Starting the providers

Every provider is started as usual, with the same model pack, plus one setting:

| provider | setting |
|---|---|
| first of two | `PGW_SERVICE_ROW_SHARD=0/2` |
| second of two | `PGW_SERVICE_ROW_SHARD=1/2` |
| provider `i` of `n` | `PGW_SERVICE_ROW_SHARD=i/n` with `i` from 0 to `n - 1` |

A provider with this setting loads only its slice of every weight, so it needs `1/n` of the GPU memory for
weights. With `PGW_SERVICE_VERIFY_PACKS=full` it still reads the whole pack once at start-up to check its
hashes. `/readyz` lists the slice as `row_shard` for each model.

A provider that holds a slice does not serve provider-assisted mask generation or the fused schedule. Clients
of a row split make their masks locally (`mask_scheme="plain"`, the default on the standard schedule).

## Starting the client

Give your process one API key per provider. The key in `api_key` (or `PGW_API_KEY`) is any one of them; the
others go in `row_provider_keys`:

```python
from pgw import OpenAI

client = OpenAI(row_provider_keys=("pgw_live_...",))   # PGW_API_KEY holds the other provider's key
```

or in the environment, comma-separated:

```bash
export PGW_API_KEY=...               # the key of one provider
export PGW_ROW_PROVIDER_KEYS=...     # the keys of the other providers
```

The order does not matter: each provider announces its slice, and your process checks that the providers
together form exactly one split of the same model before it sends anything. It refuses to start the model
otherwise. The row split needs the standard schedule and plain masks.

The model's runtime status lists the lane's counters per provider under `row_providers`, in slice order: round
trips, the time to each provider's complete reply, and the queue and compute times each provider reports.

For a gateway deployment, list the further providers under `row_providers` in the model's configuration, each
with its own `service_url`, `service_token_file`, `service_ca_file`, `client_cert_file` and `client_key_file`.

## How the client drives the connections

Your process keeps one lane connection per provider and treats them as one. By default one thread drives all
of them: it writes the request to each connection in turn, then reads the replies from all connections as they
arrive. The providers compute at the same time. The extra work per further provider is one more encryption of
the request and one more reply header; it needs no further thread and no further busy core.

`PGW_ROW_SPLIT_THREADS=1` gives each further connection its own thread, which also encrypts and decrypts that
connection's bytes. Use it only on a client with idle cores: each such thread polls for its next round trip
for `PGW_ROW_SPLIT_SPIN_US` microseconds (default 2000) before it sleeps, so it keeps a core busy while a
token is generated.

## What to expect

Only the GPU share of a token shrinks. The network share and the client share stay about the same: the same
number of round trips, the same bytes.

| | one provider (measured) | two providers (estimate) | four providers (estimate) |
|---|---|---|---|
| GPU share per token | 40.1 ms | about 20 ms | about 10 ms |
| lane and client share per token | 99.9 ms | about the same | about the same |
| tokens per second | 7.17 | about 8.4 | about 9.1 |

The measured column is Qwen2.5-32B on one L40S with the client in the same zone on 2026-12-01. The estimates
assume that the GPU share is proportional to the weight bytes read. They leave out the client's extra work per
further provider, described below, which takes some of the saving back. **No row split has been run on a GPU yet**;
these are not measurements. Reaching 10 tokens per second also needs a smaller lane or client share.

A local benchmark without a model (`benchmarks/lane_rowsplit_bench.py`: the real lane code at 32B message
sizes over loopback, a stub in place of each GPU) measures what driving several connections costs the client.
With one thread driving all connections, the client's CPU time per round trip was 42.9 us with one provider,
77.3 us with two and 122.3 us with four: 34 us more for the second provider, which is about 9 ms per token for
that provider at 257 round trips. Part of that delays the later providers' start, so it takes back part
of the GPU saving; loopback overstates it, and `PGW_ROW_SPLIT_THREADS=1` moves it to other cores. The benchmark
machine was too busy to give round-trip times
([results](../../benchmarks/results/rowsplit-20261201/README.md)).

## Not built yet

One address that returns the list of providers and their keys, so that onboarding hands out a single key. Today
each provider issues its own key and the client is given all of them.

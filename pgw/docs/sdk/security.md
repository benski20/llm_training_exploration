# Security model summary

This page summarises the security of the PGW client library for security reviewers. The full analysis is
in the [security whitepaper](../security/whitepaper.md) and the [threat model](../security/threat-model.md).
It also states plainly what has not been reviewed yet.

PGW is encrypted inference in its cryptographic mode. Your process encrypts every value it sends to our GPUs with a
fresh one-time mask (`x + r` in a ring of integers, `r` uniform and used once: one-time-pad encryption), our GPUs
compute on that encrypted data without ever holding the masks, which are the keys, and your process runs a
cryptographic integrity check on every result before it removes the mask. On this page "masked" is the precise term
for "encrypted with a one-time mask". TLS is the standard transport encryption of the connection; it is used as
well and is not the encryption this page is about. The API key and access tokens are credentials, not keys of the
encryption.

## Parties and trust

| party | trusted with | assumption |
|---|---|---|
| Your process and machine | everything (plaintext prompts, answers, masks, keys) | you control it; if it is compromised, PGW cannot protect the data |
| Our compute service and GPUs | encrypted (masked) activations, encrypted mask material, usage metadata | **untrusted**: may be curious or actively malicious |
| The network | TLS-encrypted traffic (transport encryption; the activations inside it are already encrypted with one-time masks) | untrusted |

The model weights are public. Their secrecy is not a goal.

## What is protected

* **Confidentiality of content.** Every activation sent to our GPU is encrypted with a one-time mask: a fresh
  uniformly random value used exactly once is added to it. For each such use the masked value is statistically
  independent of your data (one-time pad: information-theoretic for masks that are uniform and used once;
  whitepaper section 4). As deployed, masks are expanded from secret seeds with HKDF-SHA-256 and ChaCha20, so the
  property is computational at the level of that generator. Masks are never reused: the library refuses reuse and treats an
  attempt as a security incident (`mask_reuse`).
* **Confidentiality of the masks.** With the encrypted schemes (`pks-v3`, `mlwe`), our service helps
  generate masks while seeing them only encrypted under lattice-based encryption keyed in your process.
  Here confidentiality is computational: it rests on the hardness of ring or module learning-with-errors
  (post-quantum lattice assumptions), not on the one-time pad alone. With `mask_scheme="plain"` no help from
  us is used and no such assumption is needed.
* **Integrity.** Each result from our GPU passes a cryptographic integrity check in your process (Freivalds'
  algorithm and a range check) before use; with the default settings a wrong result passes one check with probability at most
  2^-20 (floor; usually better), and a detected failure fails the request (`integrity_check_failed`).
  Mask material we help produce is self-checked with at least 40 bits of soundness against errors of our
  choosing before use.
* **Authenticity of the service.** The certificate authority of our service is pinned by your key; TLS to
  any other server fails. With region routing (`routing="signed"`, opt-in) every endpoint, including GPU pods
  started near you on demand, must chain to that same pinned CA (each pod has its own short-lived certificate;
  no private key is shared), and the list of endpoints is signed with a second pinned key, expires, and can never
  be rolled back to an older version ([placement](../operations/placement.md#signed-endpoint-directory)).
* **Several providers for one model** ([row split](row-split.md), opt-in). Each provider holds a slice of the
  output rows of every weight and receives exactly what a single provider receives: the same masked
  activations. Providers that pool what they received hold nothing more than one of them holds alone, and the
  integrity check still covers every value of the assembled result before it is used. Each provider's
  credentials are sent to that provider only.
* **Your credentials.** The client private key is generated on your machine and never leaves it. The SDK
  key is revocable by us at your request.

## What is not protected

* **Metadata.** We see which model you use, token counts, request timing and traffic volume, and we keep
  usage records for billing and capacity. Padding and dummy traffic are planned, not in this release. With region
  routing and usage reports on, the library also sends one content-free demand record per model and hour (the
  endpoint's region label, a coarse RTT bucket, peak concurrent streams: facts the traffic already shows); we map
  your connection's address to a coarse region, drop the address, and keep only hourly aggregates with small
  counts suppressed ([details](../operations/placement.md#demand-telemetry-and-privacy)).
* **Prefix cache hits** (opt-in in the library, `prefix_cache=True`; on by default where `pgw sdk serve` serves
  PGW Chat, `PGW_SERVE_PREFIX_CACHE=off` turns it off): a request that reuses a cached prompt prefix sends only
  its new tokens' rows, so we can tell that it began with the same tokens as an earlier request of the same
  client in the last ten minutes (the usual case: the next turn of a conversation; also a regenerated or edited
  turn, or a new conversation that starts with the same instructions and document), how many of its tokens were
  new, and roughly how long its context is.
  No content is revealed ([configuration](configuration.md#prefix-cache)).
* **Where an endpoint's chat is** (`pgw sdk serve --public-url`, on in a launched stack; `--no-register` or
  `ListOnPlatform=no` turns it off): the endpoint tells us the address of its chat, its name, its model and
  whether it is ready, so that the platform's Chat page can list it. No token and no content.
* **The endpoint's access token in a browser.** The platform's quickstart can make the token inside your browser
  and its Chat page hands it to your endpoint in the address's fragment. Our servers never receive it; the code
  that handles it is a page script that we serve, so this path trusts that script (it makes no network request;
  it has not been independently reviewed). The stricter option is a token of your own
  (`AccessTokenSecretArn`), which no page of ours handles ([PGW Chat](chat.md#on-your-endpoint)).
* **A compromised client machine.** Anyone controlling the machine that runs your process can read
  everything your process can.
* **Availability.** We can refuse or delay service. We cannot make you accept a wrong answer.
* **Outputs you send elsewhere.** Once your application passes a prompt or answer to another system, PGW's
  guarantees end there.

## Review status, stated plainly

* **No external security audit of PGW has been completed yet.** The design, proofs and code have had
  internal reviews, including adversarial reviews of the mask schemes; findings and fixes are tracked in our
  release status.
* **`pks-v3`, the client library's mask scheme on the fused schedule (the model variants such as
  `qwen2.5-7b-instruct-fast`; opt-in on the standard schedule, whose default is `plain`), is pending external
  review**: an independent
  run of the lattice estimator on its parameters and a cryptographer's sign-off. Its internal adversarial
  review is done and the findings on the default path have been addressed. The library uses `pks-v3` only with an explicit
  acknowledgement of this status, which the client library gives on your behalf for the pilot.
* If your policy requires only reviewed constructions, select `mask_scheme="mlwe"` (larger one-time setup,
  same protocol and checks otherwise) or `mask_scheme="plain"` (no lattice assumption; the default on the
  standard schedule; on the fused schedule it needs much more memory, see [Memory](memory.md)).
  Note that `mlwe` has not been externally audited either.
* The one-time pad argument and the Freivalds bound are standard results; their application here is set out
  in the whitepaper for your reviewers.

We will update this page and the [changelog](changelog.md) when the external reviews conclude.

## Where the API key is kept

* **Typed at `pgw setup`'s prompt** (hidden input, never echoed): the key is checked with our service and then
  stored in one file, `~/.local/state/pgw/api-key` (`$XDG_STATE_HOME/pgw` or `PGW_STATE_DIR` when set), mode 0600
  in a directory of mode 0700, written atomically. The library refuses to read it when it is a symlink, belongs
  to another user or is readable by group or others. `pgw logout` removes it. It is plaintext on that disk, as an
  SSH private key without a passphrase is: anyone who can read your user's files can read it.
* **With a secret manager** (recommended for production): do not type the key; give the process the environment
  variable `PGW_API_KEY` from your secret manager, or pass `api_key=` in code, or use `--api-key-file` with a
  file on a memory-backed file system. These take precedence over a stored key, and a key that arrives this way
  is never written to disk by the library.
* The key is never printed, logged or put into an error message, a URL or `setup.json`. The files a client keeps
  per key (its client certificate and service token, 0600) are separate from it and are replaced on
  re-enrollment; revoking the key in the developer platform stops all of them within a minute.

## Releases: what is signed

How to check a release is on [Installing and verifying a release](installing.md). In short:

* **The signing key is not in the package and not on our servers' disks.** An OpenPGP release key lives on a
  hardware token held by the release owner (or, for releases signed in CI, in the protected `release`
  environment of the release workflow); a Sigstore signature has no long-lived key at all: it is bound to the
  identity of the release workflow and recorded in Sigstore's public log. What you pin is a **fingerprint** or
  a **workflow identity**, which we give you outside the release itself.
* **Signed:** the release's `SHA256SUMS`, which names every wheel and every hash-locked requirements file by
  SHA-256, and each wheel on its own. `pgw verify-release` (or `gpg` / `cosign` with `sha256sum`) accepts a file
  only when the signature is by the signer you named and the file's hash is in the signed list. The managed
  endpoint's servers do the same check before they install (`PackageSigner`).
* **What the package contains:** the client only. The code of our compute service, developer platform and
  placement is not in the wheel you install (the build refuses a wheel that contains it), so nothing of the
  provider's side runs, or can be started, from your installation.
* **Locked, not signed by us:** the dependencies. `pip install --require-hashes` with the release's locked file
  installs only files whose SHA-256 the signed list fixes; it cannot tell you more about a dependency than that
  it is the file we resolved.
* **Not yet, stated plainly (2026-12-02):** no release has been signed with a real release key or workflow
  identity; the tooling was exercised with a test key. `pgw-sdk` is not on the public package index. Builds are
  not reproducible. An install by name, without hashes, trusts the index it comes from.

## Operational recommendations

* Keep the SDK key in a secret manager or environment variable, never in code or images. Ask us to revoke a
  key you suspect is exposed; a new key is issued at once.
* Protect the [cache directory](configuration.md#cache-directory) like an SSH key directory, and do not
  share it between machines.
* Install from the package source we name, [verify the release](installing.md#the-locked-verified-install) and
  install it with `pip install --require-hashes`, in a dedicated virtual environment.
* Treat `integrity_check_failed` and `mask_reuse` errors as security events: do not retry automatically;
  report them to us with the time and request id.

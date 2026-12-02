# Releasing pgw-sdk: the owner's checklist

`pgw-sdk` is the client package customers install. Everything a machine can do for a release is scripted and
tested; this page is the part that needs you: an account, a key, a decision. Each step says exactly what to
type. Commands run from `pgw/`.

## One tree, two distributions

| distribution | what is in it | who gets it | how it is built |
|---|---|---|---|
| `pgw-sdk` (the client) | the client library, its engine, mask factory and mask store, the client side of the wire and lane, `pgw setup` / `pgw sdk serve` / `pgw doctor` / `pgw verify-release`, the chat app, the mask box, the self-hosted gateway, the three native extensions | customers | `PGW_DIST=client` (every release recipe sets it) |
| `pgw-provider` | the compute service, the developer platform, placement, the service's side of enrollment and mask generation, experiments: the modules of `provider-modules.txt` (69 of 305), pure Python. Requires `pgw-sdk` of the same version and installs into the same `pgw` package | our own machines only; never a customer, never an index | `python scripts/build_provider_wheel.py` |
| the full tree | both | our own deployments from a checkout (`pip install .` in the provider images and jobs, `pip install -e ".[dev]"`): unchanged | `PGW_DIST` unset |

`provider-modules.txt` is the only list. `scripts/check_wheel.py` refuses a `pgw-sdk` wheel that contains one
of its modules, and `scripts/release.py` runs that check before it signs, so a build of the full tree cannot be
released as `pgw-sdk`. `python scripts/client_boundary.py` shows what the client's entry points import and
every import that crosses the boundary; the tests in `tests/packaging/test_client_boundary.py` fail when a
client module starts to import provider code, or when a module is shipped that no client entry point reaches.

What still crosses, stated plainly: the native extension `pgw_fast` in the client wheel contains the compiled
bindings of the service's trip lane (`rust/pgw-fast/src/lane_service.rs` and the server half of `rust/pgw-lane`),
as machine code, not as source. Taking them out needs a cargo feature and a second build of that extension for
the provider; it is not done. The client wheel also keeps the extras `service` and `gpu` in its metadata (they
only name dependencies; the full tree uses them).

State on 2026-12-02: no release has been signed with a real key, the package is on no index, and customers
install from the address the developer platform shows (step 5a).

## What exists and what was run

| piece | where | run on the build machine (Ubuntu 24.04, x86_64)? |
|---|---|---|
| client wheel build with glibc 2.28 as the floor, tagged `manylinux_2_28_x86_64` | `scripts/release_check.sh --tests --fallback` (cargo-zigbuild + auditwheel) | yes, in full: 490 native tests against the installed client wheel with the provider wheel on top |
| wheel check: tag kept by the extensions, licence files, nothing but the package | `scripts/check_wheel.py` | yes; it agrees with auditwheel on a wheel built without the floor (needs glibc 2.38: refused as `manylinux_2_34`) |
| install into a fresh environment, `pgw --version`, `pgw doctor`, smoke test | `scripts/smoke_installed.py`, `tests/packaging` | yes: Python 3.11 and 3.12 (new environments, the wheel and its 50 dependencies downloaded, hash-locked and from the index) and 3.13 (the wheel alone over installed dependencies) |
| the base install runs the client and `pgw sdk serve` (no extra) | `tests/sdk/test_base_install.py` | yes, end to end against a local provider |
| release files: `SHA256SUMS`, OpenPGP signatures, locked requirements; refusal without a key | `scripts/release.py` | yes, with a throw-away test key |
| customer verification | `pgw verify-release`, `docs/sdk/installing.md` | yes (OpenPGP). The Sigstore path is written and **not run** (it needs an OIDC identity) |
| hash-locked dependencies per Python | `scripts/lock-client.sh`, `requirements/client/` | generated for 3.11, 3.12, 3.13 on Linux x86_64; the 3.12 list was installed with `--require-hashes` |
| Amazon Linux 2023 recipe with the `manylinux_2_34` tag | `deploy/aws/customer/build_wheel.sh` | **no**: the tagging step was added and is not yet run on Amazon Linux 2023 |
| signature check on the managed endpoint's servers | `deploy/aws/customer/bootstrap.sh` (`PackageSigner`) | with stubs and a real `gpg`; **not on a server** |
| CI: x86_64, aarch64, macOS arm64 wheels, tests, signatures, gated publish | `.github/workflows/wheels.yml` | **no, never run**; aarch64 and macOS wheels have never been built |
| the client wheel has no provider code and runs alone | `PGW_DIST=client`, `scripts/client_boundary.py`, `tests/packaging/test_client_boundary.py`, `tests/sdk/test_base_install.py` | yes: client wheel + provider wheel = the full wheel, file for file; the client wheel alone in a new environment ran the client, its mask factory and the `pgw sdk serve` port against a local provider, and `pgw service` there says it needs the provider package |
| provider installs from the tree are unchanged | default build (`PGW_DIST` unset) | a build from the files the provider images copy (`pyproject.toml`, `README.md`, `src`) gives the full package as before; **no image was built and no pod or job was started** |

## Decisions only you can make

**D1. Public index or private delivery.** The customer's wheel no longer contains the provider's code (the
service, the platform, placement: see above). It still contains the Python source of the client: the engine,
the mask factory, the protocol's client side. On the public index anyone can download and read that; the
licence forbids use without an agreement, it does not prevent reading. Recommendation until you decide
otherwise: **private delivery** (step 5a or 5b), and register the name on the public index anyway (step 1) so
that nobody else can publish a `pgw-sdk` that a customer's `pip` might pick up.

**D2. The signing identity** (step 3): an OpenPGP key you hold (works offline, works on the managed endpoint's
servers, you must protect the key), Sigstore keyless from CI (no key to protect; the repository's name and each
file's hash go into a public log; customers need `cosign` or the `sigstore` package), or both.

**D3. The licence text.** `LICENSE` now has a paragraph "What a licensee may do" (install and run on own
machines, internal copies and mirrors, verify and audit; no redistribution, modification or reverse
engineering). It is a plain summary written by an engineer: have it read by whoever drafts your agreements.

## Step 1: the package name (10 minutes, once)

1. Create an account on pypi.org with two-factor authentication. Create an organisation account if the name
   should not belong to one person.
2. If D1 is "public": nothing more here; the first upload (step 5c) registers the name.
3. If D1 is "private": the index has no reservation without an upload. Either accept that the name is free, or
   upload one placeholder release that contains no code. State your choice here: ______.

## Step 2: where the files live (once)

An `https://` location that serves a directory of static files to your customers: a bucket behind your domain,
or the host of the developer platform. One directory per release, for example
`https://releases.<your domain>/pgw-sdk/0.1.0/`. Signed (expiring) links work for the wheel alone; the managed
endpoint's signature check needs plain addresses, because it fetches four more files from the same directory.

## Step 3: the signing identity (once)

**OpenPGP** (recommended first, because the managed endpoint's servers can check it):

```bash
gpg --quick-generate-key "PGW releases <releases@your-domain>" ed25519 sign 2y
gpg --list-secret-keys --with-colons | awk -F: '/^fpr:/{print $10; exit}'      # the fingerprint: 40 hex digits
```

Better: generate it on a hardware token (`gpg --card-edit`) so that the secret key never sits on a disk. Then:

1. Write the fingerprint here: ______. Send it to customers with the onboarding documents, not with the release.
2. Put it into `RELEASE_SIGNERS` in `src/pgw/cli/verify_release.py` (one line), so that an installed release
   verifies the next one without `--signer`.
3. Keep a revocation certificate offline (`gpg --gen-revoke <FINGERPRINT>`).

**Sigstore keyless** needs nothing here: the identity is the release workflow itself (step 4). Customers verify
against `https://github.com/<owner>/<repo>/.github/workflows/pgw-wheels.yml@refs/heads/main` and the issuer
`https://token.actions.githubusercontent.com`; send them those two strings.

## Step 4: CI (once; optional for a first x86_64 release)

1. Copy `pgw/.github/workflows/wheels.yml` to the repository root as `.github/workflows/pgw-wheels.yml`.
2. In the repository settings create two environments, each with **required reviewers** (you):
   `release` (signing) and `pypi` (publishing). Without reviewers the gates are not gates.
3. Only for OpenPGP signing in CI: in the `release` environment add the secret `PGW_RELEASE_GPG_PRIVATE_KEY`
   (the armoured secret key, without a passphrase) and the variable `PGW_RELEASE_GPG_KEY` (the fingerprint).
   A key in CI is weaker than a key on your token: prefer signing locally (step 5) and let CI do Sigstore.
4. Only for D1 "public": on pypi.org add a trusted publisher for the project `pgw-sdk`: owner, repository,
   workflow `pgw-wheels.yml`, environment `pypi`. No token is stored anywhere.
5. Run the workflow once by hand without ticking anything: it builds and tests only. Fix what its first run
   shows (it has never run). When the aarch64 and macOS jobs pass, add their rows to the platform table in
   `docs/sdk/installing.md` and `README.sdk.md`, the macOS classifier to `pyproject.toml`, and their locks
   (`PLATFORMS="linux-x86_64 linux-aarch64 macos-arm64" scripts/lock-client.sh`).

## Step 5: a release

Before: `src/pgw/__init__.py` has the new version; `docs/sdk/changelog.md` has its section;
`scripts/lock-client.sh` was run and its diff reviewed; `python scripts/third_party_notices.py --check` passes.

```bash
scripts/release_check.sh --tests                               # the CLIENT wheel: builds, checks, installs, tests
W=build/release-check/wheelhouse                               # (the provider wheel goes to build/release-check/provider)
PGW_RELEASE_GPG_KEY=<FINGERPRINT> python scripts/release.py $W  # SHA256SUMS, signatures, locked requirements
python scripts/release.py $W --verify-only --signer <FINGERPRINT>
```

`release.py` stops with one line, and writes nothing, when there is no signing identity, when a wheel does not
keep its tag, when a wheel contains provider code or is the provider wheel, or when a source distribution is in
the directory. From CI instead: start the workflow by hand
with `sign` ticked, approve the `release` environment, download the artefact `release`.

Then deliver the directory `$W`:

**5a. Through the developer platform (how a package that is on no index reaches customers today).** Upload
the directory to the location of step 2 and set on the platform:

```bash
PGW_PLATFORM_PACKAGE_URL=https://releases.<your domain>/pgw-sdk/0.1.0/pgw_sdk-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl
PGW_PLATFORM_PACKAGE_SHA256=<the wheel's line in SHA256SUMS>
PGW_PLATFORM_PACKAGE_VERSION=0.1.0
```

The Quickstart page then shows `pip install <that address> && pgw setup`, and the launch template's form gets
`PackageUrl`, `PackageSha256` and `PackageVersion`. For the signature check on the managed endpoint's servers
the customer (or the launch link, once the platform passes it) also sets `PackageSigner=<FINGERPRINT>`.
Leave `PGW_PLATFORM_PACKAGE_URL` unset only when the package really is on the public index: the page then
says `pip install pgw-sdk`, which is false until then.

**5b. To a customer's private index or as files.** Send the directory; the customer follows
`docs/sdk/installing.md` (verify, then `pip install --require-hashes --find-links . -r pgw-sdk-<version>-py312-linux-x86_64.txt`).

**5c. To the public index (only with D1 "public").** Start the workflow by hand with `sign` and `publish`
ticked and approve both environments. Without CI: `twine upload $W/pgw_sdk-*.whl` with an API token of the
account of step 1. Wheels only: never a `.tar.gz`.

After: tag the commit `pgw-v<version>`; announce the fingerprint or identity with the first signed release in
`docs/sdk/changelog.md` and remove the "not yet" lines in `docs/sdk/installing.md`, `docs/sdk/security.md` and
`deploy/aws/customer/README.md`.

## What is deliberately not done

* **No source distribution is released.** It is still built by `scripts/release_check.sh` and CI, to prove that
  the tree builds with and without Rust, and stays in the build directory.
* **No project URLs** in the package metadata: there is no public home page, documentation site or issue
  address yet. Add `[project.urls]` to `pyproject.toml` when there is.
* **Linux aarch64 and macOS** are not claimed anywhere until a wheel has been built and run (step 4.5).
* **Reproducible builds and a software bill of materials** are not attempted.

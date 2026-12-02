# Installing and verifying a release

This page is for the person who installs `pgw-sdk` and for the person who has to approve that install. It
says what one install command pulls onto the machine, how to install exactly the files of a release and
nothing else, how to check that a release is ours, and on which platforms the package has been built and run.

`pgw-sdk` is the client of PGW's encrypted inference: it is the software that encrypts your data with one-time
masks, holds the keys and checks every result. Whoever can change it could read what it handles, which is why this
page is about installing exactly the files you approved.

## The standard install

```bash
pip install pgw-sdk && pgw setup
```

The base install is everything the client library, `pgw setup` and `pgw sdk serve` need. No extra is
required. (The extras `gateway`, `service` and `factory` are for the server roles of a self-hosted deployment.)

While `pgw-sdk` is not on the public package index, the Quickstart page of your developer platform shows this
line with the address of the release's wheel file in place of the name: copy it from there. That is the case
on 2026-12-02.

What the command installs: the `pgw-sdk` wheel (22 MB, most of it the draft heads used for speculation) and
the 50 packages it depends on, the largest of which is PyTorch. PGW uses PyTorch on the CPU only.

What is in the wheel: the client. That is the library (`from pgw import OpenAI`), its engine, mask factory and
mask store, the client side of the protocol, the commands that run on your machines (`pgw setup`, `pgw status`,
`pgw sdk serve`, `pgw doctor`, `pgw verify-release`, `pgw chat`, `pgw maskbox`, and `pgw gateway` / `pgw factory`
for a self-hosted gateway) and three native extensions. The code of our compute service, developer platform and
placement is not in it: `pgw service serve` on your machine says in one line that it needs the provider package,
which we do not distribute. The build refuses a wheel that contains a module of the provider.

* On Linux x86_64 the default PyTorch package brings several gigabytes of CUDA libraries that PGW never uses.
  The install works all the same; `pgw setup` and `pgw doctor` say so in one line.
* A package cannot tell `pip` to take one dependency from another index, so the small install names the index
  of the CPU build in the same command. Measured on 2026-12-02 (Python 3.12, Ubuntu 24.04): 1.3 GB on disk.

```bash
pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu
```

With the `uv` installer: `uv pip install pgw-sdk --torch-backend=cpu`.

Check the result with `pgw version` and `pgw doctor`. The `native` line of `pgw doctor` must say
`pgw_fast, pgw_ntt, pgw_pks loaded`.

## The locked, verified install

For environments where every installed file must be named in advance. A release is a directory of files:

| file | what it is |
|---|---|
| `pgw_sdk-<version>-cp311-abi3-<platform>.whl` | the package, one per platform, for CPython 3.11 and later |
| `pgw-sdk-<version>-py312-linux-x86_64.txt` (and `py311`, `py313`) | the hash-locked requirements: every dependency by name, exact version and SHA-256, and the wheel above by its SHA-256 |
| `SHA256SUMS` | the SHA-256 of each file above |
| `SHA256SUMS.asc` and/or `SHA256SUMS.sigstore.json` | the signature over `SHA256SUMS` |
| `<wheel>.asc` and/or `<wheel>.sigstore.json` | the wheel's own signature (the managed endpoint's servers check it) |
| `pgw-release-key.asc` | the OpenPGP public key of the release. A convenience only: what you trust is its fingerprint, which you get from us by another route |

**1. Verify.** You need the signer's identity from a source other than the release directory: the fingerprint
of our release key, or the Sigstore identity of our release workflow. We send it with your onboarding documents.
(On 2026-12-02 no release has been signed with a real release key yet; see [what is signed](#what-is-signed-and-what-is-not).)

With an installed, trusted `pgw-sdk` (for an upgrade):

```bash
pgw verify-release pgw_sdk-<version>-cp311-abi3-manylinux_2_28_x86_64.whl \
    --signer <FINGERPRINT> --key pgw-release-key.asc
```

It finds `SHA256SUMS` and its signature beside the file, and ends with `verified:` and exit code 0 only when the
signature over `SHA256SUMS` is by that signer **and** the file's SHA-256 is the one that list names. Anything
else is one line starting with `NOT VERIFIED:` and a non-zero exit code. For a Sigstore signature pass the
certificate identity as `--signer` and add `--issuer <ISSUER>` (the address of the identity provider of our release workflow; we name both).

Without `pgw-sdk` (the first install), the same two checks with standard tools:

```bash
# OpenPGP: the key file counts only because its fingerprint is the one you were given
gpg --show-keys --fingerprint pgw-release-key.asc          # compare the fingerprint with ours, digit by digit
gpg --import pgw-release-key.asc
gpg --verify SHA256SUMS.asc SHA256SUMS                     # "Good signature", by that fingerprint
sha256sum -c SHA256SUMS                                    # every file: OK

# Sigstore (cosign), instead of the two gpg lines
cosign verify-blob --bundle SHA256SUMS.sigstore.json --certificate-identity <IDENTITY> \
    --certificate-oidc-issuer <ISSUER> SHA256SUMS
```

**2. Install exactly those files.** From the directory that holds the release:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --require-hashes --find-links . -r pgw-sdk-<version>-py312-linux-x86_64.txt
```

`--require-hashes` makes `pip` refuse any file whose SHA-256 is not in the list, including the dependencies of
dependencies. The list names two indexes at its top (the public index and the PyTorch CPU index); it installs
the CPU build of PyTorch, so no second command is needed. To take the files from your own mirror, delete those
two lines and configure your index as usual: the hashes still decide which files are accepted.

This sequence was run on 2026-12-02 on Ubuntu 24.04 with Python 3.12, with a release signed by a throw-away
test key: the wheel and its 50 dependencies in 48 seconds, 1.3 GB, no CUDA libraries, `pgw doctor` healthy.

## When the package is not on the public index

Three ways to deliver the same release files, in the order we use them:

1. **The wheel's address.** `pip install https://<host>/pgw_sdk-<version>-cp311-abi3-manylinux_2_28_x86_64.whl`.
   This is the line your developer platform's Quickstart page shows today. The dependencies come from the
   public index.
2. **The release directory**, copied to your machine or artefact store: verify it and install with
   `--require-hashes --find-links <directory>` as above. Nothing but the dependencies is fetched from outside;
   with a mirror of the dependencies, nothing is.
3. **Your private index** (Artifactory, Nexus, CodeArtifact, devpi). Upload the wheel, then
   `pip install pgw-sdk --index-url https://<your index>/simple`. Your licence allows a copy in your
   organisation's own index. Verify the wheel before you upload it; an index does not keep our signature.

A name on the public index can be taken by anyone. If you install by name from an index that also mirrors the
public one, pin the hash (the locked file does) so that a different `pgw-sdk` cannot be installed in its place.
Never install the package called `pgw`: it is an unrelated project.

## Platforms

Supported means: we built the wheel for it, installed it and ran the client on it.

| platform | status on 2026-12-02 |
|---|---|
| Linux x86_64, glibc 2.34 or newer (Amazon Linux 2023, Ubuntu 22.04 and 24.04, Debian 12, RHEL 9) | **supported.** Run on Ubuntu 24.04 (the `manylinux_2_28` wheel) and on Amazon Linux 2023 (a wheel built there on 2026-12-01; the wheel with the `manylinux` tag has not been run there yet) |
| Linux x86_64, glibc 2.28 to 2.33 (RHEL 8, Debian 11, Ubuntu 20.04) | the `manylinux_2_28` wheel is built so that none of its extensions needs a newer glibc, and that is checked at build time; **not yet run** on such a system |
| Linux aarch64 (Graviton, Ampere) | planned: the build is configured, no wheel has been built |
| macOS on Apple silicon | planned: the build is configured, no wheel has been built |
| Windows, Alpine Linux (musl), 32-bit systems | not supported |

Python: CPython 3.11, 3.12 and 3.13. One wheel serves all three (stable ABI, tag `cp311-abi3`); its native
extensions load under each of them. The full install and `pgw doctor` were run under 3.12 and 3.13.

On a platform without a wheel there is nothing to install: we do not publish a source distribution.

What the tag promises. A wheel named `manylinux_2_28_x86_64` runs on any x86_64 Linux with glibc 2.28 or newer.
Our build refuses to produce a wheel whose native extensions need a newer glibc than its name says
(`scripts/check_wheel.py` reads the extensions' symbol requirements; the release script runs it again before it
signs). `ldd --version` shows your system's glibc.

## What is signed and what is not

* **Signed:** `SHA256SUMS`, and through it every wheel and every locked requirements file of the release; each
  wheel also has its own signature. Two forms are supported: an OpenPGP detached signature, checked against a
  key fingerprint, and a Sigstore bundle, checked against the identity of our release workflow.
* **Hash-locked, not signed by us:** the dependencies. The locked file pins the exact files that were resolved
  when the release was made; their integrity is that of the indexes they came from on that day.
* **Not yet:** no release has been signed with our real release key or by our release workflow: the tooling
  is in place and was exercised with a test key. The first signed release will be announced in the
  [changelog](changelog.md) together with the fingerprint or identity to verify against. The wheels are not
  reproducible builds: you cannot yet rebuild one from source and compare. There is no software bill of
  materials beyond the locked file and `THIRD_PARTY_NOTICES.txt` (the Rust crates inside the extensions).

## Licence

`pgw-sdk` is proprietary software (`LicenseRef-Proprietary`; the text is the `LICENSE` file inside the wheel).
With a written agreement with us you may install and run it on machines you control, for the purposes and the
term of that agreement, and keep the copies that installing, backing up and mirroring it inside your
organisation need. You may not pass it on, change it or reverse engineer it. Having obtained the wheel, from an
index or elsewhere, grants no licence by itself.

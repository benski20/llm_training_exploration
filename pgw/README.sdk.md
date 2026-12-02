# pgw-sdk: the PGW client library

PGW lets your application use an open-weight LLM on the PGW service's GPUs without those GPUs seeing your
prompts or the answers. The library runs in your process, on your machine: it keeps prompts, activations and
answers in plaintext there, sends the GPU only values hidden under one-time masks, and checks every result
before it uses it. Your code keeps the OpenAI client interface.

You need an API key from the PGW service (it starts with `pgw_`). Without a key and a written agreement the
package does nothing useful and may not be used; see *Licence* below.

## Install

```bash
pip install pgw-sdk && pgw setup
```

`pgw setup` asks for the API key, checks the machine and the link to the service, prepares the model and ends
with `Ready.` Then:

```python
from pgw import OpenAI          # drop-in for openai.OpenAI (also AsyncOpenAI)

client = OpenAI()
reply = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Say hello."}],
)
print(reply.choices[0].message.content)
```

or keep your OpenAI code and run `pgw sdk serve` (an OpenAI-compatible port on `127.0.0.1:8000`).

The distribution is `pgw-sdk`; the import name is `pgw`. (`pgw` on the public package index is an unrelated
project.)

### What the install pulls

The base install is everything `pgw setup` and `pgw sdk serve` need: no extra is required. Its largest
dependency is PyTorch, used on the CPU only. On Linux x86_64 the default PyTorch package also brings several
gigabytes of CUDA libraries that PGW never uses; it works all the same. For the small install (about 1.3 GB in
total) name the CPU build's index in the same command:

```bash
pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu
```

### Locked and verified install

Every release comes with a `SHA256SUMS` file, a signature over it, and one hash-locked requirements file per
supported Python. For regulated environments:

```bash
pgw verify-release pgw_sdk-<version>-<tags>.whl --sums SHA256SUMS --signature SHA256SUMS.asc --signer <fingerprint>
pip install --require-hashes -r pgw-sdk-<version>-py312-linux-x86_64.txt
```

(`pgw verify-release` needs an earlier, trusted install; the same checks with `sha256sum` and `gpg` or `cosign`
alone are in the documentation page *Installing and verifying a release* that comes with your onboarding.)

## Platforms

| | |
|---|---|
| Python | CPython 3.11, 3.12, 3.13 (one `abi3` wheel) |
| Supported | Linux x86_64 with glibc 2.34 or newer (Amazon Linux 2023, Ubuntu 22.04 and later, Debian 12, RHEL 9) |
| Planned, not yet released | Linux aarch64; Linux with glibc 2.28 (RHEL 8, Debian 11, Ubuntu 20.04); macOS on Apple silicon |
| Not supported | Windows, Alpine Linux (musl) |

The wheel carries three native extensions (`pgw_fast`, `pgw_ntt`, `pgw_pks`). `pgw doctor` says whether they
loaded; every native function gives bit-identical results to its Python fallback.

The wheel is the client only: what runs on your machines. The PGW compute service and developer platform are
not in it.

## Licence

Proprietary: `LicenseRef-Proprietary`, the text is the `LICENSE` file inside the wheel. In short: with a
written agreement with the PGW maintainers (pilot, evaluation or commercial) you may install and run the
software on machines you control, for the purposes and the term of that agreement, and keep the copies that
installing, backing up and mirroring it inside your organisation need. You may not pass it on, change it or
reverse engineer it. The open-source components inside the compiled extensions keep their own licences
(`THIRD_PARTY_NOTICES.txt` in the wheel).

## Help

`pgw doctor` checks the installation; `pgw sdk doctor` checks the key, the link and the mask supply. The
documentation (quickstart, configuration, security model, troubleshooting, changelog) comes with your onboarding
and is on the Docs pages of the developer platform your key belongs to.

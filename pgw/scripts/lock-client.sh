#!/bin/sh
# Regenerate the hash-locked dependency lists of the CLIENT install (`pip install pgw-sdk`, no extra), one per
# supported Python: requirements/client/py311-linux-x86_64.txt, py312-..., py313-...
#
# A regulated customer installs with `pip install --require-hashes -r <file>`: every dependency is then the exact
# file that was resolved here (name, version, SHA-256), and PyTorch is the CPU build (the file names its index).
# scripts/release.py copies each list into a release and adds the release's own wheel with its hash.
# Resolving reads package metadata only: nothing large is downloaded. Review the diff like code.
#
# Usage (from pgw/):  scripts/lock-client.sh [--upgrade]
#   PLATFORMS="linux-x86_64 linux-aarch64 macos-arm64" scripts/lock-client.sh   # when those wheels are released
# Needs uv (https://docs.astral.sh/uv/). The versions agree with the image locks (scripts/lock-requirements.sh):
# the same torch build and the same transformers/tokenizers pins (requirements/pack-pins.in).
set -eu
cd "$(dirname "$0")/.."
UPGRADE=""
[ "${1:-}" = "--upgrade" ] && UPGRADE="--upgrade"
PLATFORMS="${PLATFORMS:-linux-x86_64}"
PYTHONS="${PYTHONS:-3.11 3.12 3.13}"
CPU=https://download.pytorch.org/whl/cpu
mkdir -p requirements/client
for plat in $PLATFORMS; do
    case "$plat" in
        linux-x86_64)  uvplat=x86_64-manylinux_2_28 ;;
        linux-aarch64) uvplat=aarch64-manylinux_2_28 ;;
        macos-arm64)   uvplat=aarch64-apple-darwin ;;
        *) echo "unknown platform $plat" >&2; exit 2 ;;
    esac
    if [ "$plat" = macos-arm64 ]; then
        set --   # PyTorch for macOS has no CUDA build: the default index
    else
        set -- --extra-index-url "$CPU" --index-strategy unsafe-best-match --emit-index-url -c requirements/torch-cpu.in
    fi
    for py in $PYTHONS; do
        out="requirements/client/py$(echo "$py" | tr -d .)-$plat.txt"
        uv pip compile pyproject.toml $UPGRADE --generate-hashes --python-version "$py" --python-platform "$uvplat" \
            -c requirements/pack-pins.in "$@" --custom-compile-command "scripts/lock-client.sh" -o "$out" -q
        echo "$out: $(grep -c '^[a-zA-Z0-9_.-]*==' "$out") packages"
    done
done

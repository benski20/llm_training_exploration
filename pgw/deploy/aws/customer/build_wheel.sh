#!/bin/bash
# Build the release wheel the customer template installs (PackageUrl + PackageSha256): pgw-sdk with its three
# native extensions (pgw_fast, pgw_ntt, pgw_pks) for x86_64 Linux, abi3 (CPython 3.11, 3.12, 3.13).
#
# Build it on AMAZON LINUX 2023 (glibc 2.34), the template's own image: a wheel built on Ubuntu 24.04 (glibc 2.39)
# has extensions that need GLIBC_2.38 and does not load on Amazon Linux 2023. This script FAILS when an extension
# in the wheel needs a glibc symbol version above MAX_GLIBC (default 2.34), wherever it was built.
#
#   bash deploy/aws/customer/build_wheel.sh [OUT_DIR]        # from pgw/ (a checkout or an extracted bundle), as root
#   As a test-kit job on a fresh instance launched with --ami al2023 (no jobs/setup.sh):
#   awsrun.py job ROLE deploy/aws/customer/build_wheel.sh --var BUNDLE=bundle-NN     # the wheel is in the job result
#
# Installs (dnf or apt): Python 3.12 with headers, a C compiler, cmake (aws-lc-sys, the lane's TLS), binutils; the
# pinned Rust toolchain through rustup-init (checked by sha256, as deploy/runpod/job_setup.sh).
set -euo pipefail
RUST_TOOLCHAIN=1.89.0
RUSTUP_VERSION=1.28.2
RUSTUP_INIT_SHA256_X86_64=20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c
MAX_GLIBC="${MAX_GLIBC:-2.34}"
[ "$(uname -m)" = x86_64 ] || { echo "only x86_64 is built here" >&2; exit 2; }
if [ -n "${BUNDLE:-}" ]; then   # test-kit job on a fresh instance: the source comes from the code bundle
  rm -rf /opt/pgw-wheel-src && mkdir -p /opt/pgw-wheel-src && cd /opt/pgw-wheel-src
  python3 "$PGW_AGENT" get "$BUNDLE" src.tgz && tar xzf src.tgz && rm src.tgz
  OUT="${PGW_JOB_RESULT_DIR:?}/wheel"
else
  cd "$(dirname "$0")/../../.."
  OUT="${1:-dist}"
fi
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
t0=$(date +%s)
if command -v dnf >/dev/null; then
  dnf install -y -q python3.12 python3.12-pip python3.12-devel gcc gcc-c++ make cmake binutils perl-core tar gzip
else
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o DPkg::Lock::Timeout=600 update -qq
  apt-get -o DPkg::Lock::Timeout=600 install -y -qq --no-install-recommends python3.12 python3.12-venv python3.12-dev \
      build-essential cmake binutils curl ca-certificates >/dev/null
fi
export CARGO_HOME="${CARGO_HOME:-/opt/cargo}" RUSTUP_HOME="${RUSTUP_HOME:-/opt/rustup}" PIP_DISABLE_PIP_VERSION_CHECK=1
export PATH="$CARGO_HOME/bin:$PATH"
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
  curl --proto '=https' --tlsv1.2 -sSf -o /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init"
  echo "${RUSTUP_INIT_SHA256_X86_64}  /tmp/rustup-init" | sha256sum -c -
  chmod 0755 /tmp/rustup-init
  /tmp/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN"
  rm -f /tmp/rustup-init
fi
python3.12 -m venv /opt/pgw-wheel-venv
rm -f "$OUT"/pgw_sdk-*.whl
PGW_REQUIRE_NATIVE=1 /opt/pgw-wheel-venv/bin/pip wheel . --no-deps -w "$OUT" 2>&1 | tail -3
WHEEL="$(ls "$OUT"/pgw_sdk-*.whl | head -n 1)"

# ---- the check: every extension is in the wheel and none needs a glibc newer than MAX_GLIBC -------------------
X="$(mktemp -d)"
/opt/pgw-wheel-venv/bin/python -m zipfile -e "$WHEEL" "$X"
bad=0
for m in pgw_fast pgw_ntt pgw_pks; do
  so="$(ls "$X"/$m*.so 2>/dev/null | head -n 1)"
  [ -n "$so" ] || { echo "FAIL: $m is not in the wheel"; bad=1; continue; }
  need="$(objdump -T "$so" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -V | tail -n 1)"
  top="$(printf '%s\n%s\n' "$need" "$MAX_GLIBC" | sort -V | tail -n 1)"
  if [ "$top" = "$MAX_GLIBC" ]; then echo "ok:   $m needs glibc up to $need (limit $MAX_GLIBC)"
  else echo "FAIL: $m needs glibc $need, above the limit $MAX_GLIBC: build on Amazon Linux 2023 or an older base"; bad=1; fi
done
rm -rf "$X"
{ . /etc/os-release && echo "built on: $PRETTY_NAME"; ldd --version 2>&1 | sed -n 1p; python3.12 -V; rustc --version 2>/dev/null; } | tee "$OUT/build-host.txt"
/opt/pgw-wheel-venv/bin/python -c 'import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
print("\n".join(line for n in z.namelist() if n.endswith("/WHEEL") for line in z.read(n).decode().splitlines() if line.startswith("Tag:")))' "$WHEEL"
[ "$bad" = 0 ] || { rm -f "$WHEEL"; echo "no wheel: see FAIL above"; exit 1; }
(cd "$OUT" && sha256sum "$(basename "$WHEEL")" | tee "$(basename "$WHEEL").sha256")
echo "wheel: $(basename "$WHEEL"), $(stat -c %s "$WHEEL") bytes, built in $(( $(date +%s) - t0 )) s"

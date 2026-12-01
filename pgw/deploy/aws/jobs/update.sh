#!/bin/bash
# Switch a set-up instance to a newer code bundle (Python package reinstalled, native extensions rebuilt
# incrementally). Vars: BUNDLE.
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup PATH="/opt/pgw/bin:/opt/cargo/bin:$PATH"
old="$(readlink -f /opt/pgw-src/current)"
python3 "$PGW_AGENT" get "$BUNDLE" "/opt/pgw-src/$BUNDLE.tgz"
rm -rf "/opt/pgw-src/$BUNDLE" && mkdir "/opt/pgw-src/$BUNDLE"
tar xzf "/opt/pgw-src/$BUNDLE.tgz" -C "/opt/pgw-src/$BUNDLE" && rm "/opt/pgw-src/$BUNDLE.tgz"
cd "/opt/pgw-src/$BUNDLE"
# aws-lc-sys (the lane's TLS) builds C code
if ! command -v cc >/dev/null || ! command -v cmake >/dev/null; then
  DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq --no-install-recommends gcc cmake make >/dev/null || echo "gcc / cmake not installed"
fi
if [ -d "$old/rust/target" ]; then mv "$old/rust/target" rust/target; fi
pip install -q --no-deps --no-build-isolation .
(cd rust && PYO3_PYTHON=/opt/pgw/bin/python cargo build -q --release --locked -p pgw-fast -p pgw-ntt -p pgw-pks)
site="$(/opt/pgw/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
for m in pgw_fast pgw_ntt pgw_pks; do
    cp "rust/target/release/lib$m.so" "src/$m.abi3.so"
    # replace by rename: a running provider has the old file mapped (copying over it in place crashed one)
    cp "rust/target/release/lib$m.so" "$site/$m.abi3.so.new" && mv -f "$site/$m.abi3.so.new" "$site/$m.abi3.so"
done
ln -sfn "/opt/pgw-src/$BUNDLE" /opt/pgw-src/current
/opt/pgw/bin/python -c 'import pgw_fast; print("lane TLS crypto:", getattr(pgw_fast, "lane_tls_crypto", lambda: "n/a")())'
echo "update complete: $BUNDLE"

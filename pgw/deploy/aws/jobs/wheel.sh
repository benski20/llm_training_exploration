#!/bin/bash
# Build the release wheel of the installed bundle on this instance (which has the Rust toolchain from
# jobs/setup.sh): pgw-sdk with the three native extensions for this platform, abi3 (CPython >= 3.11).
# The wheel comes back in the job's result directory (awsrun.py fetch). Vars: none.
set -uo pipefail
cd /opt/pgw-src/current
export CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup PATH="/opt/pgw/bin:/opt/cargo/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1
out="$PGW_JOB_RESULT_DIR/wheel"; mkdir -p "$out"
t0=$(date +%s)
PGW_DIST=client PGW_REQUIRE_NATIVE=1 /opt/pgw/bin/pip wheel . --no-deps -w "$out" 2>&1 | tail -5  # client only
echo "pip wheel: rc ${PIPESTATUS[0]} after $(( $(date +%s) - t0 )) s"
ls -la "$out"
for w in "$out"/*.whl; do
  sha256sum "$w" | tee "$w.sha256"
  /opt/pgw/bin/python -m zipfile -l "$w" | grep -E "\.so|WHEEL|METADATA" | cut -c1-140
  /opt/pgw/bin/python -c 'import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for n in z.namelist():
    if n.endswith("/WHEEL") or n.endswith("/METADATA"):
        print("\n".join(line for line in z.read(n).decode().splitlines()
                        if line.startswith(("Tag:", "Requires-Python", "Version:", "Name:", "Requires-Dist"))))' "$w"
done
{ /opt/pgw/bin/python -V; ldd --version | head -1; lsb_release -ds 2>/dev/null; rustc --version; } | tee "$out/build-host.txt"
objdump -T "$out"/../../pgw_fast* 2>/dev/null | head -0
for so in src/pgw_fast.abi3.so src/pgw_ntt.abi3.so src/pgw_pks.abi3.so; do
  [ -f "$so" ] && echo "$so needs glibc up to $(objdump -T "$so" | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1)"
done
exit 0

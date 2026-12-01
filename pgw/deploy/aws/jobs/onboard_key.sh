#!/bin/bash
# Make an API key the way a customer does (deploy/runpod/onboarding_check.py: sign-up with the link in a headless
# browser, name the organisation, create a key, `pgw setup`, a first answer) on a kit client (after jobs/setup.sh),
# and hand the key to another instance through a peer object of the private bucket (never to this log).
# Vars: SIGNUP (peer object with the sign-up link, from jobs/provider.sh), KEYPEER (peer object that gets
# {"key": ...}), MODEL, LINK_HOST (optional: use this host:port in the link instead of the one in it, e.g. the
# provider's private address when the link was made for its public one).
set -uo pipefail
cd /opt/pgw-src/current
export PATH="/opt/pgw/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1
py=/opt/pgw/bin/python
D=/var/lib/pgw-onboard; umask 077; mkdir -p "$D"
python3 "$PGW_AGENT" wait "$SIGNUP" "$D/signup.json" 5400 || { echo "no sign-up link"; exit 1; }
$py - "$D/signup.json" "$D/signup.link" "${LINK_HOST:-}" <<'PY'
import json, sys
from urllib.parse import urlsplit, urlunsplit
link = json.load(open(sys.argv[1]))["link"]
u = urlsplit(link)
print("link: host", u.netloc, "path", u.path, "(code not shown)")
if sys.argv[3]:
    link = urlunsplit((u.scheme, sys.argv[3], u.path, u.query, u.fragment))
    print("link host replaced by", sys.argv[3])
open(sys.argv[2], "w").write(link)
PY
$py deploy/runpod/onboarding_check.py --link-file "$D/signup.link" --model "$MODEL" --org-name "One Click Test Co" \
    --out "$PGW_JOB_RESULT_DIR/onboarding" --key-out "$D/key" --work "$D/work" --max-tokens 16
rc=$?
rm -f "$PGW_JOB_RESULT_DIR"/onboarding/*.png "$D/signup.link" "$D/signup.json"
echo "onboarding flow: rc $rc"
[ -s "$D/key" ] || { echo "no API key"; exit 1; }
$py - "$D/key" "$D/keypeer.json" <<'PY'
import json, sys
key = open(sys.argv[1]).read().strip()
json.dump({"key": key}, open(sys.argv[2], "w"))
# where a client with this key connects (the key carries the service's address): not a secret
from pgw.sdk.keys import parse_key
try:
    print("the key binds clients to:", parse_key(key).service_url)
except Exception as exc:
    print("key parse:", type(exc).__name__)
PY
python3 "$PGW_AGENT" put "$KEYPEER" "$D/keypeer.json"; rm -f "$D/keypeer.json"
exit "$rc"

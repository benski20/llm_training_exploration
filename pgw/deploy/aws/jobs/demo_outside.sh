#!/bin/bash
# The test kit's public path, checked from another machine (the provider instance, through its public address,
# after `demo-open --allow-cidr <that address>/32`): the client's TLS port answers with the kit's certificate, says
# which services are up, and refuses both APIs without the access token. The token is not on this machine.
# Vars: HOST (the client's public address), PORT, FP (the certificate's SHA-256).
cd /opt/pgw-src/current/deploy/aws || exit 1
T="$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')"
echo "from public address $(curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/public-ipv4) to https://$HOST:${PORT:-443}"
/opt/pgw/bin/python - "https://$HOST:${PORT:-443}" "$FP" <<'EOF'
import json, sys
import demo_check as c
base, fp = sys.argv[1], sys.argv[2]
h = c.health(base, fp)
print("health with the pinned certificate:", json.dumps(h))
bad = c.health(base, "00" * 32)
print("with another fingerprint:", json.dumps(bad))
codes = {}
for path in ("/v1/models", "/api/info"):
    conn = c.connect(base, fp, 15)
    conn.request("GET", path)
    codes[path] = conn.getresponse().status
    conn.close()
conn = c.connect(base, fp, 15)
conn.request("GET", "/")
r = conn.getresponse()
page = (r.status, r.getheader("Content-Type"))
print("without a token:", json.dumps(codes), "; PGW Chat's page:", page)
ok = h.get("ok") and h.get("api") and h.get("chat") and not bad.get("ok") and set(codes.values()) == {401} and page[0] == 200
print("outside path:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF

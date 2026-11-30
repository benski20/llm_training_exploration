"""Maskgen wire bytes per pks-v3 slot at 7B: wraps the stand-in provider of ``pks_factory_e2e`` and counts request and reply bytes (one decoder layer, times 28). ``python benchmarks/pks_wire_bytes.py <slots> <tmpdir>``."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "src")
import benchmarks.pks_factory_e2e as b
tot = {"up": 0, "down": 0, "calls": 0}
orig = b._Provider.__call__
def call(self, body, rid, decode):
    tot["up"] += len(body); tot["calls"] += 1
    it_bytes = [0]
    def dec(data):
        it_bytes[0] = len(data); return decode(data)
    r = orig(self, body, rid, dec); tot["down"] += it_bytes[0]; return r
b._Provider.__call__ = call
slots = int(sys.argv[1])
with tempfile.TemporaryDirectory(dir=sys.argv[2]) as t:
    b.run("7b", slots, 1, Path(t))
# run() does a warm-up + 1 segment: halve
for k in tot: tot[k] //= 2
L = 28
print({"slots": slots, "calls_per_layer": tot["calls"], "up_MB_per_layer": round(tot["up"]/1e6,1),
       "down_MB_per_layer": round(tot["down"]/1e6,1), "model_up_GB": round(tot["up"]*L/1e9,2),
       "model_down_GB": round(tot["down"]*L/1e9,2), "MB_per_slot": round((tot["up"]+tot["down"])*L/1e6/slots,1)})

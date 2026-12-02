"""The base install (``pip install pgw-sdk``, no extra) is enough for the client library and ``pgw sdk serve``.

A fresh customer server once failed in ``pgw setup`` with ``No module named 'fastapi'``: ``pgw.sdk.engine`` imports
``pgw.gateway.safety``, and the package ``pgw.gateway`` imported its FastAPI application eagerly. The packages of the
server extras ("gateway", "service") are hidden from the client process here, so the same mistake fails this test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from tests.sdk.conftest import ROOT, Provider

#: Import names of what the "gateway" and "service" extras add to the base install.
SERVER_ONLY = ("fastapi", "starlette", "uvicorn", "hypercorn", "sse_starlette", "prometheus_client", "uvloop",
               "httptools", "websockets", "watchfiles")

_HIDE = f"""
import sys
class _Hidden:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {SERVER_ONLY!r}:
            raise ModuleNotFoundError("No module named " + repr(name) + " (not part of the base install)", name=name)
sys.meta_path.insert(0, _Hidden())
"""

_IMPORTS = _HIDE + """
import importlib, pkgutil
sys.path.insert(0, sys.argv[1])
import pgw.sdk
names = ["pgw", "pgw.cli.main", "pgw.cli.doctor", "pgw.cli.verify_release"]
names += [m.name for m in pkgutil.iter_modules(pgw.sdk.__path__, "pgw.sdk.")]
for n in names:
    importlib.import_module(n)
from pgw.cli.doctor import run_doctor
print(sorted(c.name for c in run_doctor().checks if c.status == "fail"))
"""

_SERVE = _HIDE + """
import json, threading, urllib.request
sys.path[:0] = [sys.argv[4], sys.argv[5]]
from pgw import OpenAI
from pgw.sdk import LocalPackProvisioner
from pgw.sdk.serve import make_server
root, model = sys.argv[2], "qwen2.5-0.5b-instruct"
c = OpenAI(api_key=sys.argv[1], cache_dir=root + "/cache", state_dir=root + "/state", mask_scheme="plain",
           mask_workers=1, mask_target_slots=400, mask_low_water_slots=200, mask_segment_slots=128,
           provisioner=LocalPackProvisioner({model: sys.argv[3]}))
srv = make_server(c, "127.0.0.1", 0, model=model)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = "http://127.0.0.1:" + str(srv.server_address[1])
health = urllib.request.urlopen(base + "/healthz", timeout=30).status
req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
    data=json.dumps({"model": model, "messages": [{"role": "user", "content": "Hi"}], "temperature": 0,
                     "max_tokens": 4, "extra_body": {"ignore_eos": True}}).encode())
reply = json.load(urllib.request.urlopen(req, timeout=600))
srv.shutdown(); srv.server_close(); c.close()
hidden = sorted(m for m in sys.modules if m.split(".")[0] in SERVER_ONLY)
print(json.dumps({"health": health, "tokens": reply["usage"]["completion_tokens"], "server_modules": hidden}))
""".replace("SERVER_ONLY", repr(SERVER_ONLY))


def _env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}


def test_server_only_list_matches_the_extras() -> None:
    """Every hidden package is something an extra installs and the base install does not."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    base = " ".join(project["dependencies"])
    extra = " ".join(project["optional-dependencies"]["gateway"] + project["optional-dependencies"]["service"])
    for dist in ("fastapi", "uvicorn", "hypercorn", "sse-starlette", "prometheus-client"):
        assert dist in extra and dist not in base, dist


def test_client_modules_import_without_the_server_extras() -> None:
    out = subprocess.run([sys.executable, "-c", _IMPORTS, str(ROOT / "src")], capture_output=True, text=True,  # noqa: S603
                         env=_env(), timeout=600, check=False)
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip() == "[]", out.stdout  # pgw doctor: nothing failed


def test_serve_answers_without_the_server_extras(provider: Provider, tmp_path: Path) -> None:
    """The client, its mask factory and the OpenAI-compatible port of ``pgw sdk serve``, end to end."""
    key = provider.new_key("base-install")
    args = [sys.executable, "-c", _SERVE, key, str(tmp_path), str(provider.pack_dir), str(ROOT / "src"), str(ROOT)]
    out = subprocess.run(args, capture_output=True, text=True, env=_env(), timeout=900, check=False)  # noqa: S603
    assert out.returncode == 0, out.stderr[-3000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == {"health": 200, "tokens": 4, "server_modules": []}

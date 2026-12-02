"""``python -m pgw.sdk.endpoint_bootstrap``: stage 2 of a managed endpoint's server bootstrap.

A new server of a managed endpoint (``deploy/aws/customer``) starts in two stages. Stage 1 is the few kilobytes
EC2 user data can carry (``deploy/aws/customer/bootstrap.sh``): it fetches the pinned release of this package,
checks its sha256 (and, with ``PackageSigner``, the signed checksum list), installs it, and runs this module. Stage 2
is the shell script next to this file (``endpoint_bootstrap.sh``): the key, ``pgw setup``, the service unit, logs.
Because it is a file of the release, it is covered by the same check as every other line of the client, and it is
not bound by the size limit of user data.

The module only finds the script and replaces itself with ``bash`` running it; settings are the script's
(``/etc/pgw/endpoint.conf`` or the environment). It must run as root on the server; it is of no use elsewhere.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

__all__ = ["SCRIPT", "main"]

#: the stage-2 script, a data file of this package (``[tool.setuptools.package-data]`` in pyproject.toml)
SCRIPT = Path(__file__).with_name("endpoint_bootstrap.sh")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--path"]:  # where the script is (to read it before running it)
        print(SCRIPT)
        return 0
    if args:
        print("usage: python -m pgw.sdk.endpoint_bootstrap [--path]", file=sys.stderr)
        return 2
    bash = shutil.which("bash")
    if bash is None or not SCRIPT.is_file():
        print("pgw.sdk.endpoint_bootstrap: needs bash and the script that ships with pgw-sdk "
              f"({SCRIPT.name}); this installation has "
              f"{'no bash' if bash is None else 'no such file'}", file=sys.stderr)
        return 1
    sys.stdout.flush()
    os.execv(bash, [bash, str(SCRIPT)])  # noqa: S606 - the script of this package, no shell string
    return 1  # pragma: no cover - execv does not return


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

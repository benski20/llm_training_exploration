#!/usr/bin/env python3
"""Copy bootstrap.sh into pgw-customer.yaml (between the BEGIN / END bootstrap.sh comments), verbatim.

CloudFormation cannot read a second file, so the template carries a copy of the one bootstrap script; this keeps
the copy identical (tests/deploy/test_aws_customer_template.py fails when it is not).

    python deploy/aws/customer/embed_bootstrap.py            # rewrite the template's copy
    python deploy/aws/customer/embed_bootstrap.py --check    # exit 1 when the copy differs
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCK = re.compile(r"(?P<head>^(?P<pad> +)# BEGIN bootstrap\.sh[^\n]*\n(?P=pad)- \|\n)(?P<body>.*?)"
                   r"(?P<tail>^(?P=pad)# END bootstrap\.sh)", re.M | re.S)


def embedded(template: str, script: str) -> str:
    m = BLOCK.search(template)
    if m is None:
        raise SystemExit("pgw-customer.yaml: no BEGIN / END bootstrap.sh block")
    pad = m.group("pad") + "  "
    body = "".join((pad + line if line.strip() else "") + "\n" for line in script.splitlines())
    return template[:m.start()] + m.group("head") + body + m.group("tail") + template[m.end():]


def main() -> int:
    path = HERE / "pgw-customer.yaml"
    old = path.read_text(encoding="utf-8")
    new = embedded(old, (HERE / "bootstrap.sh").read_text(encoding="utf-8"))
    if "--check" in sys.argv[1:]:
        return int(new != old)
    path.write_text(new, encoding="utf-8")
    print("pgw-customer.yaml: bootstrap.sh embedded" + ("" if new != old else " (no change)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

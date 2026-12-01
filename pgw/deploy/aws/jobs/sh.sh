#!/bin/bash
# Run one shell command on the instance (inspection). Var: CMD.
cd /opt/pgw-src/current 2>/dev/null
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current PATH="/opt/pgw/bin:$PATH"
eval "$CMD"

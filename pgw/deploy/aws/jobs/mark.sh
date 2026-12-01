#!/bin/bash
# Write a marker peer object (another instance waits for it with jobs/waitfor.sh or AFTER=). Var: MARK.
echo done > /tmp/mark && python3 "$PGW_AGENT" put "$MARK" /tmp/mark

#!/bin/bash
# Wait until a marker peer object exists (written by jobs/mark.sh or DONE= on another instance). Var: MARK.
python3 "$PGW_AGENT" wait "$MARK" /tmp/waited 7200

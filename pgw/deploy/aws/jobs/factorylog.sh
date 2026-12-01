#!/bin/bash
# What the client's mask factory logged: restarts, scaling steps and committed segments (counts and the last lines).
# Vars: CACHE (/workspace/pgw-client), TAIL (40).
cd "${CACHE:-/workspace/pgw-client}" || exit 1
find . -name "factory.log*" -o -name "*.log" | head -20
for f in $(find . -name "factory.log"); do
  echo "== $f ($(wc -l < "$f") lines)"
  for p in "mask generator for" "factory loaded pack" "weight streamer:" "committed segment" "scal" "started" "exited" "stopped responding"; do
    echo "  $p: $(grep -c -i "$p" "$f")"
  done
  echo "-- first lines"; head -5 "$f" | cut -c1-300
  echo "-- generator / pack / scaling lines"
  grep -i -E "mask generator for|factory loaded pack|scal|plan|started|exited|stopped responding|pid" "$f" | tail -"${TAIL:-40}" | cut -c1-300
  echo "-- last committed segments"; grep -i "committed segment" "$f" | tail -8 | cut -c1-220
  cp "$f" "$PGW_JOB_RESULT_DIR/$(echo "$f" | tr '/' '_' | sed 's/^\._//')"
done
exit 0

#!/usr/bin/env bash
# Stop local dev servers started with start_local.sh (PID files in /tmp).
for name in pf dc web; do
  f="/tmp/pd_${name}.pid"
  if [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; then
    kill "$(cat "$f")" && echo "stopped $name pid=$(cat "$f")"
  fi
  rm -f "$f"
done

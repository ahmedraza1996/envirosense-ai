#!/bin/sh
# Run a command detached from the SSH session. Usage: bg.sh NAME command [args...]
# Log: <project>/runs/logs/NAME.log   PID: <project>/runs/logs/NAME.pid
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
name="$1"; shift
mkdir -p "$root/runs/logs"
log="$root/runs/logs/$name.log"
setsid nohup "$@" > "$log" 2>&1 < /dev/null &
echo $! > "$root/runs/logs/$name.pid"
echo "started $name pid $(cat "$root/runs/logs/$name.pid") log $log"

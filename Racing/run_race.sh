#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
NAME_A="${NAME_A:-Driver-A}"
NAME_B="${NAME_B:-Driver-B}"

$PY viewer.py --auto-start &
VPID=$!
sleep 2.5

$PY driver.py --slot A --name "$NAME_A" --no-curses &
APID=$!
$PY driver.py --slot B --name "$NAME_B" --no-curses &
BPID=$!

trap 'kill $VPID $APID $BPID 2>/dev/null || true' INT TERM
wait $VPID

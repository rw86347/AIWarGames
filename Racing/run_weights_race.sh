#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-/Users/rwilson/.local/share/venvs/metadrive/bin/python}"

$PY viewer.py --auto-start --loop &
VPID=$!
sleep 2.5

$PY driver.py --slot A --name "NewWeights-S2" --policy-module residual_adapter --weights checkpoints/residual_rl_s2/best_val.pt --keep-alive --no-curses &
APID=$!
$PY driver.py --slot B --name "OldWeights-S1" --policy-module residual_adapter --weights checkpoints/residual_rl_s1/best_val.pt --keep-alive --no-curses &
BPID=$!

trap 'kill $VPID $APID $BPID 2>/dev/null || true' INT TERM
wait $VPID

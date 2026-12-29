#!/bin/bash
set -euo pipefail
cd /home/rwilson/chess_policy_net
PY=/home/rwilson/chess_retrain/.venv/bin/python

tmux kill-session -t chess_policy 2>/dev/null || true

# Window 0: Multi-worker data gen + DAgger sparring (nice 10)
tmux new-session -d -s chess_policy -n datagen   "nice -n 10 $PY -u gen_policy_data.py --workers 8 --shard-size 4096 --label-depth 12 --halfkp-ms 100 --dagger-ratio 0.50 >> gen_policy.log 2>&1"

# Window 1: Continuous GPU trainer (nice 5)
tmux new-window -t chess_policy -n trainer   "nice -n 5 $PY -u train_policy.py --batch-size 192 --grad-accum 2 --num-workers 4 >> policy_train.log 2>&1"

echo "Started tmux session chess_policy (windows: datagen, trainer)"
tmux list-windows -t chess_policy


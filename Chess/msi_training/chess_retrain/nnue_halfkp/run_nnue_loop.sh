#!/bin/bash
# MSI continuous HalfKP NNUE training loop (private; not for git).
# Fixed-validation rework (2026-12-24):
#   * each round trains FRESH from random init (no resume of memorized checkpoints)
#   * validation is a fixed held-out shard set (checkpoints/fixed_val_shards.txt)
#   * a new round starts only after +10 new shards (~100k positions)
#   * chess_nnue.bin is replaced only if the round strictly beats the recorded
#     best fixed-val MSE (checkpoints/fixed_val_best.json)
set -u
cd "$(dirname "$0")"
PY="$HOME/chess_retrain/.venv/bin/python"
MAX_EPOCHS=40
MIN_NEW_SHARDS=10
LR="1e-3"
STATE=./checkpoints/loop_last_shard_count.txt
count_shards() { find ../shards -maxdepth 1 -name 'shard_*.npz' | wc -l; }
LAST=$(cat "$STATE" 2>/dev/null || echo -1)
while true; do
  CUR=$(count_shards)
  if [ "$LAST" -ge 0 ] && [ $((CUR - LAST)) -lt "$MIN_NEW_SHARDS" ]; then
    echo "[loop] $(date '+%F %T') waiting: shards=$CUR, next round at >= $((LAST + MIN_NEW_SHARDS))"
    while [ $((CUR - LAST)) -lt "$MIN_NEW_SHARDS" ]; do
      sleep 60
      CUR=$(count_shards)
    done
  fi
  echo "[loop] $(date '+%F %T') round start | shards=$CUR (prev=$LAST) | FRESH train, max_epochs=$MAX_EPOCHS lr=$LR"
  if "$PY" -u train_nnue.py --shards-dir ../shards --ckpt-dir ./checkpoints \
      --epochs "$MAX_EPOCHS" --batch-size 8192 --lr "$LR" --device cuda; then
    LAST=$CUR
  else
    echo "[loop] train_nnue exited nonzero; retrying in 5 min"
    sleep 300
    continue
  fi
  echo "$LAST" > "$STATE"
  echo "[loop] $(date '+%F %T') round end (waiting for +$MIN_NEW_SHARDS new shards)"
  sleep 5
done


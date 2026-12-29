#!/bin/zsh
set -eu
setopt null_glob
cd "$(dirname "$0")"

mkdir -p shards checkpoints

echo "=================================================================="
echo "  Chess Duel Neural Retraining (Isolated: $PWD)"
echo "  Arch: 773 -> 512 (SCReLU) -> 32 (SCReLU) -> 1 | eval_scale=400"
echo "  Horizon: Auto-Growing (d10 -> d12 -> d14 -> d16)"
echo "  Bench: Live vs Old 10k Weights + Stockfish-19 Elo Ladder"
echo "  Mode: nice -n 15 | 4 Stockfish workers | Live app untouched"
echo "=================================================================="

nice -n 15 python3 -u gen_data.py \
  --stockfish /opt/homebrew/bin/stockfish \
  --shards-dir "$PWD/shards" \
  --workers 4 \
  --depth 0 \
  --shard-size 10000 &
GEN_PID=$!
echo "$GEN_PID" > gen.pid
echo "[pipeline] $(date '+%H:%M:%S') Data generator started (PID=$GEN_PID, 4 workers, growing horizon)"

cleanup() {
  echo "[pipeline] $(date '+%H:%M:%S') Stopping generator PID=$GEN_PID..."
  kill "$GEN_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

LAST_SHARDS=0
LAST_BENCH_SHARDS=-100
while kill -0 "$GEN_PID" 2>/dev/null; do
  CUR_SHARDS=$(find shards -maxdepth 1 -name 'shard_*.npz' | wc -l | tr -d ' ')
  if [[ "$CUR_SHARDS" -gt "$LAST_SHARDS" ]]; then
    echo "[pipeline] $(date '+%H:%M:%S') Shards ready ($LAST_SHARDS -> $CUR_SHARDS) — launching PyTorch MPS training round..."
    nice -n 15 python3 -u train.py \
      --shards-dir "$PWD/shards" \
      --ckpt-dir "$PWD/checkpoints" \
      --epochs 4 \
      --batch-size 2048 \
      --lr 1e-3 || true
    LAST_SHARDS="$CUR_SHARDS"

    # Run live Elo benchmark right after first round, then every 5 shards (~50k pos)
    if [[ $((CUR_SHARDS - LAST_BENCH_SHARDS)) -ge 5 ]]; then
      echo "[pipeline] $(date '+%H:%M:%S') Running live Elo benchmark (vs old 10k + Stockfish-19 ladder)..."
      nice -n 15 python3 -u bench_elo.py \
        --bin "$PWD/bench_engine" \
        --candidate "$PWD/checkpoints/chess_weights.candidate.json" \
        --baseline "/Users/rwilson/Desktop/TTT/Chess/chess_weights.old_10k.json" \
        --stockfish /opt/homebrew/bin/stockfish \
        --shards-dir "$PWD/shards" \
        --ckpt-dir "$PWD/checkpoints" \
        --budget 0.15 || true
      LAST_BENCH_SHARDS="$CUR_SHARDS"
    fi
  fi
  sleep 60
done

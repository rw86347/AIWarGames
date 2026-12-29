#!/bin/bash
# Launch persistent MSI chess retraining: Stockfish shard generation + HalfKP NNUE on GPU.
set -u
cd "$HOME/chess_retrain"
if ! pgrep -f "gen_data.py --stockfish" >/dev/null; then
  setsid nohup .venv/bin/python -u gen_data.py --stockfish /usr/games/stockfish --shards-dir ./shards --workers 12 --depth 0 --shard-size 10000 >> gen_msi.log 2>&1 < /dev/null &
  echo $! > gen_msi.pid
fi
if ! tmux has-session -t chess_nnue 2>/dev/null; then
  tmux new-session -d -s chess_nnue "cd $HOME/chess_retrain/nnue_halfkp && ./run_nnue_loop.sh >> nnue_train.log 2>&1"
fi
sleep 1
echo "gen pid: $(cat gen_msi.pid 2>/dev/null)"; pgrep -af "gen_data.py|stockfish" | head -20; tmux ls

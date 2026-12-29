# MSI chess training archive

Training code, logs, benchmark results, and weights from the MSI chess runs
(`/home/rwilson/chess_policy_net/` and `/home/rwilson/chess_retrain/`).

Training on the MSI was stopped gracefully on Tuesday, December 29, 2026, at
06:26 UTC (2:26 PM Asia/Shanghai), right after round 1404 finished and saved
its checkpoint. Both checkpoints load cleanly and no partial checkpoint files were left behind.

## Final training state (policy transformer)

Model: `ChessTransformer`, 10 layers, d_model 320, 8 heads, 20 input planes,
16,996,460 parameters (`chess_policy_net/model.py`).

| Checkpoint | Round | Step | Saved (UTC) | Saved (Asia/Shanghai) |
|---|---|---|---|---|
| `best_policy.pt` | 1349 | 1,495,949 | 2026-12-29 03:11:29 | 2026-12-29 11:11 AM |
| `latest_policy.pt` | 1404 | 1,558,546 | 2026-12-29 06:26:42 | 2026-12-29 2:26 PM |

Validation of `best_policy.pt` (round 1349), from `chess_policy_net/checkpoints/best_metrics.json`:

| Validation set | Loss | Policy CE | Top-1 | Top-3 | CP MAE |
|---|---|---|---|---|---|
| Fixed held-out (`val_fixed.npz`) | 1.8330 | 1.7289 | 49.12% | 79.27% | 80.8 cp |
| Lichess (`val_lichess.npz`) | 1.7317 | 1.3204 | 57.28% | 86.13% | 116.6 cp |

Validation of `latest_policy.pt` (round 1404, the last completed round):

| Validation set | Loss | Policy CE | Top-1 | Top-3 | CP MAE |
|---|---|---|---|---|---|
| Fixed held-out | 1.8749 | 1.7612 | 47.83% | 78.98% | 90.2 cp |
| Lichess | 1.7709 | 1.3555 | 56.12% | 84.90% | 124.6 cp |

`best_policy.pt` is chosen by the lowest fixed held-out validation loss, so it
stayed at round 1349 while training continued to round 1404.

## Elo gauntlets against Stockfish

Scores are from the logs in `chess_policy_net/elo_bench_r608/` and
`chess_policy_net/elo_bench_r1001/`. "1ply" is the policy net with no lookahead.
"look" is the net with lookahead search.

| Checkpoint | Mode | Opponent | W / D / L | Games | Score |
|---|---|---|---|---|---|
| Round 608 | 1ply | SF 2100 | 13 / 5 / 2 | 20 | 77.5% |
| Round 608 | 1ply | SF 2250 | 14 / 11 / 5 | 30 | 65.0% |
| Round 608 | look | SF 2400 | 12 / 3 / 1 | 16 | 84.4% |
| Round 608 | look | SF 2700 | 3 / 9 / 4 | 16 | 46.9% |
| Round 1001 | 1ply | SF 2100 | 16 / 4 / 0 | 20 | 90.0% |
| Round 1001 | 1ply | SF 2250 | 22 / 6 / 2 | 30 | 83.3% |
| Round 1001 | 1ply | SF 2400 | 13 / 4 / 3 | 20 | 75.0% |
| Round 1001 | look | SF 2400 | 13 / 3 / 0 | 16 | 90.6% |
| Round 1001 | look | SF 2700 | 4 / 10 / 2 | 16 | 56.2% |

The first round 608 run against SF 2100 (`run_1ply_sf2100.log`) crashed with an
illegal-move error. The rerun is `run_1ply_sf2100_b.log`, and that is the row above.
No gauntlet was run on the final round 1349 / 1404 checkpoints.

## Weights

PyTorch checkpoints over 100 MB cannot be stored as normal git files, so they are
published as assets on the GitHub release
[`chess-policy-final`](https://github.com/rw86347/AIWarGames/releases/tag/chess-policy-final).

| Asset | Original location on the MSI | Size (bytes) | SHA-256 |
|---|---|---|---|
| `best_policy.pt` | `chess_policy_net/checkpoints/best_policy.pt` | 204,176,509 | `1cc779bbdb1dc09fd747b7bb275a3155c8fb533f28753ad764dc713c2fdffe42` |
| `latest_policy.pt` | `chess_policy_net/checkpoints/latest_policy.pt` | 204,177,937 | `b65e36cbd5199196c026f936dc75b7af17b9128cb63d90da9f22f5d8bd8c7f56` |
| `best_policy_r1001.pt` | `chess_policy_net/elo_bench_r1001/best_policy_r1001.pt` | 204,176,509 | `277bef3606f53167a7dc1b95615e190be0cf2545513c740b31ed8a115a35d5ec` |
| `best_policy_r608.pt` | `chess_policy_net/elo_bench_r608/best_policy_r608.pt` | 204,176,509 | `f517ac80f80575e9729dd149ad4627ccda24314a19c2cc49fcaa2c555e40f723` |
| `best_nnue.pt` | `chess_retrain/nnue_halfkp/checkpoints/best_nnue.pt` | 126,055,823 | `82bf988a22fdcb92ad542d8372b0f63ce4ded71aee60a2b9f4914f4bcb97cf79` |
| `latest_nnue.pt` | `chess_retrain/nnue_halfkp/checkpoints/latest_nnue.pt` | 126,055,899 | `edf0e1566c6711b87765676da50017ce65271d6ea53b0e7c468f23d658a2fbe2` |
| `candidate_nnue.pt` | `chess_retrain/nnue_halfkp/checkpoints/candidate_nnue.pt` | 126,056,013 | `7879bfde495b85103e40bd93eef104adb6c65494ea72533fcd59da45d20c1967` |
| `backup_ep1415_best_nnue.pt` | `chess_retrain/nnue_halfkp/checkpoints/backup_ep1415/best_nnue.pt` | 126,055,631 | `eeb4b0aaa660159f5483168c25c190d496e2624b66382e4bfd19c2c2d00c2e25` |
| `backup_ep1415_latest_nnue.pt` | `chess_retrain/nnue_halfkp/checkpoints/backup_ep1415/latest_nnue.pt` | 126,055,707 | `637d8ae74aabc4773aae6ece8509ad52d78939f1fb91b1e90a53bc756ac4c737` |

Direct downloads:

- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/best_policy.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/latest_policy.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/best_policy_r1001.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/best_policy_r608.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/best_nnue.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/latest_nnue.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/candidate_nnue.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/backup_ep1415_best_nnue.pt
- https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/backup_ep1415_latest_nnue.pt

Smaller weights are committed directly in this folder:

- `chess_retrain/nnue_halfkp/checkpoints/chess_nnue.bin` and `candidate_nnue.bin` (identical, 42 MB, `CDNNUE01` export)
- `chess_retrain/nnue_halfkp/checkpoints/backup_ep1415/chess_nnue.bin`
- `chess_retrain/bench/chess_nnue.tested.bin` and `chess_retrain/bench_side_gb162_20261225_142906/chess_nnue.tested.bin`
- `chess_retrain/checkpoints/best.pt`, `latest.pt`, and `chess_weights.candidate.json` (earlier MLP evaluator)

### Download and load the policy checkpoint

```bash
mkdir -p Chess/msi_training/chess_policy_net/checkpoints
cd Chess/msi_training/chess_policy_net/checkpoints
curl -L -o best_policy.pt   https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/best_policy.pt
curl -L -o latest_policy.pt https://github.com/rw86347/AIWarGames/releases/download/chess-policy-final/latest_policy.pt
shasum -a 256 best_policy.pt latest_policy.pt   # compare with the table above
```

```python
import sys, torch
sys.path.insert(0, "Chess/msi_training/chess_policy_net")
from model import ChessTransformer

ckpt = torch.load("Chess/msi_training/chess_policy_net/checkpoints/best_policy.pt",
                  map_location="cpu", weights_only=False)
cfg = ckpt["cfg"]   # arch, n_layers, d_model, n_heads, in_planes
model = ChessTransformer(n_layers=cfg["n_layers"], d_model=cfg["d_model"], n_heads=cfg["n_heads"])
model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()})
model.eval()
print("round", ckpt["round"], "step", ckpt["step"])
```

Each checkpoint also stores the optimizer state, so training can resume from
`latest_policy.pt` exactly as `train_policy.py` does.

## Layout

```
chess_policy_net/     Policy transformer (the final MSI run)
  model.py, board_encoding.py, bench_arch.py
  gen_policy_data.py  Self-play / DAgger data generation (Stockfish labels)
  train_policy.py     Continuous GPU trainer (train_policy.py.bak = earlier version)
  run_policy_loop.sh  Starts the tmux session with datagen + trainer
  policy_train.log    Full training log through round 1404
  gen_policy.log      Data-generation log
  val_fixed.npz, val_lichess.npz   Held-out validation sets
  checkpoints/best_metrics.json
  elo_bench_r608/, elo_bench_r1001/  Benchmark scripts, logs, and per-game .jsonl results
chess_retrain/        Earlier MLP evaluator and HalfKP NNUE runs
  train.py, gen_data.py, bench_elo.py, run_pipeline.sh, start_msi_training.sh
  README_MSI_HANDOFF.md
  nnue_halfkp/        HalfKP NNUE trainer, loop script, parity test, exported .bin nets
  bench/, bench_side_gb162_20261225_142906/   Match scripts and Stockfish results
  checkpoints/        MLP checkpoints, candidate weights JSON, metrics CSVs
```

## Not included

- `shards/` in both folders: regenerable training data.
- `.venv/` and `__pycache__/`.
- Compiled Linux binaries `bench_cli` and `bench_engine` (build them from `bench_cli.c` and `bench_engine.c`).

## Restarting training

The original launcher is `chess_policy_net/run_policy_loop.sh`. It expects the
MSI layout (`/home/rwilson/chess_policy_net`, the venv at
`/home/rwilson/chess_retrain/.venv`, and the HalfKP engine at
`/home/rwilson/chess_retrain/nnue_halfkp/checkpoints/chess_nnue.bin`).
`train_policy.py` resumes from `checkpoints/latest_policy.pt` when that file exists.

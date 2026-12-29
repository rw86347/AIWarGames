#!/usr/bin/env python3
"""
Fast, polite live Elo benchmark for Chess Duel candidate weights:
  1. Candidate vs old 10k weights (both using upgraded NEON search -> pure weights delta)
  2. Adaptive Stockfish-19 UCI_LimitStrength Elo ladder (1320 -> 1600 -> 1900 -> 2200 -> 2500 -> 2800)
Prints crisp scoreboard to stdout (train.log) and appends to checkpoints/elo_history.csv.
"""
import argparse
import csv
import glob
import math
import os
import subprocess
import time
import chess
import chess.engine

OPENINGS = [
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",          # 1. e4
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",          # 1. d4
]

TIERS = [1320, 1600, 1900, 2200, 2500, 2800]


class BenchEngine:
    def __init__(self, bin_path: str, weights_path: str, budget_sec: float):
        self.proc = subprocess.Popen(
            [bin_path, weights_path, f"{budget_sec:.2f}"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def choose_move(self, board: chess.Board) -> chess.Move:
        self.proc.stdin.write(f"GO {board.fen()}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        if line.startswith("BESTMOVE "):
            u = line.split()[1]
            if u != "none":
                return chess.Move.from_uci(u)
        return next(iter(board.legal_moves))

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def play_match_pair(cand: BenchEngine, opp_fn, openings=OPENINGS, max_plies=160):
    """Plays 2*len(openings) games (both colors per opening). Returns (W, D, L)."""
    w = d = l = 0
    for fen in openings:
        for cand_white in (True, False):
            board = chess.Board(fen)
            for _ in range(max_plies):
                if board.is_game_over(claim_draw=True):
                    break
                is_cand = (board.turn == chess.WHITE) == cand_white
                mv = cand.choose_move(board) if is_cand else opp_fn(board)
                if mv not in board.legal_moves:
                    # illegal -> forfeit
                    if is_cand: l += 1
                    else: w += 1
                    board = None
                    break
                board.push(mv)
            if board is None:
                continue
            if board.is_checkmate():
                winner_white = (board.turn == chess.BLACK)
                if winner_white == cand_white:
                    w += 1
                else:
                    l += 1
            else:
                d += 1
    return w, d, l


def elo_from_score(tier_elo: float, score_frac: float) -> float:
    s = max(0.05, min(0.95, score_frac))
    return tier_elo + 400.0 * math.log10(s / (1.0 - s))


def main():
    try:
        os.nice(15)
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/Users/rwilson/Dropbox/dev/chess_retrain/bench_engine")
    ap.add_argument("--candidate", default="/Users/rwilson/Dropbox/dev/chess_retrain/checkpoints/chess_weights.candidate.json")
    ap.add_argument("--baseline", default="/Users/rwilson/Desktop/TTT/Chess/chess_weights.old_10k.json")
    ap.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--shards-dir", default="/Users/rwilson/Dropbox/dev/chess_retrain/shards")
    ap.add_argument("--ckpt-dir", default="/Users/rwilson/Dropbox/dev/chess_retrain/checkpoints")
    ap.add_argument("--budget", type=float, default=0.20)
    args = ap.parse_args()

    if not os.path.exists(args.candidate):
        print("[bench] No candidate weights yet; skipping benchmark.", flush=True)
        return

    t0 = time.time()
    n_shards = len(glob.glob(os.path.join(args.shards_dir, "shard_*.npz")))
    cand = BenchEngine(args.bin, args.candidate, args.budget)

    # 1. Candidate vs old 10k weights (both with new NEON search)
    old_res_str = "n/a"
    old_score = -1.0
    if os.path.exists(args.baseline):
        old_eng = BenchEngine(args.bin, args.baseline, args.budget)
        try:
            ow, od, ol = play_match_pair(cand, old_eng.choose_move)
            old_score = (ow + 0.5 * od) / max(1, ow + od + ol)
            old_res_str = f"+{ow} ={od} -{ol} ({old_score*100:.0f}%)"
            print(f"[bench]   vs Old 10k Weights: {old_res_str}", flush=True)
        finally:
            old_eng.close()

    # 2. Adaptive Stockfish-19 UCI_LimitStrength Elo ladder
    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True})
    sf_limit = chess.engine.Limit(time=0.05)

    tier_lines = []
    elo_estimates = []
    try:
        for tier in TIERS:
            sf.configure({"UCI_Elo": tier})
            def sf_move(b):
                return sf.play(b, sf_limit).move
            tw, td, tl = play_match_pair(cand, sf_move)
            sc = (tw + 0.5 * td) / max(1, tw + td + tl)
            tline = f"SF-{tier}: +{tw} ={td} -{tl} ({sc*100:.0f}%)"
            tier_lines.append(tline)
            print(f"[bench]   vs {tline}", flush=True)
            elo_estimates.append((tier, sc))
            if sc < 0.25:
                break
    finally:
        sf.quit()
        cand.close()

    # Compute estimated Elo from ladder
    # Prefer the highest tier where score is in [0.15, 0.85], else extrapolate from last played tier
    est_elo = 1200.0
    mid = [elo_from_score(t, s) for t, s in elo_estimates if 0.15 <= s <= 0.85]
    if mid:
        est_elo = sum(mid) / len(mid)
    elif elo_estimates:
        last_t, last_s = elo_estimates[-1]
        est_elo = elo_from_score(last_t, last_s)

    dt = time.time() - t0
    print("+------------------------------------------------------------------+", flush=True)
    print(f"| [BENCHMARK] Shards={n_shards} | Budget={args.budget:.2f}s/mv | Elapsed={dt:.1f}s", flush=True)
    print(f"|   vs Old 10k Weights (same NEON search): {old_res_str}", flush=True)
    for line in tier_lines:
        print(f"|   vs {line}", flush=True)
    print(f"|   ==> Estimated Strength (at {args.budget:.2f}s/mv): ~{est_elo:.0f} Elo", flush=True)
    print("+------------------------------------------------------------------+", flush=True)

    csv_path = os.path.join(args.ckpt_dir, "elo_history.csv")
    write_hdr = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_hdr:
            w.writerow(["timestamp", "shards", "vs_old_10k", "sf_ladder", "est_elo", "sec"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), n_shards, old_res_str, " ; ".join(tier_lines), f"{est_elo:.0f}", f"{dt:.1f}"])


if __name__ == "__main__":
    main()

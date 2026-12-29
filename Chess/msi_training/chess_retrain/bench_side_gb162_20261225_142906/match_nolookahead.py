#!/usr/bin/env python3
"""No-lookahead (pure 1-ply NNUE evaluation) match vs Stockfish 17.1 UCI_LimitStrength.
For the net's turn: generate legal moves, apply each, evaluate the resulting position
with the net via 'eval fen' (no search, no quiescence), pick the move best for the net.
eval is from the side to move, so after the net moves the opponent is to move:
net score = -eval(opponent stm). Checkmate delivered -> +1e9. Stalemate -> 0 (draw).
Same openings/colors/time controls as match.py.
Usage: match_nolookahead.py --elo 2000 --games 12 --workers 2 --offset 0 --tag _nolook
"""
import argparse, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import chess, chess.engine, chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from match import OPENINGS

class PureNet:
    def __init__(self):
        self.p = subprocess.Popen(["nice", "-n", "10", os.path.join(HERE, "bench_cli"),
                                   os.path.join(HERE, "chess_nnue.tested.bin")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.stats = []  # (n_legal_moves_evaluated, seconds) per net move
        self.evals = 0
        self.go_calls = 0  # must stay 0: proves no search was invoked
    def eval_stm(self, board):
        self.p.stdin.write(f"eval fen {board.fen()}\n"); self.p.stdin.flush()
        parts = self.p.stdout.readline().split()
        if len(parts) != 2 or parts[0] != "eval":
            raise RuntimeError("bad eval reply: %r" % parts)
        self.evals += 1
        return float(parts[1])
    def go(self, board):
        t0 = time.time()
        best = None; best_score = None; n = 0
        for mv in board.legal_moves:
            board.push(mv)
            n += 1
            if board.is_checkmate():
                score = 1e9
            elif board.is_stalemate() or board.is_insufficient_material():
                score = 0.0
            else:
                score = -self.eval_stm(board)
            board.pop()
            if best is None or score > best_score:
                best, best_score = mv, score
        self.stats.append((n, time.time() - t0))
        return best
    def close(self):
        try:
            self.p.stdin.write("quit\n"); self.p.stdin.flush(); self.p.wait(timeout=3)
        except Exception:
            self.p.kill()

def play_game(idx, elo, nnue_white, sf_time, max_plies):
    name, moves = OPENINGS[idx % len(OPENINGS)]
    board = chess.Board()
    for m in moves.split():
        board.push_san(m)
    start_fen = board.fen()
    nn = PureNet()
    sf = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": elo})
    result = None; reason = ""
    try:
        while True:
            if board.is_game_over(claim_draw=True):
                break
            if len(board.move_stack) >= max_plies:
                reason = "ply cap"; break
            nnue_turn = (board.turn == chess.WHITE) == nnue_white
            if nnue_turn:
                mv = nn.go(board)
            else:
                mv = sf.play(board, chess.engine.Limit(time=sf_time)).move
            if mv is None or mv not in board.legal_moves:
                result = 0.0 if nnue_turn else 1.0
                reason = "illegal/none move by " + ("NNUE" if nnue_turn else "SF")
                break
            board.push(mv)
    finally:
        sf.quit(); stats = nn.stats; evals = nn.evals; go_calls = nn.go_calls; nn.close()
    if result is None:
        if board.is_checkmate():
            winner_white = board.turn == chess.BLACK
            result = 1.0 if winner_white == nnue_white else 0.0
            reason = "checkmate"
        else:
            result = 0.5
            if reason != "ply cap":
                o = board.outcome(claim_draw=True)
                reason = o.termination.name.lower() if o else "draw"
    vals = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}
    mat = sum(v * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK))) for pt, v in vals.items())
    if not nnue_white: mat = -mat
    g = chess.pgn.Game.from_board(board)
    g.headers["Event"] = f"NNUE pure-eval (no lookahead) vs SF{elo}"
    g.headers["White"] = "chess_nnue_nolookahead" if nnue_white else f"Stockfish17.1@{elo}"
    g.headers["Black"] = f"Stockfish17.1@{elo}" if nnue_white else "chess_nnue_nolookahead"
    g.headers["Opening"] = name
    g.headers["Result"] = board.result(claim_draw=True) if result == 0.5 or board.is_checkmate() else "*"
    return {"idx": idx, "elo": elo, "opening": name, "nnue_white": nnue_white, "start_fen": start_fen,
            "score": result, "reason": reason, "plies": len(board.move_stack), "pieces": len(board.piece_map()),
            "mat_nnue": mat, "stats": stats, "evals": evals, "go_calls": go_calls, "mode": "pure_eval_1ply",
            "pgn": str(g)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elo", type=int, required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--sf-time", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--tag", default="_nolook")
    a = ap.parse_args()
    try: os.nice(10)
    except Exception: pass
    jobs = []
    for k in range(a.games):
        op = a.offset + k // 2
        jobs.append((op, k % 2 == 0))
    t0 = time.time()
    out = os.path.join(HERE, f"results_sf{a.elo}{a.tag}.jsonl")
    lock = threading.Lock()
    results = []
    def run(j):
        op, white = j
        r = play_game(op, a.elo, white, a.sf_time, a.max_plies)
        with lock:
            results.append(r)
            with open(out, "a") as f: f.write(json.dumps(r) + "\n")
            s = r["score"]
            print(f"  [{len(results)}/{a.games}] SF{a.elo} {r['opening']:16s} NNUE={'W' if white else 'B'} -> "
                  f"{'win' if s==1 else 'draw' if s==0.5 else 'loss'} ({r['reason']}, {r['plies']} plies, mat {r['mat_nnue']:+d}) t={time.time()-t0:.0f}s", flush=True)
        return r
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(run, jobs))
    w = sum(1 for r in results if r["score"] == 1); d = sum(1 for r in results if r["score"] == 0.5); l = sum(1 for r in results if r["score"] == 0)
    st = [s for r in results for s in r["stats"]]
    at = sum(s[1] for s in st) / max(1, len(st))
    print(f"SUMMARY SF{a.elo} nolookahead: +{w} ={d} -{l} score={(w+0.5*d)/max(1,len(results))*100:.1f}% games={len(results)} "
          f"net_moves={len(st)} eval_calls={sum(r['evals'] for r in results)} go_calls={sum(r['go_calls'] for r in results)} "
          f"avg_net_move_time={at:.3f}s elapsed={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

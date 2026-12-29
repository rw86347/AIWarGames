#!/usr/bin/env python3
"""Elo calibration: Chess Duel NNUE (bench_cli) vs Stockfish 17.1 UCI_LimitStrength.
Usage: match.py --elo 2000 --games 8 --movetime 500 --workers 2 --offset 0
"""
import argparse, json, math, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import chess, chess.engine, chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))

# Diverse standard openings (as move lists)
OPENINGS = [
    ("Italian",        "e4 e5 Nf3 Nc6 Bc4 Bc5"),
    ("Ruy Lopez",      "e4 e5 Nf3 Nc6 Bb5 a6"),
    ("Sicilian Najdorf","e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6"),
    ("Sicilian Open",  "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 Nc6"),
    ("French",         "e4 e6 d4 d5 Nc3 Nf6"),
    ("Caro-Kann",      "c4 c6 e4 d5 exd5 cxd5 d4 Nf6"),
    ("QGD",            "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7"),
    ("Slav",           "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4"),
    ("KID",            "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6"),
    ("Nimzo-Indian",   "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O"),
    ("English",        "c4 e5 Nc3 Nf6 Nf3 Nc6"),
    ("Reti",           "Nf3 d5 c4 e6 g3 Nf6 Bg2 Be7"),
    ("Scandinavian",   "e4 d5 exd5 Qxd5 Nc3 Qa5"),
    ("Pirc",           "e4 d6 d4 Nf6 Nc3 g6"),
    ("Grunfeld",       "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5"),
    ("Queen's Indian", "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7"),
]

class NNUE:
    def __init__(self, movetime):
        self.movetime = movetime
        self.p = subprocess.Popen(["nice", "-n", "10", os.path.join(HERE, "bench_cli"),
                                   os.path.join(HERE, "chess_nnue.tested.bin")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.stats = []  # (depth, nodes, time, nps)
    def go(self, board):
        self.p.stdin.write(f"go fen {board.fen()} movetime {self.movetime}\n"); self.p.stdin.flush()
        parts = self.p.stdout.readline().split()
        if len(parts) < 2 or parts[0] != "bestmove":
            return None
        d = dict(zip(parts[2::2], parts[3::2]))
        if int(d.get("nodes", 0)) > 0:
            self.stats.append((int(d["depth"]), int(d["nodes"]), float(d["time"]), float(d["nps"])))
        return chess.Move.from_uci(parts[1])
    def close(self):
        try:
            self.p.stdin.write("quit\n"); self.p.stdin.flush(); self.p.wait(timeout=3)
        except Exception:
            self.p.kill()

def play_game(idx, elo, nnue_white, movetime, sf_time, max_plies):
    name, moves = OPENINGS[idx % len(OPENINGS)]
    board = chess.Board()
    for m in moves.split():
        board.push_san(m)
    start_fen = board.fen()
    nn = NNUE(movetime)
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
        sf.quit(); stats = nn.stats; nn.close()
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
    # material balance at end from NNUE perspective
    vals = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}
    mat = sum(v * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK))) for pt, v in vals.items())
    if not nnue_white: mat = -mat
    g = chess.pgn.Game.from_board(board)
    g.headers["Event"] = f"NNUE vs SF{elo}"
    g.headers["White"] = "chess_nnue" if nnue_white else f"Stockfish17.1@{elo}"
    g.headers["Black"] = f"Stockfish17.1@{elo}" if nnue_white else "chess_nnue"
    g.headers["Opening"] = name
    g.headers["Result"] = board.result(claim_draw=True) if result == 0.5 or board.is_checkmate() else "*"
    return {"idx": idx, "elo": elo, "opening": name, "nnue_white": nnue_white, "start_fen": start_fen,
            "score": result, "reason": reason, "plies": len(board.move_stack), "pieces": len(board.piece_map()),
            "mat_nnue": mat, "stats": stats, "pgn": str(g)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elo", type=int, required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--movetime", type=int, default=500)
    ap.add_argument("--sf-time", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--offset", type=int, default=0, help="opening index offset (pairs)")
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    try: os.nice(10)
    except Exception: pass
    # game list: pairs of colors per opening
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
        r = play_game(op, a.elo, white, a.movetime, a.sf_time, a.max_plies)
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
    ad = sum(s[0] for s in st) / max(1, len(st)); an = sum(s[1] for s in st) / max(1, len(st))
    anps = sum(s[1] for s in st) / max(1e-9, sum(s[2] for s in st)); at = sum(s[2] for s in st) / max(1, len(st))
    print(f"SUMMARY SF{a.elo}: +{w} ={d} -{l} score={(w+0.5*d)/max(1,len(results))*100:.1f}% games={len(results)} "
          f"avg_depth={ad:.2f} avg_nodes={an:.0f} avg_nps={anps:.0f} avg_time={at:.3f}s moves={len(st)} elapsed={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

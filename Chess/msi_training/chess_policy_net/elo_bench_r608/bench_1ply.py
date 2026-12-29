#!/usr/bin/env python3
"""Dedicated 1-ply (no lookahead) Elo match: round-608 best ChessTransformer vs Stockfish UCI_LimitStrength.
Move selection is exactly model.select_move_1ply(..., temperature=0.0), as in train_policy.eval_1ply_vs_sf.
Differences from the training probe: diverse openings, paired colors, more games.
Usage: bench_1ply.py --elo 2100 --pairs 15 --offset 0
"""
import argparse, json, os, sys, time
sys.path.insert(0, "/home/rwilson/chess_policy_net")
import numpy as np, torch, chess, chess.engine, chess.pgn
from model import ChessTransformer, select_move_1ply

HERE = os.path.dirname(os.path.abspath(__file__))
OPENINGS = [
    ("Italian",        "e4 e5 Nf3 Nc6 Bc4 Bc5"),
    ("Ruy Lopez",      "e4 e5 Nf3 Nc6 Bb5 a6"),
    ("Sicilian Najdorf","e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6"),
    ("Sicilian Open",  "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 Nc6"),
    ("French",         "e4 e6 d4 d5 Nc3 Nf6"),
    ("Caro-Kann",      "e4 c6 d4 d5 exd5 cxd5 Nc3 Nf6"),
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
    ("Scotch",         "e4 e5 Nf3 Nc6 d4 exd4 Nxd4"),
    ("Petroff",        "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4"),
    ("Vienna",         "e4 e5 Nc3 Nf6 f4 d5"),
    ("Sicilian Alapin","e4 c5 c3 Nf6 e5 Nd5 d4 cxd4"),
    ("London",         "d4 d5 Bf4 Nf6 e3 c5 c3 Nc6"),
    ("Catalan",        "d4 Nf6 c4 e6 g3 d5 Bg2 Be7"),
    ("Dutch",          "d4 f5 g3 Nf6 Bg2 e6"),
    ("Benoni",         "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6"),
]

def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    m = ChessTransformer(n_layers=10, d_model=320, n_heads=8)
    m.load_state_dict(sd, strict=True)
    m.eval().to(device)
    return m, ckpt

def play_game(model, device, sf, op_idx, net_white, sf_time, max_plies, mover):
    name, moves = OPENINGS[op_idx % len(OPENINGS)]
    board = chess.Board()
    for m in moves.split():
        board.push_san(m)
    reason = ""
    illegal = None
    while True:
        if board.is_game_over(claim_draw=True):
            break
        if len(board.move_stack) >= max_plies:
            reason = "ply cap"; break
        net_turn = (board.turn == chess.WHITE) == net_white
        if net_turn:
            mv = mover(model, board, device)
        else:
            mv = sf.play(board, chess.engine.Limit(time=sf_time)).move
        if mv is None or mv not in board.legal_moves:
            illegal = net_turn
            reason = "illegal move by " + ("net" if net_turn else "SF")
            break
        board.push(mv)
    if illegal is not None:
        score = 0.0 if illegal else 1.0
    elif board.is_checkmate():
        winner_white = board.turn == chess.BLACK
        score = 1.0 if winner_white == net_white else 0.0
        reason = "checkmate"
    else:
        score = 0.5
        if not reason:
            o = board.outcome(claim_draw=True)
            reason = o.termination.name.lower() if o else "draw"
    g = chess.pgn.Game.from_board(board)
    g.headers["Opening"] = name
    g.headers["White"] = "ChessTransformer-r608" if net_white else "Stockfish"
    g.headers["Black"] = "Stockfish" if net_white else "ChessTransformer-r608"
    return {"opening": name, "op_idx": op_idx, "net_white": net_white, "score": score,
            "reason": reason, "plies": len(board.move_stack), "pgn": str(g)}

def one_ply_mover(model, board, device):
    mv, _, _, _ = select_move_1ply(model, board, device, temperature=0.0)
    return mv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elo", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=15)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--sf-time", type=float, default=0.05)
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "best_policy_r608.pt"))
    ap.add_argument("--tag", default="1ply")
    a = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    model, ckpt = load_model(a.ckpt, device)
    print(f"loaded {a.ckpt} round={ckpt.get('round')} step={ckpt.get('step')} best_val={ckpt.get('best_val_loss')} "
          f"lichess_top1={ckpt.get('val_lichess_metrics',{}).get('val_top1')}", flush=True)
    sf = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": a.elo})
    out = os.path.join(HERE, f"results_{a.tag}_sf{a.elo}.jsonl")
    results = []
    t0 = time.time()
    try:
        for k in range(a.pairs):
            op = a.offset + k
            for net_white in (True, False):
                r = play_game(model, device, sf, op, net_white, a.sf_time, a.max_plies, one_ply_mover)
                r["elo"] = a.elo
                results.append(r)
                with open(out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                s = r["score"]
                print(f"  [{len(results)}/{2*a.pairs}] SF{a.elo} {r['opening']:16s} net={'W' if net_white else 'B'} -> "
                      f"{'win' if s==1 else 'draw' if s==0.5 else 'loss'} ({r['reason']}, {r['plies']} plies) t={time.time()-t0:.0f}s", flush=True)
    finally:
        sf.quit()
    w = sum(r["score"] == 1 for r in results); d = sum(r["score"] == 0.5 for r in results); l = sum(r["score"] == 0 for r in results)
    print(f"SUMMARY {a.tag} SF{a.elo}: +{w} ={d} -{l} score={(w+0.5*d)/len(results)*100:.1f}% games={len(results)} elapsed={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

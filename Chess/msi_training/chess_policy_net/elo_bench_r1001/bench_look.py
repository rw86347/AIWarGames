#!/usr/bin/env python3
"""1.5 s/move PUCT (MCTS) lookahead match: round-608 best ChessTransformer (policy + WDL value) vs Stockfish UCI_LimitStrength.
Reuses openings / game loop from bench_1ply.py.
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/rwilson/chess_policy_net")
import numpy as np, torch, chess, chess.engine
import torch.nn.functional as F
from bench_1ply import OPENINGS, load_model, play_game
from board_encoding import board_to_raw, raw_batch_to_planes, legal_mask, idx_to_move

HERE = os.path.dirname(os.path.abspath(__file__))
C_PUCT = 1.5

class Node:
    __slots__ = ("P", "N", "W", "children", "moves", "expanded", "terminal")
    def __init__(self):
        self.P = None; self.N = None; self.W = None; self.children = None
        self.moves = None; self.expanded = False; self.terminal = None

@torch.no_grad()
def evaluate_batch(model, device, boards):
    ps, ms, fs = [], [], []
    for b in boards:
        p, m, fm = board_to_raw(b)
        ps.append(p); ms.append(m); fs.append(fm)
    planes = raw_batch_to_planes(np.stack(ps), np.stack(ms), np.array(fs, dtype=np.uint16))
    x = torch.from_numpy(planes).to(device)
    pol, wdl_logits, cp = model(x)
    pol = pol.float().cpu().numpy()
    wdl = F.softmax(wdl_logits.float(), dim=-1).cpu().numpy()
    out = []
    for i, b in enumerate(boards):
        mask = legal_mask(b)
        lg = pol[i].copy(); lg[~mask] = -1e9
        pr = np.exp(lg - lg.max()); pr[~mask] = 0.0; pr /= pr.sum()
        legal = list(b.legal_moves)
        pri = np.array([pr[_move_idx(mv, b)] for mv in legal], dtype=np.float64)
        if pri.sum() <= 0: pri = np.ones(len(legal))
        pri /= pri.sum()
        v = float(wdl[i][0] + 0.5 * wdl[i][1])  # expected score for side to move
        out.append((legal, pri, v))
    return out

from board_encoding import move_to_idx
def _move_idx(mv, b):
    return move_to_idx(mv, b.turn)

def terminal_value(board):
    # value for side to move; None if not terminal
    if board.is_checkmate():
        return 0.0
    if board.is_game_over(claim_draw=True):
        return 0.5
    return None

class Searcher:
    def __init__(self, model, device, budget, batch=8):
        self.model = model; self.device = device; self.budget = budget; self.batch = batch
        self.stats = []
    def __call__(self, model, board, device):
        return self.search(board)
    def search(self, root_board):
        t0 = time.time()
        root = Node()
        if terminal_value(root_board) is not None:
            raise RuntimeError("search called on terminal position")
        legal = list(root_board.legal_moves)
        if len(legal) == 1:
            self.stats.append((0, 0.0)); return legal[0]
        sims = 0
        evals = 0
        # expand root
        (lg, pri, v), = evaluate_batch(self.model, self.device, [root_board])
        self._expand(root, lg, pri)
        evals += 1
        while time.time() - t0 < self.budget:
            paths = []
            pending = []
            vloss = {}
            for _ in range(self.batch):
                if time.time() - t0 >= self.budget:
                    break
                board = root_board.copy(stack=True)
                node = root
                path = []  # (node, action_index)
                while node.expanded:
                    a = self._select(node, vloss)
                    path.append((node, a))
                    key = (id(node), a)
                    vloss[key] = vloss.get(key, 0) + 1
                    board.push(node.moves[a])
                    if node.children[a] is None:
                        node.children[a] = Node()
                    node = node.children[a]
                    if node.terminal is None and not node.expanded:
                        tv = terminal_value(board)
                        if tv is not None:
                            node.terminal = tv
                if node.terminal is not None:
                    self._backup(path, node.terminal, vloss)
                    sims += 1
                    continue
                if node.expanded:
                    continue
                # leaf to evaluate; mark as pending by virtual loss already applied
                pending.append((path, node, board))
            if pending:
                res = evaluate_batch(self.model, self.device, [p[2] for p in pending])
                evals += len(pending)
                for (path, node, board), (lg, pri, v) in zip(pending, res):
                    if not node.expanded:
                        self._expand(node, lg, pri)
                    self._backup(path, v, vloss)
                    sims += 1
        # choose most visited
        best = int(np.argmax(root.N + 1e-6 * (root.W / np.maximum(root.N, 1))))
        mv = root.moves[best]
        self.stats.append((sims, time.time() - t0, evals))
        return mv
    def _expand(self, node, legal, pri):
        node.moves = legal
        node.P = pri
        n = len(legal)
        node.N = np.zeros(n); node.W = np.zeros(n)
        node.children = [None] * n
        node.expanded = True
    def _select(self, node, vloss):
        N = node.N.copy(); W = node.W.copy()
        for (nid, a), c in vloss.items():
            if nid == id(node):
                N[a] += c
                W[a] -= c  # virtual loss: assume loss for the player at this node
        Q = np.where(N > 0, W / np.maximum(N, 1e-9), 0.5)
        U = C_PUCT * node.P * math.sqrt(N.sum() + 1) / (1 + N)
        return int(np.argmax(Q + U))
    def _backup(self, path, leaf_value, vloss):
        # leaf_value is expected score for the side to move at the leaf.
        v = leaf_value
        for node, a in reversed(path):
            v = 1.0 - v  # now from perspective of side to move at 'node' (parent)
            node.N[a] += 1
            node.W[a] += v
            key = (id(node), a)
            if key in vloss:
                vloss[key] -= 1
                if vloss[key] <= 0: del vloss[key]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elo", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--budget", type=float, default=1.5)
    ap.add_argument("--sf-time", type=float, default=0.05)
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "best_policy_r608.pt"))
    ap.add_argument("--tag", default="look")
    ap.add_argument("--speedtest", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    model, ckpt = load_model(a.ckpt, device)
    print(f"loaded round={ckpt.get('round')} step={ckpt.get('step')}", flush=True)
    searcher = Searcher(model, device, a.budget, a.batch)
    if a.speedtest:
        b = chess.Board()
        for m in "e4 e5 Nf3 Nc6 Bc4 Bc5".split(): b.push_san(m)
        for bs in (1, 8, 16):
            searcher.batch = bs; searcher.stats.clear()
            t = time.time(); mv = searcher.search(b)
            print("batch", bs, "move", mv, "stats", searcher.stats, "wall", round(time.time()-t, 2), flush=True)
        return
    sf = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": a.elo})
    out = os.path.join(HERE, f"results_{a.tag}_sf{a.elo}.jsonl")
    results = []; t0 = time.time()
    try:
        for k in range(a.pairs):
            op = a.offset + k
            for net_white in (True, False):
                n0 = len(searcher.stats)
                r = play_game(model, device, sf, op, net_white, a.sf_time, a.max_plies, searcher)
                st = searcher.stats[n0:]
                r["elo"] = a.elo
                r["avg_sims"] = sum(s[0] for s in st) / max(1, len(st))
                r["avg_time"] = sum(s[1] for s in st) / max(1, len(st))
                results.append(r)
                with open(out, "a") as f: f.write(json.dumps(r) + "\n")
                s = r["score"]
                print(f"  [{len(results)}/{2*a.pairs}] SF{a.elo} {r['opening']:16s} net={'W' if net_white else 'B'} -> "
                      f"{'win' if s==1 else 'draw' if s==0.5 else 'loss'} ({r['reason']}, {r['plies']} plies, avg sims {r['avg_sims']:.0f}, avg t {r['avg_time']:.2f}s) t={time.time()-t0:.0f}s", flush=True)
    finally:
        sf.quit()
    w = sum(r["score"] == 1 for r in results); d = sum(r["score"] == 0.5 for r in results); l = sum(r["score"] == 0 for r in results)
    print(f"SUMMARY {a.tag} SF{a.elo}: +{w} ={d} -{l} score={(w+0.5*d)/len(results)*100:.1f}% games={len(results)} elapsed={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

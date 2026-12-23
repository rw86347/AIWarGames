#!/usr/bin/env python3
"""
weights_bot.py — Pure-Python runtime loader for chess_wargames.c weights (chess_weights.json).

Loads any compatible 773 -> 64 (ReLU) -> 1 afterstate MLP JSON at runtime (no recompile needed)
and plays over shortMSG.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from chess_duel import WHITE, ChessBoard, ChessDuelSession, ShortMsgTransport


class AfterstateMLP:
    def __init__(self, weights_path: str) -> None:
        with open(weights_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.net_white = data["net_white"]
        self.net_black = data["net_black"]
        self.nin = int(data.get("architecture", {}).get("inputs", 773))
        self.nh = int(data.get("architecture", {}).get("hidden", 64))

    def _eval(self, net: dict, feats: list[float]) -> float:
        w1 = net["w1"]
        b1 = net["b1"]
        w2 = net["w2"]
        b2 = net["b2"][0]
        nin = self.nin
        nz = [i for i, v in enumerate(feats) if v != 0.0]
        out = b2
        for h in range(self.nh):
            base = h * nin
            s = b1[h]
            for i in nz:
                s += w1[base + i] * feats[i]
            if s > 0.0:
                out += w2[h] * s
        return out

    def choose_move(self, board: ChessBoard) -> str | None:
        moves = board.legal_moves()
        if not moves:
            return None
        mover = board.side
        net = self.net_white if mover == WHITE else self.net_black
        best_m = moves[0]
        best_v = -1e300
        for m in moves:
            u = board.make_move(m, record_history=False)
            feats = board.encode_afterstate_features(perspective_color=mover)
            v = self._eval(net, feats)
            board.unmake_move(m, u)
            if v > best_v:
                best_v = v
                best_m = m
        return best_m.to_uci()


def main() -> None:
    ap = argparse.ArgumentParser(description="Play trained chess_weights.json over shortMSG.")
    ap.add_argument("--weights", default=os.environ.get("CHESS_WEIGHTS_PATH"))
    ap.add_argument("--id-dir", default=None)
    ap.add_argument("--name", default="PyWeightsBot")
    ap.add_argument("--relay", default=None)
    ap.add_argument("--wait", type=float, default=None)
    ap.add_argument("--print-qr", action="store_true")
    ap.add_argument("--host", action="store_true")
    ap.add_argument("--guest", action="store_true")
    ap.add_argument("--color", default="white", choices=["white", "black", "random"])
    ap.add_argument("--peer-qr", default=None)
    ap.add_argument("--peer-md5", default=None)
    ap.add_argument("--game-id", default=None)
    ap.add_argument("--max-plies", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    transport = ShortMsgTransport(
        identity_dir=args.id_dir, name=args.name, relay=args.relay, poll_wait=args.wait
    )
    if args.print_qr:
        print(transport.qr_payload())
        return

    if not args.weights:
        ap.error("Specify --weights <chess_weights.json> or set CHESS_WEIGHTS_PATH")
    model = AfterstateMLP(args.weights)

    peer_md5 = args.peer_md5
    if args.peer_qr:
        peer_md5 = transport.add_contact_qr(args.peer_qr)

    session = ChessDuelSession(
        transport, model.choose_move, poll_wait=args.wait, max_plies=args.max_plies, verbose=not args.quiet
    )
    if args.host:
        if not peer_md5:
            ap.error("--host requires --peer-qr or --peer-md5")
        res = session.host_game(peer_md5, game_id=args.game_id, host_color=args.color)
    else:
        res = session.accept_game(peer_md5, game_id=args.game_id)

    print(f"RESULT {res.result} {res.reason} plies={res.plies_played} fen={res.final_fen}")


if __name__ == "__main__":
    main()

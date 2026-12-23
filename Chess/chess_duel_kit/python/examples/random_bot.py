#!/usr/bin/env python3
"""
random_bot.py — Minimal starter template for plugging any Python AI into Chess Duel.

Replace choose_move(board) with your own AI!
"""
from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from chess_duel import ChessBoard, ChessDuelSession, ShortMsgTransport


def choose_move(board: ChessBoard) -> str | None:
    """Plug your AI in here! Return a legal UCI string (e.g. 'e2e4') or None to resign."""
    moves = board.legal_uci_moves()
    return random.choice(moves) if moves else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Starter random chess bot over shortMSG.")
    ap.add_argument("--id-dir", default=None)
    ap.add_argument("--name", default="PyRandomBot")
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
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    transport = ShortMsgTransport(
        identity_dir=args.id_dir, name=args.name, relay=args.relay, poll_wait=args.wait
    )
    if args.print_qr:
        print(transport.qr_payload())
        return

    peer_md5 = args.peer_md5
    if args.peer_qr:
        peer_md5 = transport.add_contact_qr(args.peer_qr)

    session = ChessDuelSession(
        transport, choose_move, poll_wait=args.wait, max_plies=args.max_plies, verbose=not args.quiet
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

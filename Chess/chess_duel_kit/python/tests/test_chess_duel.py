#!/usr/bin/env python3
"""
test_chess_duel.py — Unit & integration tests for Python chess_duel library.
"""
from __future__ import annotations

import os
import random
import sys
import tempfile
import threading
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, ROOT)

from chess_duel import (
    START_FEN,
    ChessBoard,
    ChessDuelSession,
    GameStatus,
    MockShortMsgHub,
    MockShortMsgTransport,
    ShortMsgTransport,
    decode_message,
    encode_message,
)
from mock_relay import start_mock_relay


class TestChessRules(unittest.TestCase):
    def test_perft_startpos(self) -> None:
        b = ChessBoard()
        expected = {1: 20, 2: 400, 3: 8902, 4: 197281}
        for d, exp in expected.items():
            self.assertEqual(b.perft(d), exp, f"perft(startpos, {d})")

    def test_perft_kiwipete(self) -> None:
        b = ChessBoard("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        expected = {1: 48, 2: 2039, 3: 97862}
        for d, exp in expected.items():
            self.assertEqual(b.perft(d), exp, f"perft(kiwipete, {d})")

    def test_fen_and_edge_cases(self) -> None:
        b = ChessBoard()
        self.assertEqual(b.to_fen(), START_FEN)

        # Fool's mate
        for u in ("f2f3", "e7e5", "g2g4", "d8h4"):
            b.apply_uci(u)
        self.assertEqual(b.status(), GameStatus.CHECKMATE)
        self.assertEqual(b.result(), "0-1")

        # Illegal move rejected
        b = ChessBoard()
        with self.assertRaises(ValueError):
            b.apply_uci("e2e5")
        with self.assertRaises(ValueError):
            b.apply_uci("e7e5")

        # Castling
        b = ChessBoard("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
        b.apply_uci("e1g1")
        b.apply_uci("e8c8")
        self.assertIn("2kr3r/", b.to_fen())
        self.assertIn("/R4RK1", b.to_fen())

        # En passant
        b = ChessBoard("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
        b.apply_uci("e5d6")
        self.assertNotIn("3pP3", b.to_fen())

        # Promotion
        b = ChessBoard("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        b.apply_uci("a7a8q")
        self.assertTrue(b.to_fen().startswith("Q3k3/"))

        # Stalemate
        b = ChessBoard("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertEqual(b.status(), GameStatus.STALEMATE)
        self.assertEqual(b.result(), "1/2-1/2")

        # Insufficient material
        b = ChessBoard("4k3/8/8/2b5/8/2B5/8/4K3 w - - 0 1")
        self.assertEqual(b.status(), GameStatus.INSUFFICIENT_MATERIAL)

        # Threefold repetition
        b = ChessBoard()
        for u in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"):
            b.apply_uci(u)
        self.assertEqual(b.status(), GameStatus.THREEFOLD)

        # 50-move rule
        b = ChessBoard("4k3/8/8/8/8/8/4R3/4K3 w - - 100 60")
        self.assertEqual(b.status(), GameStatus.FIFTY_MOVE)


class TestProtocolAndMatches(unittest.TestCase):
    def test_non_chess_messages_ignored(self) -> None:
        self.assertIsNone(decode_message("hey want to play?"))
        self.assertIsNone(decode_message('{"proto":"other/1","game_id":"1","type":"move"}'))
        enc = encode_message("move", "g1", ply=1, uci="e2e4", fen=START_FEN)
        dec = decode_message(enc)
        self.assertIsNotNone(dec)
        self.assertEqual(dec["type"], "move")
        self.assertEqual(dec["uci"], "e2e4")

    def test_mock_hub_match_and_illegal_rejection(self) -> None:
        hub = MockShortMsgHub()
        t1 = MockShortMsgTransport(hub, "Alice")
        t2 = MockShortMsgTransport(hub, "Bob")

        # Inject a non-chess chat message before match starts to verify it is ignored
        t1.send_text(t2.md5, "unrelated chat message")

        rng1 = random.Random(101)
        rng2 = random.Random(202)
        results = {}

        def run_guest():
            s2 = ChessDuelSession(t2, lambda b: rng2.choice(b.legal_uci_moves()), max_plies=40)
            results["guest"] = s2.accept_game(t1.md5)

        th = threading.Thread(target=run_guest)
        th.start()

        s1 = ChessDuelSession(t1, lambda b: rng1.choice(b.legal_uci_moves()), max_plies=40)
        results["host"] = s1.host_game(t2.md5, game_id="mock-001", host_color="white")
        th.join(timeout=10)

        self.assertEqual(results["host"].final_fen, results["guest"].final_fen)
        self.assertEqual(results["host"].plies_played, results["guest"].plies_played)
        self.assertGreater(results["host"].plies_played, 0)

        # Illegal move detection: host sends an illegal move -> guest declares illegal_move 0-1
        hub2 = MockShortMsgHub()
        a = MockShortMsgTransport(hub2, "BadWhite")
        b = MockShortMsgTransport(hub2, "GoodBlack")
        res2 = {}

        def bad_white_move(_board: ChessBoard) -> str:
            return "e2e5"  # illegal!

        def run_b():
            sb = ChessDuelSession(b, lambda bd: bd.legal_uci_moves()[0])
            res2["b"] = sb.accept_game(a.md5)

        tb = threading.Thread(target=run_b)
        tb.start()
        sa = ChessDuelSession(a, bad_white_move)
        res2["a"] = sa.host_game(b.md5, game_id="bad-001", host_color="white")
        tb.join(timeout=5)
        self.assertEqual(res2["a"].result, "0-1")
        self.assertEqual(res2["a"].reason, "illegal_move")
        self.assertEqual(res2["b"].result, "0-1")
        self.assertEqual(res2["b"].reason, "illegal_move")

    def test_real_encrypted_http_mock_relay_match(self) -> None:
        server, relay_url, _ = start_mock_relay("127.0.0.1", 0, quiet=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                t1 = ShortMsgTransport(os.path.join(tmp, "alice"), "Alice", relay=relay_url, poll_wait=2.0)
                t2 = ShortMsgTransport(os.path.join(tmp, "bob"), "Bob", relay=relay_url, poll_wait=2.0)
                t1.add_contact_qr(t2.qr_payload())
                t2.add_contact_qr(t1.qr_payload())

                # Play Fool's Mate through the encrypted HTTP shortMessage relay!
                w_moves = iter(["f2f3", "g2g4"])
                b_moves = iter(["e7e5", "d8h4"])
                out = {}

                def run_bob():
                    sb = ChessDuelSession(t2, lambda _b: next(b_moves), poll_wait=2.0)
                    out["bob"] = sb.accept_game(t1.md5)

                th = threading.Thread(target=run_bob)
                th.start()

                sa = ChessDuelSession(t1, lambda _b: next(w_moves), poll_wait=2.0)
                out["alice"] = sa.host_game(t2.md5, game_id="http-mate-1", host_color="white")
                th.join(timeout=15)

                self.assertEqual(out["alice"].result, "0-1")
                self.assertEqual(out["alice"].reason, "checkmate")
                self.assertEqual(out["bob"].result, "0-1")
                self.assertEqual(out["bob"].reason, "checkmate")
                self.assertEqual(out["alice"].final_fen, out["bob"].final_fen)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

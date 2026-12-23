#!/usr/bin/env python3
"""
test_cross_lang.py — End-to-end C vs Python match over mock_relay.py using real
RSA-4096 + AES-256-GCM shortMessage encryption and chessduel/1 protocol!
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, ROOT)

from chess_duel import ChessDuelSession, ShortMsgTransport
from mock_relay import start_mock_relay


def main() -> None:
    c_bot = os.path.join(ROOT, "c", "example_random_bot")
    if not os.path.exists(c_bot):
        raise SystemExit(f"Build C binaries first (missing {c_bot})")

    server, relay_url, _ = start_mock_relay("127.0.0.1", 0, quiet=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            c_dir = os.path.join(tmp, "c_id")
            py_dir = os.path.join(tmp, "py_id")

            # 1. Generate real RSA-4096 identities for C bot and Python bot & exchange Contact QRs
            c_qr = subprocess.check_output(
                [c_bot, "--id-dir", c_dir, "--name", "C_RandomBot", "--relay", relay_url, "--print-qr"],
                text=True,
            ).strip()
            py_transport = ShortMsgTransport(py_dir, "Py_RandomBot", relay=relay_url, poll_wait=2.0)
            c_md5 = py_transport.add_contact_qr(c_qr)
            py_qr = py_transport.qr_payload()

            # 2. Run C bot as Host (White) vs Python bot as Guest (Black) for up to 30 plies
            py_out = {}
            rng = random.Random(42)

            def run_py_guest():
                sess = ChessDuelSession(
                    py_transport,
                    lambda b: rng.choice(b.legal_uci_moves()),
                    poll_wait=2.0,
                    max_plies=30,
                    verbose=False,
                )
                py_out["res"] = sess.accept_game(c_md5, game_id="c-vs-py-001")

            th = threading.Thread(target=run_py_guest)
            th.start()

            c_proc = subprocess.run(
                [
                    c_bot,
                    "--id-dir", c_dir,
                    "--name", "C_RandomBot",
                    "--relay", relay_url,
                    "--wait", "2",
                    "--host",
                    "--color", "white",
                    "--peer-qr", py_qr,
                    "--game-id", "c-vs-py-001",
                    "--max-plies", "30",
                    "--seed", "77",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            th.join(timeout=30)

            assert c_proc.returncode == 0, f"C bot failed: {c_proc.stderr} {c_proc.stdout}"
            assert "res" in py_out, "Python guest did not finish"

            # Parse C bot RESULT line
            c_line = [ln for ln in c_proc.stdout.splitlines() if ln.startswith("RESULT ")][-1]
            c_fen = c_line.split("fen=", 1)[1].strip()
            py_res = py_out["res"]

            assert c_fen == py_res.final_fen, f"FEN mismatch! C={c_fen} vs Py={py_res.final_fen}"
            print(
                f"CROSS-LANG C vs PYTHON MATCH PASSED! "
                f"plies={py_res.plies_played} result={py_res.result} ({py_res.reason}) "
                f"fen={py_res.final_fen}"
            )
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

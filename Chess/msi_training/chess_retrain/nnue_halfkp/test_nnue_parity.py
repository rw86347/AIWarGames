#!/usr/bin/env python3
"""
Exact numerical parity test: PyTorch HalfKPNNUE vs C/NEON nnue_eval.h
Tests BOTH full refresh AND incremental O(1) cd_nnue_update_move across:
  - Quiet moves
  - Captures
  - En passant
  - Kingside & queenside castling
  - King moves
  - Pawn promotions
"""
import os
import subprocess
import tempfile
import chess
import numpy as np
import torch
from train_nnue import HalfKPNNUE, export_nnue_bin, board_squares_to_halfkp, EVAL_SCALE

C_HARNESS = r"""
#include <stdio.h>
#include <math.h>
#include "chess_rules.h"
#include "nnue_eval.h"

int main(int argc, char **argv) {
    CDNNUENet net;
    if (cd_nnue_load(argv[1], &net) != 0) {
        fprintf(stderr, "Failed to load %s\n", argv[1]);
        return 1;
    }
    ChessBoard b;
    chess_board_from_fen(&b, argv[2]);
    CDNNUEAcc acc_inc, acc_ref;
    cd_nnue_refresh(&net, &b, &acc_inc);

    printf("EVAL %.6f %.6f\n", cd_nnue_eval(&net, &acc_inc, b.side), cd_nnue_eval(&net, &acc_inc, b.side));
    for (int i = 3; i < argc; i++) {
        ChessBoard prev = b;
        ChessMove m;
        if (chess_parse_uci(&b, argv[i], &m) != 0) {
            fprintf(stderr, "Illegal UCI move %s\n", argv[i]);
            return 2;
        }
        ChessUndo u;
        chess_make_move(&b, &m, &u);
        cd_nnue_update_move(&net, &prev, &m, &b, &acc_inc);
        cd_nnue_refresh(&net, &b, &acc_ref);
        float e_inc = cd_nnue_eval(&net, &acc_inc, b.side);
        float e_ref = cd_nnue_eval(&net, &acc_ref, b.side);
        printf("EVAL %.6f %.6f\n", e_inc, e_ref);
    }
    cd_nnue_free(&net);
    return 0;
}
"""

def py_eval(model: HalfKPNNUE, board: chess.Board) -> float:
    sq_codes = np.zeros(64, dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        sq_codes[sq] = piece.piece_type if piece.color == chess.WHITE else (piece.piece_type + 6)
    w_f, b_f = board_squares_to_halfkp(sq_codes)
    if board.turn == chess.WHITE:
        sf, nf = w_f, b_f
    else:
        sf, nf = b_f, w_f
    with torch.no_grad():
        val = model(
            torch.from_numpy(sf.astype(np.int64)).unsqueeze(0),
            torch.from_numpy(nf.astype(np.int64)).unsqueeze(0),
        ).item() * EVAL_SCALE
    return float(val)


def main():
    torch.manual_seed(42)
    model = HalfKPNNUE()
    model.eval()

    # Rich test scenarios:
    # 1. Start pos -> quiet, capture, kingside castling, en passant, king move
    # 2. Promotion + queenside castling scenario
    scenarios = [
        (
            chess.STARTING_FEN,
            ["e2e4", "d7d5", "e4e5", "f7f5", "e5f6", "g8f6", "g1f3", "e7e6", "f1e2", "f8e7", "e1g1", "e8g8", "g1h1"],
            "quiet + ep + capture + kingside castling + king move",
        ),
        (
            "r3k2r/ppp2pP1/2n1pnp1/3pN3/1p2P3/2N2Q2/PPPBBPPP/R3K2R w KQkq - 0 1",
            ["e1c1", "e8c8", "g7h8q", "c8b8"],
            "capture-promotion + queenside castling (both sides) + king move",
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        bin_path = os.path.join(td, "test_nnue.bin")
        export_nnue_bin(model, bin_path)

        c_path = os.path.join(td, "harness.c")
        exe_path = os.path.join(td, "harness")
        with open(c_path, "w") as f:
            f.write(C_HARNESS)

        kit_c = "/Users/rwilson/Desktop/TTT/Chess/chess_duel_kit/c"
        nnue_dir = os.path.dirname(os.path.abspath(__file__))
        subprocess.check_call([
            "clang", "-std=c11", "-O3", "-Wall", "-Wextra",
            "-target", "arm64-apple-macos13.0",
            f"-I{kit_c}", f"-I{nnue_dir}",
            c_path, f"{kit_c}/chess_rules.c", "-lm", "-o", exe_path,
        ])

        max_err_py = 0.0
        max_err_inc = 0.0
        total_checks = 0
        for fen, moves, label in scenarios:
            out = subprocess.check_output([exe_path, bin_path, fen] + moves, text=True)
            c_vals = []
            for line in out.strip().splitlines():
                if line.startswith("EVAL "):
                    parts = line.split()
                    c_vals.append((float(parts[1]), float(parts[2])))

            board = chess.Board(fen)
            py_vals = [py_eval(model, board)]
            for u in moves:
                board.push_uci(u)
                py_vals.append(py_eval(model, board))

            assert len(c_vals) == len(py_vals)
            for (e_inc, e_ref), e_py in zip(c_vals, py_vals):
                err_py = abs(e_inc - e_py)
                err_inc = abs(e_inc - e_ref)
                max_err_py = max(max_err_py, err_py)
                max_err_inc = max(max_err_inc, err_inc)
                total_checks += 1
            print(f"  PASS [{label}]: {len(py_vals)} positions checked | max_err_vs_py={max_err_py:.6f}cp | max_err_inc_vs_ref={max_err_inc:.6f}cp")

        assert max_err_py < 1e-2, f"PyTorch vs C/NEON mismatch: {max_err_py}"
        assert max_err_inc < 1e-3, f"Incremental vs Refresh mismatch: {max_err_inc}"
        print(f"ALL PARITY TESTS PASSED ({total_checks} positions, max_py_err={max_err_py:.6f}cp, max_inc_err={max_err_inc:.6f}cp)")


if __name__ == "__main__":
    main()

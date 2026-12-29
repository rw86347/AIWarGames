#!/usr/bin/env python3
"""Architecture-independent chess board & move encoding (canonical side-to-move perspective).

Move index space: 4168 exact canonical logits
  - 0..4095: from_sq * 64 + to_sq (all normal moves + Queen promotions)
  - 4096..4167: underpromotions (N=0, B=1, R=2) from rank 6 to rank 7:
      4096 + promo_type * 24 + from_file * 3 + (to_file - from_file + 1)
"""
import numpy as np
import chess

POLICY_DIM = 4168
IN_PLANES = 20

PIECE_TO_CODE = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}

UNDERPROMO_TO_IDX = {
    chess.KNIGHT: 0,
    chess.BISHOP: 1,
    chess.ROOK: 2,
}
IDX_TO_UNDERPROMO = [chess.KNIGHT, chess.BISHOP, chess.ROOK]


def flip_sq(sq: int) -> int:
    """Vertical flip (rank 0 <-> rank 7, file unchanged)."""
    return sq ^ 56


def move_to_idx(move: chess.Move, turn: bool) -> int:
    f = move.from_square if turn == chess.WHITE else flip_sq(move.from_square)
    t = move.to_square if turn == chess.WHITE else flip_sq(move.to_square)
    if move.promotion is not None and move.promotion != chess.QUEEN:
        p = UNDERPROMO_TO_IDX[move.promotion]
        ff = f & 7
        tf = t & 7
        df = tf - ff  # -1, 0, +1
        return 4096 + p * 24 + ff * 3 + (df + 1)
    return f * 64 + t


def idx_to_move(idx: int, turn: bool, board: chess.Board = None) -> chess.Move:
    if idx >= 4096:
        rem = idx - 4096
        p = rem // 24
        rem %= 24
        ff = rem // 3
        df = (rem % 3) - 1
        f = 48 + ff  # rank 6
        t = 56 + ff + df  # rank 7
        promo = IDX_TO_UNDERPROMO[p]
    else:
        f = idx // 64
        t = idx % 64
        promo = None
    rf = f if turn == chess.WHITE else flip_sq(f)
    rt = t if turn == chess.WHITE else flip_sq(t)
    if promo is None and board is not None:
        piece = board.piece_at(rf)
        if piece is not None and piece.piece_type == chess.PAWN and (t >= 56):
            promo = chess.QUEEN
    return chess.Move(rf, rt, promotion=promo)


def board_to_raw(board: chess.Board):
    """Extract architecture-independent compact state in canonical side-to-move perspective."""
    turn = board.turn
    pieces = np.zeros(64, dtype=np.int8)
    for sq, piece in board.piece_map().items():
        csq = sq if turn == chess.WHITE else flip_sq(sq)
        code = PIECE_TO_CODE[piece.piece_type]
        pieces[csq] = code if piece.color == turn else -code

    us_oo = int(board.has_kingside_castling_rights(turn))
    us_ooo = int(board.has_queenside_castling_rights(turn))
    them_oo = int(board.has_kingside_castling_rights(not turn))
    them_ooo = int(board.has_queenside_castling_rights(not turn))
    if board.ep_square is not None:
        ep_val = (board.ep_square & 7) + 1  # 1..8
    else:
        ep_val = 0
    hm = min(int(board.halfmove_clock), 255)
    meta = np.array([us_oo, us_ooo, them_oo, them_ooo, ep_val, hm], dtype=np.uint8)
    fm = min(int(board.fullmove_number), 65535)
    return pieces, meta, fm


def raw_batch_to_planes(pieces: np.ndarray, meta: np.ndarray, fullmove: np.ndarray) -> np.ndarray:
    """Vectorized conversion of raw shard arrays -> float32 (N, 20, 8, 8) tensor.
    Planes:
      0..5:   our P, N, B, R, Q, K
      6..11:  their P, N, B, R, Q, K
      12..15: castling rights (us_oo, us_ooo, them_oo, them_ooo)
      16:     en-passant target square (rank 5 in canonical coords)
      17:     halfmove clock / 100.0
      18:     min(fullmove, 100) / 100.0
      19:     constant 1.0 (board boundary / bias plane)
    """
    N = pieces.shape[0]
    p2d = pieces.reshape(N, 8, 8)
    planes = np.zeros((N, IN_PLANES, 8, 8), dtype=np.float32)
    for k in range(1, 7):
        planes[:, k - 1] = (p2d == k)
        planes[:, 5 + k] = (p2d == -k)
    for c in range(4):
        planes[:, 12 + c] = meta[:, c].astype(np.float32)[:, None, None]
    ep = meta[:, 4]
    has_ep = ep > 0
    if np.any(has_ep):
        idx = np.nonzero(has_ep)[0]
        planes[idx, 16, 5, ep[idx] - 1] = 1.0
    planes[:, 17] = (meta[:, 5].astype(np.float32) / 100.0)[:, None, None]
    planes[:, 18] = (np.minimum(fullmove.astype(np.float32), 100.0) / 100.0)[:, None, None]
    planes[:, 19] = 1.0
    return planes


def legal_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros(POLICY_DIM, dtype=np.bool_)
    turn = board.turn
    for mv in board.legal_moves:
        mask[move_to_idx(mv, turn)] = True
    return mask


if __name__ == "__main__":
    # Self-test round-trip on standard + promotion positions (White & Black)
    fens = [
        chess.STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 40",
        "4k3/1P6/8/8/8/8/6p1/4K3 b - - 0 40",
    ]
    for fen in fens:
        b = chess.Board(fen)
        seen = set()
        for mv in b.legal_moves:
            idx = move_to_idx(mv, b.turn)
            assert 0 <= idx < POLICY_DIM, f"out of range {idx}"
            assert idx not in seen, f"collision {mv} -> {idx}"
            seen.add(idx)
            rt = idx_to_move(idx, b.turn, b)
            assert rt == mv, f"round-trip failed: {mv} -> {idx} -> {rt}"
        p, m, fm = board_to_raw(b)
        pl = raw_batch_to_planes(p[None], m[None], np.array([fm], dtype=np.uint16))
        assert pl.shape == (1, IN_PLANES, 8, 8)
    print("board_encoding self-test PASSED!")


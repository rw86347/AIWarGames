"""
rules.py — Self-contained FIDE chess rules engine (Python 3 stdlib only).

Exact parity with c/chess_rules.c:
  sq = rank * 8 + file (a1=0, h1=7, a8=56, h8=63)
  pieces: 0=empty, 1..6=WP..WK, 7..12=BP..BK
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

EMPTY = 0
WP, WN, WB, WR, WQ, WK = 1, 2, 3, 4, 5, 6
BP, BN, BB, BR, BQ, BK = 7, 8, 9, 10, 11, 12

WHITE = 0
BLACK = 1

CASTLE_WK = 1
CASTLE_WQ = 2
CASTLE_BK = 4
CASTLE_BQ = 8

FLAG_NONE = 0
FLAG_EP = 1
FLAG_CASTLE_K = 2
FLAG_CASTLE_Q = 4
FLAG_DBL_PAWN = 8

_CHAR_TO_PIECE = {
    "P": WP, "N": WN, "B": WB, "R": WR, "Q": WQ, "K": WK,
    "p": BP, "n": BN, "b": BB, "r": BR, "q": BQ, "k": BK,
}
_PIECE_TO_CHAR = ".PNBRQKpnbrqk"
_KNIGHT_DELTAS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class GameStatus(str, Enum):
    ONGOING = "ongoing"
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    FIFTY_MOVE = "fifty_move"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    THREEFOLD = "threefold"


@dataclass(frozen=True)
class ChessMove:
    from_sq: int
    to_sq: int
    promo: int = 0
    flags: int = 0

    def to_uci(self) -> str:
        s = (
            chr(ord("a") + (self.from_sq & 7))
            + chr(ord("1") + (self.from_sq >> 3))
            + chr(ord("a") + (self.to_sq & 7))
            + chr(ord("1") + (self.to_sq >> 3))
        )
        if self.promo:
            pt = self.promo if self.promo <= WK else self.promo - 6
            s += {5: "q", 4: "r", 3: "b", 2: "n"}[pt]
        return s


class ChessBoard:
    """Mutable FIDE chess board with full move generation, FEN/UCI, and draw rules."""

    __slots__ = ("sq", "side", "castle", "ep", "halfmove", "fullmove", "ply", "_history")

    def __init__(self, fen: str = START_FEN) -> None:
        self.sq: list[int] = [0] * 64
        self.side: int = WHITE
        self.castle: int = 0
        self.ep: int = -1
        self.halfmove: int = 0
        self.fullmove: int = 1
        self.ply: int = 0
        self._history: list[tuple] = []
        self.load_fen(fen)

    def copy(self) -> ChessBoard:
        b = ChessBoard.__new__(ChessBoard)
        b.sq = self.sq[:]
        b.side = self.side
        b.castle = self.castle
        b.ep = self.ep
        b.halfmove = self.halfmove
        b.fullmove = self.fullmove
        b.ply = self.ply
        b._history = self._history[:]
        return b

    def position_key(self) -> tuple:
        return (tuple(self.sq), self.side, self.castle, self.ep)

    def load_fen(self, fen: str) -> None:
        parts = fen.strip().split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN: {fen!r}")
        rows = parts[0].split("/")
        if len(rows) != 8:
            raise ValueError(f"Invalid FEN board: {fen!r}")

        sq = [0] * 64
        for idx, row in enumerate(rows):
            r = 7 - idx
            c = 0
            for ch in row:
                if "1" <= ch <= "8":
                    c += int(ch)
                elif ch in _CHAR_TO_PIECE:
                    if c >= 8:
                        raise ValueError(f"FEN row overflow: {row!r}")
                    sq[(r << 3) | c] = _CHAR_TO_PIECE[ch]
                    c += 1
                else:
                    raise ValueError(f"Unknown FEN piece {ch!r}")
            if c != 8:
                raise ValueError(f"FEN row length != 8: {row!r}")

        if parts[1] == "w":
            side = WHITE
        elif parts[1] == "b":
            side = BLACK
        else:
            raise ValueError(f"Invalid FEN side: {parts[1]!r}")

        castle = 0
        if parts[2] != "-":
            for ch in parts[2]:
                if ch == "K":
                    castle |= CASTLE_WK
                elif ch == "Q":
                    castle |= CASTLE_WQ
                elif ch == "k":
                    castle |= CASTLE_BK
                elif ch == "q":
                    castle |= CASTLE_BQ
                else:
                    raise ValueError(f"Invalid FEN castling: {parts[2]!r}")

        if parts[3] == "-":
            ep = -1
        else:
            if len(parts[3]) != 2 or not ("a" <= parts[3][0] <= "h" and "1" <= parts[3][1] <= "8"):
                raise ValueError(f"Invalid FEN ep square: {parts[3]!r}")
            ep = ((ord(parts[3][1]) - ord("1")) << 3) | (ord(parts[3][0]) - ord("a"))

        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = max(1, int(parts[5])) if len(parts) > 5 else 1

        self.sq = sq
        self.side = side
        self.castle = castle
        self.ep = ep
        self.halfmove = halfmove
        self.fullmove = fullmove
        self.ply = 0
        self._history = [self.position_key()]

    def to_fen(self) -> str:
        ranks = []
        sq = self.sq
        for r in range(7, -1, -1):
            out = []
            empty = 0
            base = r << 3
            for c in range(8):
                pc = sq[base | c]
                if pc == 0:
                    empty += 1
                else:
                    if empty:
                        out.append(str(empty))
                        empty = 0
                    out.append(_PIECE_TO_CHAR[pc])
            if empty:
                out.append(str(empty))
            ranks.append("".join(out))

        castle_str = ""
        if self.castle & CASTLE_WK:
            castle_str += "K"
        if self.castle & CASTLE_WQ:
            castle_str += "Q"
        if self.castle & CASTLE_BK:
            castle_str += "k"
        if self.castle & CASTLE_BQ:
            castle_str += "q"
        if not castle_str:
            castle_str = "-"

        if self.ep < 0:
            ep_str = "-"
        else:
            ep_str = chr(ord("a") + (self.ep & 7)) + chr(ord("1") + (self.ep >> 3))

        return f"{'/'.join(ranks)} {'w' if self.side == WHITE else 'b'} {castle_str} {ep_str} {self.halfmove} {self.fullmove}"

    def is_square_attacked(self, target: int, by_color: int) -> bool:
        sq = self.sq
        r = target >> 3
        c = target & 7

        # Pawns
        pr = r - 1 if by_color == WHITE else r + 1
        pawn = WP if by_color == WHITE else BP
        if 0 <= pr < 8:
            if c > 0 and sq[(pr << 3) | (c - 1)] == pawn:
                return True
            if c < 7 and sq[(pr << 3) | (c + 1)] == pawn:
                return True

        # Knights
        knight = WN if by_color == WHITE else BN
        for dr, dc in _KNIGHT_DELTAS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < 8 and 0 <= cc < 8 and sq[(rr << 3) | cc] == knight:
                return True

        # King
        king = WK if by_color == WHITE else BK
        for dr in (-1, 0, 1):
            rr = r + dr
            if not (0 <= rr < 8):
                continue
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                cc = c + dc
                if 0 <= cc < 8 and sq[(rr << 3) | cc] == king:
                    return True

        # Diagonals (Bishop / Queen)
        bishop = WB if by_color == WHITE else BB
        queen = WQ if by_color == WHITE else BQ
        for dr, dc in _BISHOP_DIRS:
            rr, cc = r + dr, c + dc
            while 0 <= rr < 8 and 0 <= cc < 8:
                pc = sq[(rr << 3) | cc]
                if pc:
                    if pc == bishop or pc == queen:
                        return True
                    break
                rr += dr
                cc += dc

        # Orthogonals (Rook / Queen)
        rook = WR if by_color == WHITE else BR
        for dr, dc in _ROOK_DIRS:
            rr, cc = r + dr, c + dc
            while 0 <= rr < 8 and 0 <= cc < 8:
                pc = sq[(rr << 3) | cc]
                if pc:
                    if pc == rook or pc == queen:
                        return True
                    break
                rr += dr
                cc += dc

        return False

    def in_check(self, color: int | None = None) -> bool:
        if color is None:
            color = self.side
        king = WK if color == WHITE else BK
        try:
            ksq = self.sq.index(king)
        except ValueError:
            return False
        return self.is_square_attacked(ksq, color ^ 1)

    def _gen_pseudo(self) -> list[ChessMove]:
        moves: list[ChessMove] = []
        sq = self.sq
        side = self.side
        opp = side ^ 1

        for s in range(64):
            pc = sq[s]
            if not pc:
                continue
            pc_color = WHITE if pc <= WK else BLACK
            if pc_color != side:
                continue
            pt = pc if pc <= WK else pc - 6
            r = s >> 3
            c = s & 7

            if pt == 1:  # Pawn
                d = 1 if side == WHITE else -1
                start_r = 1 if side == WHITE else 6
                promo_r = 7 if side == WHITE else 0
                base = 0 if side == WHITE else 6
                r1 = r + d
                if 0 <= r1 < 8:
                    t1 = (r1 << 3) | c
                    if sq[t1] == 0:
                        if r1 == promo_r:
                            moves.append(ChessMove(s, t1, WQ + base))
                            moves.append(ChessMove(s, t1, WR + base))
                            moves.append(ChessMove(s, t1, WB + base))
                            moves.append(ChessMove(s, t1, WN + base))
                        else:
                            moves.append(ChessMove(s, t1))
                            if r == start_r:
                                t2 = ((r + 2 * d) << 3) | c
                                if sq[t2] == 0:
                                    moves.append(ChessMove(s, t2, 0, FLAG_DBL_PAWN))
                    for dc in (-1, 1):
                        cc = c + dc
                        if 0 <= cc < 8:
                            tsq = (r1 << 3) | cc
                            tpc = sq[tsq]
                            if tpc and ((WHITE if tpc <= WK else BLACK) == opp):
                                if r1 == promo_r:
                                    moves.append(ChessMove(s, tsq, WQ + base))
                                    moves.append(ChessMove(s, tsq, WR + base))
                                    moves.append(ChessMove(s, tsq, WB + base))
                                    moves.append(ChessMove(s, tsq, WN + base))
                                else:
                                    moves.append(ChessMove(s, tsq))
                            elif tsq == self.ep:
                                moves.append(ChessMove(s, tsq, 0, FLAG_EP))

            elif pt == 2:  # Knight
                for dr, dc in _KNIGHT_DELTAS:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < 8 and 0 <= cc < 8:
                        tsq = (rr << 3) | cc
                        tpc = sq[tsq]
                        if not tpc or ((WHITE if tpc <= WK else BLACK) == opp):
                            moves.append(ChessMove(s, tsq))

            elif pt in (3, 4, 5):  # Bishop, Rook, Queen
                dirs = _BISHOP_DIRS if pt == 3 else (_ROOK_DIRS if pt == 4 else _BISHOP_DIRS + _ROOK_DIRS)
                for dr, dc in dirs:
                    rr, cc = r + dr, c + dc
                    while 0 <= rr < 8 and 0 <= cc < 8:
                        tsq = (rr << 3) | cc
                        tpc = sq[tsq]
                        if not tpc:
                            moves.append(ChessMove(s, tsq))
                        else:
                            if (WHITE if tpc <= WK else BLACK) == opp:
                                moves.append(ChessMove(s, tsq))
                            break
                        rr += dr
                        cc += dc

            elif pt == 6:  # King
                for dr in (-1, 0, 1):
                    rr = r + dr
                    if not (0 <= rr < 8):
                        continue
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        cc = c + dc
                        if 0 <= cc < 8:
                            tsq = (rr << 3) | cc
                            tpc = sq[tsq]
                            if not tpc or ((WHITE if tpc <= WK else BLACK) == opp):
                                moves.append(ChessMove(s, tsq))

                if side == WHITE and s == 4:
                    if (
                        (self.castle & CASTLE_WK)
                        and sq[5] == 0 and sq[6] == 0 and sq[7] == WR
                        and not self.is_square_attacked(4, BLACK)
                        and not self.is_square_attacked(5, BLACK)
                        and not self.is_square_attacked(6, BLACK)
                    ):
                        moves.append(ChessMove(4, 6, 0, FLAG_CASTLE_K))
                    if (
                        (self.castle & CASTLE_WQ)
                        and sq[3] == 0 and sq[2] == 0 and sq[1] == 0 and sq[0] == WR
                        and not self.is_square_attacked(4, BLACK)
                        and not self.is_square_attacked(3, BLACK)
                        and not self.is_square_attacked(2, BLACK)
                    ):
                        moves.append(ChessMove(4, 2, 0, FLAG_CASTLE_Q))
                elif side == BLACK and s == 60:
                    if (
                        (self.castle & CASTLE_BK)
                        and sq[61] == 0 and sq[62] == 0 and sq[63] == BR
                        and not self.is_square_attacked(60, WHITE)
                        and not self.is_square_attacked(61, WHITE)
                        and not self.is_square_attacked(62, WHITE)
                    ):
                        moves.append(ChessMove(60, 62, 0, FLAG_CASTLE_K))
                    if (
                        (self.castle & CASTLE_BQ)
                        and sq[59] == 0 and sq[58] == 0 and sq[57] == 0 and sq[56] == BR
                        and not self.is_square_attacked(60, WHITE)
                        and not self.is_square_attacked(59, WHITE)
                        and not self.is_square_attacked(58, WHITE)
                    ):
                        moves.append(ChessMove(60, 58, 0, FLAG_CASTLE_Q))

        return moves

    def make_move(self, m: ChessMove, record_history: bool = True) -> tuple:
        sq = self.sq
        pc = sq[m.from_sq]
        captured = sq[m.to_sq]
        undo = (captured, self.castle, self.ep, self.halfmove, self.fullmove, self.ply, len(self._history))

        sq[m.from_sq] = 0
        if m.flags & FLAG_EP:
            capsq = m.to_sq - 8 if self.side == WHITE else m.to_sq + 8
            captured = sq[capsq]
            sq[capsq] = 0
            undo = (captured, self.castle, self.ep, self.halfmove, self.fullmove, self.ply, len(self._history))

        sq[m.to_sq] = m.promo if m.promo else pc

        if m.flags & FLAG_CASTLE_K:
            if self.side == WHITE:
                sq[7] = 0
                sq[5] = WR
            else:
                sq[63] = 0
                sq[61] = BR
        elif m.flags & FLAG_CASTLE_Q:
            if self.side == WHITE:
                sq[0] = 0
                sq[3] = WR
            else:
                sq[56] = 0
                sq[59] = BR

        if pc == WK:
            self.castle &= ~(CASTLE_WK | CASTLE_WQ)
        elif pc == BK:
            self.castle &= ~(CASTLE_BK | CASTLE_BQ)
        if m.from_sq == 0 or m.to_sq == 0:
            self.castle &= ~CASTLE_WQ
        if m.from_sq == 7 or m.to_sq == 7:
            self.castle &= ~CASTLE_WK
        if m.from_sq == 56 or m.to_sq == 56:
            self.castle &= ~CASTLE_BQ
        if m.from_sq == 63 or m.to_sq == 63:
            self.castle &= ~CASTLE_BK

        if m.flags & FLAG_DBL_PAWN:
            self.ep = m.from_sq + 8 if self.side == WHITE else m.from_sq - 8
        else:
            self.ep = -1

        pt = pc if pc <= WK else pc - 6
        if pt == 1 or captured != 0:
            self.halfmove = 0
        else:
            self.halfmove += 1

        if self.side == BLACK:
            self.fullmove += 1

        self.side ^= 1
        self.ply += 1
        if record_history:
            self._history.append(self.position_key())
        return undo

    def unmake_move(self, m: ChessMove, undo: tuple) -> None:
        captured, castle, ep, halfmove, fullmove, ply, hist_len = undo
        sq = self.sq
        self.side ^= 1
        self.castle = castle
        self.ep = ep
        self.halfmove = halfmove
        self.fullmove = fullmove
        self.ply = ply
        del self._history[hist_len:]

        pc = sq[m.to_sq]
        if m.promo:
            pc = WP if self.side == WHITE else BP
        sq[m.from_sq] = pc

        if m.flags & FLAG_EP:
            capsq = m.to_sq - 8 if self.side == WHITE else m.to_sq + 8
            sq[m.to_sq] = 0
            sq[capsq] = captured
        else:
            sq[m.to_sq] = captured

        if m.flags & FLAG_CASTLE_K:
            if self.side == WHITE:
                sq[5] = 0
                sq[7] = WR
            else:
                sq[61] = 0
                sq[63] = BR
        elif m.flags & FLAG_CASTLE_Q:
            if self.side == WHITE:
                sq[3] = 0
                sq[0] = WR
            else:
                sq[59] = 0
                sq[56] = BR

    def legal_moves(self) -> list[ChessMove]:
        mover = self.side
        legal: list[ChessMove] = []
        for m in self._gen_pseudo():
            u = self.make_move(m, record_history=False)
            if not self.in_check(mover):
                legal.append(m)
            self.unmake_move(m, u)
        return legal

    def legal_uci_moves(self) -> list[str]:
        return [m.to_uci() for m in self.legal_moves()]

    def parse_uci(self, uci: str) -> ChessMove:
        u = uci.strip().lower()
        for m in self.legal_moves():
            if m.to_uci() == u:
                return m
        raise ValueError(f"Illegal or malformed UCI move {uci!r} for FEN {self.to_fen()!r}")

    def apply_uci(self, uci: str) -> ChessMove:
        m = self.parse_uci(uci)
        self.make_move(m, record_history=True)
        return m

    def is_insufficient_material(self) -> bool:
        wn = wb = bn = bb = 0
        wb_color = bb_color = -1
        for s, pc in enumerate(self.sq):
            if pc in (0, WK, BK):
                continue
            pt = pc if pc <= WK else pc - 6
            if pt in (1, 4, 5):
                return False
            sq_color = ((s >> 3) + (s & 7)) & 1
            if pc == WN:
                wn += 1
            elif pc == BN:
                bn += 1
            elif pc == WB:
                wb += 1
                wb_color = sq_color
            elif pc == BB:
                bb += 1
                bb_color = sq_color
        w_minor = wn + wb
        b_minor = bn + bb
        if w_minor == 0 and b_minor == 0:
            return True
        if (w_minor == 1 and b_minor == 0) or (w_minor == 0 and b_minor == 1):
            return True
        if wn == 0 and bn == 0 and wb == 1 and bb == 1 and wb_color == bb_color:
            return True
        return False

    def is_threefold(self) -> bool:
        if len(self._history) < 3:
            return False
        cur = self.position_key()
        return self._history.count(cur) >= 3

    def status(self) -> GameStatus:
        if not self.legal_moves():
            return GameStatus.CHECKMATE if self.in_check(self.side) else GameStatus.STALEMATE
        if self.halfmove >= 100:
            return GameStatus.FIFTY_MOVE
        if self.is_insufficient_material():
            return GameStatus.INSUFFICIENT_MATERIAL
        if self.is_threefold():
            return GameStatus.THREEFOLD
        return GameStatus.ONGOING

    def result(self) -> str:
        st = self.status()
        if st == GameStatus.CHECKMATE:
            return "0-1" if self.side == WHITE else "1-0"
        if st != GameStatus.ONGOING:
            return "1/2-1/2"
        return "*"

    def perft(self, depth: int) -> int:
        if depth == 0:
            return 1
        moves = self.legal_moves()
        if depth == 1:
            return len(moves)
        total = 0
        for m in moves:
            u = self.make_move(m, record_history=False)
            total += self.perft(depth - 1)
            self.unmake_move(m, u)
        return total

    def encode_afterstate_features(self, perspective_color: int | None = None) -> list[float]:
        """Encode board into the exact 773-float feature vector used by chess_wargames.c."""
        color = self.side if perspective_color is None else perspective_color
        feats = [0.0] * 773
        for s, pc in enumerate(self.sq):
            if not pc:
                continue
            r, c = s >> 3, s & 7
            if color == BLACK:
                r = 7 - r
            mapped = (r << 3) | c
            pc_color = WHITE if pc <= WK else BLACK
            pt = (pc if pc <= WK else pc - 6) - 1
            plane = pt if pc_color == color else 6 + pt
            feats[plane * 64 + mapped] = 1.0
        if color == WHITE:
            feats[768] = 1.0 if (self.castle & CASTLE_WK) else 0.0
            feats[769] = 1.0 if (self.castle & CASTLE_WQ) else 0.0
            feats[770] = 1.0 if (self.castle & CASTLE_BK) else 0.0
            feats[771] = 1.0 if (self.castle & CASTLE_BQ) else 0.0
        else:
            feats[768] = 1.0 if (self.castle & CASTLE_BK) else 0.0
            feats[769] = 1.0 if (self.castle & CASTLE_BQ) else 0.0
            feats[770] = 1.0 if (self.castle & CASTLE_WK) else 0.0
            feats[771] = 1.0 if (self.castle & CASTLE_WQ) else 0.0
        feats[772] = 1.0 if self.ep >= 0 else 0.0
        return feats

    def to_ascii(self) -> str:
        lines = []
        for r in range(7, -1, -1):
            row = " ".join(_PIECE_TO_CHAR[self.sq[(r << 3) | c]] for c in range(8))
            lines.append(f"{r + 1} {row}")
        lines.append("  a b c d e f g h")
        return "\n".join(lines)

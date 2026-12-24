/*
 * chess_rules.c — Self-contained, perft-verified FIDE chess rules engine (C11).
 */
#include "chess_rules.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int on_board_rc(int r, int c) { return r >= 0 && r < 8 && c >= 0 && c < 8; }

/* Deterministic SplitMix64 hash over pieces, side, castling, and en passant. */
static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t chess_board_hash(const ChessBoard *b) {
    uint64_t h = 0x243f6a8885a308d3ULL;
    for (int sq = 0; sq < 64; sq++) {
        if (b->sq[sq] != CHESS_EMPTY) {
            h ^= mix64((uint64_t)(sq * 16 + b->sq[sq]));
        }
    }
    if (b->side == CHESS_BLACK) h ^= mix64(0x10001ULL);
    h ^= mix64(0x20000ULL + (uint64_t)b->castle);
    if (b->ep >= 0) h ^= mix64(0x30000ULL + (uint64_t)b->ep);
    return h;
}

static void record_hash(ChessBoard *b) {
    if (b->history_len < CHESS_MAX_HISTORY) {
        b->history_hashes[b->history_len++] = chess_board_hash(b);
    }
}

void chess_board_init(ChessBoard *b) {
    chess_board_from_fen(b, CHESS_START_FEN);
}

int chess_board_from_fen(ChessBoard *b, const char *fen) {
    if (!b || !fen) return -1;
    memset(b, 0, sizeof(*b));
    b->ep = -1;
    b->halfmove = 0;
    b->fullmove = 1;
    b->ply = 0;
    b->history_len = 0;

    int r = 7, c = 0;
    const char *s = fen;
    while (*s && *s != ' ') {
        if (*s == '/') {
            if (c != 8) return -1;
            r--;
            c = 0;
        } else if (*s >= '1' && *s <= '8') {
            c += (*s - '0');
            if (c > 8) return -1;
        } else {
            int pc = CHESS_EMPTY;
            switch (*s) {
                case 'P': pc = CHESS_WP; break;
                case 'N': pc = CHESS_WN; break;
                case 'B': pc = CHESS_WB; break;
                case 'R': pc = CHESS_WR; break;
                case 'Q': pc = CHESS_WQ; break;
                case 'K': pc = CHESS_WK; break;
                case 'p': pc = CHESS_BP; break;
                case 'n': pc = CHESS_BN; break;
                case 'b': pc = CHESS_BB; break;
                case 'r': pc = CHESS_BR; break;
                case 'q': pc = CHESS_BQ; break;
                case 'k': pc = CHESS_BK; break;
                default: return -1;
            }
            if (!on_board_rc(r, c)) return -1;
            b->sq[chess_sq(r, c)] = pc;
            c++;
        }
        s++;
    }
    if (r != 0 || c != 8) return -1;

    while (*s == ' ') s++;
    if (*s == 'w') b->side = CHESS_WHITE;
    else if (*s == 'b') b->side = CHESS_BLACK;
    else return -1;
    s++;

    while (*s == ' ') s++;
    if (*s == '-') {
        s++;
    } else if (*s) {
        while (*s && *s != ' ') {
            if (*s == 'K') b->castle |= CHESS_CASTLE_WK;
            else if (*s == 'Q') b->castle |= CHESS_CASTLE_WQ;
            else if (*s == 'k') b->castle |= CHESS_CASTLE_BK;
            else if (*s == 'q') b->castle |= CHESS_CASTLE_BQ;
            else return -1;
            s++;
        }
    }

    while (*s == ' ') s++;
    if (*s == '-') {
        b->ep = -1;
        s++;
    } else if (*s >= 'a' && *s <= 'h') {
        int fc = *s - 'a';
        s++;
        if (*s < '1' || *s > '8') return -1;
        int fr = *s - '1';
        b->ep = chess_sq(fr, fc);
        s++;
    } else if (*s != '\0') {
        return -1;
    }

    while (*s == ' ') s++;
    if (isdigit((unsigned char)*s)) {
        b->halfmove = (int)strtol(s, (char **)&s, 10);
    }
    while (*s == ' ') s++;
    if (isdigit((unsigned char)*s)) {
        b->fullmove = (int)strtol(s, (char **)&s, 10);
        if (b->fullmove < 1) b->fullmove = 1;
    }

    record_hash(b);
    return 0;
}

static char piece_to_char(int pc) {
    static const char map[] = ".PNBRQKpnbrqk";
    return (pc >= 0 && pc <= 12) ? map[pc] : '.';
}

int chess_board_to_fen(const ChessBoard *b, char *buf, size_t buf_size) {
    if (!b || !buf || buf_size < 32) return -1;
    char tmp[128];
    int n = 0;

    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int c = 0; c < 8; c++) {
            int pc = b->sq[chess_sq(r, c)];
            if (pc == CHESS_EMPTY) {
                empty++;
            } else {
                if (empty > 0) {
                    tmp[n++] = (char)('0' + empty);
                    empty = 0;
                }
                tmp[n++] = piece_to_char(pc);
            }
        }
        if (empty > 0) tmp[n++] = (char)('0' + empty);
        if (r > 0) tmp[n++] = '/';
    }

    tmp[n++] = ' ';
    tmp[n++] = (b->side == CHESS_WHITE) ? 'w' : 'b';
    tmp[n++] = ' ';

    if (b->castle == 0) {
        tmp[n++] = '-';
    } else {
        if (b->castle & CHESS_CASTLE_WK) tmp[n++] = 'K';
        if (b->castle & CHESS_CASTLE_WQ) tmp[n++] = 'Q';
        if (b->castle & CHESS_CASTLE_BK) tmp[n++] = 'k';
        if (b->castle & CHESS_CASTLE_BQ) tmp[n++] = 'q';
    }

    tmp[n++] = ' ';
    if (b->ep < 0) {
        tmp[n++] = '-';
    } else {
        tmp[n++] = (char)('a' + chess_file(b->ep));
        tmp[n++] = (char)('1' + chess_rank(b->ep));
    }

    int tail = snprintf(tmp + n, sizeof(tmp) - (size_t)n, " %d %d", b->halfmove, b->fullmove);
    if (tail < 0 || (size_t)(n + tail) >= buf_size) return -1;
    memcpy(buf, tmp, (size_t)(n + tail + 1));
    return n + tail;
}

int chess_sq_attacked(const ChessBoard *b, int sq, int by_color) {
    int r = chess_rank(sq), c = chess_file(sq);

    /* Pawns */
    int pr = (by_color == CHESS_WHITE) ? r - 1 : r + 1;
    int pawn = (by_color == CHESS_WHITE) ? CHESS_WP : CHESS_BP;
    if (on_board_rc(pr, c - 1) && b->sq[chess_sq(pr, c - 1)] == pawn) return 1;
    if (on_board_rc(pr, c + 1) && b->sq[chess_sq(pr, c + 1)] == pawn) return 1;

    /* Knights */
    static const int ndr[8] = {-2,-2,-1,-1,1,1,2,2};
    static const int ndc[8] = {-1,1,-2,2,-2,2,-1,1};
    int knight = (by_color == CHESS_WHITE) ? CHESS_WN : CHESS_BN;
    for (int d = 0; d < 8; d++) {
        int rr = r + ndr[d], cc = c + ndc[d];
        if (on_board_rc(rr, cc) && b->sq[chess_sq(rr, cc)] == knight) return 1;
    }

    /* King */
    int king = (by_color == CHESS_WHITE) ? CHESS_WK : CHESS_BK;
    for (int dr = -1; dr <= 1; dr++) {
        for (int dc = -1; dc <= 1; dc++) {
            if (!dr && !dc) continue;
            int rr = r + dr, cc = c + dc;
            if (on_board_rc(rr, cc) && b->sq[chess_sq(rr, cc)] == king) return 1;
        }
    }

    /* Bishops / Queens (diagonals) */
    static const int bdr[4] = {-1,-1,1,1};
    static const int bdc[4] = {-1,1,-1,1};
    int bishop = (by_color == CHESS_WHITE) ? CHESS_WB : CHESS_BB;
    int queen  = (by_color == CHESS_WHITE) ? CHESS_WQ : CHESS_BQ;
    for (int d = 0; d < 4; d++) {
        int rr = r + bdr[d], cc = c + bdc[d];
        while (on_board_rc(rr, cc)) {
            int pc = b->sq[chess_sq(rr, cc)];
            if (pc != CHESS_EMPTY) {
                if (pc == bishop || pc == queen) return 1;
                break;
            }
            rr += bdr[d];
            cc += bdc[d];
        }
    }

    /* Rooks / Queens (orthogonals) */
    static const int rdr[4] = {-1,1,0,0};
    static const int rdc[4] = {0,0,-1,1};
    int rook = (by_color == CHESS_WHITE) ? CHESS_WR : CHESS_BR;
    for (int d = 0; d < 4; d++) {
        int rr = r + rdr[d], cc = c + rdc[d];
        while (on_board_rc(rr, cc)) {
            int pc = b->sq[chess_sq(rr, cc)];
            if (pc != CHESS_EMPTY) {
                if (pc == rook || pc == queen) return 1;
                break;
            }
            rr += rdr[d];
            cc += rdc[d];
        }
    }

    return 0;
}

static int find_king(const ChessBoard *b, int color) {
    int k = (color == CHESS_WHITE) ? CHESS_WK : CHESS_BK;
    for (int i = 0; i < 64; i++) {
        if (b->sq[i] == k) return i;
    }
    return -1;
}

int chess_in_check(const ChessBoard *b, int color) {
    int k = find_king(b, color);
    if (k < 0) return 0;
    return chess_sq_attacked(b, k, color ^ 1);
}

static void add_move(ChessMove *list, int *n, int from, int to, int promo, int flags) {
    if (*n >= CHESS_MAX_MOVES) return;
    list[*n].from = from;
    list[*n].to = to;
    list[*n].promo = promo;
    list[*n].flags = flags;
    (*n)++;
}

static void add_pawn_move(ChessMove *list, int *n, int from, int to, int color, int flags) {
    int tr = chess_rank(to);
    if ((color == CHESS_WHITE && tr == 7) || (color == CHESS_BLACK && tr == 0)) {
        int base = (color == CHESS_WHITE) ? 0 : 6;
        add_move(list, n, from, to, CHESS_WQ + base, flags);
        add_move(list, n, from, to, CHESS_WR + base, flags);
        add_move(list, n, from, to, CHESS_WB + base, flags);
        add_move(list, n, from, to, CHESS_WN + base, flags);
    } else {
        add_move(list, n, from, to, 0, flags);
    }
}

static int gen_pseudo(const ChessBoard *b, ChessMove *list) {
    int n = 0;
    int side = b->side;
    int opp = side ^ 1;

    static const int ndr[8] = {-2,-2,-1,-1,1,1,2,2};
    static const int ndc[8] = {-1,1,-2,2,-2,2,-1,1};
    static const int bdr[4] = {-1,-1,1,1};
    static const int bdc[4] = {-1,1,-1,1};
    static const int rdr[4] = {-1,1,0,0};
    static const int rdc[4] = {0,0,-1,1};

    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (!pc || chess_piece_color(pc) != side) continue;
        int r = chess_rank(sq), c = chess_file(sq);
        int pt = chess_piece_type(pc);

        if (pt == 1) { /* Pawn */
            int dir = (side == CHESS_WHITE) ? 1 : -1;
            int start_r = (side == CHESS_WHITE) ? 1 : 6;
            int r1 = r + dir;
            if (on_board_rc(r1, c) && b->sq[chess_sq(r1, c)] == CHESS_EMPTY) {
                add_pawn_move(list, &n, sq, chess_sq(r1, c), side, CHESS_MOVE_NONE);
                int r2 = r + 2 * dir;
                if (r == start_r && b->sq[chess_sq(r2, c)] == CHESS_EMPTY) {
                    add_move(list, &n, sq, chess_sq(r2, c), 0, CHESS_MOVE_DBL_PAWN);
                }
            }
            for (int dc = -1; dc <= 1; dc += 2) {
                int cc = c + dc;
                if (!on_board_rc(r1, cc)) continue;
                int tsq = chess_sq(r1, cc);
                int tpc = b->sq[tsq];
                if (tpc != CHESS_EMPTY && chess_piece_color(tpc) == opp) {
                    add_pawn_move(list, &n, sq, tsq, side, CHESS_MOVE_NONE);
                } else if (tsq == b->ep) {
                    add_move(list, &n, sq, tsq, 0, CHESS_MOVE_EP);
                }
            }
        } else if (pt == 2) { /* Knight */
            for (int d = 0; d < 8; d++) {
                int rr = r + ndr[d], cc = c + ndc[d];
                if (!on_board_rc(rr, cc)) continue;
                int tsq = chess_sq(rr, cc);
                int tpc = b->sq[tsq];
                if (tpc == CHESS_EMPTY || chess_piece_color(tpc) == opp) {
                    add_move(list, &n, sq, tsq, 0, CHESS_MOVE_NONE);
                }
            }
        } else if (pt == 3 || pt == 4 || pt == 5) { /* Bishop, Rook, Queen */
            if (pt == 3 || pt == 5) {
                for (int d = 0; d < 4; d++) {
                    int rr = r + bdr[d], cc = c + bdc[d];
                    while (on_board_rc(rr, cc)) {
                        int tsq = chess_sq(rr, cc);
                        int tpc = b->sq[tsq];
                        if (tpc == CHESS_EMPTY) {
                            add_move(list, &n, sq, tsq, 0, CHESS_MOVE_NONE);
                        } else {
                            if (chess_piece_color(tpc) == opp) {
                                add_move(list, &n, sq, tsq, 0, CHESS_MOVE_NONE);
                            }
                            break;
                        }
                        rr += bdr[d];
                        cc += bdc[d];
                    }
                }
            }
            if (pt == 4 || pt == 5) {
                for (int d = 0; d < 4; d++) {
                    int rr = r + rdr[d], cc = c + rdc[d];
                    while (on_board_rc(rr, cc)) {
                        int tsq = chess_sq(rr, cc);
                        int tpc = b->sq[tsq];
                        if (tpc == CHESS_EMPTY) {
                            add_move(list, &n, sq, tsq, 0, CHESS_MOVE_NONE);
                        } else {
                            if (chess_piece_color(tpc) == opp) {
                                add_move(list, &n, sq, tsq, 0, CHESS_MOVE_NONE);
                            }
                            break;
                        }
                        rr += rdr[d];
                        cc += rdc[d];
                    }
                }
            }
        } else if (pt == 6) { /* King */
            for (int dr = -1; dr <= 1; dr++) {
                for (int dc = -1; dc <= 1; dc++) {
                    if (!dr && !dc) continue;
                    int rr = r + dr, cc = c + dc;
                    if (!on_board_rc(rr, cc)) continue;
                    int tsq = chess_sq(rr, cc);
                    int tpc = b->sq[tsq];
                    if (tpc == CHESS_EMPTY || chess_piece_color(tpc) == opp) {
                        add_move(list, &n, sq, tsq, 0, CHESS_MOVE_NONE);
                    }
                }
            }
            if (side == CHESS_WHITE && sq == chess_sq(0, 4)) {
                if ((b->castle & CHESS_CASTLE_WK) &&
                    b->sq[chess_sq(0, 5)] == CHESS_EMPTY &&
                    b->sq[chess_sq(0, 6)] == CHESS_EMPTY &&
                    b->sq[chess_sq(0, 7)] == CHESS_WR &&
                    !chess_sq_attacked(b, chess_sq(0, 4), CHESS_BLACK) &&
                    !chess_sq_attacked(b, chess_sq(0, 5), CHESS_BLACK) &&
                    !chess_sq_attacked(b, chess_sq(0, 6), CHESS_BLACK)) {
                    add_move(list, &n, sq, chess_sq(0, 6), 0, CHESS_MOVE_CASTLE_K);
                }
                if ((b->castle & CHESS_CASTLE_WQ) &&
                    b->sq[chess_sq(0, 3)] == CHESS_EMPTY &&
                    b->sq[chess_sq(0, 2)] == CHESS_EMPTY &&
                    b->sq[chess_sq(0, 1)] == CHESS_EMPTY &&
                    b->sq[chess_sq(0, 0)] == CHESS_WR &&
                    !chess_sq_attacked(b, chess_sq(0, 4), CHESS_BLACK) &&
                    !chess_sq_attacked(b, chess_sq(0, 3), CHESS_BLACK) &&
                    !chess_sq_attacked(b, chess_sq(0, 2), CHESS_BLACK)) {
                    add_move(list, &n, sq, chess_sq(0, 2), 0, CHESS_MOVE_CASTLE_Q);
                }
            } else if (side == CHESS_BLACK && sq == chess_sq(7, 4)) {
                if ((b->castle & CHESS_CASTLE_BK) &&
                    b->sq[chess_sq(7, 5)] == CHESS_EMPTY &&
                    b->sq[chess_sq(7, 6)] == CHESS_EMPTY &&
                    b->sq[chess_sq(7, 7)] == CHESS_BR &&
                    !chess_sq_attacked(b, chess_sq(7, 4), CHESS_WHITE) &&
                    !chess_sq_attacked(b, chess_sq(7, 5), CHESS_WHITE) &&
                    !chess_sq_attacked(b, chess_sq(7, 6), CHESS_WHITE)) {
                    add_move(list, &n, sq, chess_sq(7, 6), 0, CHESS_MOVE_CASTLE_K);
                }
                if ((b->castle & CHESS_CASTLE_BQ) &&
                    b->sq[chess_sq(7, 3)] == CHESS_EMPTY &&
                    b->sq[chess_sq(7, 2)] == CHESS_EMPTY &&
                    b->sq[chess_sq(7, 1)] == CHESS_EMPTY &&
                    b->sq[chess_sq(7, 0)] == CHESS_BR &&
                    !chess_sq_attacked(b, chess_sq(7, 4), CHESS_WHITE) &&
                    !chess_sq_attacked(b, chess_sq(7, 3), CHESS_WHITE) &&
                    !chess_sq_attacked(b, chess_sq(7, 2), CHESS_WHITE)) {
                    add_move(list, &n, sq, chess_sq(7, 2), 0, CHESS_MOVE_CASTLE_Q);
                }
            }
        }
    }
    return n;
}

void chess_make_move(ChessBoard *b, const ChessMove *m, ChessUndo *u) {
    int pc = b->sq[m->from];
    int cap = b->sq[m->to];
    u->captured = cap;
    u->castle = b->castle;
    u->ep = b->ep;
    u->halfmove = b->halfmove;
    u->fullmove = b->fullmove;
    u->ply = b->ply;
    u->history_len = b->history_len;

    b->sq[m->from] = CHESS_EMPTY;
    if (m->flags & CHESS_MOVE_EP) {
        int capsq = (b->side == CHESS_WHITE) ? (m->to - 8) : (m->to + 8);
        u->captured = b->sq[capsq];
        b->sq[capsq] = CHESS_EMPTY;
    }
    b->sq[m->to] = m->promo ? m->promo : pc;

    if (m->flags & CHESS_MOVE_CASTLE_K) {
        if (b->side == CHESS_WHITE) {
            b->sq[chess_sq(0, 7)] = CHESS_EMPTY;
            b->sq[chess_sq(0, 5)] = CHESS_WR;
        } else {
            b->sq[chess_sq(7, 7)] = CHESS_EMPTY;
            b->sq[chess_sq(7, 5)] = CHESS_BR;
        }
    } else if (m->flags & CHESS_MOVE_CASTLE_Q) {
        if (b->side == CHESS_WHITE) {
            b->sq[chess_sq(0, 0)] = CHESS_EMPTY;
            b->sq[chess_sq(0, 3)] = CHESS_WR;
        } else {
            b->sq[chess_sq(7, 0)] = CHESS_EMPTY;
            b->sq[chess_sq(7, 3)] = CHESS_BR;
        }
    }

    /* Update castling rights */
    if (pc == CHESS_WK) b->castle &= ~(CHESS_CASTLE_WK | CHESS_CASTLE_WQ);
    if (pc == CHESS_BK) b->castle &= ~(CHESS_CASTLE_BK | CHESS_CASTLE_BQ);
    if (m->from == chess_sq(0, 0) || m->to == chess_sq(0, 0)) b->castle &= ~CHESS_CASTLE_WQ;
    if (m->from == chess_sq(0, 7) || m->to == chess_sq(0, 7)) b->castle &= ~CHESS_CASTLE_WK;
    if (m->from == chess_sq(7, 0) || m->to == chess_sq(7, 0)) b->castle &= ~CHESS_CASTLE_BQ;
    if (m->from == chess_sq(7, 7) || m->to == chess_sq(7, 7)) b->castle &= ~CHESS_CASTLE_BK;

    /* En passant target */
    if (m->flags & CHESS_MOVE_DBL_PAWN) {
        b->ep = (b->side == CHESS_WHITE) ? (m->from + 8) : (m->from - 8);
    } else {
        b->ep = -1;
    }

    /* Halfmove & fullmove clocks */
    if (chess_piece_type(pc) == 1 || u->captured != CHESS_EMPTY) {
        b->halfmove = 0;
    } else {
        b->halfmove++;
    }
    if (b->side == CHESS_BLACK) b->fullmove++;

    b->side ^= 1;
    b->ply++;
    record_hash(b);
}

void chess_unmake_move(ChessBoard *b, const ChessMove *m, const ChessUndo *u) {
    b->side ^= 1;
    b->castle = u->castle;
    b->ep = u->ep;
    b->halfmove = u->halfmove;
    b->fullmove = u->fullmove;
    b->ply = u->ply;
    b->history_len = u->history_len;

    int pc = b->sq[m->to];
    if (m->promo) pc = (b->side == CHESS_WHITE) ? CHESS_WP : CHESS_BP;
    b->sq[m->from] = pc;

    if (m->flags & CHESS_MOVE_EP) {
        int capsq = (b->side == CHESS_WHITE) ? (m->to - 8) : (m->to + 8);
        b->sq[m->to] = CHESS_EMPTY;
        b->sq[capsq] = u->captured;
    } else {
        b->sq[m->to] = u->captured;
    }

    if (m->flags & CHESS_MOVE_CASTLE_K) {
        if (b->side == CHESS_WHITE) {
            b->sq[chess_sq(0, 5)] = CHESS_EMPTY;
            b->sq[chess_sq(0, 7)] = CHESS_WR;
        } else {
            b->sq[chess_sq(7, 5)] = CHESS_EMPTY;
            b->sq[chess_sq(7, 7)] = CHESS_BR;
        }
    } else if (m->flags & CHESS_MOVE_CASTLE_Q) {
        if (b->side == CHESS_WHITE) {
            b->sq[chess_sq(0, 3)] = CHESS_EMPTY;
            b->sq[chess_sq(0, 0)] = CHESS_WR;
        } else {
            b->sq[chess_sq(7, 3)] = CHESS_EMPTY;
            b->sq[chess_sq(7, 0)] = CHESS_BR;
        }
    }
}

int chess_gen_legal(ChessBoard *b, ChessMove out[CHESS_MAX_MOVES]) {
    ChessMove pseudo[CHESS_MAX_MOVES];
    int np = gen_pseudo(b, pseudo);
    int nl = 0;
    int mover = b->side;
    ChessUndo u;
    for (int i = 0; i < np; i++) {
        chess_make_move(b, &pseudo[i], &u);
        if (!chess_in_check(b, mover)) {
            out[nl++] = pseudo[i];
        }
        chess_unmake_move(b, &pseudo[i], &u);
    }
    return nl;
}

void chess_move_to_uci(const ChessMove *m, char out[6]) {
    out[0] = (char)('a' + chess_file(m->from));
    out[1] = (char)('1' + chess_rank(m->from));
    out[2] = (char)('a' + chess_file(m->to));
    out[3] = (char)('1' + chess_rank(m->to));
    if (m->promo) {
        int pt = chess_piece_type(m->promo);
        out[4] = (pt == 5) ? 'q' : (pt == 4) ? 'r' : (pt == 3) ? 'b' : 'n';
        out[5] = '\0';
    } else {
        out[4] = '\0';
    }
}

int chess_parse_uci(ChessBoard *b, const char *uci, ChessMove *out) {
    if (!b || !uci) return -1;
    size_t len = strlen(uci);
    if (len != 4 && len != 5) return -1;
    if (uci[0] < 'a' || uci[0] > 'h' || uci[1] < '1' || uci[1] > '8') return -1;
    if (uci[2] < 'a' || uci[2] > 'h' || uci[3] < '1' || uci[3] > '8') return -1;

    int from = chess_sq(uci[1] - '1', uci[0] - 'a');
    int to   = chess_sq(uci[3] - '1', uci[2] - 'a');
    int promo_pt = 0;
    if (len == 5) {
        char p = (char)tolower((unsigned char)uci[4]);
        if (p == 'q') promo_pt = 5;
        else if (p == 'r') promo_pt = 4;
        else if (p == 'b') promo_pt = 3;
        else if (p == 'n') promo_pt = 2;
        else return -1;
    }

    ChessMove legal[CHESS_MAX_MOVES];
    int nl = chess_gen_legal(b, legal);
    for (int i = 0; i < nl; i++) {
        int lpt = legal[i].promo ? chess_piece_type(legal[i].promo) : 0;
        if (legal[i].from == from && legal[i].to == to && lpt == promo_pt) {
            if (out) *out = legal[i];
            return 0;
        }
    }
    return -1;
}

int chess_apply_uci(ChessBoard *b, const char *uci) {
    ChessMove m;
    if (chess_parse_uci(b, uci, &m) != 0) return -1;
    ChessUndo u;
    chess_make_move(b, &m, &u);
    return 0;
}

int chess_apply_turn_timeout(ChessBoard *b) {
    if (!b) return CHESS_PASS_INVALID;
    if (chess_in_check(b, b->side)) {
        return CHESS_PASS_IN_CHECK_LOSS;
    }
    if (b->side == CHESS_BLACK) {
        b->fullmove++;
    }
    b->side ^= 1;
    b->ep = -1;
    b->halfmove++;
    b->ply++;
    if (b->history_len < CHESS_MAX_HISTORY) {
        b->history_hashes[b->history_len++] = chess_board_hash(b);
    }
    return CHESS_PASS_OK;
}

int chess_is_insufficient_material(const ChessBoard *b) {
    int wn = 0, wb = 0, bn = 0, bb = 0;
    int wb_color = -1, bb_color = -1;
    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (pc == CHESS_EMPTY || pc == CHESS_WK || pc == CHESS_BK) continue;
        int pt = chess_piece_type(pc);
        if (pt == 1 || pt == 4 || pt == 5) return 0; /* pawn, rook, or queen */
        int sq_color = (chess_rank(sq) + chess_file(sq)) & 1;
        if (pc == CHESS_WN) wn++;
        else if (pc == CHESS_BN) bn++;
        else if (pc == CHESS_WB) { wb++; wb_color = sq_color; }
        else if (pc == CHESS_BB) { bb++; bb_color = sq_color; }
    }
    int w_minor = wn + wb;
    int b_minor = bn + bb;
    if (w_minor == 0 && b_minor == 0) return 1;                /* K vs K */
    if (w_minor == 1 && b_minor == 0) return 1;                /* K+N/B vs K */
    if (w_minor == 0 && b_minor == 1) return 1;                /* K vs K+N/B */
    if (wn == 0 && bn == 0 && wb == 1 && bb == 1 && wb_color == bb_color) return 1; /* K+B vs K+B same color */
    return 0;
}

int chess_is_threefold(const ChessBoard *b) {
    if (b->history_len < 3) return 0;
    uint64_t cur = chess_board_hash(b);
    int count = 0;
    for (int i = 0; i < b->history_len; i++) {
        if (b->history_hashes[i] == cur) count++;
    }
    return count >= 3;
}

ChessStatus chess_status(ChessBoard *b) {
    ChessMove legal[CHESS_MAX_MOVES];
    int nl = chess_gen_legal(b, legal);
    if (nl == 0) {
        return chess_in_check(b, b->side) ? CHESS_STATUS_CHECKMATE : CHESS_STATUS_STALEMATE;
    }
    if (b->halfmove >= 100) return CHESS_STATUS_FIFTY_MOVE;
    if (chess_is_insufficient_material(b)) return CHESS_STATUS_INSUFFICIENT_MATERIAL;
    if (chess_is_threefold(b)) return CHESS_STATUS_THREEFOLD;
    return CHESS_STATUS_ONGOING;
}

const char *chess_result_str(ChessBoard *b) {
    ChessStatus st = chess_status(b);
    if (st == CHESS_STATUS_CHECKMATE) {
        return (b->side == CHESS_WHITE) ? "0-1" : "1-0";
    }
    if (st == CHESS_STATUS_STALEMATE ||
        st == CHESS_STATUS_FIFTY_MOVE ||
        st == CHESS_STATUS_INSUFFICIENT_MATERIAL ||
        st == CHESS_STATUS_THREEFOLD) {
        return "1/2-1/2";
    }
    return "*";
}

const char *chess_reason_str(ChessStatus status) {
    switch (status) {
        case CHESS_STATUS_CHECKMATE: return "checkmate";
        case CHESS_STATUS_STALEMATE: return "stalemate";
        case CHESS_STATUS_FIFTY_MOVE: return "fifty_move";
        case CHESS_STATUS_INSUFFICIENT_MATERIAL: return "insufficient_material";
        case CHESS_STATUS_THREEFOLD: return "threefold";
        default: return "";
    }
}

uint64_t chess_perft(ChessBoard *b, int depth) {
    if (depth == 0) return 1ULL;
    ChessMove list[CHESS_MAX_MOVES];
    int nl = chess_gen_legal(b, list);
    if (depth == 1) return (uint64_t)nl;
    uint64_t nodes = 0;
    ChessUndo u;
    for (int i = 0; i < nl; i++) {
        chess_make_move(b, &list[i], &u);
        nodes += chess_perft(b, depth - 1);
        chess_unmake_move(b, &list[i], &u);
    }
    return nodes;
}

int chess_board_to_ascii(const ChessBoard *b, char *buf, size_t buf_size) {
    if (!b || !buf || buf_size < 256) return -1;
    int n = 0;
    for (int r = 7; r >= 0; r--) {
        n += snprintf(buf + n, buf_size - (size_t)n, "%d ", r + 1);
        for (int c = 0; c < 8; c++) {
            n += snprintf(buf + n, buf_size - (size_t)n, "%c ", piece_to_char(b->sq[chess_sq(r, c)]));
        }
        n += snprintf(buf + n, buf_size - (size_t)n, "\n");
    }
    n += snprintf(buf + n, buf_size - (size_t)n, "  a b c d e f g h\n");
    return n;
}

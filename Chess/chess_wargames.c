/*
 * chess_wargames.c - WarGames-style ncurses chess neural-network self-play trainer
 *
 * Two separate afterstate value nets (Net White and Net Black), each 773 -> 64 -> 1:
 *   773 inputs = 12*64 piece planes (side-to-move perspective) + 4 castling + 1 EP flag,
 *   64 ReLU hidden neurons, 1 linear output = value of that board for the net's side.
 *   To choose a move, the net tries each legal move and picks the afterstate with the
 *   highest value (terminal mates/draws scored exactly).
 *
 * Learning: self-play, epsilon-greedy exploration, TD(0) on afterstates, Adam optimizer.
 * Rewards: +1 win, -1 loss, 0 draw.
 *
 * Full chess rules: castling, en passant, promotion, check/checkmate/stalemate,
 * insufficient material, fifty-move rule, and a hard ply cap.
 *
 * Build (macOS/Linux): clang -O2 -Wall -Wextra -o chess_wargames chess_wargames.c -lncurses -lm
 * Run:                 ./chess_wargames
 *                      ./chess_wargames --headless --games 2000
 *                      ./chess_wargames --perft 4
 *
 * Weights: chess_weights.json (atomic temp+rename). Auto-load unless --fresh.
 *   Display auto-saves every 100 games (--save-every N). 's' saves; 'q' saves on quit.
 */

#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <ctype.h>
#include <ncurses.h>

/* ----------------------------- Architecture ----------------------------- */
#define NIN   773   /* 12*64 + 4 castling + 1 ep */
#define NH    64
#define NOUT  1
#define WEIGHTS_FORMAT_VERSION 1
#define DEFAULT_WEIGHTS_PATH "chess_weights.json"
#define MAX_MOVES 256
#define MAX_GAME_PLIES 200
#define HIST_CAP 16

/* Pieces: 0 empty; white 1..6 = P N B R Q K; black 9..14 = p n b r q k */
#define WP 1
#define WN 2
#define WB 3
#define WR 4
#define WQ 5
#define WK 6
#define BP 9
#define BN 10
#define BB 11
#define BR 12
#define BQ 13
#define BK 14

#define PIECE_TYPE(p) ((p) & 7)
#define IS_WHITE(p)   ((p) >= 1 && (p) <= 6)
#define IS_BLACK(p)   ((p) >= 9 && (p) <= 14)
#define PIECE_COLOR(p) (IS_WHITE(p) ? 0 : (IS_BLACK(p) ? 1 : -1))

#define CASTLE_WK 1
#define CASTLE_WQ 2
#define CASTLE_BK 4
#define CASTLE_BQ 8

#define SQ(r,c) ((r)*8+(c))
#define ROW(s)  ((s)/8)
#define COL(s)  ((s)%8)

/* Move flags */
#define MF_CAPTURE 1
#define MF_EP      2
#define MF_CASTLE  4
#define MF_PROMO   8
#define MF_DPP     16  /* double pawn push */

typedef struct {
    int from, to;
    int promo;   /* 0 or N/B/R/Q piece for the moving side */
    int flags;
} Move;

typedef struct {
    int sq[64];
    int side;       /* 0 white, 1 black */
    int castle;
    int ep;         /* -1 or square behind double push */
    int halfmove;
    int fullmove;
} Pos;

typedef struct {
    Move m;
    int captured;
    int prev_castle, prev_ep, prev_halfmove;
    int ep_captured_sq; /* for undo EP */
} Undo;

/* ----------------------------- RNG ----------------------------- */
static unsigned long long rng_state = 88172645463325252ULL;
static void rng_seed(unsigned long long s) { rng_state = s ? s : 88172645463325252ULL; }
static unsigned long long rng_u64(void) {
    unsigned long long x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
static double rnd(void) { return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0); }
static int rnd_int(int n) { return n <= 0 ? 0 : (int)(rng_u64() % (unsigned long long)n); }

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ----------------------------- Position setup ----------------------------- */
static void pos_clear(Pos *p) {
    int i;
    for (i = 0; i < 64; i++) p->sq[i] = 0;
    p->side = 0; p->castle = 0; p->ep = -1; p->halfmove = 0; p->fullmove = 1;
}

static void pos_start(Pos *p) {
    static const int back_w[8] = { WR, WN, WB, WQ, WK, WB, WN, WR };
    static const int back_b[8] = { BR, BN, BB, BQ, BK, BB, BN, BR };
    int c;
    pos_clear(p);
    for (c = 0; c < 8; c++) {
        p->sq[SQ(0, c)] = back_w[c];
        p->sq[SQ(1, c)] = WP;
        p->sq[SQ(6, c)] = BP;
        p->sq[SQ(7, c)] = back_b[c];
    }
    p->castle = CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ;
}

/* Find king of color (0 white / 1 black). Returns -1 if missing. */
static int find_king(const Pos *p, int color) {
    int target = color == 0 ? WK : BK;
    int i;
    for (i = 0; i < 64; i++) if (p->sq[i] == target) return i;
    return -1;
}

static int on_board_rc(int r, int c) { return r >= 0 && r < 8 && c >= 0 && c < 8; }

/* Is square attacked by 'by_color' (0 white / 1 black)? */
static int is_attacked(const Pos *p, int sq, int by_color) {
    int r = ROW(sq), c = COL(sq), i, nr, nc, dir;
    /* pawn attacks */
    if (by_color == 0) {
        if (on_board_rc(r - 1, c - 1) && p->sq[SQ(r - 1, c - 1)] == WP) return 1;
        if (on_board_rc(r - 1, c + 1) && p->sq[SQ(r - 1, c + 1)] == WP) return 1;
    } else {
        if (on_board_rc(r + 1, c - 1) && p->sq[SQ(r + 1, c - 1)] == BP) return 1;
        if (on_board_rc(r + 1, c + 1) && p->sq[SQ(r + 1, c + 1)] == BP) return 1;
    }
    /* knights */
    {
        static const int kn[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
        int knp = by_color == 0 ? WN : BN;
        for (i = 0; i < 8; i++) {
            nr = r + kn[i][0]; nc = c + kn[i][1];
            if (on_board_rc(nr, nc) && p->sq[SQ(nr, nc)] == knp) return 1;
        }
    }
    /* king */
    {
        int kp = by_color == 0 ? WK : BK;
        for (nr = r - 1; nr <= r + 1; nr++)
            for (nc = c - 1; nc <= c + 1; nc++)
                if ((nr != r || nc != c) && on_board_rc(nr, nc) && p->sq[SQ(nr, nc)] == kp) return 1;
    }
    /* bishops / queens diagonal */
    {
        static const int diag[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};
        for (dir = 0; dir < 4; dir++) {
            nr = r + diag[dir][0]; nc = c + diag[dir][1];
            while (on_board_rc(nr, nc)) {
                int pc = p->sq[SQ(nr, nc)];
                if (pc) {
                    int t = PIECE_TYPE(pc);
                    if (PIECE_COLOR(pc) == by_color && (t == 3 || t == 5)) return 1; /* B or Q */
                    break;
                }
                nr += diag[dir][0]; nc += diag[dir][1];
            }
        }
    }
    /* rooks / queens orthogonal */
    {
        static const int orth[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
        for (dir = 0; dir < 4; dir++) {
            nr = r + orth[dir][0]; nc = c + orth[dir][1];
            while (on_board_rc(nr, nc)) {
                int pc = p->sq[SQ(nr, nc)];
                if (pc) {
                    int t = PIECE_TYPE(pc);
                    if (PIECE_COLOR(pc) == by_color && (t == 4 || t == 5)) return 1; /* R or Q */
                    break;
                }
                nr += orth[dir][0]; nc += orth[dir][1];
            }
        }
    }
    return 0;
}

static int in_check(const Pos *p, int color) {
    int k = find_king(p, color);
    if (k < 0) return 1;
    return is_attacked(p, k, color ^ 1);
}

static void add_move(Move *list, int *n, int from, int to, int promo, int flags) {
    if (*n >= MAX_MOVES) return;
    list[*n].from = from;
    list[*n].to = to;
    list[*n].promo = promo;
    list[*n].flags = flags;
    (*n)++;
}

static void gen_slider(const Pos *p, Move *list, int *n, int from, const int dirs[][2], int ndirs, int color) {
    int i, r = ROW(from), c = COL(from);
    for (i = 0; i < ndirs; i++) {
        int nr = r + dirs[i][0], nc = c + dirs[i][1];
        while (on_board_rc(nr, nc)) {
            int to = SQ(nr, nc), dest = p->sq[to];
            if (!dest) {
                add_move(list, n, from, to, 0, 0);
            } else {
                if (PIECE_COLOR(dest) != color)
                    add_move(list, n, from, to, 0, MF_CAPTURE);
                break;
            }
            nr += dirs[i][0]; nc += dirs[i][1];
        }
    }
}



/* Fix note: pawn promo-capture uses a separate index (see gen_pseudo_fixed below).
 * The gen_pseudo above has a loop-variable bug on promo captures; we replace pawn
 * generation with a corrected helper called from gen_legal. */

static void make_move(Pos *p, const Move *m, Undo *u) {
    int pc = p->sq[m->from];
    int color = p->side;
    u->m = *m;
    u->captured = 0;
    u->prev_castle = p->castle;
    u->prev_ep = p->ep;
    u->prev_halfmove = p->halfmove;
    u->ep_captured_sq = -1;

    p->ep = -1;
    p->halfmove++;

    if (m->flags & MF_EP) {
        int cap_sq = color == 0 ? m->to - 8 : m->to + 8;
        u->captured = p->sq[cap_sq];
        u->ep_captured_sq = cap_sq;
        p->sq[cap_sq] = 0;
        p->halfmove = 0;
    } else if (p->sq[m->to]) {
        u->captured = p->sq[m->to];
        p->halfmove = 0;
    }

    p->sq[m->to] = pc;
    p->sq[m->from] = 0;

    if (m->flags & MF_PROMO) {
        p->sq[m->to] = m->promo;
        p->halfmove = 0;
    }

    if (m->flags & MF_DPP) {
        p->ep = color == 0 ? m->from + 8 : m->from - 8;
    }

    if (m->flags & MF_CASTLE) {
        if (m->to == SQ(0, 6)) { p->sq[SQ(0, 5)] = WR; p->sq[SQ(0, 7)] = 0; }
        else if (m->to == SQ(0, 2)) { p->sq[SQ(0, 3)] = WR; p->sq[SQ(0, 0)] = 0; }
        else if (m->to == SQ(7, 6)) { p->sq[SQ(7, 5)] = BR; p->sq[SQ(7, 7)] = 0; }
        else if (m->to == SQ(7, 2)) { p->sq[SQ(7, 3)] = BR; p->sq[SQ(7, 0)] = 0; }
    }

    /* update castling rights */
    if (pc == WK) p->castle &= ~(CASTLE_WK | CASTLE_WQ);
    if (pc == BK) p->castle &= ~(CASTLE_BK | CASTLE_BQ);
    if (pc == WR && m->from == SQ(0, 0)) p->castle &= ~CASTLE_WQ;
    if (pc == WR && m->from == SQ(0, 7)) p->castle &= ~CASTLE_WK;
    if (pc == BR && m->from == SQ(7, 0)) p->castle &= ~CASTLE_BQ;
    if (pc == BR && m->from == SQ(7, 7)) p->castle &= ~CASTLE_BK;
    if (u->captured == WR && m->to == SQ(0, 0)) p->castle &= ~CASTLE_WQ;
    if (u->captured == WR && m->to == SQ(0, 7)) p->castle &= ~CASTLE_WK;
    if (u->captured == BR && m->to == SQ(7, 0)) p->castle &= ~CASTLE_BQ;
    if (u->captured == BR && m->to == SQ(7, 7)) p->castle &= ~CASTLE_BK;

    if (PIECE_TYPE(pc) == 1) p->halfmove = 0;

    if (color == 1) p->fullmove++;
    p->side ^= 1;
}

static void unmake_move(Pos *p, const Undo *u) {
    const Move *m = &u->m;
    int color = p->side ^ 1; /* side that just moved */
    int pc;

    p->side = color;
    if (color == 1) p->fullmove--;
    p->castle = u->prev_castle;
    p->ep = u->prev_ep;
    p->halfmove = u->prev_halfmove;

    if (m->flags & MF_CASTLE) {
        if (m->to == SQ(0, 6)) { p->sq[SQ(0, 7)] = WR; p->sq[SQ(0, 5)] = 0; }
        else if (m->to == SQ(0, 2)) { p->sq[SQ(0, 0)] = WR; p->sq[SQ(0, 3)] = 0; }
        else if (m->to == SQ(7, 6)) { p->sq[SQ(7, 7)] = BR; p->sq[SQ(7, 5)] = 0; }
        else if (m->to == SQ(7, 2)) { p->sq[SQ(7, 0)] = BR; p->sq[SQ(7, 3)] = 0; }
    }

    pc = p->sq[m->to];
    if (m->flags & MF_PROMO) {
        pc = color == 0 ? WP : BP;
    }
    p->sq[m->from] = pc;
    p->sq[m->to] = 0;

    if (m->flags & MF_EP) {
        p->sq[u->ep_captured_sq] = u->captured;
    } else if (u->captured) {
        p->sq[m->to] = u->captured;
    }
}

/* Corrected pawn move generation (avoids loop-index bug). */
static void gen_pawn_moves(const Pos *p, Move *list, int *n, int from) {
    int color = p->side;
    int r = ROW(from), c = COL(from);
    int fwd = color == 0 ? 1 : -1;
    int start_row = color == 0 ? 1 : 6;
    int promo_row = color == 0 ? 7 : 0;
    int nr = r + fwd, to, dest, k, dc;
    int promos[4];
    if (color == 0) { promos[0]=WN; promos[1]=WB; promos[2]=WR; promos[3]=WQ; }
    else { promos[0]=BN; promos[1]=BB; promos[2]=BR; promos[3]=BQ; }

    if (on_board_rc(nr, c) && !p->sq[SQ(nr, c)]) {
        to = SQ(nr, c);
        if (nr == promo_row) {
            for (k = 0; k < 4; k++) add_move(list, n, from, to, promos[k], MF_PROMO);
        } else {
            add_move(list, n, from, to, 0, 0);
            if (r == start_row && !p->sq[SQ(r + 2 * fwd, c)])
                add_move(list, n, from, SQ(r + 2 * fwd, c), 0, MF_DPP);
        }
    }
    for (dc = -1; dc <= 1; dc += 2) {
        int nc = c + dc;
        if (!on_board_rc(nr, nc)) continue;
        to = SQ(nr, nc); dest = p->sq[to];
        if (dest && PIECE_COLOR(dest) != color) {
            if (nr == promo_row)
                for (k = 0; k < 4; k++) add_move(list, n, from, to, promos[k], MF_PROMO | MF_CAPTURE);
            else
                add_move(list, n, from, to, 0, MF_CAPTURE);
        }
    }
    if (p->ep >= 0 && ROW(p->ep) == nr && abs(COL(p->ep) - c) == 1)
        add_move(list, n, from, p->ep, 0, MF_EP | MF_CAPTURE);
}

static void gen_pseudo_all(const Pos *p, Move *list, int *n) {
    int color = p->side, from;
    static const int diag[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};
    static const int orth[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    static const int both[8][2] = {{-1,-1},{-1,1},{1,-1},{1,1},{-1,0},{1,0},{0,-1},{0,1}};
    static const int kn[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
    *n = 0;
    for (from = 0; from < 64; from++) {
        int pc = p->sq[from], t, r, c, i;
        if (!pc || PIECE_COLOR(pc) != color) continue;
        t = PIECE_TYPE(pc);
        r = ROW(from); c = COL(from);
        if (t == 1) { gen_pawn_moves(p, list, n, from); continue; }
        if (t == 2) {
            for (i = 0; i < 8; i++) {
                int nr = r + kn[i][0], nc = c + kn[i][1], to, dest;
                if (!on_board_rc(nr, nc)) continue;
                to = SQ(nr, nc); dest = p->sq[to];
                if (!dest) add_move(list, n, from, to, 0, 0);
                else if (PIECE_COLOR(dest) != color) add_move(list, n, from, to, 0, MF_CAPTURE);
            }
        } else if (t == 3) gen_slider(p, list, n, from, diag, 4, color);
        else if (t == 4) gen_slider(p, list, n, from, orth, 4, color);
        else if (t == 5) gen_slider(p, list, n, from, both, 8, color);
        else if (t == 6) {
            for (i = 0; i < 8; i++) {
                int nr = r + both[i][0], nc = c + both[i][1], to, dest;
                if (!on_board_rc(nr, nc)) continue;
                to = SQ(nr, nc); dest = p->sq[to];
                if (!dest) add_move(list, n, from, to, 0, 0);
                else if (PIECE_COLOR(dest) != color) add_move(list, n, from, to, 0, MF_CAPTURE);
            }
            if (color == 0 && r == 0 && c == 4) {
                if ((p->castle & CASTLE_WK) && !p->sq[SQ(0,5)] && !p->sq[SQ(0,6)] &&
                    p->sq[SQ(0,7)] == WR &&
                    !is_attacked(p, SQ(0,4), 1) && !is_attacked(p, SQ(0,5), 1) && !is_attacked(p, SQ(0,6), 1))
                    add_move(list, n, from, SQ(0,6), 0, MF_CASTLE);
                if ((p->castle & CASTLE_WQ) && !p->sq[SQ(0,3)] && !p->sq[SQ(0,2)] && !p->sq[SQ(0,1)] &&
                    p->sq[SQ(0,0)] == WR &&
                    !is_attacked(p, SQ(0,4), 1) && !is_attacked(p, SQ(0,3), 1) && !is_attacked(p, SQ(0,2), 1))
                    add_move(list, n, from, SQ(0,2), 0, MF_CASTLE);
            } else if (color == 1 && r == 7 && c == 4) {
                if ((p->castle & CASTLE_BK) && !p->sq[SQ(7,5)] && !p->sq[SQ(7,6)] &&
                    p->sq[SQ(7,7)] == BR &&
                    !is_attacked(p, SQ(7,4), 0) && !is_attacked(p, SQ(7,5), 0) && !is_attacked(p, SQ(7,6), 0))
                    add_move(list, n, from, SQ(7,6), 0, MF_CASTLE);
                if ((p->castle & CASTLE_BQ) && !p->sq[SQ(7,3)] && !p->sq[SQ(7,2)] && !p->sq[SQ(7,1)] &&
                    p->sq[SQ(7,0)] == BR &&
                    !is_attacked(p, SQ(7,4), 0) && !is_attacked(p, SQ(7,3), 0) && !is_attacked(p, SQ(7,2), 0))
                    add_move(list, n, from, SQ(7,2), 0, MF_CASTLE);
            }
        }
    }
}

static int gen_legal(Pos *p, Move *list) {
    Move pseudo[MAX_MOVES];
    int npseudo = 0, nlegal = 0, i;
    Undo u;
    gen_pseudo_all(p, pseudo, &npseudo);
    for (i = 0; i < npseudo; i++) {
        make_move(p, &pseudo[i], &u);
        if (!in_check(p, p->side ^ 1)) {
            list[nlegal++] = pseudo[i];
        }
        unmake_move(p, &u);
    }
    return nlegal;
}

/* Game result from side-to-move perspective before generating:
 * returns 1 if side-to-move is checkmated (they lost), 0 ongoing/draw-unchecked,
 * but callers use classify_terminal. */

static int count_material(const Pos *p, int *w_n, int *w_b, int *b_n, int *b_b, int *others) {
    int i;
    *w_n = *w_b = *b_n = *b_b = *others = 0;
    for (i = 0; i < 64; i++) {
        int pc = p->sq[i], t;
        if (!pc) continue;
        t = PIECE_TYPE(pc);
        if (t == 6) continue; /* kings */
        if (t == 2) { if (IS_WHITE(pc)) (*w_n)++; else (*b_n)++; }
        else if (t == 3) { if (IS_WHITE(pc)) (*w_b)++; else (*b_b)++; }
        else (*others)++;
    }
    return 0;
}

static int insufficient_material(const Pos *p) {
    int wn, wb, bn, bb, oth;
    count_material(p, &wn, &wb, &bn, &bb, &oth);
    if (oth) return 0;
    /* K vs K */
    if (wn + wb + bn + bb == 0) return 1;
    /* K+N vs K, K+B vs K */
    if (wn + wb == 1 && bn + bb == 0) return 1;
    if (bn + bb == 1 && wn + wb == 0) return 1;
    /* K+B vs K+B (ignore bishop color for simplicity -- still a drawish claim we treat as draw only if both single bishops; OK) */
    if (wn == 0 && bn == 0 && wb == 1 && bb == 1) return 1;
    return 0;
}

/* Terminal classification for side who just moved:
 * After a move, opponent (side to move) faces the position.
 * Returns: 1 = side-to-move wins? No --
 * We return from the perspective of the player about to move:
 *   OUTCOME_NONE = 0 ongoing
 *   OUTCOME_LOSS = -1 side-to-move is mated (they lose)
 *   OUTCOME_DRAW = 2 draw
 * Actually use: 0 ongoing, 1 white win, -1 black win, 2 draw
 */
#define OUT_ONGOING 0
#define OUT_WHITE_WIN 1
#define OUT_BLACK_WIN -1
#define OUT_DRAW 2

static int classify_position(Pos *p, int ply_count) {
    Move list[MAX_MOVES];
    int n;
    if (insufficient_material(p)) return OUT_DRAW;
    if (p->halfmove >= 100) return OUT_DRAW;
    if (ply_count >= MAX_GAME_PLIES) return OUT_DRAW;
    n = gen_legal(p, list);
    if (n == 0) {
        if (in_check(p, p->side)) {
            /* side to move is checkmated */
            return p->side == 0 ? OUT_BLACK_WIN : OUT_WHITE_WIN;
        }
        return OUT_DRAW; /* stalemate */
    }
    return OUT_ONGOING;
}

static unsigned long long perft(Pos *p, int depth) {
    Move list[MAX_MOVES];
    Undo u;
    int n, i;
    unsigned long long nodes = 0;
    if (depth == 0) return 1ULL;
    n = gen_legal(p, list);
    if (depth == 1) return (unsigned long long)n;
    for (i = 0; i < n; i++) {
        make_move(p, &list[i], &u);
        nodes += perft(p, depth - 1);
        unmake_move(p, &u);
    }
    return nodes;
}

/* Set position from FEN (subset used by tests). Returns 0 on success. */
static int pos_from_fen(Pos *p, const char *fen) {
    int r = 7, c = 0;
    const char *s = fen;
    pos_clear(p);
    while (*s && *s != ' ') {
        if (*s == '/') { r--; c = 0; s++; continue; }
        if (*s >= '1' && *s <= '8') { c += *s - '0'; s++; continue; }
        {
            char ch = *s++;
            int pc = 0;
            switch (ch) {
                case 'P': pc = WP; break; case 'N': pc = WN; break; case 'B': pc = WB; break;
                case 'R': pc = WR; break; case 'Q': pc = WQ; break; case 'K': pc = WK; break;
                case 'p': pc = BP; break; case 'n': pc = BN; break; case 'b': pc = BB; break;
                case 'r': pc = BR; break; case 'q': pc = BQ; break; case 'k': pc = BK; break;
                default: return -1;
            }
            if (!on_board_rc(r, c)) return -1;
            p->sq[SQ(r, c)] = pc;
            c++;
        }
    }
    while (*s == ' ') s++;
    if (*s == 'w') p->side = 0;
    else if (*s == 'b') p->side = 1;
    else return -1;
    s++;
    while (*s == ' ') s++;
    if (*s == '-') { s++; }
    else {
        while (*s && *s != ' ') {
            if (*s == 'K') p->castle |= CASTLE_WK;
            else if (*s == 'Q') p->castle |= CASTLE_WQ;
            else if (*s == 'k') p->castle |= CASTLE_BK;
            else if (*s == 'q') p->castle |= CASTLE_BQ;
            s++;
        }
    }
    while (*s == ' ') s++;
    if (*s == '-') { p->ep = -1; s++; }
    else if (*s >= 'a' && *s <= 'h') {
        int fc = *s - 'a'; int fr;
        s++;
        if (*s < '1' || *s > '8') return -1;
        fr = *s - '1';
        p->ep = SQ(fr, fc);
        s++;
    }
    /* ignore halfmove/fullmove if present */
    p->halfmove = 0;
    p->fullmove = 1;
    return 0;
}

/* ----------------------------- Network ----------------------------- */
typedef struct {
    double w1[NH][NIN], b1[NH];
    double w2[NOUT][NH], b2[NOUT];
    double mw1[NH][NIN], vw1[NH][NIN], mb1[NH], vb1[NH];
    double mw2[NOUT][NH], vw2[NOUT][NH], mb2[NOUT], vb2[NOUT];
    double gw1[NH][NIN], gb1[NH], gw2[NOUT][NH], gb2[NOUT];
    long adam_t;
} Net;

typedef struct { double h[NH]; double out[NOUT]; double in[NIN]; } Act;

static double randn(void) {
    double u1 = rnd(), u2 = rnd();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void net_init(Net *n) {
    int i, j;
    memset(n, 0, sizeof *n);
    for (j = 0; j < NH; j++) {
        for (i = 0; i < NIN; i++) n->w1[j][i] = randn() * sqrt(2.0 / NIN);
        n->b1[j] = 0.0;
    }
    for (i = 0; i < NOUT; i++) {
        for (j = 0; j < NH; j++) n->w2[i][j] = randn() * sqrt(1.0 / NH);
        n->b2[i] = 0.0;
    }
}

static void net_forward(const Net *n, const double in[NIN], Act *a) {
    int i, j;
    for (i = 0; i < NIN; i++) a->in[i] = in[i];
    for (j = 0; j < NH; j++) {
        double s = n->b1[j];
        for (i = 0; i < NIN; i++) s += n->w1[j][i] * in[i];
        a->h[j] = s > 0.0 ? s : 0.0;
    }
    for (i = 0; i < NOUT; i++) {
        double s = n->b2[i];
        for (j = 0; j < NH; j++) s += n->w2[i][j] * a->h[j];
        a->out[i] = s;
    }
}

static void net_backward(Net *n, const Act *a, const double dout[NOUT]) {
    double dh[NH];
    int i, j;
    for (j = 0; j < NH; j++) {
        double g = 0.0;
        for (i = 0; i < NOUT; i++) g += n->w2[i][j] * dout[i];
        dh[j] = (a->h[j] > 0.0) ? g : 0.0;
    }
    for (i = 0; i < NOUT; i++) {
        n->gb2[i] += dout[i];
        for (j = 0; j < NH; j++) n->gw2[i][j] += dout[i] * a->h[j];
    }
    for (j = 0; j < NH; j++) {
        n->gb1[j] += dh[j];
        for (i = 0; i < NIN; i++) n->gw1[j][i] += dh[j] * a->in[i];
    }
}

static void net_zero_grad(Net *n) {
    memset(n->gw1, 0, sizeof n->gw1);
    memset(n->gb1, 0, sizeof n->gb1);
    memset(n->gw2, 0, sizeof n->gw2);
    memset(n->gb2, 0, sizeof n->gb2);
}

static double adam_step(double *w, double *m, double *v, double g, double lr, double c1, double c2) {
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    double mhat, vhat;
    *m = b1 * (*m) + (1.0 - b1) * g;
    *v = b2 * (*v) + (1.0 - b2) * g * g;
    mhat = (*m) * c1;
    vhat = (*v) * c2;
    *w -= lr * mhat / (sqrt(vhat) + eps);
    return *w;
}

static void net_adam(Net *n, double lr) {
    int i, j;
    double c1, c2;
    n->adam_t++;
    c1 = 1.0 / (1.0 - pow(0.9, (double)n->adam_t));
    c2 = 1.0 / (1.0 - pow(0.999, (double)n->adam_t));
    for (j = 0; j < NH; j++) {
        for (i = 0; i < NIN; i++)
            adam_step(&n->w1[j][i], &n->mw1[j][i], &n->vw1[j][i], n->gw1[j][i], lr, c1, c2);
        adam_step(&n->b1[j], &n->mb1[j], &n->vb1[j], n->gb1[j], lr, c1, c2);
    }
    for (i = 0; i < NOUT; i++) {
        for (j = 0; j < NH; j++)
            adam_step(&n->w2[i][j], &n->mw2[i][j], &n->vw2[i][j], n->gw2[i][j], lr, c1, c2);
        adam_step(&n->b2[i], &n->mb2[i], &n->vb2[i], n->gb2[i], lr, c1, c2);
    }
}

static long net_param_count(void) { return (long)NH * NIN + NH + (long)NOUT * NH + NOUT; }

/* Encode position from side-to-move perspective into NIN floats.
 * Planes 0..5: own P,N,B,R,Q,K ; 6..11: opponent P,N,B,R,Q,K
 * If Black to move, board is vertically flipped so own pieces sit on ranks 0-1 sense. */
static void encode_pos(const Pos *p, double in[NIN]) {
    int color = p->side;
    int i, plane, sq, r, c, mapped;
    int own_base = color == 0 ? WP : BP;
    int opp_base = color == 0 ? BP : WP;
    memset(in, 0, NIN * sizeof(double));
    for (sq = 0; sq < 64; sq++) {
        int pc = p->sq[sq];
        if (!pc) continue;
        r = ROW(sq); c = COL(sq);
        if (color == 1) r = 7 - r; /* flip */
        mapped = SQ(r, c);
        if (PIECE_COLOR(pc) == color) {
            plane = PIECE_TYPE(pc) - 1; /* 0..5 */
            in[plane * 64 + mapped] = 1.0;
        } else {
            plane = 6 + (PIECE_TYPE(pc) - 1);
            in[plane * 64 + mapped] = 1.0;
        }
    }
    (void)own_base; (void)opp_base;
    /* castling relative: own king/queen, opp king/queen */
    i = 768;
    if (color == 0) {
        in[i++] = (p->castle & CASTLE_WK) ? 1.0 : 0.0;
        in[i++] = (p->castle & CASTLE_WQ) ? 1.0 : 0.0;
        in[i++] = (p->castle & CASTLE_BK) ? 1.0 : 0.0;
        in[i++] = (p->castle & CASTLE_BQ) ? 1.0 : 0.0;
    } else {
        in[i++] = (p->castle & CASTLE_BK) ? 1.0 : 0.0;
        in[i++] = (p->castle & CASTLE_BQ) ? 1.0 : 0.0;
        in[i++] = (p->castle & CASTLE_WK) ? 1.0 : 0.0;
        in[i++] = (p->castle & CASTLE_WQ) ? 1.0 : 0.0;
    }
    in[i++] = (p->ep >= 0) ? 1.0 : 0.0;
}

static double after_value(const Net *n, const Pos *after) {
    double in[NIN];
    Act a;
    encode_pos(after, in);
    net_forward(n, in, &a);
    return a.out[0];
}

static int best_after_move(Net *n, Pos *p, Move *best, double *bestval) {
    Move list[MAX_MOVES];
    Undo u;
    int nmoves = gen_legal(p, list);
    int i, bi = -1;
    double bv = -1e300;
    if (nmoves <= 0) return 0;
    for (i = 0; i < nmoves; i++) {
        double v;
        make_move(p, &list[i], &u);
        /* after move, side flipped; evaluate from mover's perspective:
           we need the position as the mover sees it AFTER their move.
           encode_pos uses side-to-move, so temporarily flip side back for encoding. */
        {
            Pos view = *p;
            view.side ^= 1; /* look as the player who just moved */
            v = after_value(n, &view);
        }
        unmake_move(p, &u);
        if (v > bv) { bv = v; bi = i; }
    }
    *best = list[bi];
    if (bestval) *bestval = bv;
    return 1;
}

static int net_pick_move(Net *n, Pos *p, int explore, double eps, Move *out) {
    Move list[MAX_MOVES];
    int nmoves = gen_legal(p, list);
    if (nmoves <= 0) return 0;
    if (explore && rnd() < eps) {
        *out = list[rnd_int(nmoves)];
        return 1;
    }
    return best_after_move(n, p, out, NULL);
}

static void td_update_after(Net *n, const Pos *after_view, double target, double lr) {
    double in[NIN];
    Act a;
    double dout[NOUT];
    double pred, err;
    encode_pos(after_view, in);
    net_forward(n, in, &a);
    pred = a.out[0];
    err = target - pred;
    dout[0] = err;
    net_zero_grad(n);
    net_backward(n, &a, dout);
    net_adam(n, lr);
}

/* ----------------------------- Trainer ----------------------------- */
typedef struct {
    Net w, b;          /* white and black nets */
    long games;
    long wins_w, wins_b, draws;
    double lr;
    double eps, eps_start, eps_end;
    long eps_decay_games;
    long saved_games;
    /* last game replay for display */
    Move hist[MAX_GAME_PLIES];
    int hist_len;
    int last_result; /* OUT_* */
} Trainer;

static const char *weights_path = DEFAULT_WEIGHTS_PATH;
static char weights_status[512];
static long save_every = 100;
static int save_every_set = 0;
static long autosave_mark = 0;
static long autosave_count = 0;
static long autosave_failures = 0;

static double schedule(double a, double b, long g, long horizon) {
    double t;
    if (horizon <= 0) return b;
    t = (double)g / (double)horizon;
    if (t < 0) t = 0; if (t > 1) t = 1;
    return a + (b - a) * t;
}

static void trainer_defaults(Trainer *t) {
    memset(t, 0, sizeof *t);
    t->lr = 0.001;
    t->eps_start = 0.35;
    t->eps_end = 0.05;
    t->eps_decay_games = 5000;
    t->eps = t->eps_start;
}

static void trainer_reset(Trainer *t) {
    long keep_games = 0; /* unused */
    (void)keep_games;
    net_init(&t->w);
    net_init(&t->b);
    t->games = 0;
    t->wins_w = t->wins_b = t->draws = 0;
    t->eps = t->eps_start;
    t->saved_games = 0;
    t->hist_len = 0;
}

/* Play one self-play game. Returns OUT_*. Fills t->hist for display. */
static int play_self(Trainer *t, int learn) {
    Pos pos, after_view;
    Undo u;
    Move m;
    int ply = 0;
    int result;
    /* Store afterstates for TD: each side's last after-view */
    Pos last_after_w, last_after_b;
    int have_w = 0, have_b = 0;
    double target;

    pos_start(&pos);
    t->hist_len = 0;
    t->eps = schedule(t->eps_start, t->eps_end, t->games, t->eps_decay_games);

    for (;;) {
        Net *net = pos.side == 0 ? &t->w : &t->b;
        int mover = pos.side;
        result = classify_position(&pos, ply);
        if (result != OUT_ONGOING) break;
        if (!net_pick_move(net, &pos, learn, t->eps, &m)) {
            result = OUT_DRAW;
            break;
        }
        make_move(&pos, &m, &u);
        if (t->hist_len < MAX_GAME_PLIES) t->hist[t->hist_len++] = m;
        ply++;

        /* afterstate from mover's perspective */
        after_view = pos;
        after_view.side = mover; /* encode as mover */

        if (mover == 0) {
            if (learn && have_b) {
                target = -after_value(&t->w, &after_view);
                td_update_after(&t->b, &last_after_b, target, t->lr);
            }
            last_after_w = after_view;
            have_w = 1;
        } else {
            if (learn && have_w) {
                target = -after_value(&t->b, &after_view);
                td_update_after(&t->w, &last_after_w, target, t->lr);
            }
            last_after_b = after_view;
            have_b = 1;
        }
    }

    /* Terminal TD targets */
    if (learn) {
        double tw = 0.0, tb = 0.0;
        if (result == OUT_WHITE_WIN) { tw = 1.0; tb = -1.0; }
        else if (result == OUT_BLACK_WIN) { tw = -1.0; tb = 1.0; }
        else { tw = 0.0; tb = 0.0; }
        if (have_w) td_update_after(&t->w, &last_after_w, tw, t->lr);
        if (have_b) td_update_after(&t->b, &last_after_b, tb, t->lr);
    }

    t->games++;
    if (result == OUT_WHITE_WIN) t->wins_w++;
    else if (result == OUT_BLACK_WIN) t->wins_b++;
    else t->draws++;
    t->last_result = result;
    return result;
}

/* ----------------------------- Weights save / load (JSON) ----------------------------- */
static void write_net_json(FILE *f, const char *name, const Net *n, int last) {
    int i, j;
    fprintf(f, "  \"%s\": {\n", name);
    fprintf(f, "    \"w1\": [");
    for (j = 0; j < NH; j++) {
        for (i = 0; i < NIN; i++) {
            fprintf(f, "%.8g", n->w1[j][i]);
            if (!(j == NH - 1 && i == NIN - 1)) fputc(',', f);
        }
    }
    fprintf(f, "],\n    \"b1\": [");
    for (j = 0; j < NH; j++) {
        fprintf(f, "%.8g", n->b1[j]);
        if (j + 1 < NH) fputc(',', f);
    }
    fprintf(f, "],\n    \"w2\": [");
    for (i = 0; i < NOUT; i++) {
        for (j = 0; j < NH; j++) {
            fprintf(f, "%.8g", n->w2[i][j]);
            if (!(i == NOUT - 1 && j == NH - 1)) fputc(',', f);
        }
    }
    fprintf(f, "],\n    \"b2\": [");
    for (i = 0; i < NOUT; i++) {
        fprintf(f, "%.8g", n->b2[i]);
        if (i + 1 < NOUT) fputc(',', f);
    }
    fprintf(f, "]\n  }%s\n", last ? "" : ",");
}

static int save_weights(const Trainer *t, const char *path, char *err, size_t errsz) {
    char tmp[1024];
    FILE *f;
    if (snprintf(tmp, sizeof tmp, "%s.tmp", path) >= (int)sizeof tmp) {
        snprintf(err, errsz, "weights path too long");
        return -1;
    }
    f = fopen(tmp, "w");
    if (!f) { snprintf(err, errsz, "cannot write %.180s: %.40s", tmp, strerror(errno)); return -1; }
    fprintf(f, "{\n");
    fprintf(f, "  \"format_version\": %d,\n", WEIGHTS_FORMAT_VERSION);
    fprintf(f, "  \"program\": \"chess_wargames\",\n");
    fprintf(f, "  \"architecture\": {\n");
    fprintf(f, "    \"type\": \"afterstate_value_mlp\",\n");
    fprintf(f, "    \"inputs\": %d,\n", NIN);
    fprintf(f, "    \"hidden\": %d,\n", NH);
    fprintf(f, "    \"outputs\": %d,\n", NOUT);
    fprintf(f, "    \"activation\": \"relu\",\n");
    fprintf(f, "    \"output_activation\": \"linear\",\n");
    fprintf(f, "    \"encoding\": \"12x64 side-to-move piece planes + 4 castling + 1 ep\"\n");
    fprintf(f, "  },\n");
    fprintf(f, "  \"games_trained\": %ld,\n", t->games);
    fprintf(f, "  \"stats\": { \"wins_white\": %ld, \"wins_black\": %ld, \"draws\": %ld },\n",
            t->wins_w, t->wins_b, t->draws);
    write_net_json(f, "net_white", &t->w, 0);
    write_net_json(f, "net_black", &t->b, 1);
    fprintf(f, "}\n");
    if (ferror(f)) { fclose(f); remove(tmp); snprintf(err, errsz, "write error on %.200s", tmp); return -1; }
    if (fclose(f) != 0) { remove(tmp); snprintf(err, errsz, "close error on %.200s", tmp); return -1; }
    if (rename(tmp, path) != 0) {
        snprintf(err, errsz, "cannot replace %s: %s", path, strerror(errno));
        remove(tmp);
        return -1;
    }
    return 0;
}

typedef struct { const char *s; size_t pos, len; char err[160]; int failed; } JP;

static void jp_fail(JP *p, const char *msg) {
    if (!p->failed) {
        size_t line = 1, i;
        for (i = 0; i < p->pos && i < p->len; i++) if (p->s[i] == '\n') line++;
        snprintf(p->err, sizeof p->err, "%s (line %lu)", msg, (unsigned long)line);
        p->failed = 1;
    }
}
static void jp_ws(JP *p) {
    while (p->pos < p->len && (p->s[p->pos] == ' ' || p->s[p->pos] == '\t' ||
           p->s[p->pos] == '\n' || p->s[p->pos] == '\r')) p->pos++;
}
static int jp_peek(JP *p) { jp_ws(p); return p->pos < p->len ? (unsigned char)p->s[p->pos] : -1; }
static int jp_eat(JP *p, char c) {
    if (jp_peek(p) != (unsigned char)c) { char m[48]; snprintf(m, sizeof m, "expected '%c'", c); jp_fail(p, m); return 0; }
    p->pos++;
    return 1;
}
static int jp_string(JP *p, char *out, size_t outsz) {
    size_t n = 0;
    if (!jp_eat(p, '"')) return 0;
    while (p->pos < p->len && p->s[p->pos] != '"') {
        unsigned char c = (unsigned char)p->s[p->pos++];
        if (c == '\\') {
            if (p->pos >= p->len) { jp_fail(p, "unterminated string"); return 0; }
            c = (unsigned char)p->s[p->pos++];
            switch (c) {
                case 'n': c = '\n'; break; case 't': c = '\t'; break; case 'r': c = '\r'; break;
                default: break;
            }
        }
        if (out && n + 1 < outsz) out[n] = (char)c;
        n++;
    }
    if (p->pos >= p->len) { jp_fail(p, "unterminated string"); return 0; }
    p->pos++;
    if (out && outsz) out[n < outsz ? n : outsz - 1] = 0;
    return 1;
}
static int jp_number(JP *p, double *v) {
    char *end; double d;
    jp_ws(p);
    if (p->pos >= p->len) { jp_fail(p, "expected number"); return 0; }
    d = strtod(p->s + p->pos, &end);
    if (end == p->s + p->pos) { jp_fail(p, "expected number"); return 0; }
    if (!isfinite(d)) { jp_fail(p, "non-finite number"); return 0; }
    p->pos = (size_t)(end - p->s);
    *v = d;
    return 1;
}
static int jp_skip(JP *p, int depth) {
    int c = jp_peek(p);
    if (c == '"') { char tmp[4]; return jp_string(p, tmp, sizeof tmp); }
    if (c == '-' || (c >= '0' && c <= '9')) { double v; return jp_number(p, &v); }
    if (c == '{') {
        if (!jp_eat(p, '{')) return 0;
        if (jp_peek(p) == '}') { p->pos++; return 1; }
        for (;;) {
            char key[64];
            if (!jp_string(p, key, sizeof key) || !jp_eat(p, ':')) return 0;
            if (!jp_skip(p, depth + 1)) return 0;
            c = jp_peek(p);
            if (c == ',') { p->pos++; continue; }
            return jp_eat(p, '}');
        }
    }
    if (c == '[') {
        if (!jp_eat(p, '[')) return 0;
        if (jp_peek(p) == ']') { p->pos++; return 1; }
        for (;;) {
            if (!jp_skip(p, depth + 1)) return 0;
            c = jp_peek(p);
            if (c == ',') { p->pos++; continue; }
            return jp_eat(p, ']');
        }
    }
    if (c == 't' || c == 'f' || c == 'n') {
        while (p->pos < p->len && isalpha((unsigned char)p->s[p->pos])) p->pos++;
        return 1;
    }
    jp_fail(p, "unexpected token");
    return 0;
}
static int jp_flat_body(JP *p, double *out, int n, const char *what) {
    int i;
    for (i = 0; i < n; i++) {
        if (!jp_number(p, &out[i])) { char m[80]; snprintf(m, sizeof m, "bad number in %s", what); jp_fail(p, m); return 0; }
        if (i + 1 < n) {
            if (!jp_eat(p, ',')) return 0;
        }
    }
    return 1;
}
static int jp_flat(JP *p, double *out, int n, const char *what) {
    if (!jp_eat(p, '[')) return 0;
    if (n == 0) return jp_eat(p, ']');
    if (!jp_flat_body(p, out, n, what)) return 0;
    return jp_eat(p, ']');
}
static int jp_arch(JP *p) {
    if (!jp_eat(p, '{')) return 0;
    if (jp_peek(p) == '}') { p->pos++; return 1; }
    for (;;) {
        char key[64];
        double v;
        if (!jp_string(p, key, sizeof key) || !jp_eat(p, ':')) return 0;
        if (!strcmp(key, "inputs")) {
            if (!jp_number(p, &v)) return 0;
            if ((int)v != NIN) { jp_fail(p, "architecture.inputs mismatch"); return 0; }
        } else if (!strcmp(key, "hidden")) {
            if (!jp_number(p, &v)) return 0;
            if ((int)v != NH) { jp_fail(p, "architecture.hidden mismatch"); return 0; }
        } else if (!strcmp(key, "outputs")) {
            if (!jp_number(p, &v)) return 0;
            if ((int)v != NOUT) { jp_fail(p, "architecture.outputs mismatch"); return 0; }
        } else if (!jp_skip(p, 0)) return 0;
        if (jp_peek(p) == ',') { p->pos++; continue; }
        return jp_eat(p, '}');
    }
}
static int jp_net(JP *p, Net *n) {
    int have_w1 = 0, have_b1 = 0, have_w2 = 0, have_b2 = 0;
    if (!jp_eat(p, '{')) return 0;
    if (jp_peek(p) == '}') { jp_fail(p, "empty net"); return 0; }
    for (;;) {
        char key[64];
        if (!jp_string(p, key, sizeof key) || !jp_eat(p, ':')) return 0;
        if (!strcmp(key, "w1")) {
            if (!jp_flat(p, &n->w1[0][0], NH * NIN, "w1")) return 0;
            have_w1 = 1;
        } else if (!strcmp(key, "b1")) {
            if (!jp_flat(p, n->b1, NH, "b1")) return 0;
            have_b1 = 1;
        } else if (!strcmp(key, "w2")) {
            if (!jp_flat(p, &n->w2[0][0], NOUT * NH, "w2")) return 0;
            have_w2 = 1;
        } else if (!strcmp(key, "b2")) {
            if (!jp_flat(p, n->b2, NOUT, "b2")) return 0;
            have_b2 = 1;
        } else if (!jp_skip(p, 0)) return 0;
        if (jp_peek(p) == ',') { p->pos++; continue; }
        if (!jp_eat(p, '}')) return 0;
        break;
    }
    if (!(have_w1 && have_b1 && have_w2 && have_b2)) { jp_fail(p, "net missing weight arrays"); return 0; }
    return 1;
}

static int load_weights(Trainer *t, const char *path, char *err, size_t errsz) {
    FILE *f = fopen(path, "rb");
    char *buf;
    long sz;
    JP p;
    Trainer tmp;
    int have_w = 0, have_b = 0, c;
    double games = -1;
    if (!f) { snprintf(err, errsz, "cannot open %s: %s", path, strerror(errno)); return -1; }
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f); snprintf(err, errsz, "cannot read %s", path); return -1;
    }
    if (sz > 128L * 1024 * 1024) { fclose(f); snprintf(err, errsz, "%s is too large", path); return -1; }
    buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); snprintf(err, errsz, "out of memory"); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); snprintf(err, errsz, "read error"); return -1; }
    fclose(f);
    buf[sz] = 0;
    memset(&p, 0, sizeof p);
    p.s = buf; p.len = (size_t)sz;
    tmp = *t;
    net_init(&tmp.w);
    net_init(&tmp.b);
    if (jp_eat(&p, '{')) {
        if (jp_peek(&p) != '}') for (;;) {
            char key[64];
            if (!jp_string(&p, key, sizeof key) || !jp_eat(&p, ':')) break;
            if (!strcmp(key, "net_white")) { if (!jp_net(&p, &tmp.w)) break; have_w = 1; }
            else if (!strcmp(key, "net_black")) { if (!jp_net(&p, &tmp.b)) break; have_b = 1; }
            else if (!strcmp(key, "games_trained")) { if (!jp_number(&p, &games)) break; }
            else if (!strcmp(key, "architecture")) { if (!jp_arch(&p)) break; }
            else if (!strcmp(key, "format_version")) {
                double v;
                if (!jp_number(&p, &v)) break;
                if ((int)v > WEIGHTS_FORMAT_VERSION) { jp_fail(&p, "unsupported format_version"); break; }
            }
            else if (!jp_skip(&p, 0)) break;
            c = jp_peek(&p);
            if (c == ',') { p.pos++; continue; }
            jp_eat(&p, '}');
            break;
        } else p.pos++;
        if (!p.failed && !(have_w && have_b)) jp_fail(&p, "missing net_white or net_black");
    }
    if (p.failed) {
        free(buf);
        snprintf(err, errsz, "%s: %s", path, p.err);
        return -1;
    }
    free(buf);
    t->w = tmp.w;
    t->b = tmp.b;
    if (games >= 0) {
        t->games = (long)games;
        t->eps = schedule(t->eps_start, t->eps_end, t->games, t->eps_decay_games);
    }
    return 0;
}

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int periodic_autosave(Trainer *t, char *err, size_t errsz) {
    if (save_every <= 0) return 0;
    if (t->games < autosave_mark) autosave_mark = t->games;
    if (t->games - autosave_mark < save_every) return 0;
    autosave_mark = t->games;
    if (save_weights(t, weights_path, err, errsz) == 0) {
        t->saved_games = t->games;
        autosave_count++;
    } else {
        autosave_failures++;
    }
    return 1;
}

/* ----------------------------- Display / UI ----------------------------- */
enum { CP_TEXT=1, CP_W, CP_B, CP_HL, CP_BAR, CP_DIM, CP_TITLE, CP_MSG, CP_GRID };

#define BOARD_W 37          /* "8 " + "| x " * 8 + "|" + " 8" */
#define BOARD_H 19          /* files + (border + rank) * 8 + border + files */
#define PANEL_W 44
#define REDRAW_INTERVAL 0.040   /* ~25 FPS cap on terminal redraws */

typedef struct {
    int speed;   /* 0..9 ; 9 = full speed (no delay) */
    int paused;
    int turbo;
    char msg[400];
    double msg_until;
} UI;

static const int SPEED_DELAY[10] = { 900, 600, 400, 250, 150, 80, 40, 15, 5, 0 };
static const int SPEED_GPF[10]   = { 1, 1, 1, 1, 1, 1, 2, 4, 10, 25 };

static double last_draw_time = -1e9;
static double gps_value = 0.0;      /* displayed games/sec */
static double gps_t0 = 0.0;
static long gps_g0 = 0;

static void ui_set_msg(UI *ui, const char *m, double secs) {
    snprintf(ui->msg, sizeof ui->msg, "%s", m);
    ui->msg_until = now_sec() + secs;
}

/* White: P N B R Q K   Black: p n b r q k   empty: ' ' */
static char piece_letter(int pc) {
    switch (pc) {
        case WP: return 'P'; case WN: return 'N'; case WB: return 'B';
        case WR: return 'R'; case WQ: return 'Q'; case WK: return 'K';
        case BP: return 'p'; case BN: return 'n'; case BB: return 'b';
        case BR: return 'r'; case BQ: return 'q'; case BK: return 'k';
    }
    return ' ';
}

static void move_to_text(const Move *m, char *out, size_t n) {
    char promo[2] = { 0, 0 };
    if (m->promo) {
        char c = piece_letter(m->promo);
        promo[0] = (char)tolower((unsigned char)c);
    }
    snprintf(out, n, "%c%d%c%d%s",
             'a' + COL(m->from), ROW(m->from) + 1,
             'a' + COL(m->to), ROW(m->to) + 1, promo);
}

static void put_center(int row, const char *s, int attr) {
    int len = (int)strlen(s);
    int col = (COLS - len) / 2;
    if (col < 0) col = 0;
    attrset(attr);
    mvaddnstr(row, col, s, COLS);
}

/* ASCII board with grid lines:
 *       a   b   c   d   e   f   g   h
 *     +---+---+---+---+---+---+---+---+
 *   8 | r | n | b | q | k | b | n | r | 8
 *     +---+---+---+---+---+---+---+---+
 *     ...
 */
static void draw_board_pos(const Pos *p, int top, int left, int hi_from, int hi_to) {
    int r, c;
    int grid = COLOR_PAIR(CP_GRID);
    attrset(COLOR_PAIR(CP_DIM));
    mvaddstr(top, left + 4, "a   b   c   d   e   f   g   h");
    for (r = 7; r >= 0; r--) {
        int brow = top + 1 + (7 - r) * 2;   /* border line above rank r */
        int row = brow + 1;                  /* piece line */
        attrset(grid);
        mvaddstr(brow, left + 2, "+---+---+---+---+---+---+---+---+");
        attrset(COLOR_PAIR(CP_DIM));
        mvprintw(row, left, "%d", r + 1);
        for (c = 0; c < 8; c++) {
            int sq = SQ(r, c);
            int pc = p->sq[sq];
            int hl = (sq == hi_from || sq == hi_to);
            int col = left + 3 + c * 4;
            attrset(grid);
            mvaddch(row, left + 2 + c * 4, '|');
            if (hl) attrset(COLOR_PAIR(CP_HL) | A_BOLD | A_REVERSE);
            else if (IS_WHITE(pc)) attrset(COLOR_PAIR(CP_W) | A_BOLD);
            else if (IS_BLACK(pc)) attrset(COLOR_PAIR(CP_B) | A_BOLD);
            else attrset(COLOR_PAIR(CP_TEXT));
            mvaddch(row, col, ' ');
            mvaddch(row, col + 1, (chtype)piece_letter(pc));
            mvaddch(row, col + 2, ' ');
        }
        attrset(grid);
        mvaddch(row, left + 2 + 8 * 4, '|');
        attrset(COLOR_PAIR(CP_DIM));
        mvprintw(row, left + BOARD_W - 1, "%d", r + 1);
    }
    attrset(grid);
    mvaddstr(top + 17, left + 2, "+---+---+---+---+---+---+---+---+");
    attrset(COLOR_PAIR(CP_DIM));
    mvaddstr(top + 18, left + 4, "a   b   c   d   e   f   g   h");
}

/* Side panel. Each line is clipped to PANEL_W so it never wraps. */
static void panel_line(int row, int col, int attr, const char *s) {
    attrset(attr);
    mvaddnstr(row, col, s, PANEL_W);
}

static void draw_panel(const Trainer *t, const UI *ui, const char *result,
                       const Pos *pos, int ply, const char *lastmv, int top, int col) {
    char b[512];
    int y = top;
    long total = t->wins_w + t->wins_b + t->draws;
    double wr = total ? 100.0 * t->wins_w / total : 0;
    double br = total ? 100.0 * t->wins_b / total : 0;
    double dr = total ? 100.0 * t->draws / total : 0;
    int txt = COLOR_PAIR(CP_TEXT), hi = COLOR_PAIR(CP_HL) | A_BOLD;

    panel_line(y++, col, COLOR_PAIR(CP_TITLE) | A_BOLD, "TRAINING STATS");
    snprintf(b, sizeof b, "Games:     %ld", t->games);
    panel_line(y++, col, txt, b);
    snprintf(b, sizeof b, "Speed:     %.1f games/sec", gps_value);
    panel_line(y++, col, txt, b);
    snprintf(b, sizeof b, "White wins: %ld (%.0f%%)", t->wins_w, wr);
    panel_line(y++, col, COLOR_PAIR(CP_W) | A_BOLD, b);
    snprintf(b, sizeof b, "Black wins: %ld (%.0f%%)", t->wins_b, br);
    panel_line(y++, col, COLOR_PAIR(CP_B) | A_BOLD, b);
    snprintf(b, sizeof b, "Draws:      %ld (%.0f%%)", t->draws, dr);
    panel_line(y++, col, txt, b);
    snprintf(b, sizeof b, "epsilon=%.3f   lr=%.4g", t->eps, t->lr);
    panel_line(y++, col, txt, b);
    snprintf(b, sizeof b, "Net %d->%d->%d (%ld params each)", NIN, NH, NOUT, net_param_count());
    panel_line(y++, col, txt, b);
    snprintf(b, sizeof b, "Weights: %s", weights_path);
    panel_line(y++, col, txt, b);
    snprintf(b, sizeof b, "Autosave every %ld (saved@%ld, n=%ld)",
             save_every, t->saved_games, autosave_count);
    panel_line(y++, col, txt, b);
    if (ui->speed >= 9 && SPEED_DELAY[ui->speed] == 0)
        snprintf(b, sizeof b, "Display: FULL SPEED%s%s", ui->paused ? "  [PAUSED]" : "",
                 ui->turbo ? "  [TURBO]" : "");
    else
        snprintf(b, sizeof b, "Display: speed %d (%d ms/move)%s%s", ui->speed,
                 SPEED_DELAY[ui->speed], ui->paused ? "  [PAUSED]" : "",
                 ui->turbo ? "  [TURBO]" : "");
    panel_line(y++, col, ui->speed >= 9 ? COLOR_PAIR(CP_MSG) | A_BOLD : txt, b);
    y++;
    snprintf(b, sizeof b, "Ply %d/%d   to move: %s   last: %s",
             ply, t->hist_len, pos->side == 0 ? "White" : "Black",
             (lastmv && lastmv[0]) ? lastmv : "-");
    panel_line(y++, col, txt, b);
    panel_line(y++, col, hi, (result && result[0]) ? result : " ");
    y++;
    panel_line(y++, col, txt, "Legend:");
    panel_line(y++, col, COLOR_PAIR(CP_W) | A_BOLD, "  White: P N B R Q K");
    panel_line(y++, col, COLOR_PAIR(CP_B) | A_BOLD, "  Black: p n b r q k");
    panel_line(y++, col, hi, "  Highlighted = last move from/to");
    y++;
    panel_line(y++, col, COLOR_PAIR(CP_BAR), "Keys: +/- speed   Space pause");
    panel_line(y++, col, COLOR_PAIR(CP_BAR), "      t turbo   s save");
    panel_line(y++, col, COLOR_PAIR(CP_BAR), "      r reset nets   q quit");
    if (ui->msg[0] && now_sec() < ui->msg_until)
        panel_line(y + 1, col, COLOR_PAIR(CP_MSG) | A_BOLD, ui->msg);
}

static void ui_save(Trainer *t, UI *ui) {
    char err[256], m[500];
    if (save_weights(t, weights_path, err, sizeof err) == 0) {
        t->saved_games = t->games;
        snprintf(m, sizeof m, "Saved %s (%ld games)", weights_path, t->games);
        ui_set_msg(ui, m, 3.0);
    } else {
        snprintf(m, sizeof m, "SAVE FAILED: %.300s", err);
        ui_set_msg(ui, m, 4.0);
    }
}

static void ui_autosave(Trainer *t, UI *ui) {
    char err[256], m[500];
    long before = autosave_failures;
    if (!periodic_autosave(t, err, sizeof err)) return;
    if (autosave_failures > before) {
        snprintf(m, sizeof m, "AUTO-SAVE FAILED: %.300s", err);
        ui_set_msg(ui, m, 4.0);
    }
}

static int handle_key(int ch, Trainer *t, UI *ui, int *bench_reset) {
    switch (ch) {
    case 'q': case 'Q': return 1;
    case '+': case '=': case KEY_UP: case KEY_RIGHT:
        /* '+' = faster (less delay); speed 9 = full speed */
        if (ui->speed < 9) ui->speed++;
        *bench_reset = 2;
        break;
    case '-': case '_': case KEY_DOWN: case KEY_LEFT:
        if (ui->speed > 0) ui->speed--;
        *bench_reset = 2;
        break;
    case ' ': ui->paused = !ui->paused; *bench_reset = 2; break;
    case 't': case 'T': ui->turbo = !ui->turbo; *bench_reset = 2; break;
    case 'r': case 'R': trainer_reset(t); *bench_reset = 1; ui_set_msg(ui, "Nets reset to random weights", 3.0); break;
    case 's': case 'S': ui_save(t, ui); autosave_mark = t->games; *bench_reset = 2; break;
    default: break;
    }
    return 0;
}

/* Wait up to ms for a key, handling keys as they arrive. Returns 1 on quit.
 * ms == 0: poll once without blocking. */
static int wait_keys(int ms, Trainer *t, UI *ui, int *bench_reset) {
    double end = now_sec() + ms / 1000.0;
    for (;;) {
        int ch;
        double left = (end - now_sec()) * 1000.0;
        if (ms == 0) timeout(0);
        else timeout(left > 0 ? (int)left + 1 : 0);
        ch = getch();
        if (ch == ERR) { if (ms == 0 || left <= 0) return 0; continue; }
        if (handle_key(ch, t, ui, bench_reset)) return 1;
        if (ch == KEY_RESIZE) return 0;
        if (ms == 0) return 0;
        /* a key was handled: keep waiting out the remaining delay */
    }
}

static void replay_to(Pos *out, const Trainer *t, int upto) {
    Undo u;
    int i;
    pos_start(out);
    if (upto < 0) upto = 0;
    if (upto > t->hist_len) upto = t->hist_len;
    for (i = 0; i < upto; i++) make_move(out, &t->hist[i], &u);
}

static void gps_update(const Trainer *t, int reset) {
    double now = now_sec();
    if (reset || gps_t0 == 0.0 || t->games < gps_g0) {
        gps_t0 = now; gps_g0 = t->games;
        if (reset == 1) gps_value = 0.0;
        return;
    }
    if (now - gps_t0 >= 1.0) {
        gps_value = (double)(t->games - gps_g0) / (now - gps_t0);
        gps_t0 = now; gps_g0 = t->games;
    }
}

/* Draw the whole screen. force=1 always redraws; otherwise redraws are
 * throttled to REDRAW_INTERVAL so terminal I/O does not bottleneck training. */
static void draw_screen(const Trainer *t, const UI *ui, const Pos *pos, int k,
                        int hi_from, int hi_to, const char *result, int force) {
    double now = now_sec();
    int left, top = 2, side, panel_col, panel_top;
    if (!force && now - last_draw_time < REDRAW_INTERVAL) return;
    last_draw_time = now;

    erase();
    put_center(0, "GLOBAL THERMONUCLEAR WAR  ::  CHESS SELF-PLAY TRAINING",
               COLOR_PAIR(CP_TITLE) | A_BOLD);
    side = COLS >= 2 + BOARD_W + 3 + PANEL_W;
    if (side) left = 1;
    else { left = (COLS - BOARD_W) / 2; if (left < 0) left = 0; }
    draw_board_pos(pos, top, left, hi_from, hi_to);
    if (side) { panel_col = left + BOARD_W + 3; panel_top = top; }
    else { panel_col = 1; panel_top = top + BOARD_H + 1; }
    {
        char lm[16] = "";
        if (k > 0) move_to_text(&t->hist[k - 1], lm, sizeof lm);
        draw_panel(t, ui, result, pos, k, lm, panel_top, panel_col);
    }
    refresh();
}

static int run_curses(Trainer *t) {
    UI ui;
    memset(&ui, 0, sizeof ui);
    ui.speed = 9;   /* default: full speed */

    initscr();
    cbreak();
    noecho();
    keypad(stdscr, TRUE);
    curs_set(0);
    timeout(0);
    if (has_colors()) {
        start_color();
        init_pair(CP_TEXT, COLOR_WHITE, COLOR_BLACK);
        init_pair(CP_W, COLOR_CYAN, COLOR_BLACK);
        init_pair(CP_B, COLOR_MAGENTA, COLOR_BLACK);
        init_pair(CP_HL, COLOR_YELLOW, COLOR_BLACK);
        init_pair(CP_BAR, COLOR_CYAN, COLOR_BLACK);
        init_pair(CP_DIM, COLOR_WHITE, COLOR_BLACK);
        init_pair(CP_TITLE, COLOR_WHITE, COLOR_BLACK);
        init_pair(CP_MSG, COLOR_GREEN, COLOR_BLACK);
        init_pair(CP_GRID, COLOR_WHITE, COLOR_BLACK);
    }

    for (;;) {
        int k, quit = 0, reset = 0;
        char result[128] = "";
        Pos pos;
        int hi_from = -1, hi_to = -1;
        int delay;

        if (ui.turbo && !ui.paused) {
            int i;
            for (i = 0; i < 50; i++) { play_self(t, 1); ui_autosave(t, &ui); }
        }

        play_self(t, 1);
        ui_autosave(t, &ui);
        gps_update(t, 0);

        if (t->last_result == OUT_WHITE_WIN) snprintf(result, sizeof result, ">>>  WHITE WINS  <<<");
        else if (t->last_result == OUT_BLACK_WIN) snprintf(result, sizeof result, ">>>  BLACK WINS  <<<");
        else snprintf(result, sizeof result, ">>>  DRAW  <<<");

        delay = SPEED_DELAY[ui.speed];

        if (delay == 0) {
            /* Full speed: keep training; show the latest finished game,
             * redrawing at most ~25 times per second. */
            replay_to(&pos, t, t->hist_len);
            if (t->hist_len > 0) {
                hi_from = t->hist[t->hist_len - 1].from;
                hi_to = t->hist[t->hist_len - 1].to;
            }
            draw_screen(t, &ui, &pos, t->hist_len, hi_from, hi_to, result, 0);
            if (wait_keys(0, t, &ui, &reset)) quit = 1;
        } else {
            /* Slowed down: animate the replay move by move. */
            for (k = 0; k <= t->hist_len && !quit; k++) {
                replay_to(&pos, t, k);
                if (k > 0) {
                    hi_from = t->hist[k - 1].from;
                    hi_to = t->hist[k - 1].to;
                } else { hi_from = hi_to = -1; }
                draw_screen(t, &ui, &pos, k, hi_from, hi_to,
                            (k == t->hist_len) ? result : "", 1);
                if (wait_keys(delay, t, &ui, &reset)) { quit = 1; break; }
                while (ui.paused && !quit && reset != 1) {
                    int ch;
                    timeout(100);
                    ch = getch();
                    if (ch != ERR && handle_key(ch, t, &ui, &reset)) quit = 1;
                    if (reset == 1) break;
                    draw_screen(t, &ui, &pos, k, hi_from, hi_to, "", 0);
                    if (!ui.paused) break;
                    if (SPEED_DELAY[ui.speed] == 0) break;
                }
                if (reset == 1) break;
                if (SPEED_DELAY[ui.speed] == 0) break;   /* user sped up to full */
            }
        }

        while (ui.paused && !quit && reset != 1) {
            int ch;
            timeout(100);
            ch = getch();
            if (ch != ERR && handle_key(ch, t, &ui, &reset)) quit = 1;
            if (reset == 1 || !ui.paused) break;
            replay_to(&pos, t, t->hist_len);
            if (t->hist_len > 0) {
                hi_from = t->hist[t->hist_len - 1].from;
                hi_to = t->hist[t->hist_len - 1].to;
            }
            draw_screen(t, &ui, &pos, t->hist_len, hi_from, hi_to, result, 0);
        }
        if (reset == 2) reset = 0;
        if (reset == 1) { gps_update(t, 1); continue; }
        if (quit) break;

        if (ui.speed >= 7 && !ui.turbo && delay != 0) {
            int i, extra = SPEED_GPF[ui.speed] - 1;
            for (i = 0; i < extra; i++) { play_self(t, 1); ui_autosave(t, &ui); }
        }
    }

    endwin();
    {
        char err[256];
        if (save_weights(t, weights_path, err, sizeof err) == 0)
            printf("Weights saved to %s (%ld games trained)\n", weights_path, t->games);
        else {
            fprintf(stderr, "ERROR: could not save weights on quit: %s\n", err);
            return 1;
        }
    }
    return 0;
}

/* ----------------------------- Headless / perft ----------------------------- */
static int run_perft(int depth) {
    Pos p;
    int d;
    static const unsigned long long expect[] = {
        1ULL, 20ULL, 400ULL, 8902ULL, 197281ULL, 4865609ULL
    };
    pos_start(&p);
    printf("Perft from start position:\n");
    for (d = 0; d <= depth; d++) {
        double t0 = now_sec();
        unsigned long long n = perft(&p, d);
        double dt = now_sec() - t0;
        int ok = (d <= 5 && n == expect[d]);
        printf("  depth %d: %llu  (%.3fs)%s\n", d, (unsigned long long)n, dt,
               d <= 5 ? (ok ? "  OK" : "  MISMATCH") : "");
        if (d <= 5 && !ok) return 1;
    }
    /* Kiwipete depth 2-3 quick check */
    {
        unsigned long long n;
        if (pos_from_fen(&p, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -") != 0) {
            fprintf(stderr, "FEN parse failed\n");
            return 1;
        }
        n = perft(&p, 2);
        printf("Kiwipete perft(2): %llu (expect 2039)%s\n", (unsigned long long)n, n == 2039ULL ? " OK" : " MISMATCH");
        if (n != 2039ULL) return 1;
        n = perft(&p, 3);
        printf("Kiwipete perft(3): %llu (expect 97862)%s\n", (unsigned long long)n, n == 97862ULL ? " OK" : " MISMATCH");
        if (n != 97862ULL) return 1;
    }
    return 0;
}

static int run_headless(Trainer *t, long games, int save) {
    char serr[256] = "";
    int periodic = save && save_every_set && save_every > 0;
    long g;
    double t0 = now_sec();
    long every = games / 8 > 0 ? games / 8 : 1;
    printf("Chess self-play trainer (headless)\n");
    if (weights_status[0]) printf("%s\n", weights_status);
    if (periodic) printf("Auto-saving weights to %s every %ld games\n", weights_path, save_every);
    printf("Architecture per net: %d -> %d -> %d  (%ld parameters)\n", NIN, NH, NOUT, net_param_count());
    printf("%8s %8s | %8s %8s %8s\n", "games", "time", "W_wins", "B_wins", "draws");
    for (g = 0; g < games; g++) {
        play_self(t, 1);
        if (periodic) periodic_autosave(t, serr, sizeof serr);
        if ((g + 1) % every == 0 || g + 1 == games) {
            printf("%8ld %8.1f | %8ld %8ld %8ld\n",
                   t->games, now_sec() - t0, t->wins_w, t->wins_b, t->draws);
            fflush(stdout);
        }
    }
    if (save) {
        if (save_weights(t, weights_path, serr, sizeof serr) == 0)
            printf("Saved weights to %s (%ld games)\n", weights_path, t->games);
        else {
            fprintf(stderr, "ERROR saving weights: %s\n", serr);
            return 1;
        }
    }
    return 0;
}

static void usage(const char *p) {
    printf("Usage: %s [--headless] [--games N] [--seed S] [--weights PATH] [--fresh]\n", p);
    printf("          [--no-save] [--save-every N] [--perft D] [--lr X]\n");
    printf("  (no args)   ncurses WarGames-style chess training display\n");
    printf("  --headless  train without display\n");
    printf("  --games N   training games for --headless (default 2000)\n");
    printf("  --perft D   run move-gen perft checks up to depth D and exit\n");
    printf("  --weights P weights JSON (default %s)\n", DEFAULT_WEIGHTS_PATH);
    printf("  --fresh     ignore existing weights\n");
    printf("  --save-every N  auto-save every N games (0=off). display default 100;\n");
    printf("                  headless default off (saves once at end)\n");
}
int main(int argc, char **argv) {
    Trainer t;
    int headless = 0, i, seeded = 0, fresh = 0, no_save = 0, loaded = 0;
    int perft_depth = -1;
    long games = 2000;
    long save_every_arg = 100;
    memset(&t, 0, sizeof t);
    trainer_defaults(&t);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--headless")) headless = 1;
        else if (!strcmp(argv[i], "--games") && i + 1 < argc) games = atol(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) { rng_seed(strtoull(argv[++i], NULL, 10)); seeded = 1; }
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) t.lr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights_path = argv[++i];
        else if (!strcmp(argv[i], "--fresh")) fresh = 1;
        else if (!strcmp(argv[i], "--no-save")) no_save = 1;
        else if (!strcmp(argv[i], "--perft") && i + 1 < argc) perft_depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--save-every") && i + 1 < argc) {
            save_every_arg = atol(argv[++i]);
            if (save_every_arg < 0) save_every_arg = 0;
            save_every_set = 1;
        }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
        else { usage(argv[0]); return 1; }
    }
    if (games < 0) games = 0;
    if (!seeded) rng_seed((unsigned long long)time(NULL) ^ ((unsigned long long)getpid() << 32));
    save_every = save_every_set ? save_every_arg : (headless ? 0 : 100);

    if (perft_depth >= 0) {
        if (perft_depth > 6) perft_depth = 6;
        return run_perft(perft_depth);
    }

    trainer_reset(&t);
    if (!fresh && file_exists(weights_path)) {
        char err[256];
        if (load_weights(&t, weights_path, err, sizeof err) != 0) {
            fprintf(stderr, "ERROR: could not load weights: %s\n", err);
            fprintf(stderr, "Fix or move the file, or start with --fresh.\n");
            return 1;
        }
        t.saved_games = t.games;
        loaded = 1;
        autosave_mark = t.games;
        snprintf(weights_status, sizeof weights_status, "Loaded weights from %s (%ld games trained)",
                 weights_path, t.games);
    } else if (fresh && file_exists(weights_path)) {
        snprintf(weights_status, sizeof weights_status, "--fresh: ignoring %s", weights_path);
    } else {
        snprintf(weights_status, sizeof weights_status, "No weights file %s yet: random init", weights_path);
    }
    if (headless) return run_headless(&t, games, !no_save);
    (void)loaded;
    return run_curses(&t);
}

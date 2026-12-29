/*
 * chess_rules.h — Self-contained, perft-verified FIDE chess rules engine (C11).
 *
 * Board square indexing: sq = rank * 8 + file
 *   rank 0 = rank '1' (White back rank), rank 7 = rank '8' (Black back rank)
 *   file 0 = file 'a', file 7 = file 'h'
 *   a1 = 0, h1 = 7, a8 = 56, h8 = 63
 */
#ifndef CHESS_RULES_H
#define CHESS_RULES_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CHESS_MAX_MOVES   256
#define CHESS_MAX_HISTORY 1024
#define CHESS_START_FEN   "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

enum {
    CHESS_EMPTY = 0,
    CHESS_WP = 1, CHESS_WN = 2, CHESS_WB = 3, CHESS_WR = 4, CHESS_WQ = 5, CHESS_WK = 6,
    CHESS_BP = 7, CHESS_BN = 8, CHESS_BB = 9, CHESS_BR = 10, CHESS_BQ = 11, CHESS_BK = 12
};

enum {
    CHESS_WHITE = 0,
    CHESS_BLACK = 1
};

enum {
    CHESS_CASTLE_WK = 1,
    CHESS_CASTLE_WQ = 2,
    CHESS_CASTLE_BK = 4,
    CHESS_CASTLE_BQ = 8
};

enum {
    CHESS_MOVE_NONE     = 0,
    CHESS_MOVE_EP       = 1,
    CHESS_MOVE_CASTLE_K = 2,
    CHESS_MOVE_CASTLE_Q = 4,
    CHESS_MOVE_DBL_PAWN = 8
};

typedef enum {
    CHESS_STATUS_ONGOING = 0,
    CHESS_STATUS_CHECKMATE = 1,
    CHESS_STATUS_STALEMATE = 2,
    CHESS_STATUS_FIFTY_MOVE = 3,
    CHESS_STATUS_INSUFFICIENT_MATERIAL = 4,
    CHESS_STATUS_THREEFOLD = 5
} ChessStatus;

typedef struct {
    int from;   /* 0..63 */
    int to;     /* 0..63 */
    int promo;  /* 0 or CHESS_WN..CHESS_WQ / CHESS_BN..CHESS_BQ */
    int flags;  /* CHESS_MOVE_* */
} ChessMove;

typedef struct {
    int sq[64];
    int side;       /* CHESS_WHITE (0) or CHESS_BLACK (1) */
    int castle;     /* bitmask of CHESS_CASTLE_* */
    int ep;         /* en passant target square 0..63, or -1 */
    int halfmove;   /* halfmove clock for 50-move rule */
    int fullmove;   /* starts at 1, increments after Black moves */
    int ply;        /* half-moves played since board init/load */
    uint64_t history_hashes[CHESS_MAX_HISTORY];
    int history_len;
} ChessBoard;

typedef struct {
    int captured;
    int castle;
    int ep;
    int halfmove;
    int fullmove;
    int ply;
    int history_len;
} ChessUndo;

static inline int chess_sq(int rank, int file) { return (rank << 3) | file; }
static inline int chess_rank(int sq) { return sq >> 3; }
static inline int chess_file(int sq) { return sq & 7; }
static inline int chess_piece_color(int pc) { return pc == 0 ? -1 : (pc <= CHESS_WK ? CHESS_WHITE : CHESS_BLACK); }
static inline int chess_piece_type(int pc) { return pc == 0 ? 0 : (pc <= CHESS_WK ? pc : pc - 6); }

/* Initialize to standard starting position. */
void chess_board_init(ChessBoard *b);

/* Load position from FEN string. Returns 0 on success, -1 on invalid FEN. */
int chess_board_from_fen(ChessBoard *b, const char *fen);

/* Export position to FEN string. Returns length written, or -1 if buf too small. */
int chess_board_to_fen(const ChessBoard *b, char *buf, size_t buf_size);

/* Compute 64-bit position hash (pieces + side + castle + ep) for repetition detection. */
uint64_t chess_board_hash(const ChessBoard *b);

/* Attack & check queries. */
int chess_sq_attacked(const ChessBoard *b, int sq, int by_color);
int chess_in_check(const ChessBoard *b, int color);

/* Generate all legal moves into out[CHESS_MAX_MOVES]. Returns count. */
int chess_gen_legal(ChessBoard *b, ChessMove out[CHESS_MAX_MOVES]);

/* Low-level make/unmake (for search / perft). */
void chess_make_move(ChessBoard *b, const ChessMove *m, ChessUndo *u);
void chess_unmake_move(ChessBoard *b, const ChessMove *m, const ChessUndo *u);

/* Format a move as UCI string (e.g. "e2e4", "e7e8q"). */
void chess_move_to_uci(const ChessMove *m, char out[6]);

/* Parse a UCI move string and validate it is legal on board b.
 * Returns 0 and fills *out on success, -1 if malformed or illegal. */
int chess_parse_uci(ChessBoard *b, const char *uci, ChessMove *out);

/* Apply a UCI move if legal. Returns 0 on success, -1 if illegal. */
int chess_apply_uci(ChessBoard *b, const char *uci);

/* Turn timeout (lose-your-turn) result codes. */
enum {
    CHESS_PASS_OK = 0,               /* Turn forfeited; side flipped */
    CHESS_PASS_IN_CHECK_LOSS = 1,    /* Side to move is in check -> instant loss */
    CHESS_PASS_INVALID = -1          /* Invalid board pointer */
};

/* Apply a turn timeout (lose-your-turn pass) for b->side.
 * If b->side is currently in check, passing is illegal: board is unchanged and
 * CHESS_PASS_IN_CHECK_LOSS (1) is returned so both sides end the game cleanly.
 * Otherwise flips b->side, clears b->ep, increments b->halfmove and b->ply
 * (and b->fullmove if Black lost its turn), records history hash, and returns
 * CHESS_PASS_OK (0). */
int chess_apply_turn_timeout(ChessBoard *b);

/* Game status & result helpers. */
int chess_is_insufficient_material(const ChessBoard *b);
int chess_is_threefold(const ChessBoard *b);
ChessStatus chess_status(ChessBoard *b);

/* Returns "1-0", "0-1", "1/2-1/2", or "*" for ongoing. */
const char *chess_result_str(ChessBoard *b);

/* Returns protocol reason string ("checkmate", "stalemate", "fifty_move",
 * "insufficient_material", "threefold", or "" if ongoing). */
const char *chess_reason_str(ChessStatus status);

/* Perft node count at given depth (for engine verification). */
uint64_t chess_perft(ChessBoard *b, int depth);

/* Print an ASCII representation of the board to buf (optional helper). */
int chess_board_to_ascii(const ChessBoard *b, char *buf, size_t buf_size);

#ifdef __cplusplus
}
#endif

#endif /* CHESS_RULES_H */

/*
 * chess_duel.h — High-level chessduel/1 protocol and match runner over shortMSG.
 *
 * Plug in your own AI with a single callback:
 *   int my_ai(const ChessBoard *board, char out_uci[6], void *user_ctx);
 */
#ifndef CHESS_DUEL_H
#define CHESS_DUEL_H

#include "chess_rules.h"
#include "shortmsg_client.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CHESS_DUEL_PROTO "chessduel/1"

typedef enum {
    CD_MSG_UNKNOWN = 0,
    CD_MSG_CHALLENGE,
    CD_MSG_ACCEPT,
    CD_MSG_MOVE,
    CD_MSG_GAMEOVER,
    CD_MSG_RESIGN,
    CD_MSG_REMATCH
} ChessDuelMsgType;

typedef struct {
    ChessDuelMsgType type;
    char game_id[64];
    char host_color[16];     /* challenge: "white" | "black" | "random" */
    char fen[128];           /* challenge (optional) / move */
    char time_control[32];   /* challenge (optional) */
    char white[64];          /* accept */
    char black[64];          /* accept */
    int ply;                 /* move */
    char uci[8];             /* move */
    char result[16];         /* gameover: "1-0" | "0-1" | "1/2-1/2" */
    char reason[32];         /* gameover */
    char new_game_id[64];    /* rematch */
    int swap_colors;         /* rematch: 0 or 1 */
} ChessDuelMsg;

/*
 * Pluggable AI callback.
 * Given the current board (read-only), write your chosen legal UCI move into
 * out_uci (e.g. "e2e4", "e7e8q") and return 0. Return non-zero to resign.
 */
typedef int (*ChessMoveCallback)(const ChessBoard *board, char out_uci[6], void *user_ctx);

/* Optional event observer (for logging or UI). */
typedef void (*ChessEventCallback)(const char *event, const ChessBoard *board, const char *detail, void *user_ctx);

typedef struct {
    int is_host;             /* 1 = send challenge; 0 = wait for challenge */
    const char *opponent_md5;/* required for host; optional filter for guest */
    const char *game_id;     /* required for host (e.g. "match-001"); optional for guest */
    const char *host_color;  /* host: "white", "black", or "random" (default "white") */
    const char *start_fen;   /* host: optional custom FEN (NULL = standard startpos) */
    const char *time_control;/* host: optional (NULL = "none") */
    int max_plies;           /* safety cap (0 = no cap; e.g. 400) */
    double poll_wait_sec;    /* long-poll wait per iteration (<= 0 uses client default) */
    int verbose;             /* 1 = print match progress to stdout */
    ChessEventCallback on_event;
    void *event_ctx;
} ChessDuelOptions;

typedef struct {
    char game_id[64];
    char white_md5[64];
    char black_md5[64];
    int my_color;            /* CHESS_WHITE or CHESS_BLACK */
    char result[16];         /* "1-0", "0-1", "1/2-1/2" */
    char reason[32];
    int plies_played;
    char final_fen[128];
} ChessDuelResult;

/* Protocol encoding & decoding (chessduel/1 JSON). */
int chess_duel_encode(const ChessDuelMsg *msg, char *buf, size_t buf_size);
int chess_duel_decode(const char *json_text, ChessDuelMsg *out);

/* Compare two FEN strings for board-state parity (first 4 fields: pieces, side, castle, ep).
 * Returns 1 if equal, 0 if mismatched. */
int chess_duel_fen_core_equal(const char *fen_a, const char *fen_b);

/* Run a complete chess match over shortMSG. Returns 0 on normal completion, negative on transport error. */
int chess_duel_run(ShortMsgClient *client,
                   const ChessDuelOptions *opts,
                   ChessMoveCallback choose_move,
                   void *ai_ctx,
                   ChessDuelResult *out_result);

#ifdef __cplusplus
}
#endif

#endif /* CHESS_DUEL_H */

/*
 * chess_duel.h — High-level chessduel/2 protocol and match runner over shortMSG.
 *
 * Protocol v2 adds:
 *   - Strict protocol version matching ("chessduel/2") with explicit mismatch errors
 *   - 2.0-second per-move turn timeout (lose-your-turn pass; timeout in check = instant loss)
 *   - Lightweight NTP-style clock synchronization (t0/t1/t2/t3 -> rtt_ms, clock_offset_ms)
 *
 * Plug in your own AI with a single callback:
 *   int my_ai(const ChessBoard *board, char out_uci[6], void *user_ctx);
 */
#ifndef CHESS_DUEL_H
#define CHESS_DUEL_H

#include "chess_rules.h"
#include "shortmsg_client.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CHESS_DUEL_PROTO            "chessduel/2"
#define CHESS_DUEL_TURN_TIMEOUT_MS  2000

/* Decode return codes */
#define CHESS_DUEL_DECODE_OK             0
#define CHESS_DUEL_DECODE_ERR           -1
#define CHESS_DUEL_DECODE_PROTO_MISMATCH -2

typedef enum {
    CD_MSG_UNKNOWN = 0,
    CD_MSG_CHALLENGE,
    CD_MSG_ACCEPT,
    CD_MSG_MOVE,
    CD_MSG_TIMEOUT,
    CD_MSG_SYNC,
    CD_MSG_SYNC_ACK,
    CD_MSG_PROTO_ERROR,
    CD_MSG_GAMEOVER,
    CD_MSG_RESIGN,
    CD_MSG_REMATCH
} ChessDuelMsgType;

typedef struct {
    ChessDuelMsgType type;
    char proto[32];          /* decoded proto string (populated even on PROTO_MISMATCH) */
    char game_id[64];
    char host_color[16];     /* challenge: "white" | "black" | "random" */
    char fen[128];           /* challenge (optional) / move / timeout */
    char time_control[32];   /* challenge (optional) */
    int turn_timeout_ms;     /* challenge (default CHESS_DUEL_TURN_TIMEOUT_MS = 2000) */
    char white[64];          /* accept */
    char black[64];          /* accept */
    int ply;                 /* move / timeout */
    char uci[8];             /* move */
    char timed_out_side[16]; /* timeout: "white" | "black" */
    int in_check_forfeit;    /* timeout: 1 if timed out in check (instant loss), 0 if lost turn */
    int elapsed_ms;          /* timeout: elapsed turn ms */
    int64_t sent_ms;         /* challenge / accept / move / timeout: sender Unix epoch ms */
    int64_t turn_deadline_ms;/* move: sender-clock deadline ms (optional) */
    int64_t t0;              /* sync / sync_ack / accept: initiator send ms */
    int64_t t1;              /* sync_ack / accept: peer receive ms */
    int64_t t2;              /* sync_ack / accept: peer reply ms */
    char expected_proto[32]; /* proto_error */
    char received_proto[32]; /* proto_error */
    char error_msg[160];     /* proto_error */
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
    const char *time_control;/* host: optional (NULL = "2s/move") */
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
    int64_t rtt_ms;
    int64_t clock_offset_ms;
} ChessDuelResult;

/* Current Unix epoch time in milliseconds. */
int64_t chess_duel_now_ms(void);

/* Compute NTP-style RTT and clock offset from 4 timestamps (ms):
 *   rtt_ms          = max(0, (t3 - t0) - (t2 - t1))
 *   clock_offset_ms = ((t1 - t0) + (t2 - t3)) / 2
 * where remote_clock ~= local_clock + clock_offset_ms. */
void chess_duel_compute_clock_sync(int64_t t0, int64_t t1, int64_t t2, int64_t t3,
                                   int64_t *out_rtt_ms, int64_t *out_offset_ms);

/* Protocol encoding & decoding (chessduel/2 JSON).
 * chess_duel_decode returns:
 *   CHESS_DUEL_DECODE_OK (0)              on valid chessduel/2 message
 *   CHESS_DUEL_DECODE_PROTO_MISMATCH (-2) if JSON has a different "proto" (out->proto populated)
 *   CHESS_DUEL_DECODE_ERR (-1)            on non-chess / malformed JSON */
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

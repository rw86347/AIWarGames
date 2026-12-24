/*
 * chess_duel.c — chessduel/2 protocol encode/decode, NTP clock sync,
 * 2.0-second turn timeout handling, and match runner over shortMSG.
 */
#include "chess_duel.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

/* ---------------- Time & Clock Sync Helpers ---------------- */

int64_t chess_duel_now_ms(void) {
    struct timeval tv;
    if (gettimeofday(&tv, NULL) != 0) {
        return (int64_t)time(NULL) * 1000LL;
    }
    return (int64_t)tv.tv_sec * 1000LL + (int64_t)(tv.tv_usec / 1000);
}

void chess_duel_compute_clock_sync(int64_t t0, int64_t t1, int64_t t2, int64_t t3,
                                   int64_t *out_rtt_ms, int64_t *out_offset_ms) {
    int64_t rtt = (t3 - t0) - (t2 - t1);
    if (rtt < 0) rtt = 0;
    int64_t offset = ((t1 - t0) + (t2 - t3)) / 2;
    if (out_rtt_ms) *out_rtt_ms = rtt;
    if (out_offset_ms) *out_offset_ms = offset;
}

/* ---------------- Minimal safe JSON helpers ---------------- */

static int json_escape(const char *src, char *dst, size_t dst_size) {
    size_t j = 0;
    if (!src) src = "";
    for (size_t i = 0; src[i]; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (j + 2 >= dst_size) return -1;
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c >= 0x20) {
            if (j + 1 >= dst_size) return -1;
            dst[j++] = (char)c;
        }
    }
    if (j >= dst_size) return -1;
    dst[j] = '\0';
    return (int)j;
}

static const char *find_json_key(const char *json, const char *key) {
    char pat[80];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += strlen(pat);
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == ':') {
            p++;
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            return p;
        }
    }
    return NULL;
}

static int json_get_string(const char *json, const char *key, char *out, size_t out_size) {
    const char *p = find_json_key(json, key);
    if (!p || *p != '"') return 0;
    p++;
    size_t j = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            if (j + 1 < out_size) out[j++] = c;
        } else {
            if (j + 1 < out_size) out[j++] = *p;
        }
        p++;
    }
    if (*p != '"') return 0;
    out[j] = '\0';
    return 1;
}

static int json_get_int(const char *json, const char *key, int *out) {
    const char *p = find_json_key(json, key);
    if (!p) return 0;
    if (*p != '-' && !isdigit((unsigned char)*p)) return 0;
    *out = (int)strtol(p, NULL, 10);
    return 1;
}

static int json_get_int64(const char *json, const char *key, int64_t *out) {
    const char *p = find_json_key(json, key);
    if (!p) return 0;
    if (*p != '-' && !isdigit((unsigned char)*p)) return 0;
    *out = (int64_t)strtoll(p, NULL, 10);
    return 1;
}

static int json_get_bool(const char *json, const char *key, int *out) {
    const char *p = find_json_key(json, key);
    if (!p) return 0;
    if (strncmp(p, "true", 4) == 0) { *out = 1; return 1; }
    if (strncmp(p, "false", 5) == 0) { *out = 0; return 1; }
    return 0;
}

int chess_duel_encode(const ChessDuelMsg *msg, char *buf, size_t buf_size) {
    if (!msg || !buf || buf_size < 64) return -1;
    char gid[128], e1[256], e2[256], e3[256];
    if (json_escape(msg->game_id, gid, sizeof(gid)) < 0) return -1;

    int n = -1;
    switch (msg->type) {
        case CD_MSG_CHALLENGE: {
            const char *hc = msg->host_color[0] ? msg->host_color : "white";
            const char *fen = msg->fen[0] ? msg->fen : CHESS_START_FEN;
            const char *tc = msg->time_control[0] ? msg->time_control : "2s/move";
            int timeout_ms = msg->turn_timeout_ms > 0 ? msg->turn_timeout_ms : CHESS_DUEL_TURN_TIMEOUT_MS;
            json_escape(hc, e1, sizeof(e1));
            json_escape(fen, e2, sizeof(e2));
            json_escape(tc, e3, sizeof(e3));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"challenge\","
                "\"host_color\":\"%s\",\"fen\":\"%s\",\"time_control\":\"%s\","
                "\"turn_timeout_ms\":%d,\"sent_ms\":%" PRId64 "}",
                CHESS_DUEL_PROTO, gid, e1, e2, e3, timeout_ms, msg->sent_ms);
            break;
        }
        case CD_MSG_ACCEPT: {
            json_escape(msg->white, e1, sizeof(e1));
            json_escape(msg->black, e2, sizeof(e2));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"accept\","
                "\"white\":\"%s\",\"black\":\"%s\","
                "\"t0\":%" PRId64 ",\"t1\":%" PRId64 ",\"t2\":%" PRId64 "}",
                CHESS_DUEL_PROTO, gid, e1, e2, msg->t0, msg->t1, msg->t2);
            break;
        }
        case CD_MSG_MOVE: {
            json_escape(msg->uci, e1, sizeof(e1));
            json_escape(msg->fen, e2, sizeof(e2));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"move\","
                "\"ply\":%d,\"uci\":\"%s\",\"fen\":\"%s\","
                "\"sent_ms\":%" PRId64 ",\"turn_deadline_ms\":%" PRId64 "}",
                CHESS_DUEL_PROTO, gid, msg->ply, e1, e2, msg->sent_ms, msg->turn_deadline_ms);
            break;
        }
        case CD_MSG_TIMEOUT: {
            const char *side = msg->timed_out_side[0] ? msg->timed_out_side : "white";
            int elapsed = msg->elapsed_ms > 0 ? msg->elapsed_ms : CHESS_DUEL_TURN_TIMEOUT_MS;
            json_escape(side, e1, sizeof(e1));
            json_escape(msg->fen, e2, sizeof(e2));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"timeout\","
                "\"ply\":%d,\"timed_out_side\":\"%s\",\"in_check_forfeit\":%s,"
                "\"fen\":\"%s\",\"sent_ms\":%" PRId64 ",\"elapsed_ms\":%d}",
                CHESS_DUEL_PROTO, gid, msg->ply, e1,
                msg->in_check_forfeit ? "true" : "false",
                e2, msg->sent_ms, elapsed);
            break;
        }
        case CD_MSG_SYNC: {
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"sync\","
                "\"t0\":%" PRId64 "}",
                CHESS_DUEL_PROTO, gid, msg->t0);
            break;
        }
        case CD_MSG_SYNC_ACK: {
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"sync_ack\","
                "\"t0\":%" PRId64 ",\"t1\":%" PRId64 ",\"t2\":%" PRId64 "}",
                CHESS_DUEL_PROTO, gid, msg->t0, msg->t1, msg->t2);
            break;
        }
        case CD_MSG_PROTO_ERROR: {
            const char *exp = msg->expected_proto[0] ? msg->expected_proto : CHESS_DUEL_PROTO;
            const char *rec = msg->received_proto[0] ? msg->received_proto : "unknown";
            const char *err = msg->error_msg[0] ? msg->error_msg : "Protocol version mismatch";
            json_escape(exp, e1, sizeof(e1));
            json_escape(rec, e2, sizeof(e2));
            json_escape(err, e3, sizeof(e3));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"proto_error\","
                "\"expected_proto\":\"%s\",\"received_proto\":\"%s\",\"error\":\"%s\"}",
                CHESS_DUEL_PROTO, gid, e1, e2, e3);
            break;
        }
        case CD_MSG_GAMEOVER: {
            json_escape(msg->result, e1, sizeof(e1));
            json_escape(msg->reason, e2, sizeof(e2));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"gameover\","
                "\"result\":\"%s\",\"reason\":\"%s\"}",
                CHESS_DUEL_PROTO, gid, e1, e2);
            break;
        }
        case CD_MSG_RESIGN: {
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"resign\"}",
                CHESS_DUEL_PROTO, gid);
            break;
        }
        case CD_MSG_REMATCH: {
            json_escape(msg->new_game_id, e1, sizeof(e1));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"rematch\","
                "\"new_game_id\":\"%s\",\"swap_colors\":%s}",
                CHESS_DUEL_PROTO, gid, e1, msg->swap_colors ? "true" : "false");
            break;
        }
        default:
            return -1;
    }
    return (n > 0 && (size_t)n < buf_size) ? n : -1;
}

int chess_duel_decode(const char *json_text, ChessDuelMsg *out) {
    if (!json_text || !out) return CHESS_DUEL_DECODE_ERR;
    memset(out, 0, sizeof(*out));

    /* Quick reject non-JSON messages */
    while (*json_text == ' ' || *json_text == '\t' || *json_text == '\r' || *json_text == '\n') json_text++;
    if (*json_text != '{') return CHESS_DUEL_DECODE_ERR;

    if (!json_get_string(json_text, "proto", out->proto, sizeof(out->proto))) {
        return CHESS_DUEL_DECODE_ERR;
    }
    /* Capture game_id if present even on version mismatch */
    json_get_string(json_text, "game_id", out->game_id, sizeof(out->game_id));

    if (strcmp(out->proto, CHESS_DUEL_PROTO) != 0) {
        if (strncmp(out->proto, "chessduel/", 10) == 0) {
            return CHESS_DUEL_DECODE_PROTO_MISMATCH;
        }
        return CHESS_DUEL_DECODE_ERR;
    }

    char type_str[32] = {0};
    if (!json_get_string(json_text, "type", type_str, sizeof(type_str))) {
        return CHESS_DUEL_DECODE_ERR;
    }

    /* proto_error is allowed to have an empty game_id */
    if (strcmp(type_str, "proto_error") == 0) {
        out->type = CD_MSG_PROTO_ERROR;
        json_get_string(json_text, "expected_proto", out->expected_proto, sizeof(out->expected_proto));
        json_get_string(json_text, "received_proto", out->received_proto, sizeof(out->received_proto));
        json_get_string(json_text, "error", out->error_msg, sizeof(out->error_msg));
        return CHESS_DUEL_DECODE_OK;
    }

    if (!out->game_id[0]) return CHESS_DUEL_DECODE_ERR;

    if (strcmp(type_str, "challenge") == 0) {
        out->type = CD_MSG_CHALLENGE;
        json_get_string(json_text, "host_color", out->host_color, sizeof(out->host_color));
        json_get_string(json_text, "fen", out->fen, sizeof(out->fen));
        json_get_string(json_text, "time_control", out->time_control, sizeof(out->time_control));
        if (!json_get_int(json_text, "turn_timeout_ms", &out->turn_timeout_ms)) {
            out->turn_timeout_ms = CHESS_DUEL_TURN_TIMEOUT_MS;
        }
        json_get_int64(json_text, "sent_ms", &out->sent_ms);
    } else if (strcmp(type_str, "accept") == 0) {
        out->type = CD_MSG_ACCEPT;
        json_get_string(json_text, "white", out->white, sizeof(out->white));
        json_get_string(json_text, "black", out->black, sizeof(out->black));
        json_get_int64(json_text, "t0", &out->t0);
        json_get_int64(json_text, "t1", &out->t1);
        json_get_int64(json_text, "t2", &out->t2);
    } else if (strcmp(type_str, "move") == 0) {
        out->type = CD_MSG_MOVE;
        if (!json_get_int(json_text, "ply", &out->ply)) return CHESS_DUEL_DECODE_ERR;
        if (!json_get_string(json_text, "uci", out->uci, sizeof(out->uci))) return CHESS_DUEL_DECODE_ERR;
        json_get_string(json_text, "fen", out->fen, sizeof(out->fen));
        json_get_int64(json_text, "sent_ms", &out->sent_ms);
        json_get_int64(json_text, "turn_deadline_ms", &out->turn_deadline_ms);
    } else if (strcmp(type_str, "timeout") == 0) {
        out->type = CD_MSG_TIMEOUT;
        if (!json_get_int(json_text, "ply", &out->ply)) return CHESS_DUEL_DECODE_ERR;
        json_get_string(json_text, "timed_out_side", out->timed_out_side, sizeof(out->timed_out_side));
        json_get_bool(json_text, "in_check_forfeit", &out->in_check_forfeit);
        json_get_string(json_text, "fen", out->fen, sizeof(out->fen));
        json_get_int64(json_text, "sent_ms", &out->sent_ms);
        if (!json_get_int(json_text, "elapsed_ms", &out->elapsed_ms)) {
            out->elapsed_ms = CHESS_DUEL_TURN_TIMEOUT_MS;
        }
    } else if (strcmp(type_str, "sync") == 0) {
        out->type = CD_MSG_SYNC;
        if (!json_get_int64(json_text, "t0", &out->t0)) return CHESS_DUEL_DECODE_ERR;
    } else if (strcmp(type_str, "sync_ack") == 0) {
        out->type = CD_MSG_SYNC_ACK;
        if (!json_get_int64(json_text, "t0", &out->t0)) return CHESS_DUEL_DECODE_ERR;
        if (!json_get_int64(json_text, "t1", &out->t1)) return CHESS_DUEL_DECODE_ERR;
        if (!json_get_int64(json_text, "t2", &out->t2)) return CHESS_DUEL_DECODE_ERR;
    } else if (strcmp(type_str, "gameover") == 0) {
        out->type = CD_MSG_GAMEOVER;
        json_get_string(json_text, "result", out->result, sizeof(out->result));
        json_get_string(json_text, "reason", out->reason, sizeof(out->reason));
    } else if (strcmp(type_str, "resign") == 0) {
        out->type = CD_MSG_RESIGN;
    } else if (strcmp(type_str, "rematch") == 0) {
        out->type = CD_MSG_REMATCH;
        json_get_string(json_text, "new_game_id", out->new_game_id, sizeof(out->new_game_id));
        json_get_bool(json_text, "swap_colors", &out->swap_colors);
    } else {
        return CHESS_DUEL_DECODE_ERR;
    }
    return CHESS_DUEL_DECODE_OK;
}

int chess_duel_fen_core_equal(const char *fen_a, const char *fen_b) {
    if (!fen_a || !fen_b) return 0;
    int spaces = 0;
    while (*fen_a && *fen_b) {
        if (*fen_a != *fen_b) return 0;
        if (*fen_a == ' ') {
            spaces++;
            if (spaces == 4) return 1;
        }
        fen_a++;
        fen_b++;
    }
    if (spaces == 3 && (*fen_a == '\0' || *fen_a == ' ') && (*fen_b == '\0' || *fen_b == ' ')) {
        return 1;
    }
    return (*fen_a == '\0' && *fen_b == '\0');
}

static int send_msg(ShortMsgClient *client, const char *to_md5, const ChessDuelMsg *msg) {
    char buf[1024];
    if (chess_duel_encode(msg, buf, sizeof(buf)) < 0) return -1;
    return shortmsg_send(client, to_md5, buf);
}

static void send_proto_mismatch(ShortMsgClient *client, const char *to_md5, const ChessDuelMsg *bad) {
    if (!client || !to_md5 || !to_md5[0] || !bad) return;
    ChessDuelMsg err;
    memset(&err, 0, sizeof(err));
    err.type = CD_MSG_PROTO_ERROR;
    snprintf(err.game_id, sizeof(err.game_id), "%s", bad->game_id);
    snprintf(err.expected_proto, sizeof(err.expected_proto), "%s", CHESS_DUEL_PROTO);
    snprintf(err.received_proto, sizeof(err.received_proto), "%s", bad->proto);
    snprintf(err.error_msg, sizeof(err.error_msg),
             "Protocol mismatch: peer uses %s — both sides must upgrade to %s",
             bad->proto[0] ? bad->proto : "unknown", CHESS_DUEL_PROTO);
    send_msg(client, to_md5, &err);
}

static void emit_event(const ChessDuelOptions *opts, const char *ev, const ChessBoard *b, const char *detail) {
    if (opts && opts->on_event) {
        opts->on_event(ev, b, detail, opts->event_ctx);
    }
    if (opts && opts->verbose) {
        printf("[chessduel] %s%s%s\n", ev, (detail && detail[0]) ? ": " : "", detail ? detail : "");
        fflush(stdout);
    }
}

int chess_duel_run(ShortMsgClient *client,
                   const ChessDuelOptions *opts,
                   ChessMoveCallback choose_move,
                   void *ai_ctx,
                   ChessDuelResult *out_result) {
    if (!client || !opts || !choose_move) return -1;

    ChessBoard board;
    ChessDuelResult res;
    memset(&res, 0, sizeof(res));

    char peer_md5[64] = {0};
    if (opts->opponent_md5) snprintf(peer_md5, sizeof(peer_md5), "%s", opts->opponent_md5);

    const char *my_md5 = shortmsg_md5(client);
    double wait_s = (opts->poll_wait_sec > 0.0) ? opts->poll_wait_sec : client->poll_wait_sec;

    /* ---- Phase 1: Challenge / Accept handshake + NTP clock sync ---- */
    if (opts->is_host) {
        if (!peer_md5[0]) return -1;
        if (opts->game_id && opts->game_id[0]) {
            snprintf(res.game_id, sizeof(res.game_id), "%s", opts->game_id);
        } else {
            snprintf(res.game_id, sizeof(res.game_id), "g-%ld", (long)time(NULL));
        }

        const char *hc = (opts->host_color && opts->host_color[0]) ? opts->host_color : "white";
        const char *start_fen = (opts->start_fen && opts->start_fen[0]) ? opts->start_fen : CHESS_START_FEN;
        if (chess_board_from_fen(&board, start_fen) != 0) return -1;

        int64_t t0 = chess_duel_now_ms();
        ChessDuelMsg ch;
        memset(&ch, 0, sizeof(ch));
        ch.type = CD_MSG_CHALLENGE;
        snprintf(ch.game_id, sizeof(ch.game_id), "%s", res.game_id);
        snprintf(ch.host_color, sizeof(ch.host_color), "%s", hc);
        snprintf(ch.fen, sizeof(ch.fen), "%s", start_fen);
        snprintf(ch.time_control, sizeof(ch.time_control), "%s",
                 (opts->time_control && opts->time_control[0]) ? opts->time_control : "2s/move");
        ch.turn_timeout_ms = CHESS_DUEL_TURN_TIMEOUT_MS;
        ch.sent_ms = t0;

        if (send_msg(client, peer_md5, &ch) != SM_OK) return -2;
        emit_event(opts, "challenge_sent", &board, res.game_id);

        /* Wait for accept */
        int accepted = 0;
        while (!accepted) {
            sm_message *msgs = NULL;
            size_t count = 0;
            int rc = shortmsg_poll(client, wait_s, &msgs, &count);
            if (rc != SM_OK) return -2;
            int64_t recv_ms = chess_duel_now_ms();
            for (size_t i = 0; i < count; i++) {
                if (msgs[i].is_control || !msgs[i].text) continue;
                if (peer_md5[0] && msgs[i].sender && strcasecmp(msgs[i].sender, peer_md5) != 0) continue;
                ChessDuelMsg m;
                int dec = chess_duel_decode(msgs[i].text, &m);
                if (dec == CHESS_DUEL_DECODE_PROTO_MISMATCH) {
                    send_proto_mismatch(client, peer_md5, &m);
                    emit_event(opts, "proto_mismatch", &board, m.proto);
                    sm_messages_free(msgs, count);
                    return -3;
                }
                if (dec != CHESS_DUEL_DECODE_OK) continue;
                if (m.type == CD_MSG_PROTO_ERROR) {
                    emit_event(opts, "proto_error", &board, m.error_msg);
                    sm_messages_free(msgs, count);
                    return -3;
                }
                if (strcmp(m.game_id, res.game_id) != 0) continue;
                if (m.type == CD_MSG_ACCEPT) {
                    snprintf(res.white_md5, sizeof(res.white_md5), "%s", m.white);
                    snprintf(res.black_md5, sizeof(res.black_md5), "%s", m.black);
                    res.my_color = (strcasecmp(res.white_md5, my_md5) == 0) ? CHESS_WHITE : CHESS_BLACK;
                    if (m.t0 > 0 && m.t1 > 0 && m.t2 > 0) {
                        chess_duel_compute_clock_sync(m.t0, m.t1, m.t2, recv_ms,
                                                      &res.rtt_ms, &res.clock_offset_ms);
                    }
                    accepted = 1;
                    break;
                }
            }
            sm_messages_free(msgs, count);
        }
        emit_event(opts, "match_started", &board, res.my_color == CHESS_WHITE ? "white" : "black");
    } else {
        /* Guest: wait for challenge, then send accept */
        int got_challenge = 0;
        while (!got_challenge) {
            sm_message *msgs = NULL;
            size_t count = 0;
            int rc = shortmsg_poll(client, wait_s, &msgs, &count);
            if (rc != SM_OK) return -2;
            int64_t t1 = chess_duel_now_ms();
            for (size_t i = 0; i < count; i++) {
                if (msgs[i].is_control || !msgs[i].text) continue;
                if (peer_md5[0] && msgs[i].sender && strcasecmp(msgs[i].sender, peer_md5) != 0) continue;
                ChessDuelMsg m;
                int dec = chess_duel_decode(msgs[i].text, &m);
                if (dec == CHESS_DUEL_DECODE_PROTO_MISMATCH) {
                    if (msgs[i].sender) send_proto_mismatch(client, msgs[i].sender, &m);
                    emit_event(opts, "proto_mismatch", &board, m.proto);
                    sm_messages_free(msgs, count);
                    return -3;
                }
                if (dec != CHESS_DUEL_DECODE_OK) continue;
                if (m.type != CD_MSG_CHALLENGE) continue;
                if (opts->game_id && opts->game_id[0] && strcmp(m.game_id, opts->game_id) != 0) continue;

                snprintf(res.game_id, sizeof(res.game_id), "%s", m.game_id);
                if (!peer_md5[0] && msgs[i].sender) {
                    snprintf(peer_md5, sizeof(peer_md5), "%s", msgs[i].sender);
                }
                const char *start_fen = m.fen[0] ? m.fen : CHESS_START_FEN;
                if (chess_board_from_fen(&board, start_fen) != 0) continue;

                int host_is_white = 1;
                if (strcmp(m.host_color, "black") == 0) host_is_white = 0;
                else if (strcmp(m.host_color, "random") == 0) {
                    host_is_white = (int)((time(NULL) ^ (long)strlen(res.game_id)) & 1);
                }

                if (host_is_white) {
                    snprintf(res.white_md5, sizeof(res.white_md5), "%s", peer_md5);
                    snprintf(res.black_md5, sizeof(res.black_md5), "%s", my_md5);
                    res.my_color = CHESS_BLACK;
                } else {
                    snprintf(res.white_md5, sizeof(res.white_md5), "%s", my_md5);
                    snprintf(res.black_md5, sizeof(res.black_md5), "%s", peer_md5);
                    res.my_color = CHESS_WHITE;
                }

                ChessDuelMsg acc;
                memset(&acc, 0, sizeof(acc));
                acc.type = CD_MSG_ACCEPT;
                snprintf(acc.game_id, sizeof(acc.game_id), "%s", res.game_id);
                snprintf(acc.white, sizeof(acc.white), "%s", res.white_md5);
                snprintf(acc.black, sizeof(acc.black), "%s", res.black_md5);
                acc.t0 = m.sent_ms;
                acc.t1 = t1;
                acc.t2 = chess_duel_now_ms();
                if (send_msg(client, peer_md5, &acc) != SM_OK) {
                    sm_messages_free(msgs, count);
                    return -2;
                }
                got_challenge = 1;
                break;
            }
            sm_messages_free(msgs, count);
        }
        emit_event(opts, "match_started", &board, res.my_color == CHESS_WHITE ? "white" : "black");
    }

    /* ---- Phase 2: Turn loop ---- */
    int done = 0;
    while (!done) {
        ChessStatus st = chess_status(&board);
        if (st != CHESS_STATUS_ONGOING) {
            snprintf(res.result, sizeof(res.result), "%s", chess_result_str(&board));
            snprintf(res.reason, sizeof(res.reason), "%s", chess_reason_str(st));
            done = 1;
            break;
        }
        if (opts->max_plies > 0 && board.ply >= opts->max_plies) {
            snprintf(res.result, sizeof(res.result), "1/2-1/2");
            snprintf(res.reason, sizeof(res.reason), "max_plies");
            ChessDuelMsg go;
            memset(&go, 0, sizeof(go));
            go.type = CD_MSG_GAMEOVER;
            snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
            snprintf(go.result, sizeof(go.result), "%s", res.result);
            snprintf(go.reason, sizeof(go.reason), "%s", res.reason);
            send_msg(client, peer_md5, &go);
            done = 1;
            break;
        }

        if (board.side == res.my_color) {
            /* Our turn */
            int64_t turn_start_ms = chess_duel_now_ms();
            char uci[6] = {0};
            int ai_rc = choose_move(&board, uci, ai_ctx);
            int64_t turn_end_ms = chess_duel_now_ms();
            int64_t elapsed_ms = turn_end_ms - turn_start_ms;

            if (ai_rc != 0) {
                /* Resign */
                ChessDuelMsg rmsg;
                memset(&rmsg, 0, sizeof(rmsg));
                rmsg.type = CD_MSG_RESIGN;
                snprintf(rmsg.game_id, sizeof(rmsg.game_id), "%s", res.game_id);
                send_msg(client, peer_md5, &rmsg);
                snprintf(res.result, sizeof(res.result), "%s",
                         res.my_color == CHESS_WHITE ? "0-1" : "1-0");
                snprintf(res.reason, sizeof(res.reason), "resign");
                emit_event(opts, "resigned", &board, res.result);
                done = 1;
                break;
            }

            if (elapsed_ms > CHESS_DUEL_TURN_TIMEOUT_MS) {
                int pass_rc = chess_apply_turn_timeout(&board);
                ChessDuelMsg tmsg;
                memset(&tmsg, 0, sizeof(tmsg));
                tmsg.type = CD_MSG_TIMEOUT;
                snprintf(tmsg.game_id, sizeof(tmsg.game_id), "%s", res.game_id);
                tmsg.ply = board.ply;
                snprintf(tmsg.timed_out_side, sizeof(tmsg.timed_out_side), "%s",
                         res.my_color == CHESS_WHITE ? "white" : "black");
                tmsg.in_check_forfeit = (pass_rc == CHESS_PASS_IN_CHECK_LOSS) ? 1 : 0;
                chess_board_to_fen(&board, tmsg.fen, sizeof(tmsg.fen));
                tmsg.sent_ms = turn_end_ms;
                tmsg.elapsed_ms = (int)elapsed_ms;
                if (send_msg(client, peer_md5, &tmsg) != SM_OK) return -2;

                if (pass_rc == CHESS_PASS_IN_CHECK_LOSS) {
                    snprintf(res.result, sizeof(res.result), "%s",
                             res.my_color == CHESS_WHITE ? "0-1" : "1-0");
                    snprintf(res.reason, sizeof(res.reason), "timeout_in_check");
                    ChessDuelMsg go;
                    memset(&go, 0, sizeof(go));
                    go.type = CD_MSG_GAMEOVER;
                    snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                    snprintf(go.result, sizeof(go.result), "%s", res.result);
                    snprintf(go.reason, sizeof(go.reason), "%s", res.reason);
                    send_msg(client, peer_md5, &go);
                    emit_event(opts, "timeout_in_check", &board, res.result);
                    done = 1;
                    break;
                }
                emit_event(opts, "timeout_sent", &board, tmsg.timed_out_side);
                continue;
            }

            if (chess_apply_uci(&board, uci) != 0) {
                /* Our own AI produced an illegal move -> forfeit */
                snprintf(res.result, sizeof(res.result), "%s",
                         res.my_color == CHESS_WHITE ? "0-1" : "1-0");
                snprintf(res.reason, sizeof(res.reason), "illegal_move");
                ChessDuelMsg go;
                memset(&go, 0, sizeof(go));
                go.type = CD_MSG_GAMEOVER;
                snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                snprintf(go.result, sizeof(go.result), "%s", res.result);
                snprintf(go.reason, sizeof(go.reason), "%s", res.reason);
                send_msg(client, peer_md5, &go);
                emit_event(opts, "local_illegal_move", &board, uci);
                done = 1;
                break;
            }

            ChessDuelMsg mmsg;
            memset(&mmsg, 0, sizeof(mmsg));
            mmsg.type = CD_MSG_MOVE;
            snprintf(mmsg.game_id, sizeof(mmsg.game_id), "%s", res.game_id);
            mmsg.ply = board.ply;
            snprintf(mmsg.uci, sizeof(mmsg.uci), "%s", uci);
            chess_board_to_fen(&board, mmsg.fen, sizeof(mmsg.fen));
            mmsg.sent_ms = chess_duel_now_ms();
            mmsg.turn_deadline_ms = mmsg.sent_ms + CHESS_DUEL_TURN_TIMEOUT_MS;
            if (send_msg(client, peer_md5, &mmsg) != SM_OK) return -2;
            emit_event(opts, "move_sent", &board, uci);

            ChessStatus post = chess_status(&board);
            if (post != CHESS_STATUS_ONGOING) {
                snprintf(res.result, sizeof(res.result), "%s", chess_result_str(&board));
                snprintf(res.reason, sizeof(res.reason), "%s", chess_reason_str(post));
                ChessDuelMsg go;
                memset(&go, 0, sizeof(go));
                go.type = CD_MSG_GAMEOVER;
                snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                snprintf(go.result, sizeof(go.result), "%s", res.result);
                snprintf(go.reason, sizeof(go.reason), "%s", res.reason);
                send_msg(client, peer_md5, &go);
                emit_event(opts, "gameover", &board, res.reason);
                done = 1;
            }
        } else {
            /* Opponent's turn: wait for move, timeout, sync, resign, or gameover */
            int got_turn = 0;
            while (!got_turn && !done) {
                sm_message *msgs = NULL;
                size_t count = 0;
                int rc = shortmsg_poll(client, wait_s, &msgs, &count);
                if (rc != SM_OK) return -2;
                int64_t recv_ms = chess_duel_now_ms();
                for (size_t i = 0; i < count; i++) {
                    if (msgs[i].is_control || !msgs[i].text) continue;
                    if (msgs[i].sender && strcasecmp(msgs[i].sender, peer_md5) != 0) continue;
                    ChessDuelMsg m;
                    int dec = chess_duel_decode(msgs[i].text, &m);
                    if (dec == CHESS_DUEL_DECODE_PROTO_MISMATCH) {
                        send_proto_mismatch(client, peer_md5, &m);
                        emit_event(opts, "proto_mismatch", &board, m.proto);
                        done = 1;
                        break;
                    }
                    if (dec != CHESS_DUEL_DECODE_OK) continue;
                    if (strcmp(m.game_id, res.game_id) != 0) continue;

                    if (m.type == CD_MSG_SYNC) {
                        ChessDuelMsg ack;
                        memset(&ack, 0, sizeof(ack));
                        ack.type = CD_MSG_SYNC_ACK;
                        snprintf(ack.game_id, sizeof(ack.game_id), "%s", res.game_id);
                        ack.t0 = m.t0;
                        ack.t1 = recv_ms;
                        ack.t2 = chess_duel_now_ms();
                        send_msg(client, peer_md5, &ack);
                    } else if (m.type == CD_MSG_SYNC_ACK) {
                        chess_duel_compute_clock_sync(m.t0, m.t1, m.t2, recv_ms,
                                                      &res.rtt_ms, &res.clock_offset_ms);
                    } else if (m.type == CD_MSG_MOVE) {
                        if (chess_apply_uci(&board, m.uci) != 0) {
                            snprintf(res.result, sizeof(res.result), "%s",
                                     res.my_color == CHESS_WHITE ? "1-0" : "0-1");
                            snprintf(res.reason, sizeof(res.reason), "illegal_move");
                            ChessDuelMsg go;
                            memset(&go, 0, sizeof(go));
                            go.type = CD_MSG_GAMEOVER;
                            snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                            snprintf(go.result, sizeof(go.result), "%s", res.result);
                            snprintf(go.reason, sizeof(go.reason), "%s", res.reason);
                            send_msg(client, peer_md5, &go);
                            emit_event(opts, "opponent_illegal_move", &board, m.uci);
                            done = 1;
                            break;
                        }
                        if (m.fen[0]) {
                            char local_fen[128];
                            chess_board_to_fen(&board, local_fen, sizeof(local_fen));
                            if (!chess_duel_fen_core_equal(local_fen, m.fen)) {
                                snprintf(res.result, sizeof(res.result), "%s",
                                         res.my_color == CHESS_WHITE ? "1-0" : "0-1");
                                snprintf(res.reason, sizeof(res.reason), "illegal_move");
                                ChessDuelMsg go;
                                memset(&go, 0, sizeof(go));
                                go.type = CD_MSG_GAMEOVER;
                                snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                                snprintf(go.result, sizeof(go.result), "%s", res.result);
                                snprintf(go.reason, sizeof(go.reason), "%s", res.reason);
                                send_msg(client, peer_md5, &go);
                                emit_event(opts, "fen_desync", &board, m.fen);
                                done = 1;
                                break;
                            }
                        }
                        emit_event(opts, "move_recv", &board, m.uci);
                        got_turn = 1;
                        break;
                    } else if (m.type == CD_MSG_TIMEOUT) {
                        if (m.in_check_forfeit) {
                            snprintf(res.result, sizeof(res.result), "%s",
                                     res.my_color == CHESS_WHITE ? "1-0" : "0-1");
                            snprintf(res.reason, sizeof(res.reason), "timeout_in_check");
                            emit_event(opts, "opponent_timeout_in_check", &board, res.result);
                            done = 1;
                            break;
                        }
                        int pass_rc = chess_apply_turn_timeout(&board);
                        if (pass_rc == CHESS_PASS_IN_CHECK_LOSS) {
                            snprintf(res.result, sizeof(res.result), "%s",
                                     res.my_color == CHESS_WHITE ? "1-0" : "0-1");
                            snprintf(res.reason, sizeof(res.reason), "timeout_in_check");
                            done = 1;
                            break;
                        }
                        emit_event(opts, "timeout_recv", &board, m.timed_out_side);
                        got_turn = 1;
                        break;
                    } else if (m.type == CD_MSG_RESIGN) {
                        snprintf(res.result, sizeof(res.result), "%s",
                                 res.my_color == CHESS_WHITE ? "1-0" : "0-1");
                        snprintf(res.reason, sizeof(res.reason), "resign");
                        emit_event(opts, "opponent_resigned", &board, res.result);
                        done = 1;
                        break;
                    } else if (m.type == CD_MSG_GAMEOVER) {
                        snprintf(res.result, sizeof(res.result), "%s", m.result[0] ? m.result : "1/2-1/2");
                        snprintf(res.reason, sizeof(res.reason), "%s", m.reason[0] ? m.reason : "gameover");
                        emit_event(opts, "gameover", &board, res.reason);
                        done = 1;
                        break;
                    }
                }
                sm_messages_free(msgs, count);
            }
        }
    }

    res.plies_played = board.ply;
    chess_board_to_fen(&board, res.final_fen, sizeof(res.final_fen));
    if (out_result) *out_result = res;
    return 0;
}

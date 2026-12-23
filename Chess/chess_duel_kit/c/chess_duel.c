/*
 * chess_duel.c — chessduel/1 protocol encode/decode and match runner over shortMSG.
 */
#include "chess_duel.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static int json_get_bool(const char *json, const char *key, int *out) {
    const char *p = find_json_key(json, key);
    if (!p) return 0;
    if (strncmp(p, "true", 4) == 0) { *out = 1; return 1; }
    if (strncmp(p, "false", 5) == 0) { *out = 0; return 1; }
    return 0;
}

int chess_duel_encode(const ChessDuelMsg *msg, char *buf, size_t buf_size) {
    if (!msg || !buf || buf_size < 64) return -1;
    char gid[128], e1[256], e2[128], e3[128];
    if (json_escape(msg->game_id, gid, sizeof(gid)) < 0) return -1;

    int n = -1;
    switch (msg->type) {
        case CD_MSG_CHALLENGE: {
            const char *hc = msg->host_color[0] ? msg->host_color : "white";
            const char *fen = msg->fen[0] ? msg->fen : CHESS_START_FEN;
            const char *tc = msg->time_control[0] ? msg->time_control : "none";
            json_escape(hc, e1, sizeof(e1));
            json_escape(fen, e2, sizeof(e2));
            json_escape(tc, e3, sizeof(e3));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"challenge\","
                "\"host_color\":\"%s\",\"fen\":\"%s\",\"time_control\":\"%s\"}",
                CHESS_DUEL_PROTO, gid, e1, e2, e3);
            break;
        }
        case CD_MSG_ACCEPT: {
            json_escape(msg->white, e1, sizeof(e1));
            json_escape(msg->black, e2, sizeof(e2));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"accept\","
                "\"white\":\"%s\",\"black\":\"%s\"}",
                CHESS_DUEL_PROTO, gid, e1, e2);
            break;
        }
        case CD_MSG_MOVE: {
            json_escape(msg->uci, e1, sizeof(e1));
            json_escape(msg->fen, e2, sizeof(e2));
            n = snprintf(buf, buf_size,
                "{\"proto\":\"%s\",\"game_id\":\"%s\",\"type\":\"move\","
                "\"ply\":%d,\"uci\":\"%s\",\"fen\":\"%s\"}",
                CHESS_DUEL_PROTO, gid, msg->ply, e1, e2);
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
    if (!json_text || !out) return -1;
    memset(out, 0, sizeof(*out));

    /* Quick reject non-JSON / non-chessduel messages */
    while (*json_text == ' ' || *json_text == '\t' || *json_text == '\r' || *json_text == '\n') json_text++;
    if (*json_text != '{') return -1;

    char proto[32] = {0};
    if (!json_get_string(json_text, "proto", proto, sizeof(proto))) return -1;
    if (strcmp(proto, CHESS_DUEL_PROTO) != 0) return -1;

    if (!json_get_string(json_text, "game_id", out->game_id, sizeof(out->game_id))) return -1;

    char type_str[32] = {0};
    if (!json_get_string(json_text, "type", type_str, sizeof(type_str))) return -1;

    if (strcmp(type_str, "challenge") == 0) {
        out->type = CD_MSG_CHALLENGE;
        json_get_string(json_text, "host_color", out->host_color, sizeof(out->host_color));
        json_get_string(json_text, "fen", out->fen, sizeof(out->fen));
        json_get_string(json_text, "time_control", out->time_control, sizeof(out->time_control));
    } else if (strcmp(type_str, "accept") == 0) {
        out->type = CD_MSG_ACCEPT;
        json_get_string(json_text, "white", out->white, sizeof(out->white));
        json_get_string(json_text, "black", out->black, sizeof(out->black));
    } else if (strcmp(type_str, "move") == 0) {
        out->type = CD_MSG_MOVE;
        if (!json_get_int(json_text, "ply", &out->ply)) return -1;
        if (!json_get_string(json_text, "uci", out->uci, sizeof(out->uci))) return -1;
        json_get_string(json_text, "fen", out->fen, sizeof(out->fen));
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
        return -1;
    }
    return 0;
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
    char buf[512];
    if (chess_duel_encode(msg, buf, sizeof(buf)) < 0) return -1;
    return shortmsg_send(client, to_md5, buf);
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

    /* ---- Phase 1: Challenge / Accept handshake ---- */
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

        ChessDuelMsg ch;
        memset(&ch, 0, sizeof(ch));
        ch.type = CD_MSG_CHALLENGE;
        snprintf(ch.game_id, sizeof(ch.game_id), "%s", res.game_id);
        snprintf(ch.host_color, sizeof(ch.host_color), "%s", hc);
        snprintf(ch.fen, sizeof(ch.fen), "%s", start_fen);
        snprintf(ch.time_control, sizeof(ch.time_control), "%s",
                 (opts->time_control && opts->time_control[0]) ? opts->time_control : "none");

        if (send_msg(client, peer_md5, &ch) != SM_OK) return -2;
        emit_event(opts, "challenge_sent", &board, res.game_id);

        /* Wait for accept */
        int accepted = 0;
        while (!accepted) {
            sm_message *msgs = NULL;
            size_t count = 0;
            int rc = shortmsg_poll(client, wait_s, &msgs, &count);
            if (rc != SM_OK) return -2;
            for (size_t i = 0; i < count; i++) {
                if (msgs[i].is_control || !msgs[i].text) continue;
                if (peer_md5[0] && msgs[i].sender && strcasecmp(msgs[i].sender, peer_md5) != 0) continue;
                ChessDuelMsg m;
                if (chess_duel_decode(msgs[i].text, &m) != 0) continue;
                if (strcmp(m.game_id, res.game_id) != 0) continue;
                if (m.type == CD_MSG_ACCEPT) {
                    snprintf(res.white_md5, sizeof(res.white_md5), "%s", m.white);
                    snprintf(res.black_md5, sizeof(res.black_md5), "%s", m.black);
                    res.my_color = (strcasecmp(res.white_md5, my_md5) == 0) ? CHESS_WHITE : CHESS_BLACK;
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
            for (size_t i = 0; i < count; i++) {
                if (msgs[i].is_control || !msgs[i].text) continue;
                if (peer_md5[0] && msgs[i].sender && strcasecmp(msgs[i].sender, peer_md5) != 0) continue;
                ChessDuelMsg m;
                if (chess_duel_decode(msgs[i].text, &m) != 0) continue;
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
                else if (strcmp(m.host_color, "random") == 0) host_is_white = (int)(time(NULL) & 1);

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

    /* ---- Phase 2: Main Move Loop ---- */
    int done = 0;
    while (!done) {
        ChessStatus st = chess_status(&board);
        if (st != CHESS_STATUS_ONGOING) {
            snprintf(res.result, sizeof(res.result), "%s", chess_result_str(&board));
            snprintf(res.reason, sizeof(res.reason), "%s", chess_reason_str(st));
            break;
        }
        if (opts->max_plies > 0 && board.ply >= opts->max_plies) {
            snprintf(res.result, sizeof(res.result), "1/2-1/2");
            snprintf(res.reason, sizeof(res.reason), "max_plies");
            ChessDuelMsg go;
            memset(&go, 0, sizeof(go));
            go.type = CD_MSG_GAMEOVER;
            snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
            snprintf(go.result, sizeof(go.result), "1/2-1/2");
            snprintf(go.reason, sizeof(go.reason), "fifty_move");
            send_msg(client, peer_md5, &go);
            break;
        }

        if (board.side == res.my_color) {
            /* Our turn: ask AI callback */
            char uci[6] = {0};
            ChessBoard snap = board;
            int cb_rc = choose_move(&snap, uci, ai_ctx);
            if (cb_rc != 0 || uci[0] == '\0') {
                ChessDuelMsg rsg;
                memset(&rsg, 0, sizeof(rsg));
                rsg.type = CD_MSG_RESIGN;
                snprintf(rsg.game_id, sizeof(rsg.game_id), "%s", res.game_id);
                send_msg(client, peer_md5, &rsg);
                snprintf(res.result, sizeof(res.result), "%s",
                         res.my_color == CHESS_WHITE ? "0-1" : "1-0");
                snprintf(res.reason, sizeof(res.reason), "resign");
                emit_event(opts, "resign", &board, res.result);
                break;
            }
            if (chess_apply_uci(&board, uci) != 0) {
                /* Local AI produced illegal move: forfeit */
                ChessDuelMsg go;
                memset(&go, 0, sizeof(go));
                go.type = CD_MSG_GAMEOVER;
                snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                snprintf(go.result, sizeof(go.result), "%s",
                         res.my_color == CHESS_WHITE ? "0-1" : "1-0");
                snprintf(go.reason, sizeof(go.reason), "illegal_move");
                send_msg(client, peer_md5, &go);
                snprintf(res.result, sizeof(res.result), "%s", go.result);
                snprintf(res.reason, sizeof(res.reason), "illegal_move");
                break;
            }

            char fen[128];
            chess_board_to_fen(&board, fen, sizeof(fen));

            ChessDuelMsg mv;
            memset(&mv, 0, sizeof(mv));
            mv.type = CD_MSG_MOVE;
            snprintf(mv.game_id, sizeof(mv.game_id), "%s", res.game_id);
            mv.ply = board.ply;
            snprintf(mv.uci, sizeof(mv.uci), "%s", uci);
            snprintf(mv.fen, sizeof(mv.fen), "%s", fen);
            if (send_msg(client, peer_md5, &mv) != SM_OK) return -2;
            emit_event(opts, "move_sent", &board, uci);

            ChessStatus post = chess_status(&board);
            if (post != CHESS_STATUS_ONGOING) {
                ChessDuelMsg go;
                memset(&go, 0, sizeof(go));
                go.type = CD_MSG_GAMEOVER;
                snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                snprintf(go.result, sizeof(go.result), "%s", chess_result_str(&board));
                snprintf(go.reason, sizeof(go.reason), "%s", chess_reason_str(post));
                send_msg(client, peer_md5, &go);
                snprintf(res.result, sizeof(res.result), "%s", go.result);
                snprintf(res.reason, sizeof(res.reason), "%s", go.reason);
                emit_event(opts, "gameover", &board, go.reason);
                done = 1;
            }
        } else {
            /* Opponent's turn: wait for their move / resign / gameover */
            int got_turn = 0;
            while (!got_turn && !done) {
                sm_message *msgs = NULL;
                size_t count = 0;
                int rc = shortmsg_poll(client, wait_s, &msgs, &count);
                if (rc != SM_OK) return -2;
                for (size_t i = 0; i < count; i++) {
                    if (msgs[i].is_control || !msgs[i].text) continue;
                    if (msgs[i].sender && strcasecmp(msgs[i].sender, peer_md5) != 0) continue;
                    ChessDuelMsg m;
                    if (chess_duel_decode(msgs[i].text, &m) != 0) continue;
                    if (strcmp(m.game_id, res.game_id) != 0) continue;

                    if (m.type == CD_MSG_MOVE) {
                        if (m.ply <= board.ply) continue; /* ignore duplicate/stale */
                        if (m.ply != board.ply + 1 || chess_apply_uci(&board, m.uci) != 0) {
                            ChessDuelMsg go;
                            memset(&go, 0, sizeof(go));
                            go.type = CD_MSG_GAMEOVER;
                            snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                            snprintf(go.result, sizeof(go.result), "%s",
                                     res.my_color == CHESS_WHITE ? "1-0" : "0-1");
                            snprintf(go.reason, sizeof(go.reason), "illegal_move");
                            send_msg(client, peer_md5, &go);
                            snprintf(res.result, sizeof(res.result), "%s", go.result);
                            snprintf(res.reason, sizeof(res.reason), "illegal_move");
                            emit_event(opts, "illegal_move", &board, m.uci);
                            done = 1;
                            break;
                        }
                        char local_fen[128];
                        chess_board_to_fen(&board, local_fen, sizeof(local_fen));
                        if (m.fen[0] && !chess_duel_fen_core_equal(local_fen, m.fen)) {
                            ChessDuelMsg go;
                            memset(&go, 0, sizeof(go));
                            go.type = CD_MSG_GAMEOVER;
                            snprintf(go.game_id, sizeof(go.game_id), "%s", res.game_id);
                            snprintf(go.result, sizeof(go.result), "%s",
                                     res.my_color == CHESS_WHITE ? "1-0" : "0-1");
                            snprintf(go.reason, sizeof(go.reason), "illegal_move");
                            send_msg(client, peer_md5, &go);
                            snprintf(res.result, sizeof(res.result), "%s", go.result);
                            snprintf(res.reason, sizeof(res.reason), "illegal_move");
                            emit_event(opts, "fen_desync", &board, m.fen);
                            done = 1;
                            break;
                        }
                        emit_event(opts, "move_recv", &board, m.uci);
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

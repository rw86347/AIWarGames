/*
 * example_weights_bot.c — Plays a trained chess_wargames.c neural net
 * (chess_weights.json) over shortMSG. Weights are loaded at runtime via
 * --weights <path> or CHESS_WEIGHTS_PATH (no recompile needed).
 *
 * Architecture: 773 -> 64 (ReLU) -> 1 afterstate value MLP (separate White/Black nets).
 */
#include "chess_duel.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NET_IN  773
#define NET_H   64

typedef struct {
    double w1[NET_H * NET_IN];
    double b1[NET_H];
    double w2[NET_H];
    double b2;
} EvalNet;

typedef struct {
    EvalNet white;
    EvalNet black;
} WeightsModel;

/* Minimal JSON array extractor for net_white / net_black */
static const char *skip_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int parse_double_array(const char *start, const char *key, double *out, int expected) {
    char pat[32];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(start, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), '[');
    if (!p) return -1;
    p++;
    for (int i = 0; i < expected; i++) {
        p = skip_ws(p);
        char *end = NULL;
        out[i] = strtod(p, &end);
        if (end == p) return -1;
        p = skip_ws(end);
        if (i + 1 < expected) {
            if (*p != ',') return -1;
            p++;
        }
    }
    return 0;
}

static int load_net_block(const char *json, const char *block_key, EvalNet *net) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", block_key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    if (parse_double_array(p, "w1", net->w1, NET_H * NET_IN) != 0) return -1;
    if (parse_double_array(p, "b1", net->b1, NET_H) != 0) return -1;
    if (parse_double_array(p, "w2", net->w2, NET_H) != 0) return -1;
    if (parse_double_array(p, "b2", &net->b2, 1) != 0) return -1;
    return 0;
}

static int load_weights_json(const char *path, WeightsModel *m) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 32 * 1024 * 1024) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
    buf[sz] = '\0';
    fclose(f);

    int ok = (load_net_block(buf, "net_white", &m->white) == 0 &&
              load_net_block(buf, "net_black", &m->black) == 0);
    free(buf);
    return ok ? 0 : -1;
}

/* Exact same 773-feature encoding as chess_wargames.c */
static void encode_pos(const ChessBoard *b, double in[NET_IN]) {
    int color = b->side;
    memset(in, 0, NET_IN * sizeof(double));
    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (!pc) continue;
        int r = chess_rank(sq), c = chess_file(sq);
        if (color == CHESS_BLACK) r = 7 - r;
        int mapped = chess_sq(r, c);
        int pt = chess_piece_type(pc) - 1;
        int plane = (chess_piece_color(pc) == color) ? pt : (6 + pt);
        in[plane * 64 + mapped] = 1.0;
    }
    int i = 768;
    if (color == CHESS_WHITE) {
        in[i++] = (b->castle & CHESS_CASTLE_WK) ? 1.0 : 0.0;
        in[i++] = (b->castle & CHESS_CASTLE_WQ) ? 1.0 : 0.0;
        in[i++] = (b->castle & CHESS_CASTLE_BK) ? 1.0 : 0.0;
        in[i++] = (b->castle & CHESS_CASTLE_BQ) ? 1.0 : 0.0;
    } else {
        in[i++] = (b->castle & CHESS_CASTLE_BK) ? 1.0 : 0.0;
        in[i++] = (b->castle & CHESS_CASTLE_BQ) ? 1.0 : 0.0;
        in[i++] = (b->castle & CHESS_CASTLE_WK) ? 1.0 : 0.0;
        in[i++] = (b->castle & CHESS_CASTLE_WQ) ? 1.0 : 0.0;
    }
    in[i++] = (b->ep >= 0) ? 1.0 : 0.0;
}

static double eval_afterstate(const EvalNet *net, const ChessBoard *after_view) {
    double in[NET_IN];
    encode_pos(after_view, in);
    double out = net->b2;
    for (int h = 0; h < NET_H; h++) {
        double s = net->b1[h];
        const double *row = &net->w1[h * NET_IN];
        for (int i = 0; i < NET_IN; i++) {
            if (in[i] != 0.0) s += row[i] * in[i];
        }
        if (s > 0.0) out += net->w2[h] * s;
    }
    return out;
}

static int weights_ai_move(const ChessBoard *board, char out_uci[6], void *user_ctx) {
    const WeightsModel *m = (const WeightsModel *)user_ctx;
    const EvalNet *net = (board->side == CHESS_WHITE) ? &m->white : &m->black;

    ChessBoard copy = *board;
    ChessMove legal[CHESS_MAX_MOVES];
    int n = chess_gen_legal(&copy, legal);
    if (n <= 0) return -1;

    int best_i = 0;
    double best_v = -1e300;
    ChessUndo u;
    for (int i = 0; i < n; i++) {
        chess_make_move(&copy, &legal[i], &u);
        ChessBoard view = copy;
        view.side ^= 1; /* mover's perspective after move */
        double v = eval_afterstate(net, &view);
        chess_unmake_move(&copy, &legal[i], &u);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    chess_move_to_uci(&legal[best_i], out_uci);
    return 0;
}

int main(int argc, char **argv) {
    ShortMsgConfig cfg = {0};
    ChessDuelOptions opts = {0};
    opts.host_color = "white";
    opts.verbose = 1;
    const char *peer_qr = NULL;
    const char *weights_path = getenv("CHESS_WEIGHTS_PATH");
    int print_qr = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--id-dir") && i + 1 < argc) cfg.identity_dir = argv[++i];
        else if (!strcmp(argv[i], "--name") && i + 1 < argc) cfg.display_name = argv[++i];
        else if (!strcmp(argv[i], "--relay") && i + 1 < argc) cfg.relay_url = argv[++i];
        else if (!strcmp(argv[i], "--wait") && i + 1 < argc) cfg.poll_wait_sec = atof(argv[++i]);
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights_path = argv[++i];
        else if (!strcmp(argv[i], "--host")) opts.is_host = 1;
        else if (!strcmp(argv[i], "--guest")) opts.is_host = 0;
        else if (!strcmp(argv[i], "--color") && i + 1 < argc) opts.host_color = argv[++i];
        else if (!strcmp(argv[i], "--peer-qr") && i + 1 < argc) peer_qr = argv[++i];
        else if (!strcmp(argv[i], "--peer-md5") && i + 1 < argc) opts.opponent_md5 = argv[++i];
        else if (!strcmp(argv[i], "--game-id") && i + 1 < argc) opts.game_id = argv[++i];
        else if (!strcmp(argv[i], "--max-plies") && i + 1 < argc) opts.max_plies = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--print-qr")) print_qr = 1;
        else if (!strcmp(argv[i], "--quiet")) opts.verbose = 0;
    }

    ShortMsgClient client;
    if (shortmsg_open(&client, &cfg, NULL) != SM_OK) {
        fprintf(stderr, "Failed to open shortMSG identity.\n");
        return 1;
    }

    if (print_qr) {
        char *qr = NULL;
        if (shortmsg_export_qr(&client, &qr) == SM_OK && qr) {
            printf("%s\n", qr);
            sm_string_free(qr);
        }
        shortmsg_close(&client);
        return 0;
    }

    if (!weights_path || !weights_path[0]) {
        fprintf(stderr, "Specify --weights <chess_weights.json> or set CHESS_WEIGHTS_PATH.\n");
        shortmsg_close(&client);
        return 1;
    }

    WeightsModel *model = (WeightsModel *)calloc(1, sizeof(WeightsModel));
    if (!model || load_weights_json(weights_path, model) != 0) {
        fprintf(stderr, "Failed to load weights from %s\n", weights_path);
        free(model);
        shortmsg_close(&client);
        return 1;
    }

    char peer_md5_buf[33] = {0};
    if (peer_qr) {
        if (shortmsg_add_contact_qr(&client, peer_qr, peer_md5_buf) != SM_OK) {
            fprintf(stderr, "Invalid --peer-qr: %s\n", shortmsg_last_error(&client));
            free(model);
            shortmsg_close(&client);
            return 1;
        }
        if (!opts.opponent_md5) opts.opponent_md5 = peer_md5_buf;
    }

    ChessDuelResult result;
    int rc = chess_duel_run(&client, &opts, weights_ai_move, model, &result);
    if (rc != 0) {
        fprintf(stderr, "Match error (%d): %s\n", rc, shortmsg_last_error(&client));
        free(model);
        shortmsg_close(&client);
        return 2;
    }

    printf("RESULT %s %s plies=%d fen=%s\n",
           result.result, result.reason, result.plies_played, result.final_fen);
    free(model);
    shortmsg_close(&client);
    return 0;
}

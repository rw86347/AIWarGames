#include "ChessDuelBridge.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NET_IN 773
#define NET_H  64

typedef struct {
    double w1[NET_H * NET_IN];
    double b1[NET_H];
    double w2[NET_H];
    double b2;
} CDEvalNet;

struct CDWeightsModel {
    CDEvalNet white;
    CDEvalNet black;
    int games_trained;
};

static const char *skip_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int parse_int_field(const char *json, const char *key, int *out_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p) return -1;
    p = skip_ws(p + 1);
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p) return -1;
    *out_val = (int)v;
    return 0;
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

static int load_net_block(const char *json, const char *block_key, CDEvalNet *net) {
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

int cd_weights_load(const char *path, CDWeightsModel **out_model, char *err_buf, size_t err_size) {
    if (!path || !out_model) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid arguments");
        return -1;
    }
    *out_model = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Cannot open file");
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Cannot seek file");
        return -1;
    }
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 64L * 1024L * 1024L) {
        fclose(f);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid file size");
        return -1;
    }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Out of memory");
        return -1;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Read failed");
        return -1;
    }
    buf[sz] = '\0';
    fclose(f);

    CDWeightsModel *m = (CDWeightsModel *)calloc(1, sizeof(CDWeightsModel));
    if (!m) {
        free(buf);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Out of memory");
        return -1;
    }

    int games = 0;
    parse_int_field(buf, "games_trained", &games);
    m->games_trained = games;

    if (load_net_block(buf, "net_white", &m->white) != 0) {
        free(m);
        free(buf);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid or missing net_white weights");
        return -1;
    }
    if (load_net_block(buf, "net_black", &m->black) != 0) {
        free(m);
        free(buf);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid or missing net_black weights");
        return -1;
    }

    free(buf);
    *out_model = m;
    return 0;
}

void cd_weights_free(CDWeightsModel *model) {
    free(model);
}

int cd_weights_games_trained(const CDWeightsModel *model) {
    return model ? model->games_trained : 0;
}

/* Exact sparse-input 773 -> 64 ReLU -> 1 evaluation matching chess_wargames.c */
static double eval_afterstate_sparse(const CDEvalNet *net, const ChessBoard *b) {
    int color = b->side;
    int active[40];
    int n_act = 0;

    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (!pc) continue;
        int r = chess_rank(sq), c = chess_file(sq);
        if (color == CHESS_BLACK) r = 7 - r;
        int mapped = chess_sq(r, c);
        int pt = chess_piece_type(pc) - 1;
        int plane = (chess_piece_color(pc) == color) ? pt : (6 + pt);
        active[n_act++] = plane * 64 + mapped;
    }
    if (color == CHESS_WHITE) {
        if (b->castle & CHESS_CASTLE_WK) active[n_act++] = 768;
        if (b->castle & CHESS_CASTLE_WQ) active[n_act++] = 769;
        if (b->castle & CHESS_CASTLE_BK) active[n_act++] = 770;
        if (b->castle & CHESS_CASTLE_BQ) active[n_act++] = 771;
    } else {
        if (b->castle & CHESS_CASTLE_BK) active[n_act++] = 768;
        if (b->castle & CHESS_CASTLE_BQ) active[n_act++] = 769;
        if (b->castle & CHESS_CASTLE_WK) active[n_act++] = 770;
        if (b->castle & CHESS_CASTLE_WQ) active[n_act++] = 771;
    }
    if (b->ep >= 0) active[n_act++] = 772;

    double out = net->b2;
    for (int h = 0; h < NET_H; h++) {
        double s = net->b1[h];
        const double *row = &net->w1[h * NET_IN];
        for (int k = 0; k < n_act; k++) {
            s += row[active[k]];
        }
        if (s > 0.0) out += net->w2[h] * s;
    }
    return out;
}

int cd_weights_choose_move(const CDWeightsModel *model, const ChessBoard *board, char out_uci[6]) {
    if (!board || !out_uci) return -1;

    ChessBoard copy = *board;
    ChessMove legal[CHESS_MAX_MOVES];
    int n = chess_gen_legal(&copy, legal);
    if (n <= 0) return -1;

    if (!model) {
        /* Fallback if no weights loaded: random legal move */
        int idx = rand() % n;
        chess_move_to_uci(&legal[idx], out_uci);
        return 0;
    }

    const CDEvalNet *net = (copy.side == CHESS_WHITE) ? &model->white : &model->black;
    int best_i = 0;
    double best_v = -1e300;
    ChessUndo u;

    for (int i = 0; i < n; i++) {
        chess_make_move(&copy, &legal[i], &u);
        ChessStatus st = chess_status(&copy);
        double v;
        if (st == CHESS_STATUS_CHECKMATE) {
            v = 1000.0; /* immediate checkmate delivered by mover */
        } else if (st != CHESS_STATUS_ONGOING) {
            v = 0.0; /* stalemate / draw */
        } else {
            ChessBoard view = copy;
            view.side ^= 1; /* mover's perspective after move */
            v = eval_afterstate_sparse(net, &view);
        }
        chess_unmake_move(&copy, &legal[i], &u);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    chess_move_to_uci(&legal[best_i], out_uci);
    return 0;
}

int cd_board_legal_ucis(const ChessBoard *board, char *uci_buf, size_t buf_size) {
    if (!board) return 0;
    ChessBoard copy = *board;
    ChessMove moves[CHESS_MAX_MOVES];
    int n = chess_gen_legal(&copy, moves);
    if (!uci_buf || buf_size == 0) return n;

    size_t pos = 0;
    uci_buf[0] = '\0';
    for (int i = 0; i < n; i++) {
        char uci[6];
        chess_move_to_uci(&moves[i], uci);
        size_t len = strlen(uci);
        if (pos + len + 2 >= buf_size) break;
        if (pos > 0) uci_buf[pos++] = '\n';
        memcpy(uci_buf + pos, uci, len);
        pos += len;
        uci_buf[pos] = '\0';
    }
    return n;
}

int cd_board_apply_uci(ChessBoard *board, const char *uci) {
    if (!board || !uci) return -1;
    return chess_apply_uci(board, uci);
}

int cd_board_fen(const ChessBoard *board, char *buf, size_t buf_size) {
    if (!board || !buf) return -1;
    return chess_board_to_fen(board, buf, buf_size);
}

int cd_board_status(const ChessBoard *board) {
    if (!board) return CHESS_STATUS_ONGOING;
    ChessBoard copy = *board;
    return (int)chess_status(&copy);
}

int cd_board_in_check(const ChessBoard *board, int color) {
    if (!board) return 0;
    return chess_in_check(board, color);
}

int cd_board_king_sq(const ChessBoard *board, int color) {
    if (!board) return -1;
    int target = (color == CHESS_WHITE) ? CHESS_WK : CHESS_BK;
    for (int sq = 0; sq < 64; sq++) {
        if (board->sq[sq] == target) return sq;
    }
    return -1;
}

int cd_shortmsg_list_contacts(ShortMsgClient *c, CDContactInfo *out_list, int max_count) {
    if (!c || !c->client || !out_list || max_count <= 0) return 0;
    sm_contact *contacts = NULL;
    size_t count = 0;
    if (sm_contacts(c->client, &contacts, &count) != SM_OK) return 0;
    int n = (int)count < max_count ? (int)count : max_count;
    for (int i = 0; i < n; i++) {
        memset(&out_list[i], 0, sizeof(CDContactInfo));
        if (contacts[i].md5) strncpy(out_list[i].md5, contacts[i].md5, 32);
        if (contacts[i].name) strncpy(out_list[i].name, contacts[i].name, 127);
    }
    sm_contacts_free(contacts, count);
    return n;
}


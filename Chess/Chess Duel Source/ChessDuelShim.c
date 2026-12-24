#include "ChessDuelBridge.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

/* Sparse-input 773 -> 64 ReLU -> 1 position evaluation */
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

/* ---------------- Alpha-Beta + Quiescence Search (Neural Eval) ---------------- */
#define CD_MATE_SCORE        1000.0
#define CD_SEARCH_MAX_DEPTH  4
#define CD_SEARCH_MAX_QDEPTH 6
#define CD_SEARCH_BUDGET_SEC 0.40

typedef struct {
    const CDWeightsModel *model;
    double deadline;
    unsigned long nodes;
    int aborted;
    int allow_abort;
} CDSearchCtx;

static double cd_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const int cd_piece_val[7] = { 0, 100, 320, 330, 500, 900, 20000 };

/* Evaluate position from side-to-move perspective using the evaluator
 * for the side that just moved (view.side = b->side ^ 1), negated for STM. */
static double cd_eval_leaf_stm(const CDWeightsModel *model, const ChessBoard *b) {
    ChessBoard view = *b;
    view.side ^= 1;
    const CDEvalNet *net = (view.side == CHESS_WHITE) ? &model->white : &model->black;
    return -eval_afterstate_sparse(net, &view);
}

static int cd_is_repetition(const ChessBoard *b) {
    if (b->history_len < 5 || b->halfmove < 4) return 0;
    uint64_t cur = b->history_hashes[b->history_len - 1];
    int limit = b->history_len - 1 - b->halfmove;
    if (limit < 0) limit = 0;
    for (int i = b->history_len - 3; i >= limit; i -= 2) {
        if (b->history_hashes[i] == cur) return 1;
    }
    return 0;
}

static int cd_is_tactical(const ChessBoard *b, const ChessMove *m) {
    return b->sq[m->to] != CHESS_EMPTY || (m->flags & CHESS_MOVE_EP) != 0 || m->promo != 0;
}

static int cd_move_score(const ChessBoard *b, const ChessMove *m) {
    int s = 0;
    int captured = b->sq[m->to];
    if (captured != CHESS_EMPTY || (m->flags & CHESS_MOVE_EP)) {
        int vic = (m->flags & CHESS_MOVE_EP) ? 1 : chess_piece_type(captured);
        int att = chess_piece_type(b->sq[m->from]);
        s += 10000 + 10 * cd_piece_val[vic] - cd_piece_val[att];
    }
    if (m->promo != 0) {
        s += 8000 + cd_piece_val[chess_piece_type(m->promo)];
    }
    return s;
}

static void cd_pick_best(ChessMove *list, int *scores, int n, int idx) {
    int best = idx;
    for (int j = idx + 1; j < n; j++) {
        if (scores[j] > scores[best]) best = j;
    }
    if (best != idx) {
        ChessMove tm = list[idx]; list[idx] = list[best]; list[best] = tm;
        int ts = scores[idx]; scores[idx] = scores[best]; scores[best] = ts;
    }
}

static void cd_check_time(CDSearchCtx *ctx) {
    ctx->nodes++;
    if (ctx->allow_abort && (ctx->nodes & 255UL) == 0) {
        if (cd_now_sec() >= ctx->deadline) ctx->aborted = 1;
    }
}

static double cd_qsearch(CDSearchCtx *ctx, ChessBoard *b, double alpha, double beta, int ply, int qdepth) {
    cd_check_time(ctx);
    if (ctx->aborted) return 0.0;

    if (b->halfmove >= 100 || cd_is_repetition(b)) return 0.0;

    int in_chk = chess_in_check(b, b->side);
    if (!in_chk) {
        double stand = cd_eval_leaf_stm(ctx->model, b);
        if (stand >= beta) return beta;
        if (stand > alpha) alpha = stand;
        if (qdepth <= 0) return alpha;
    } else if (qdepth <= 0) {
        return cd_eval_leaf_stm(ctx->model, b);
    }

    ChessMove legal[CHESS_MAX_MOVES];
    int nmoves = chess_gen_legal(b, legal);
    if (nmoves == 0) {
        return in_chk ? (-CD_MATE_SCORE + (double)ply) : 0.0;
    }

    ChessMove tac[CHESS_MAX_MOVES];
    int scores[CHESS_MAX_MOVES];
    int ntac = 0;
    for (int i = 0; i < nmoves; i++) {
        if (in_chk || cd_is_tactical(b, &legal[i])) {
            tac[ntac] = legal[i];
            scores[ntac] = cd_move_score(b, &legal[i]);
            ntac++;
        }
    }

    ChessUndo u;
    for (int i = 0; i < ntac; i++) {
        cd_pick_best(tac, scores, ntac, i);
        chess_make_move(b, &tac[i], &u);
        double sc = -cd_qsearch(ctx, b, -beta, -alpha, ply + 1, qdepth - 1);
        chess_unmake_move(b, &tac[i], &u);
        if (ctx->aborted) return 0.0;
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

static double cd_negamax(CDSearchCtx *ctx, ChessBoard *b, int depth, double alpha, double beta, int ply) {
    cd_check_time(ctx);
    if (ctx->aborted) return 0.0;

    if (ply > 0 && (b->halfmove >= 100 || cd_is_repetition(b))) return 0.0;
    if (depth <= 0) return cd_qsearch(ctx, b, alpha, beta, ply, CD_SEARCH_MAX_QDEPTH);

    ChessMove legal[CHESS_MAX_MOVES];
    int nmoves = chess_gen_legal(b, legal);
    if (nmoves == 0) {
        return chess_in_check(b, b->side) ? (-CD_MATE_SCORE + (double)ply) : 0.0;
    }

    int scores[CHESS_MAX_MOVES];
    for (int i = 0; i < nmoves; i++) scores[i] = cd_move_score(b, &legal[i]);

    ChessUndo u;
    for (int i = 0; i < nmoves; i++) {
        cd_pick_best(legal, scores, nmoves, i);
        chess_make_move(b, &legal[i], &u);
        double sc = -cd_negamax(ctx, b, depth - 1, -beta, -alpha, ply + 1);
        chess_unmake_move(b, &legal[i], &u);
        if (ctx->aborted) return 0.0;
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

static int cd_move_equal(const ChessMove *a, const ChessMove *b) {
    return a->from == b->from && a->to == b->to && a->promo == b->promo;
}

int cd_weights_choose_move(const CDWeightsModel *model, const ChessBoard *board, char out_uci[6]) {
    if (!board || !out_uci) return -1;

    ChessBoard copy = *board;
    ChessMove legal[CHESS_MAX_MOVES];
    int n = chess_gen_legal(&copy, legal);
    if (n <= 0) return -1;
    if (n == 1) {
        chess_move_to_uci(&legal[0], out_uci);
        return 0;
    }

    if (!model) {
        /* Fallback if no weights loaded: random legal move */
        int idx = rand() % n;
        chess_move_to_uci(&legal[idx], out_uci);
        return 0;
    }

    CDSearchCtx ctx;
    ctx.model = model;
    ctx.deadline = cd_now_sec() + CD_SEARCH_BUDGET_SEC;
    ctx.nodes = 0;
    ctx.aborted = 0;
    ctx.allow_abort = 0;

    ChessMove best_move = legal[0];
    int have_best = 0;
    int scores[CHESS_MAX_MOVES];
    ChessUndo u;

    for (int depth = 1; depth <= CD_SEARCH_MAX_DEPTH; depth++) {
        ctx.allow_abort = (depth >= 2);
        ctx.aborted = 0;

        for (int i = 0; i < n; i++) {
            scores[i] = cd_move_score(&copy, &legal[i]);
            if (have_best && cd_move_equal(&legal[i], &best_move)) {
                scores[i] = 1000000;
            }
        }

        double alpha = -1e9, beta = 1e9;
        double iter_best_v = -1e300;
        ChessMove iter_best = legal[0];

        for (int i = 0; i < n; i++) {
            cd_pick_best(legal, scores, n, i);
            chess_make_move(&copy, &legal[i], &u);
            double sc = -cd_negamax(&ctx, &copy, depth - 1, -beta, -alpha, 1);
            chess_unmake_move(&copy, &legal[i], &u);
            if (ctx.aborted) break;
            if (sc > iter_best_v) {
                iter_best_v = sc;
                iter_best = legal[i];
            }
            if (sc > alpha) alpha = sc;
        }

        if (!ctx.aborted) {
            best_move = iter_best;
            have_best = 1;
            if (fabs(iter_best_v) > CD_MATE_SCORE - 100.0) break;
        } else {
            break;
        }
        if (cd_now_sec() >= ctx.deadline) break;
    }

    chess_move_to_uci(&best_move, out_uci);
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

int cd_board_apply_turn_timeout(ChessBoard *board) {
    if (!board) return CHESS_PASS_INVALID;
    return chess_apply_turn_timeout(board);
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


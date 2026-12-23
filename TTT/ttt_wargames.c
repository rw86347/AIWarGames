/*
 * ttt_wargames.c - WarGames-style ncurses tic-tac-toe neural-network self-play trainer
 *
 * Two separate afterstate value nets (Net X and Net O), each 9 -> 40 -> 1:
 *   9 inputs (+1 own piece, -1 opponent, 0 empty) describing the board AFTER the net's move,
 *   40 ReLU hidden neurons, 1 linear output = value of that board for the net's side.
 *   To choose a move, the net tries each legal square and picks the move whose resulting
 *   board has the highest value (immediate wins/draws are scored exactly).
 *   400 weights + 41 biases = 441 parameters per net.
 *
 * Learning: self-play, epsilon-greedy exploration, TD(0) on afterstates (the value of the
 * board after my move is pulled toward minus the opponent's value of the board after the
 * opponent's reply, or toward the final result if the game ended), Adam optimizer, and
 * D4 symmetry augmentation (each update is applied to all 8 rotations/reflections).
 * Training games start from the empty board or, with some probability, from a random
 * non-terminal position reached by random play, so unusual positions are covered too.
 *
 * Rewards: +1 win, -1 loss, 0 draw.
 *
 * Build (macOS): clang -O2 -Wall -Wextra -o ttt_wargames ttt_wargames.c -lncurses -lm
 * Run:           ./ttt_wargames            (ncurses display)
 *                ./ttt_wargames --headless (train + benchmark, prints results, saves weights)
 *
 * Weights: saved as JSON to ttt_weights.json (change with --weights <path>).
 *   On startup an existing weights file is loaded automatically unless --fresh is given.
 *   --headless saves when training finishes; the ncurses display saves on 's' and on quit ('q').
 *   See README.md for the file format and how to use the weights from other programs.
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
#include <ncurses.h>

#define NIN   9
#define NH    40
#define NOUT  1

/* ----------------------------- RNG (xorshift64*) ----------------------------- */
static unsigned long long rng_state = 88172645463325252ULL;
static void rng_seed(unsigned long long s) { rng_state = s ? s : 88172645463325252ULL; }
static unsigned long long rng_u64(void) {
    unsigned long long x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
static double rnd(void) { return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0); }
static int rnd_int(int n) { return (int)(rng_u64() % (unsigned long long)n); }

/* ----------------------------- Network ----------------------------- */
typedef struct {
    double w1[NH][NIN], b1[NH];
    double w2[NOUT][NH], b2[NOUT];
    /* Adam moments */
    double mw1[NH][NIN], vw1[NH][NIN], mb1[NH], vb1[NH];
    double mw2[NOUT][NH], vw2[NOUT][NH], mb2[NOUT], vb2[NOUT];
    /* accumulated gradients */
    double gw1[NH][NIN], gb1[NH], gw2[NOUT][NH], gb2[NOUT];
    long   adam_t;
    double baseline;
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
        for (j = 0; j < NH; j++) n->w2[i][j] = randn() * sqrt(1.0 / NH) * 0.5;
        n->b2[i] = 0.0;
    }
    n->baseline = 0.0;
}

static void net_forward(const Net *n, const double in[NIN], Act *a) {
    int i, j, k;
    memcpy(a->in, in, sizeof a->in);
    for (j = 0; j < NH; j++) {
        double s = n->b1[j];
        for (i = 0; i < NIN; i++) s += n->w1[j][i] * in[i];
        a->h[j] = s > 0.0 ? s : 0.0;
    }
    for (k = 0; k < NOUT; k++) {
        double s = n->b2[k];
        for (j = 0; j < NH; j++) s += n->w2[k][j] * a->h[j];
        a->out[k] = s;
    }
}

/* accumulate gradient for dL/dout = dout */
static void net_backward(Net *n, const Act *a, const double dout[NOUT]) {
    double dh[NH];
    int i, j, k;
    for (j = 0; j < NH; j++) dh[j] = 0.0;
    for (k = 0; k < NOUT; k++) {
        if (dout[k] == 0.0) continue;
        for (j = 0; j < NH; j++) {
            n->gw2[k][j] += dout[k] * a->h[j];
            dh[j] += dout[k] * n->w2[k][j];
        }
        n->gb2[k] += dout[k];
    }
    for (j = 0; j < NH; j++) {
        if (a->h[j] <= 0.0 || dh[j] == 0.0) continue;
        for (i = 0; i < NIN; i++) n->gw1[j][i] += dh[j] * a->in[i];
        n->gb1[j] += dh[j];
    }
}

static void net_zero_grad(Net *n) {
    memset(n->gw1, 0, sizeof n->gw1); memset(n->gb1, 0, sizeof n->gb1);
    memset(n->gw2, 0, sizeof n->gw2); memset(n->gb2, 0, sizeof n->gb2);
}

#define ADAM_B1 0.9
#define ADAM_B2 0.999
#define ADAM_EPS 1e-8

static double adam_step(double *w, double *m, double *v, double g, double lr, double c1, double c2) {
    *m = ADAM_B1 * *m + (1.0 - ADAM_B1) * g;
    *v = ADAM_B2 * *v + (1.0 - ADAM_B2) * g * g;
    double mh = *m / c1, vh = *v / c2;
    *w -= lr * mh / (sqrt(vh) + ADAM_EPS);
    return *w;
}

static void net_adam(Net *n, double lr) {
    int i, j, k;
    n->adam_t++;
    double c1 = 1.0 - pow(ADAM_B1, (double)n->adam_t);
    double c2 = 1.0 - pow(ADAM_B2, (double)n->adam_t);
    for (j = 0; j < NH; j++) {
        for (i = 0; i < NIN; i++)
            adam_step(&n->w1[j][i], &n->mw1[j][i], &n->vw1[j][i], n->gw1[j][i], lr, c1, c2);
        adam_step(&n->b1[j], &n->mb1[j], &n->vb1[j], n->gb1[j], lr, c1, c2);
    }
    for (k = 0; k < NOUT; k++) {
        for (j = 0; j < NH; j++)
        adam_step(&n->b2[k], &n->mb2[k], &n->vb2[k], n->gb2[k], lr, c1, c2);
    }
}

static long net_param_count(void) { return NH * NIN + NH + NOUT * NH + NOUT; }

static int minimax_move(const int b0[9], int p);

/* ----------------------------- Game rules ----------------------------- */
static const int WINLINES[8][3] = {
    {0,1,2},{3,4,5},{6,7,8},{0,3,6},{1,4,7},{2,5,8},{0,4,8},{2,4,6}
};

/* returns 1 if X won, -1 if O won, 0 otherwise; *line = winning line index or -1 */
static int winner_line(const int b[9], int *line) {
    int l;
    if (line) *line = -1;
    for (l = 0; l < 8; l++) {
        int a = b[WINLINES[l][0]], c = b[WINLINES[l][1]], d = b[WINLINES[l][2]];
        if (a != 0 && a == c && c == d) { if (line) *line = l; return a; }
    }
    return 0;
}
static int board_full(const int b[9]) {
    int i;
    for (i = 0; i < 9; i++) if (b[i] == 0) return 0;
    return 1;
}

/* encode board from the perspective of player p (+1 or -1) */
static void encode(const int b[9], int p, double in[NIN]) {
    int i;
    for (i = 0; i < 9; i++) in[i] = (b[i] == 0) ? 0.0 : (b[i] == p ? 1.0 : -1.0);
}

/* softmax over legal moves; returns number of legal moves */


static int random_legal(const int b[9]) {
    int legal[9], n = 0, i;
    for (i = 0; i < 9; i++) if (b[i] == 0) legal[n++] = i;
    return legal[rnd_int(n)];
}


/* max output over legal moves (legal = prob > 0) */

/* ----------------------------- Trainer ----------------------------- */

typedef struct {
    Net x, o;
    long games;
    double eps;          /* exploration rate (random-move probability) */
    /* hyper-parameters */
    double lr, lr_end;
    double eps_start, eps_end;
    long   eps_decay_games;
    long   total_games;  /* schedule horizon */
    double draw_reward;
    double entropy;
    double td_weight;    /* regression step weight of score toward outcome */
    double p_randstart;  /* probability a training game starts from a random position */
    /* recent history ring: 1 X win, -1 O win, 0 draw */
    int hist[500];
    int hist_n, hist_pos;
    long saved_games;    /* t->games at the last save/load, -1 if never saved */
} Trainer;

static void trainer_defaults(Trainer *t) {
    t->lr = 0.004;
    t->lr_end = 0.0008;
    t->eps_start = 0.30;
    t->eps_end = 0.05;
    t->eps_decay_games = 25000;
    t->total_games = 40000;
    t->draw_reward = -0.05;
    t->entropy = 0.01;
    t->td_weight = 0.5;
    t->p_randstart = 0.3;
}

static void trainer_reset(Trainer *t) {
    net_init(&t->x);
    net_init(&t->o);
    t->games = 0;
    t->eps = t->eps_start;
    t->hist_n = t->hist_pos = 0;
    t->saved_games = -1;
}

static double schedule(double a, double b, long g, long horizon) {
    if (g >= horizon) return b;
    return a + (b - a) * ((double)g / (double)horizon);
}


/* ----------------------------- Afterstate value evaluation ----------------------------- */
/* 8 symmetries of the board (D4) */
static const int SYM[8][9] = {
    {0,1,2,3,4,5,6,7,8}, {6,3,0,7,4,1,8,5,2}, {8,7,6,5,4,3,2,1,0}, {2,5,8,1,4,7,0,3,6},
    {2,1,0,5,4,3,8,7,6}, {0,3,6,1,4,7,2,5,8}, {6,7,8,3,4,5,0,1,2}, {8,5,2,7,4,1,6,3,0}
};
static void apply_sym(const int b[9], int s, int o[9]) {
    int i;
    for (i = 0; i < 9; i++) o[i] = b[SYM[s][i]];
}

/* value of afterstate b for player p (p has just moved) */
static double after_value(const Net *n, const int b[9], int p) {
    int w = winner_line(b, NULL);
    double in[NIN];
    Act a;
    if (w != 0) return w == p ? 1.0 : -1.0;
    if (board_full(b)) return 0.0;
    encode(b, p, in);
    net_forward(n, in, &a);
    return a.out[0];
}

/* best legal move by afterstate value; fills vals if non-NULL */
static int best_after_move(const Net *n, const int b0[9], int p, double *bestval) {
    int b[9], i, best = -1;
    double bv = -1e300;
    memcpy(b, b0, sizeof b);
    for (i = 0; i < 9; i++) {
        double v;
        if (b[i]) continue;
        b[i] = p;
        v = after_value(n, b, p);
        b[i] = 0;
        if (best < 0 || v > bv) { bv = v; best = i; }
    }
    if (bestval) *bestval = bv;
    return best;
}

/* choose a move for net n on board b as player p.
   explore: use epsilon-greedy random / policy sampling (training); otherwise greedy.
   record step if st != NULL */
static int net_move(Net *n, const int b[9], int p, int explore, double eps, void *st) {
    (void)st;
    if (explore && rnd() < eps) return random_legal(b);
    return best_after_move(n, b, p, NULL);
}

/* A recorded move: the afterstate (board after the move) */
typedef struct { int after[9]; } Rec;

/* TD(0) update of net n's value of afterstate 'after' (from perspective p) toward target,
   applied to all 8 symmetries. */
static void td_update_after(Net *n, const int after[9], int p, double target, double lr) {
    int s, bb[9];
    double in[NIN], dout[NOUT];
    Act a;
    if (winner_line(after, NULL) || board_full(after)) return; /* terminal values are exact */
    net_zero_grad(n);
    for (s = 0; s < 8; s++) {
        apply_sym(after, s, bb);
        encode(bb, p, in);
        net_forward(n, in, &a);
        dout[0] = (a.out[0] - target) / 8.0;
        net_backward(n, &a, dout);
    }
    net_adam(n, lr);
}

/* Play one self-play game; if learn, update both nets online with TD(0).
   Returns 1 X win, -1 O win, 0 draw.
   If moves != NULL (array of >=10 ints) record moves in order (moves[9] = count). */
static int play_self(Trainer *t, int learn, int *moves) {
    int b[9] = {0};
    int p = 1, res = 0, over = 0;
    int prev_after[9], prev_p = 0, have_prev = 0;
    double lr = schedule(t->lr, t->lr_end, t->games, t->total_games);
    if (moves) moves[9] = 0;
    if (learn && t->p_randstart > 0.0 && rnd() < t->p_randstart) {
        int k = 1 + rnd_int(5), j;
        for (j = 0; j < k; j++) {
            int mv = random_legal(b);
            b[mv] = p;
            p = -p;
            if (winner_line(b, NULL) || board_full(b)) { memset(b, 0, sizeof b); p = 1; break; }
        }
    }
    while (!over) {
        Net *n = p == 1 ? &t->x : &t->o;
        int mv = net_move(n, b, p, learn, t->eps, NULL);
        b[mv] = p;
        if (moves) moves[moves[9]++] = mv;
        if (winner_line(b, NULL) != 0) { res = p; over = 1; }
        else if (board_full(b)) { res = 0; over = 1; }
        /* the previous mover's afterstate is followed by this move */
        if (learn && have_prev) {
            Net *pn = prev_p == 1 ? &t->x : &t->o;
            double target;
            if (over) target = (res == 0) ? t->draw_reward : (res == prev_p ? 1.0 : -1.0);
            else target = -after_value(n, b, p);   /* opponent's value, negated */
            td_update_after(pn, prev_after, prev_p, target, lr);
        }
        if (learn && over) {
            double target = (res == 0) ? t->draw_reward : (res == p ? 1.0 : -1.0);
            td_update_after(n, b, p, target, lr);
        }
        memcpy(prev_after, b, sizeof prev_after);
        prev_p = p;
        have_prev = 1;
        p = -p;
    }
    t->hist[t->hist_pos] = res;
    t->hist_pos = (t->hist_pos + 1) % 500;
    if (t->hist_n < 500) t->hist_n++;
    if (learn) {
        t->games++;
        t->eps = schedule(t->eps_start, t->eps_end, t->games, t->eps_decay_games);
    }
    return res;
}

/* ----------------------------- Opponents: exact minimax & random ----------------------------- */
/* minimax value for player to move = p; returns score from perspective of p? We compute from X view. */
static int mm_cache_valid = 0;
static signed char mm_memo[19683]; /* 3^9 */

static int key_of(const int b[9]) {
    int k = 0, i;
    for (i = 0; i < 9; i++) k = k * 3 + (b[i] + 1);
    return k;
}

/* returns best outcome for X (1 X win, 0 draw, -1 O win) with optimal play by both */
static int minimax_value(int b[9], int p) {
    int k = key_of(b), i, w = winner_line(b, NULL);
    int best;
    if (mm_memo[k] != 2) return mm_memo[k];
    if (w != 0) { mm_memo[k] = (signed char)w; return w; }
    if (board_full(b)) { mm_memo[k] = 0; return 0; }
    best = (p == 1) ? -2 : 2;
    for (i = 0; i < 9; i++) {
        if (b[i]) continue;
        int v;
        b[i] = p;
        v = minimax_value(b, -p);
        b[i] = 0;
        if (p == 1) { if (v > best) best = v; }
        else        { if (v < best) best = v; }
    }
    mm_memo[k] = (signed char)best;
    return best;
}
static void minimax_init(void) {
    int i;
    if (mm_cache_valid) return;
    for (i = 0; i < 19683; i++) mm_memo[i] = 2;
    mm_cache_valid = 1;
}

/* exact optimal move for player p, random among equally optimal moves */
static int minimax_move(const int b0[9], int p) {
    int b[9], i, best = (p == 1) ? -2 : 2, cand[9], nc = 0;
    memcpy(b, b0, sizeof b);
    minimax_init();
    for (i = 0; i < 9; i++) {
        int v;
        if (b[i]) continue;
        b[i] = p;
        v = minimax_value(b, -p);
        b[i] = 0;
        if ((p == 1 && v > best) || (p == -1 && v < best)) { best = v; nc = 0; }
        if (v == best) cand[nc++] = i;
    }
    return cand[rnd_int(nc)];
}

typedef int (*mover_fn)(const int b[9], int p, void *ctx);

static int play_match(mover_fn fx, void *cx, mover_fn fo, void *co) {
    int b[9] = {0}, p = 1;
    for (;;) {
        int mv = (p == 1) ? fx(b, p, cx) : fo(b, p, co);
        b[mv] = p;
        int w = winner_line(b, NULL);
        if (w) return w;
        if (board_full(b)) return 0;
        p = -p;
    }
}

static int mv_net_greedy(const int b[9], int p, void *ctx) { return net_move((Net *)ctx, b, p, 0, 0.0, NULL); }
static int mv_minimax(const int b[9], int p, void *ctx) { (void)ctx; return minimax_move(b, p); }
static int mv_random(const int b[9], int p, void *ctx) { (void)b; (void)p; (void)ctx; return random_legal(b); }

typedef struct {
    int mm_x_w, mm_x_d, mm_x_l;   /* net X vs minimax O */
    int mm_o_w, mm_o_d, mm_o_l;   /* net O vs minimax X */
    int rd_x_w, rd_x_d, rd_x_l;   /* net X vs random O */
    int rd_o_w, rd_o_d, rd_o_l;   /* net O vs random X */
    int n_mm, n_rd;
    double progress;              /* 0..100 */
} Bench;

/* count positions (reachable, net to move) where the greedy move is optimal, exhaustive.
   This is the strict "never loses / always optimal" check. opt_x/opt_o = fraction optimal. */
static void exhaustive_optimal(Trainer *t, double *opt_x, double *opt_o, double *safe_x, double *safe_o) {
    int code, tot_x = 0, ok_x = 0, sf_x = 0, tot_o = 0, ok_o = 0, sf_o = 0;
    minimax_init();
    for (code = 0; code < 19683; code++) {
        int b[9], c = code, i, nx = 0, no = 0, p;
        for (i = 8; i >= 0; i--) { b[i] = c % 3 - 1; c /= 3; }
        for (i = 0; i < 9; i++) { if (b[i] == 1) nx++; if (b[i] == -1) no++; }
        if (nx != no && nx != no + 1) continue;
        if (winner_line(b, NULL) || board_full(b)) continue;
        p = (nx == no) ? 1 : -1;
        {
            int mv = net_move(p == 1 ? &t->x : &t->o, b, p, 0, 0, NULL);
            int before = minimax_value(b, p); /* outcome (X view) achievable */
            int after, bestv = before;
            b[mv] = p;
            after = winner_line(b, NULL) ? winner_line(b, NULL) : (board_full(b) ? 0 : minimax_value(b, -p));
            b[mv] = 0;
            /* optimal if after == best achievable */
            int optimal = (after == bestv);
            /* safe: does not turn a non-loss into a loss, from p's view */
            int safe = !((p == 1 && bestv >= 0 && after < 0) || (p == -1 && bestv <= 0 && after > 0));
            if (p == 1) { tot_x++; ok_x += optimal; sf_x += safe; }
            else        { tot_o++; ok_o += optimal; sf_o += safe; }
        }
    }
    *opt_x = tot_x ? (double)ok_x / tot_x : 0;
    *opt_o = tot_o ? (double)ok_o / tot_o : 0;
    *safe_x = tot_x ? (double)sf_x / tot_x : 0;
    *safe_o = tot_o ? (double)sf_o / tot_o : 0;
}

static void benchmark(Trainer *t, Bench *bm, int n_mm, int n_rd) {
    int i, r;
    memset(bm, 0, sizeof *bm);
    bm->n_mm = n_mm; bm->n_rd = n_rd;
    for (i = 0; i < n_mm; i++) {
        r = play_match(mv_net_greedy, &t->x, mv_minimax, NULL);
        if (r == 1) bm->mm_x_w++; else if (r == 0) bm->mm_x_d++; else bm->mm_x_l++;
        r = play_match(mv_minimax, NULL, mv_net_greedy, &t->o);
        if (r == -1) bm->mm_o_w++; else if (r == 0) bm->mm_o_d++; else bm->mm_o_l++;
    }
    for (i = 0; i < n_rd; i++) {
        r = play_match(mv_net_greedy, &t->x, mv_random, NULL);
        if (r == 1) bm->rd_x_w++; else if (r == 0) bm->rd_x_d++; else bm->rd_x_l++;
        r = play_match(mv_random, NULL, mv_net_greedy, &t->o);
        if (r == -1) bm->rd_o_w++; else if (r == 0) bm->rd_o_d++; else bm->rd_o_l++;
    }
    {
        double nonloss_mm = 1.0 - (double)(bm->mm_x_l + bm->mm_o_l) / (2.0 * n_mm);
        double score_rd = ((double)bm->rd_x_w + bm->rd_o_w + 0.5 * (bm->rd_x_d + bm->rd_o_d)) / (2.0 * n_rd);
        double noloss_rd = 1.0 - (double)(bm->rd_x_l + bm->rd_o_l) / (2.0 * n_rd);
        bm->progress = 100.0 * (0.5 * nonloss_mm + 0.3 * score_rd + 0.2 * noloss_rd);
    }
}

static const char *level_name(const Bench *bm) {
    double mm_loss = (double)(bm->mm_x_l + bm->mm_o_l) / (2.0 * bm->n_mm);
    double rd_loss = (double)(bm->rd_x_l + bm->rd_o_l) / (2.0 * bm->n_rd);
    if (mm_loss == 0.0 && rd_loss == 0.0 && bm->progress >= 93.0) return "EXPERT";
    if (bm->progress >= 88.0) return "Strong";
    if (bm->progress >= 75.0) return "Intermediate";
    if (bm->progress >= 60.0) return "Beginner";
    return "Random";
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}


/* ----------------------------- Weights save / load (JSON) ----------------------------- */
#define WEIGHTS_FORMAT_VERSION 1
#define DEFAULT_WEIGHTS_PATH "ttt_weights.json"

static const char *weights_path = DEFAULT_WEIGHTS_PATH;
/* human-readable status shown in the ncurses display */
static char weights_status[512] = "";

/* periodic auto-save: every N self-play games (0 = off).
   Display: 100 by default. Headless: off by default (saves once at the end) unless --save-every is given. */
static long save_every = 100;
static int  save_every_set = 0;
static long autosave_mark = 0;     /* games count at the last save / load / reset */
static long autosave_count = 0;    /* periodic saves performed */
static long autosave_failures = 0;

/* Write one net: w1 as 40 rows of 9, b1 as 40, w2 as a flat array of 40, b2 as a scalar. */
static void write_net_json(FILE *f, const char *name, const Net *n, int last) {
    int j, i;
    fprintf(f, "  \"%s\": {\n", name);
    fprintf(f, "    \"w1\": [\n");
    for (j = 0; j < NH; j++) {
        fprintf(f, "      [");
        for (i = 0; i < NIN; i++) fprintf(f, "%s%.17g", i ? ", " : "", n->w1[j][i]);
        fprintf(f, "]%s\n", j + 1 < NH ? "," : "");
    }
    fprintf(f, "    ],\n");
    fprintf(f, "    \"b1\": [");
    for (j = 0; j < NH; j++) fprintf(f, "%s%.17g", j ? ", " : "", n->b1[j]);
    fprintf(f, "],\n");
    fprintf(f, "    \"w2\": [");
    for (j = 0; j < NH; j++) fprintf(f, "%s%.17g", j ? ", " : "", n->w2[0][j]);
    fprintf(f, "],\n");
    fprintf(f, "    \"b2\": %.17g\n", n->b2[0]);
    fprintf(f, "  }%s\n", last ? "" : ",");
}

/* Save both nets + games_trained. Writes to a temp file and renames, so a failed
   save never leaves a half-written weights file. Returns 0 on success. */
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
    fprintf(f, "  \"program\": \"ttt_wargames\",\n");
    fprintf(f, "  \"architecture\": {\n");
    fprintf(f, "    \"type\": \"afterstate_value_mlp\",\n");
    fprintf(f, "    \"inputs\": %d,\n", NIN);
    fprintf(f, "    \"hidden\": %d,\n", NH);
    fprintf(f, "    \"outputs\": %d,\n", NOUT);
    fprintf(f, "    \"activation\": \"relu\",\n");
    fprintf(f, "    \"output_activation\": \"linear\"\n");
    fprintf(f, "  },\n");
    fprintf(f, "  \"board_layout\": \"row-major 0..8: [0,1,2 / 3,4,5 / 6,7,8]\",\n");
    fprintf(f, "  \"encoding\": { \"own\": 1, \"opponent\": -1, \"empty\": 0 },\n");
    fprintf(f, "  \"games_trained\": %ld,\n", t->games);
    write_net_json(f, "net_x", &t->x, 0);
    write_net_json(f, "net_o", &t->o, 1);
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

/* ---- minimal JSON reader (enough for the weights file; tolerant of whitespace) ---- */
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
/* parse a JSON string into out (truncated to outsz-1). Only simple escapes needed here. */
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
                case 'b': c = '\b'; break; case 'f': c = '\f'; break;
                case 'u': { int k; for (k = 0; k < 4 && p->pos < p->len; k++) p->pos++; c = '?'; break; }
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
    char *end;
    double d;
    jp_ws(p);
    if (p->pos >= p->len) { jp_fail(p, "unexpected end of file, expected number"); return 0; }
    d = strtod(p->s + p->pos, &end);
    if (end == p->s + p->pos) { jp_fail(p, "expected number"); return 0; }
    if (!isfinite(d)) { jp_fail(p, "non-finite number"); return 0; }
    p->pos = (size_t)(end - p->s);
    *v = d;
    return 1;
}
/* skip any JSON value (used for keys we do not care about) */
static int jp_skip(JP *p, int depth) {
    int c = jp_peek(p);
    if (depth > 64) { jp_fail(p, "nesting too deep"); return 0; }
    if (c == '{') {
        p->pos++;
        if (jp_peek(p) == '}') { p->pos++; return 1; }
        for (;;) {
            if (!jp_string(p, NULL, 0) || !jp_eat(p, ':') || !jp_skip(p, depth + 1)) return 0;
            c = jp_peek(p);
            if (c == ',') { p->pos++; continue; }
            return jp_eat(p, '}');
        }
    }
    if (c == '[') {
        p->pos++;
        if (jp_peek(p) == ']') { p->pos++; return 1; }
        for (;;) {
            if (!jp_skip(p, depth + 1)) return 0;
            c = jp_peek(p);
            if (c == ',') { p->pos++; continue; }
            return jp_eat(p, ']');
        }
    }
    if (c == '"') return jp_string(p, NULL, 0);
    if (c == 't' || c == 'f' || c == 'n') {
        const char *lit = c == 't' ? "true" : c == 'f' ? "false" : "null";
        size_t l = strlen(lit);
        if (p->pos + l <= p->len && !strncmp(p->s + p->pos, lit, l)) { p->pos += l; return 1; }
        jp_fail(p, "bad literal");
        return 0;
    }
    { double d; return jp_number(p, &d); }
}

/* flat array of exactly n numbers; the opening '[' has already been consumed */
static int jp_flat_body(JP *p, double *out, int n, const char *what) {
    int k = 0, c;
    if (jp_peek(p) == ']') { p->pos++; }
    else for (;;) {
        double v;
        if (!jp_number(p, &v)) return 0;
        if (k < n) out[k] = v;
        k++;
        c = jp_peek(p);
        if (c == ',') { p->pos++; continue; }
        if (!jp_eat(p, ']')) return 0;
        break;
    }
    if (k != n) {
        char m[120];
        snprintf(m, sizeof m, "%s: expected %d numbers, found %d", what, n, k);
        jp_fail(p, m);
        return 0;
    }
    return 1;
}
static int jp_flat(JP *p, double *out, int n, const char *what) {
    if (!jp_eat(p, '[')) return 0;
    return jp_flat_body(p, out, n, what);
}

/* w1: NH rows of NIN numbers (a flat NH*NIN array, row-major, is also accepted) */
static int jp_w1(JP *p, double w1[NH][NIN]) {
    int rows = 0, c;
    if (!jp_eat(p, '[')) return 0;
    if (jp_peek(p) != '[') { /* flat form */
        double flat[NH * NIN];
        int k = 0;
        if (!jp_flat_body(p, flat, NH * NIN, "w1")) return 0;
        for (k = 0; k < NH * NIN; k++) w1[k / NIN][k % NIN] = flat[k];
        return 1;
    }
    for (;;) {
        double row[NIN];
        if (!jp_flat(p, row, NIN, "w1 row")) return 0;
        if (rows < NH) memcpy(w1[rows], row, sizeof row);
        rows++;
        c = jp_peek(p);
        if (c == ',') { p->pos++; continue; }
        if (!jp_eat(p, ']')) return 0;
        break;
    }
    if (rows != NH) {
        char m[120];
        snprintf(m, sizeof m, "w1: expected %d rows, found %d", NH, rows);
        jp_fail(p, m);
        return 0;
    }
    return 1;
}
/* w2: flat array of NH numbers, or [[NH numbers]] (1 x NH) */
static int jp_w2(JP *p, double w2[NH]) {
    int c;
    if (!jp_eat(p, '[')) return 0;
    c = jp_peek(p);
    if (c == '[') {
        if (!jp_flat(p, w2, NH, "w2")) return 0;
        c = jp_peek(p);
        if (c == ',') { jp_fail(p, "w2: expected a single row"); return 0; }
        return jp_eat(p, ']');
    }
    return jp_flat_body(p, w2, NH, "w2");
}
static int jp_net(JP *p, Net *n) {
    int have_w1 = 0, have_b1 = 0, have_w2 = 0, have_b2 = 0, c;
    if (!jp_eat(p, '{')) return 0;
    if (jp_peek(p) != '}') for (;;) {
        char key[64];
        if (!jp_string(p, key, sizeof key) || !jp_eat(p, ':')) return 0;
        if (!strcmp(key, "w1")) { if (!jp_w1(p, n->w1)) return 0; have_w1 = 1; }
        else if (!strcmp(key, "b1")) { if (!jp_flat(p, n->b1, NH, "b1")) return 0; have_b1 = 1; }
        else if (!strcmp(key, "w2")) { if (!jp_w2(p, n->w2[0])) return 0; have_w2 = 1; }
        else if (!strcmp(key, "b2")) {
            if (jp_peek(p) == '[') { double v[1]; if (!jp_flat(p, v, 1, "b2")) return 0; n->b2[0] = v[0]; }
            else if (!jp_number(p, &n->b2[0])) return 0;
            have_b2 = 1;
        }
        else if (!jp_skip(p, 0)) return 0;
        c = jp_peek(p);
        if (c == ',') { p->pos++; continue; }
        if (!jp_eat(p, '}')) return 0;
        break;
    } else p->pos++;
    if (!(have_w1 && have_b1 && have_w2 && have_b2)) { jp_fail(p, "net is missing w1, b1, w2 or b2"); return 0; }
    return 1;
}
static int jp_arch(JP *p) {
    int c;
    if (!jp_eat(p, '{')) return 0;
    if (jp_peek(p) != '}') for (;;) {
        char key[64];
        if (!jp_string(p, key, sizeof key) || !jp_eat(p, ':')) return 0;
        if (!strcmp(key, "inputs") || !strcmp(key, "hidden") || !strcmp(key, "outputs")) {
            double v;
            int want = !strcmp(key, "inputs") ? NIN : !strcmp(key, "hidden") ? NH : NOUT;
            if (!jp_number(p, &v)) return 0;
            if ((int)v != want) {
                char m[120];
                snprintf(m, sizeof m, "architecture.%s is %d, this program needs %d", key, (int)v, want);
                jp_fail(p, m);
                return 0;
            }
        } else if (!jp_skip(p, 0)) return 0;
        c = jp_peek(p);
        if (c == ',') { p->pos++; continue; }
        if (!jp_eat(p, '}')) return 0;
        break;
    } else p->pos++;
    return 1;
}

/* Load weights into t (nets are re-initialized first so optimizer state starts clean).
   Returns 0 on success, -1 on error (t is left untouched on error). */
static int load_weights(Trainer *t, const char *path, char *err, size_t errsz) {
    FILE *f = fopen(path, "rb");
    char *buf;
    long sz;
    JP p;
    Trainer tmp;
    int have_x = 0, have_o = 0, c;
    double games = -1;
    if (!f) { snprintf(err, errsz, "cannot open %s: %s", path, strerror(errno)); return -1; }
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f); snprintf(err, errsz, "cannot read %s", path); return -1;
    }
    if (sz > 64L * 1024 * 1024) { fclose(f); snprintf(err, errsz, "%s is too large to be a weights file", path); return -1; }
    buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); snprintf(err, errsz, "out of memory"); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); snprintf(err, errsz, "read error on %s", path); return -1; }
    fclose(f);
    buf[sz] = 0;
    memset(&p, 0, sizeof p);
    p.s = buf; p.len = (size_t)sz;
    if (p.len >= 3 && (unsigned char)buf[0] == 0xEF && (unsigned char)buf[1] == 0xBB && (unsigned char)buf[2] == 0xBF) p.pos = 3;
    tmp = *t;
    net_init(&tmp.x);
    net_init(&tmp.o);
    if (jp_eat(&p, '{')) {
        if (jp_peek(&p) != '}') for (;;) {
            char key[64];
            if (!jp_string(&p, key, sizeof key) || !jp_eat(&p, ':')) break;
            if (!strcmp(key, "net_x")) { if (!jp_net(&p, &tmp.x)) break; have_x = 1; }
            else if (!strcmp(key, "net_o")) { if (!jp_net(&p, &tmp.o)) break; have_o = 1; }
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
        if (!p.failed && jp_peek(&p) != -1) jp_fail(&p, "extra data after top-level object");
        if (!p.failed && !(have_x && have_o)) jp_fail(&p, "missing net_x or net_o");
    }
    if (p.failed) {
        free(buf);
        snprintf(err, errsz, "%s: %s", path, p.err);
        return -1;
    }
    free(buf);
    t->x = tmp.x;
    t->o = tmp.o;
    if (games >= 0) {
        t->games = (long)games;
        t->eps = schedule(t->eps_start, t->eps_end, t->games, t->eps_decay_games);
    }
    t->hist_n = t->hist_pos = 0;
    return 0;
}

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

/* Call after training games. Saves when at least save_every games have been played since
   the last save, load or reset. If a save fails, remembers the error and tries again at the
   next interval (training continues). Returns 1 if a save was attempted. */
static int periodic_autosave(Trainer *t, char *err, size_t errsz) {
    if (save_every <= 0) return 0;
    if (t->games < autosave_mark) autosave_mark = t->games;   /* after 'r' reset */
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

/* ----------------------------- Headless ----------------------------- */
static int run_headless(Trainer *t, long games, int verbose, int save) {
    char serr[256] = "";
    int periodic = save && save_every_set && save_every > 0;
    long g;
    double t0 = now_sec();
    Bench bm;
    long every = games / 8 > 0 ? games / 8 : 1;
    printf("Tic-tac-toe self-play trainer (headless)\n");
    if (weights_status[0]) printf("%s\n", weights_status);
    if (periodic) printf("Auto-saving weights to %s every %ld games (atomic writes)\n", weights_path, save_every);
    printf("Architecture per net: %d -> %d -> %d  (%ld parameters)\n", NIN, NH, NOUT, net_param_count());
    printf("%8s %8s | %-26s | %-26s | %s\n", "games", "time", "vs minimax X: W/D/L  O: W/D/L",
           "vs random  X: W/D/L  O: W/D/L", "progress  optimal-move X/O");
    for (g = 0; g <= games; g++) {
        if (g % every == 0 || g == games) {
            double ox, oo, sx, so;
            benchmark(t, &bm, 200, 1000);
            exhaustive_optimal(t, &ox, &oo, &sx, &so);
            printf("%8ld %7.2fs | X: %3d/%3d/%3d  O: %3d/%3d/%3d | X: %4d/%4d/%4d  O: %4d/%4d/%4d | %5.1f%% %-12s %5.1f%%/%5.1f%% (safe %5.1f%%/%5.1f%%)\n",
                   t->games, now_sec() - t0,
                   bm.mm_x_w, bm.mm_x_d, bm.mm_x_l, bm.mm_o_w, bm.mm_o_d, bm.mm_o_l,
                   bm.rd_x_w, bm.rd_x_d, bm.rd_x_l, bm.rd_o_w, bm.rd_o_d, bm.rd_o_l,
                   bm.progress, level_name(&bm), 100 * ox, 100 * oo, 100 * sx, 100 * so);
            fflush(stdout);
        }
        if (g < games) {
            play_self(t, 1, NULL);
            if (periodic && periodic_autosave(t, serr, sizeof serr) && autosave_failures)
                fprintf(stderr, "WARNING: auto-save failed: %s\n", serr);
        }
    }
    (void)verbose;
    {
        double ox, oo, sx, so;
        double tt = now_sec() - t0;
        exhaustive_optimal(t, &ox, &oo, &sx, &so);
        printf("\nFinal after %ld games in %.2f s:\n", t->games, tt);
        printf("  Net X vs minimax: %d wins, %d draws, %d losses (of %d)\n", bm.mm_x_w, bm.mm_x_d, bm.mm_x_l, bm.n_mm);
        printf("  Net O vs minimax: %d wins, %d draws, %d losses (of %d)\n", bm.mm_o_w, bm.mm_o_d, bm.mm_o_l, bm.n_mm);
        printf("  Net X vs random : %.1f%% wins, %.1f%% draws, %.1f%% losses\n",
               100.0 * bm.rd_x_w / bm.n_rd, 100.0 * bm.rd_x_d / bm.n_rd, 100.0 * bm.rd_x_l / bm.n_rd);
        printf("  Net O vs random : %.1f%% wins, %.1f%% draws, %.1f%% losses\n",
               100.0 * bm.rd_o_w / bm.n_rd, 100.0 * bm.rd_o_d / bm.n_rd, 100.0 * bm.rd_o_l / bm.n_rd);
        printf("  Exhaustive: greedy move optimal in %.1f%% (X) / %.1f%% (O) of reachable positions; "
               "never-losing move in %.1f%% / %.1f%%\n", 100 * ox, 100 * oo, 100 * sx, 100 * so);
        printf("  Progress to Expert: %.1f%%  [%s]\n", bm.progress, level_name(&bm));
    }
    if (save) {
        char err[256];
        if (save_weights(t, weights_path, err, sizeof err) != 0) {
            fprintf(stderr, "ERROR: could not save weights: %s\n", err);
            return 1;
        }
        printf(" Weights saved to %s (games_trained = %ld)\n", weights_path, t->games);
        if (periodic) printf(" Periodic auto-saves during training: %ld (%ld failed)\n", autosave_count, autosave_failures);
    }
    return 0;
}

/* ----------------------------- ncurses UI ----------------------------- */
enum { CP_TEXT = 1, CP_X, CP_O, CP_FLASH, CP_WIN, CP_BAR, CP_DIM, CP_TITLE };

#define CELL_W 11
#define CELL_H 5
#define BOARD_W (3 * CELL_W + 2)
#define BOARD_H (3 * CELL_H + 2)

static const char *XART[CELL_H] = { " \\\\     // ", "  \\\\   //  ", "    \\\\//   ", "   // \\\\   ", " //     \\\\ " };
static const char *OART[CELL_H] = { "   OOOOO   ", "  OO   OO  ", "  OO   OO  ", "  OO   OO  ", "   OOOOO   " };

/* status message (save/load feedback) shown under the help bar */
static char ui_msg[512] = "";
static double ui_msg_until = 0.0;
static void ui_set_msg(const char *m, double secs) {
    snprintf(ui_msg, sizeof ui_msg, "%s", m);
    ui_msg_until = now_sec() + secs;
}

typedef struct {
    int speed;        /* 0..9 */
    int paused;
    int turbo;
    long shown_games;
} UI;

/* move delay in ms for speeds 0..6; speeds 7..9 run multiple games per frame */
static const int SPEED_DELAY[10] = { 700, 450, 300, 200, 120, 70, 35, 0, 0, 0 };
static const int SPEED_GPF[10]   = { 1, 1, 1, 1, 1, 1, 1, 3, 12, 60 };

static void set_bg_normal(void) {
    bkgd(COLOR_PAIR(CP_TEXT));
    erase();
}
static void set_bg_flash(void) {
    bkgd(COLOR_PAIR(CP_FLASH) | A_BOLD);
    erase();
}

static void put_center(int row, const char *s, int attr) {
    int col = (COLS - (int)strlen(s)) / 2;
    if (col < 0) col = 0;
    attrset(attr);
    mvaddnstr(row, col, s, COLS - col);
}

static void draw_cell(int top, int left, int v, int highlight) {
    int r;
    if (v == 0) return;
    if (highlight) attrset(COLOR_PAIR(CP_WIN) | A_BOLD | A_REVERSE);
    else attrset(COLOR_PAIR(v == 1 ? CP_X : CP_O) | A_BOLD);
    for (r = 0; r < CELL_H; r++)
        mvaddnstr(top + r, left, v == 1 ? XART[r] : OART[r], CELL_W);
}

static void draw_board(const int b[9], int top, int left, int win_line) {
    int r, c, i;
    attrset(COLOR_PAIR(CP_TEXT) | A_BOLD);
    for (r = 0; r < BOARD_H; r++) {
        for (c = 1; c <= 2; c++) {
            int x = left + c * CELL_W + (c - 1);
            if (r == CELL_H || r == 2 * CELL_H + 1) mvaddch(top + r, x, '+');
            else mvaddch(top + r, x, '|');
        }
    }
    for (c = 0; c < BOARD_W; c++) {
        int in_cross = (c == CELL_W) || (c == 2 * CELL_W + 1);
        if (in_cross) continue;
        mvaddch(top + CELL_H, left + c, '-');
        mvaddch(top + 2 * CELL_H + 1, left + c, '-');
    }
    for (i = 0; i < 9; i++) {
        int rr = i / 3, cc = i % 3;
        int hl = 0;
        if (win_line >= 0)
            hl = (WINLINES[win_line][0] == i || WINLINES[win_line][1] == i || WINLINES[win_line][2] == i);
        draw_cell(top + rr * (CELL_H + 1), left + cc * (CELL_W + 1), b[i], hl);
    }
    attrset(COLOR_PAIR(CP_TEXT));
}

static void recent_stats(const Trainer *t, double *xw, double *ow, double *dr) {
    int i, x = 0, o = 0, d = 0;
    for (i = 0; i < t->hist_n; i++) {
        if (t->hist[i] == 1) x++; else if (t->hist[i] == -1) o++; else d++;
    }
    if (t->hist_n == 0) { *xw = *ow = *dr = 0; return; }
    *xw = 100.0 * x / t->hist_n; *ow = 100.0 * o / t->hist_n; *dr = 100.0 * d / t->hist_n;
}

static void draw_stats(Trainer *t, UI *ui, const Bench *bm, int have_bench, const char *result, int top) {
    char line[256];
    double xw, ow, dr;
    int row = top;
    recent_stats(t, &xw, &ow, &dr);

    if (result && *result) put_center(row, result, COLOR_PAIR(CP_TEXT) | A_BOLD);
    row += 2;

    snprintf(line, sizeof line, "Games played: %-8ld  Speed: %d/9%s  Epsilon: %.3f   Params/net: %ld",
             t->games, ui->speed + 1, ui->turbo ? "  [TURBO]" : (ui->paused ? "  [PAUSED]" : ""),
             t->eps, net_param_count());
    put_center(row++, line, COLOR_PAIR(CP_TEXT));

    snprintf(line, sizeof line, "Recent %d self-play games:  X wins %5.1f%%   O wins %5.1f%%   Draws %5.1f%%",
             t->hist_n, xw, ow, dr);
    put_center(row++, line, COLOR_PAIR(CP_TEXT));
    row++;

    if (have_bench) {
        char bar[21];
        int fill = (int)(bm->progress / 5.0 + 0.5), i;
        if (fill > 20) fill = 20;
        for (i = 0; i < 20; i++) bar[i] = i < fill ? '#' : '.';
        bar[20] = 0;
        snprintf(line, sizeof line, "Progress to Expert  [%s] %5.1f%%   %s", bar, bm->progress, level_name(bm));
        put_center(row++, line, COLOR_PAIR(CP_BAR) | A_BOLD);
        snprintf(line, sizeof line, "vs Minimax:  Net X  %d%% losses, %d%% draws    Net O  %d%% losses, %d%% draws",
                 (int)(100.0 * bm->mm_x_l / bm->n_mm + 0.5), (int)(100.0 * bm->mm_x_d / bm->n_mm + 0.5),
                 (int)(100.0 * bm->mm_o_l / bm->n_mm + 0.5), (int)(100.0 * bm->mm_o_d / bm->n_mm + 0.5));
        put_center(row++, line, COLOR_PAIR(CP_TEXT));
        snprintf(line, sizeof line, "vs Random:   Net X  %.0f%% wins, %.0f%% losses    Net O  %.0f%% wins, %.0f%% losses",
                 100.0 * bm->rd_x_w / bm->n_rd, 100.0 * bm->rd_x_l / bm->n_rd,
                 100.0 * bm->rd_o_w / bm->n_rd, 100.0 * bm->rd_o_l / bm->n_rd);
        put_center(row++, line, COLOR_PAIR(CP_TEXT));
    } else {
        put_center(row++, "Progress to Expert  [....................]   0.0%   Random", COLOR_PAIR(CP_BAR) | A_BOLD);
        row += 2;
    }
    row++;
    put_center(row++, "+/- faster/slower   Space pause   t turbo   r reset   s save   q quit (saves)", COLOR_PAIR(CP_DIM));
    if (ui_msg[0] && now_sec() < ui_msg_until)
        put_center(row, ui_msg, COLOR_PAIR(CP_WIN) | A_BOLD);
    else {
        if (save_every > 0)
            snprintf(line, sizeof line, "Weights file: %s  [%s]  auto-save every %ld games",
                     weights_path,
                     t->saved_games < 0 ? "not saved yet" :
                     t->saved_games == t->games ? "saved" : "unsaved changes", save_every);
        else
            snprintf(line, sizeof line, "Weights file: %s  [%s]  auto-save off", weights_path,
                     t->saved_games < 0 ? "not saved yet" :
                     t->saved_games == t->games ? "saved" : "unsaved changes");
        put_center(row, line, COLOR_PAIR(CP_DIM));
    }
}

static void flash_screen(void) {
    set_bg_flash();
    refresh();
    napms(50);
    set_bg_normal();
    refresh();
}

/* returns: 0 continue, 1 quit */
static void ui_save(Trainer *t) {
    char err[256], m[500];
    if (save_weights(t, weights_path, err, sizeof err) == 0) {
        t->saved_games = t->games;
        snprintf(m, sizeof m, "Saved weights to %s (%ld games trained)", weights_path, t->games);
    } else {
        snprintf(m, sizeof m, "SAVE FAILED: %s", err);
    }
    ui_set_msg(m, 3.0);
}

/* periodic auto-save in the display */
static void ui_autosave(Trainer *t) {
    char err[256], m[500];
    long before = autosave_failures;
    if (!periodic_autosave(t, err, sizeof err)) return;
    if (autosave_failures > before) {
        snprintf(m, sizeof m, "AUTO-SAVE FAILED: %.300s", err);
        ui_set_msg(m, 4.0);
    }
}

static int handle_key(int ch, Trainer *t, UI *ui, int *bench_reset) {
    switch (ch) {
    case 'q': case 'Q': return 1;
    case '+': case '=': case KEY_UP: case KEY_RIGHT: if (ui->speed < 9) ui->speed++; break;
    case '-': case '_': case KEY_DOWN: case KEY_LEFT: if (ui->speed > 0) ui->speed--; break;
    case ' ': ui->paused = !ui->paused; break;
    case 't': case 'T': ui->turbo = !ui->turbo; break;
    case 'r': case 'R': trainer_reset(t); ui->shown_games = 0; *bench_reset = 1; break;
    case 's': case 'S': ui_save(t); autosave_mark = t->games; break;
    default: break;
    }
    return 0;
}

/* wait up to ms, handling keys; returns 1 if quit requested */
static int wait_keys(int ms, Trainer *t, UI *ui, int *bench_reset, int *resized) {
    double end = now_sec() + ms / 1000.0;
    for (;;) {
        int ch;
        double left = (end - now_sec()) * 1000.0;
        timeout(left > 0 ? (int)left : 0);
        ch = getch();
        if (ch == ERR) { if (left <= 0 || ms == 0) return 0; continue; }
        if (ch == KEY_RESIZE) { *resized = 1; return 0; }
        if (handle_key(ch, t, ui, bench_reset)) return 1;
        return 0;
    }
}

static int run_curses(Trainer *t) {
    UI ui;
    Bench bm;
    int have_bench = 0;
    long last_bench = -1;
    memset(&ui, 0, sizeof ui);
    ui.speed = 2;

    initscr();
    cbreak();
    noecho();
    keypad(stdscr, TRUE);
    curs_set(0);
    if (has_colors()) {
        start_color();
        init_pair(CP_TEXT, COLOR_WHITE, COLOR_BLACK);
        init_pair(CP_X, COLOR_RED, COLOR_BLACK);
        init_pair(CP_O, COLOR_GREEN, COLOR_BLACK);
        init_pair(CP_FLASH, COLOR_WHITE, COLOR_WHITE);
        init_pair(CP_WIN, COLOR_YELLOW, COLOR_BLACK);
        init_pair(CP_BAR, COLOR_CYAN, COLOR_BLACK);
        init_pair(CP_DIM, COLOR_WHITE, COLOR_BLACK);
        init_pair(CP_TITLE, COLOR_WHITE, COLOR_BLACK);
    }
    set_bg_normal();
    refresh();

    for (;;) {
        int b[9] = {0};
        int moves[10];
        int res, line = -1, k, quit = 0, resized = 0, bench_reset = 0;
        int fast;
        char result[128] = "";
        int top, left, stats_top;

        /* turbo: run 500 training games between displayed games */
        if (ui.turbo && !ui.paused) {
            int i;
            for (i = 0; i < 500; i++) { play_self(t, 1, NULL); ui_autosave(t); }
        }

        res = play_self(t, 1, moves);
        ui_autosave(t);
        fast = ui.speed >= 7;

        for (k = 0; k <= moves[9]; k++) {
            if (k > 0) b[moves[k - 1]] = (k % 2 == 1) ? 1 : -1;
            if (LINES < 10 || COLS < 40) {
                erase();
                mvaddnstr(0, 0, "Terminal too small - please enlarge (q quits)", COLS);
                refresh();
            } else {
                top = 2;
                left = (COLS - BOARD_W) / 2;
                stats_top = top + BOARD_H + 1;
                erase();
                put_center(0, "GLOBAL THERMONUCLEAR WAR  ::  TIC-TAC-TOE SELF-PLAY TRAINING",
                           COLOR_PAIR(CP_TITLE) | A_BOLD);
                draw_board(b, top, left, -1);
                draw_stats(t, &ui, &bm, have_bench, "", stats_top);
                refresh();
            }
            if (!fast || k == moves[9]) {
                int delay = SPEED_DELAY[ui.speed];
                if (wait_keys(delay, t, &ui, &bench_reset, &resized)) { quit = 1; break; }
            } else {
                int ch = getch();
                if (ch == KEY_RESIZE) resized = 1;
                else if (ch != ERR && handle_key(ch, t, &ui, &bench_reset)) { quit = 1; break; }
            }
            while (ui.paused && !quit) {
                int ch;
                timeout(100);
                ch = getch();
                if (ch == KEY_RESIZE) { erase(); refresh(); }
                if (ch != ERR && handle_key(ch, t, &ui, &bench_reset)) quit = 1;
                if (bench_reset) break;
                /* keep the status line / save message current while paused */
                if (LINES >= 10 && COLS >= 40) {
                    top = 2;
                    left = (COLS - BOARD_W) / 2;
                    stats_top = top + BOARD_H + 1;
                    erase();
                    put_center(0, "GLOBAL THERMONUCLEAR WAR  ::  TIC-TAC-TOE SELF-PLAY TRAINING",
                               COLOR_PAIR(CP_TITLE) | A_BOLD);
                    draw_board(b, top, left, -1);
                    draw_stats(t, &ui, &bm, have_bench, "", stats_top);
                    refresh();
                }
            }
            if (bench_reset) break;
        }
        if (quit) break;
        if (bench_reset) { have_bench = 0; last_bench = -1; flash_screen(); continue; }

        /* periodic benchmark */
        if (last_bench < 0 || t->games - last_bench >= 250) {
            benchmark(t, &bm, 100, 400);
            have_bench = 1;
            last_bench = t->games;
        }

        winner_line(b, &line);
        if (res == 1) snprintf(result, sizeof result, ">>>  X  WINS  <<<");
        else if (res == -1) snprintf(result, sizeof result, ">>>  O  WINS  <<<");
        else snprintf(result, sizeof result, ">>>  DRAW  <<<");

        /* highlight result */
        if (LINES >= 10 && COLS >= 40) {
            top = 2; left = (COLS - BOARD_W) / 2; stats_top = top + BOARD_H + 1;
            erase();
            put_center(0, "GLOBAL THERMONUCLEAR WAR  ::  TIC-TAC-TOE SELF-PLAY TRAINING",
                       COLOR_PAIR(CP_TITLE) | A_BOLD);
            draw_board(b, top, left, res ? line : -1);
            draw_stats(t, &ui, &bm, have_bench, result, stats_top);
            refresh();
        }
        {
            int hl_delay = fast ? 30 : SPEED_DELAY[ui.speed] + 150;
            if (ui.speed >= 8) hl_delay = 10;
            if (wait_keys(hl_delay, t, &ui, &bench_reset, &resized)) break;
        }
        flash_screen();

        /* fast modes: several training games per displayed frame */
        if (fast && !ui.turbo) {
            int i, extra = SPEED_GPF[ui.speed] - 1;
            for (i = 0; i < extra; i++) { play_self(t, 1, NULL); ui_autosave(t); }
        }
    }

    endwin();
    /* save on clean quit */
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

/* ----------------------------- main ----------------------------- */
static void usage(const char *p) {
    printf("Usage: %s [--headless] [--games N] [--seed S] [--weights PATH] [--fresh] [--no-save] [--save-every N]\n", p);
    printf("  (no args)   ncurses WarGames-style training display\n");
    printf("  --headless  train without display and benchmark vs minimax and random\n");
    printf("  --games N   number of training games for --headless (default 40000)\n");
    printf("  --seed S    RNG seed (default: time-based)\n");
    printf("  --weights P weights JSON file (default %s in the current directory)\n", DEFAULT_WEIGHTS_PATH);
    printf("  --fresh     ignore an existing weights file and start from random weights\n");
    printf("  --no-save   --headless only: do not save weights when training finishes\n");
    printf("  --save-every N  auto-save every N training games (0 = off).\n");
    printf("              display: default 100; headless: default off (saves once at the end)\n");    printf("Weights: loaded automatically at startup if the file exists (unless --fresh).\n");
    printf("         --headless saves after training; the display saves with 's', on quit ('q'),\n");
    printf("         and automatically every 100 games. Writes are atomic (temp file + rename).\n");
}

int main(int argc, char **argv) {
    Trainer t;
    int headless = 0, i, seeded = 0, fresh = 0, no_save = 0, loaded = 0;
    long games = 40000;
    long save_every_arg = 100;
    memset(&t, 0, sizeof t);
    trainer_defaults(&t);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--headless")) headless = 1;
        else if (!strcmp(argv[i], "--games") && i + 1 < argc) games = atol(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) { rng_seed(strtoull(argv[++i], NULL, 10)); seeded = 1; }
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) t.lr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--entropy") && i + 1 < argc) t.entropy = atof(argv[++i]);
        else if (!strcmp(argv[i], "--td") && i + 1 < argc) t.td_weight = atof(argv[++i]);
        else if (!strcmp(argv[i], "--draw") && i + 1 < argc) t.draw_reward = atof(argv[++i]);
        else if (!strcmp(argv[i], "--randstart") && i + 1 < argc) t.p_randstart = atof(argv[++i]);
        else if (!strcmp(argv[i], "--eps") && i + 1 < argc) t.eps_start = atof(argv[++i]);
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights_path = argv[++i];
        else if (!strcmp(argv[i], "--fresh")) fresh = 1;
        else if (!strcmp(argv[i], "--no-save")) no_save = 1;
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
    trainer_reset(&t);
    minimax_init();
    if (!fresh && file_exists(weights_path)) {
        char err[256];
        if (load_weights(&t, weights_path, err, sizeof err) != 0) {
            fprintf(stderr, "ERROR: could not load weights: %s\n", err);
            fprintf(stderr, "Fix or move the file, or start from random weights with --fresh.\n");
            return 1;
        }
        t.saved_games = t.games;
        loaded = 1;
        autosave_mark = t.games;
        snprintf(weights_status, sizeof weights_status, "Loaded weights from %s (%ld games trained)",
                 weights_path, t.games);
    } else if (fresh && file_exists(weights_path)) {
        snprintf(weights_status, sizeof weights_status, "--fresh: ignoring %s, starting from random weights", weights_path);
    } else {
        snprintf(weights_status, sizeof weights_status, "No weights file %s yet: starting from random weights", weights_path);
    }
    if (headless) return run_headless(&t, games, 1, !no_save);
    if (loaded) ui_set_msg(weights_status, 6.0);
    return run_curses(&t);
}

/*
 * nnue_eval.h — Self-contained HalfKP NNUE C11 + ARM NEON incremental evaluator.
 * Architecture: HalfKP (40960 -> 256) x2 [STM, NSTM] -> 32 -> 32 -> 1 (SCReLU)
 * Binary format: "CDNNUE01" (little-endian float32, feature-major ft_w).
 * 100% compatible with unmodified chess_rules.h / ChessBoard.
 */
#ifndef CD_NNUE_EVAL_H
#define CD_NNUE_EVAL_H

#include "chess_rules.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define CD_NNUE_NEON 1
#else
#define CD_NNUE_NEON 0
#endif

#define CD_NNUE_FT_IN   40960
#define CD_NNUE_FT_OUT  256
#define CD_NNUE_L1      32
#define CD_NNUE_L2      32

typedef struct {
    float *ft_w;   /* [40960 * 256], 64-byte aligned, feature-major */
    float *ft_b;   /* [256] */
    float *l1_w;   /* [32 * 512] */
    float *l1_b;   /* [32] */
    float *l2_w;   /* [32 * 32] */
    float *l2_b;   /* [32] */
    float *out_w;  /* [32] */
    float  out_b;
    float  eval_scale;
} CDNNUENet;

typedef struct {
    float v[2][CD_NNUE_FT_OUT] __attribute__((aligned(64))); /* [0]=White, [1]=Black */
    int   ksq[2];                                            /* actual king square 0..63 */
} CDNNUEAcc;

static inline float *cd_nnue_alloc_f32(size_t n) {
    void *p = NULL;
    size_t bytes = n * sizeof(float);
    if (bytes < 64) bytes = 64;
    if (posix_memalign(&p, 64, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    return (float *)p;
}

static inline void cd_nnue_free(CDNNUENet *net) {
    if (!net) return;
    free(net->ft_w); free(net->ft_b);
    free(net->l1_w); free(net->l1_b);
    free(net->l2_w); free(net->l2_b);
    free(net->out_w);
    memset(net, 0, sizeof(*net));
}

static inline int cd_nnue_load(const char *path, CDNNUENet *net) {
    memset(net, 0, sizeof(*net));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8];
    uint32_t dims[4];
    float scale = 400.0f;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "CDNNUE01", 8) != 0) { fclose(f); return -1; }
    if (fread(dims, sizeof(uint32_t), 4, f) != 4) { fclose(f); return -1; }
    if (fread(&scale, sizeof(float), 1, f) != 1) { fclose(f); return -1; }
    if (dims[0] != CD_NNUE_FT_IN || dims[1] != CD_NNUE_FT_OUT ||
        dims[2] != CD_NNUE_L1 || dims[3] != CD_NNUE_L2) { fclose(f); return -1; }

    net->eval_scale = scale;
    net->ft_w  = cd_nnue_alloc_f32((size_t)CD_NNUE_FT_IN * CD_NNUE_FT_OUT);
    net->ft_b  = cd_nnue_alloc_f32(CD_NNUE_FT_OUT);
    net->l1_w  = cd_nnue_alloc_f32(CD_NNUE_L1 * (CD_NNUE_FT_OUT * 2));
    net->l1_b  = cd_nnue_alloc_f32(CD_NNUE_L1);
    net->l2_w  = cd_nnue_alloc_f32(CD_NNUE_L2 * CD_NNUE_L1);
    net->l2_b  = cd_nnue_alloc_f32(CD_NNUE_L2);
    net->out_w = cd_nnue_alloc_f32(CD_NNUE_L2);
    if (!net->ft_w || !net->ft_b || !net->l1_w || !net->l1_b ||
        !net->l2_w || !net->l2_b || !net->out_w) {
        fclose(f); cd_nnue_free(net); return -1;
    }

    int ok = 1;
    ok &= (fread(net->ft_w,  sizeof(float), (size_t)CD_NNUE_FT_IN * CD_NNUE_FT_OUT, f) == (size_t)CD_NNUE_FT_IN * CD_NNUE_FT_OUT);
    ok &= (fread(net->ft_b,  sizeof(float), CD_NNUE_FT_OUT, f) == CD_NNUE_FT_OUT);
    ok &= (fread(net->l1_w,  sizeof(float), CD_NNUE_L1 * (CD_NNUE_FT_OUT * 2), f) == CD_NNUE_L1 * (CD_NNUE_FT_OUT * 2));
    ok &= (fread(net->l1_b,  sizeof(float), CD_NNUE_L1, f) == CD_NNUE_L1);
    ok &= (fread(net->l2_w,  sizeof(float), CD_NNUE_L2 * CD_NNUE_L1, f) == CD_NNUE_L2 * CD_NNUE_L1);
    ok &= (fread(net->l2_b,  sizeof(float), CD_NNUE_L2, f) == CD_NNUE_L2);
    ok &= (fread(net->out_w, sizeof(float), CD_NNUE_L2, f) == CD_NNUE_L2);
    ok &= (fread(&net->out_b, sizeof(float), 1, f) == 1);
    fclose(f);
    if (!ok) { cd_nnue_free(net); return -1; }
    return 0;
}

static inline int cd_nnue_halfkp_idx(int persp, int ksq_actual, int pc, int sq) {
    int is_black_pc = (pc > CHESS_WK);
    int pt0 = (is_black_pc ? (pc - 7) : (pc - 1)); /* 0..4 (P..Q) */
    int slot = (is_black_pc == persp) ? pt0 : (5 + pt0);
    int ksq = (persp == CHESS_WHITE) ? ksq_actual : (ksq_actual ^ 56);
    int psq = (persp == CHESS_WHITE) ? sq : (sq ^ 56);
    return ((ksq * 10) + slot) * 64 + psq;
}

static inline void cd_nnue_vec_add(float *dst, const float *src) {
#if CD_NNUE_NEON
    for (int j = 0; j < CD_NNUE_FT_OUT; j += 16) {
        vst1q_f32(dst + j,      vaddq_f32(vld1q_f32(dst + j),      vld1q_f32(src + j)));
        vst1q_f32(dst + j + 4,  vaddq_f32(vld1q_f32(dst + j + 4),  vld1q_f32(src + j + 4)));
        vst1q_f32(dst + j + 8,  vaddq_f32(vld1q_f32(dst + j + 8),  vld1q_f32(src + j + 8)));
        vst1q_f32(dst + j + 12, vaddq_f32(vld1q_f32(dst + j + 12), vld1q_f32(src + j + 12)));
    }
#else
    for (int j = 0; j < CD_NNUE_FT_OUT; j++) dst[j] += src[j];
#endif
}

static inline void cd_nnue_vec_sub(float *dst, const float *src) {
#if CD_NNUE_NEON
    for (int j = 0; j < CD_NNUE_FT_OUT; j += 16) {
        vst1q_f32(dst + j,      vsubq_f32(vld1q_f32(dst + j),      vld1q_f32(src + j)));
        vst1q_f32(dst + j + 4,  vsubq_f32(vld1q_f32(dst + j + 4),  vld1q_f32(src + j + 4)));
        vst1q_f32(dst + j + 8,  vsubq_f32(vld1q_f32(dst + j + 8),  vld1q_f32(src + j + 8)));
        vst1q_f32(dst + j + 12, vsubq_f32(vld1q_f32(dst + j + 12), vld1q_f32(src + j + 12)));
    }
#else
    for (int j = 0; j < CD_NNUE_FT_OUT; j++) dst[j] -= src[j];
#endif
}

static inline void cd_nnue_refresh_persp(const CDNNUENet *net, const ChessBoard *b, CDNNUEAcc *acc, int persp) {
    int kpc = (persp == CHESS_WHITE) ? CHESS_WK : CHESS_BK;
    int ksq = 0;
    for (int sq = 0; sq < 64; sq++) {
        if (b->sq[sq] == kpc) { ksq = sq; break; }
    }
    acc->ksq[persp] = ksq;
    memcpy(acc->v[persp], net->ft_b, sizeof(float) * CD_NNUE_FT_OUT);
    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (!pc || pc == CHESS_WK || pc == CHESS_BK) continue;
        int f = cd_nnue_halfkp_idx(persp, ksq, pc, sq);
        cd_nnue_vec_add(acc->v[persp], net->ft_w + (size_t)f * CD_NNUE_FT_OUT);
    }
}

static inline void cd_nnue_refresh(const CDNNUENet *net, const ChessBoard *b, CDNNUEAcc *acc) {
    cd_nnue_refresh_persp(net, b, acc, CHESS_WHITE);
    cd_nnue_refresh_persp(net, b, acc, CHESS_BLACK);
}

/* Incremental O(1) accumulator update from prev_board -> next_board after applying m. */
static inline void cd_nnue_update_move(const CDNNUENet *net, const ChessBoard *prev_b,
                                       const ChessMove *m, const ChessBoard *next_b,
                                       CDNNUEAcc *acc) {
    int moving_pc = prev_b->sq[m->from];
    int cap_pc = prev_b->sq[m->to];
    int ep_sq = -1;
    int ep_pc = CHESS_EMPTY;
    if (m->flags & CHESS_MOVE_EP) {
        ep_sq = (prev_b->side == CHESS_WHITE) ? (m->to - 8) : (m->to + 8);
        ep_pc = prev_b->sq[ep_sq];
    }
    int placed_pc = m->promo ? m->promo : moving_pc;

    for (int persp = 0; persp < 2; persp++) {
        int own_king = (persp == CHESS_WHITE) ? CHESS_WK : CHESS_BK;
        if (moving_pc == own_king) {
            cd_nnue_refresh_persp(net, next_b, acc, persp);
            continue;
        }
        int ksq = acc->ksq[persp];
        float *dst = acc->v[persp];

        /* Moving piece (skip if it's the opponent's king, since kings aren't in HalfKP) */
        if (moving_pc != CHESS_WK && moving_pc != CHESS_BK) {
            int f_sub = cd_nnue_halfkp_idx(persp, ksq, moving_pc, m->from);
            cd_nnue_vec_sub(dst, net->ft_w + (size_t)f_sub * CD_NNUE_FT_OUT);
            int f_add = cd_nnue_halfkp_idx(persp, ksq, placed_pc, m->to);
            cd_nnue_vec_add(dst, net->ft_w + (size_t)f_add * CD_NNUE_FT_OUT);
        }

        /* Capture (normal or en passant) */
        if (ep_pc != CHESS_EMPTY) {
            int f_ep = cd_nnue_halfkp_idx(persp, ksq, ep_pc, ep_sq);
            cd_nnue_vec_sub(dst, net->ft_w + (size_t)f_ep * CD_NNUE_FT_OUT);
        } else if (cap_pc != CHESS_EMPTY && cap_pc != CHESS_WK && cap_pc != CHESS_BK) {
            int f_cap = cd_nnue_halfkp_idx(persp, ksq, cap_pc, m->to);
            cd_nnue_vec_sub(dst, net->ft_w + (size_t)f_cap * CD_NNUE_FT_OUT);
        }

        /* Opponent castling rook move (own castling took the king-refresh branch above) */
        if (m->flags & (CHESS_MOVE_CASTLE_K | CHESS_MOVE_CASTLE_Q)) {
            int rook_pc = (prev_b->side == CHESS_WHITE) ? CHESS_WR : CHESS_BR;
            int r_from, r_to;
            if (prev_b->side == CHESS_WHITE) {
                r_from = (m->flags & CHESS_MOVE_CASTLE_K) ? 7 : 0;
                r_to   = (m->flags & CHESS_MOVE_CASTLE_K) ? 5 : 3;
            } else {
                r_from = (m->flags & CHESS_MOVE_CASTLE_K) ? 63 : 56;
                r_to   = (m->flags & CHESS_MOVE_CASTLE_K) ? 61 : 59;
            }
            int f_rs = cd_nnue_halfkp_idx(persp, ksq, rook_pc, r_from);
            int f_ra = cd_nnue_halfkp_idx(persp, ksq, rook_pc, r_to);
            cd_nnue_vec_sub(dst, net->ft_w + (size_t)f_rs * CD_NNUE_FT_OUT);
            cd_nnue_vec_add(dst, net->ft_w + (size_t)f_ra * CD_NNUE_FT_OUT);
        }
    }
}

/* Forward pass from [STM, NSTM] accumulators -> centipawns for stm. */
static inline float cd_nnue_eval(const CDNNUENet *net, const CDNNUEAcc *acc, int stm) {
    float x0[CD_NNUE_FT_OUT * 2] __attribute__((aligned(64)));
    const float *a_stm  = acc->v[stm];
    const float *a_nstm = acc->v[stm ^ 1];

#if CD_NNUE_NEON
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    for (int j = 0; j < CD_NNUE_FT_OUT; j += 8) {
        float32x4_t s0 = vminq_f32(vmaxq_f32(vld1q_f32(a_stm  + j),     vzero), vone);
        float32x4_t s1 = vminq_f32(vmaxq_f32(vld1q_f32(a_stm  + j + 4), vzero), vone);
        float32x4_t n0 = vminq_f32(vmaxq_f32(vld1q_f32(a_nstm + j),     vzero), vone);
        float32x4_t n1 = vminq_f32(vmaxq_f32(vld1q_f32(a_nstm + j + 4), vzero), vone);
        vst1q_f32(x0 + j,                       vmulq_f32(s0, s0));
        vst1q_f32(x0 + j + 4,                   vmulq_f32(s1, s1));
        vst1q_f32(x0 + CD_NNUE_FT_OUT + j,      vmulq_f32(n0, n0));
        vst1q_f32(x0 + CD_NNUE_FT_OUT + j + 4,  vmulq_f32(n1, n1));
    }

    float h1[CD_NNUE_L1] __attribute__((aligned(64)));
    for (int r = 0; r < CD_NNUE_L1; r++) {
        const float *row = net->l1_w + (size_t)r * (CD_NNUE_FT_OUT * 2);
        float32x4_t s0 = vzero, s1 = vzero, s2 = vzero, s3 = vzero;
        for (int j = 0; j < CD_NNUE_FT_OUT * 2; j += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(x0 + j),      vld1q_f32(row + j));
            s1 = vfmaq_f32(s1, vld1q_f32(x0 + j + 4),  vld1q_f32(row + j + 4));
            s2 = vfmaq_f32(s2, vld1q_f32(x0 + j + 8),  vld1q_f32(row + j + 8));
            s3 = vfmaq_f32(s3, vld1q_f32(x0 + j + 12), vld1q_f32(row + j + 12));
        }
        float v = net->l1_b[r] + vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
        h1[r] = v * v;
    }

    float out = net->out_b;
    for (int r = 0; r < CD_NNUE_L2; r++) {
        const float *row = net->l2_w + (size_t)r * CD_NNUE_L1;
        float32x4_t s0 = vzero, s1 = vzero;
        for (int j = 0; j < CD_NNUE_L1; j += 8) {
            s0 = vfmaq_f32(s0, vld1q_f32(h1 + j),     vld1q_f32(row + j));
            s1 = vfmaq_f32(s1, vld1q_f32(h1 + j + 4), vld1q_f32(row + j + 4));
        }
        float v = net->l2_b[r] + vaddvq_f32(vaddq_f32(s0, s1));
        if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
        out += net->out_w[r] * (v * v);
    }
    return out * net->eval_scale;
#else
    for (int j = 0; j < CD_NNUE_FT_OUT; j++) {
        float s = a_stm[j];  if (s < 0.0f) s = 0.0f; else if (s > 1.0f) s = 1.0f;
        float n = a_nstm[j]; if (n < 0.0f) n = 0.0f; else if (n > 1.0f) n = 1.0f;
        x0[j] = s * s;
        x0[CD_NNUE_FT_OUT + j] = n * n;
    }
    float h1[CD_NNUE_L1];
    for (int r = 0; r < CD_NNUE_L1; r++) {
        const float *row = net->l1_w + (size_t)r * (CD_NNUE_FT_OUT * 2);
        float v = net->l1_b[r];
        for (int j = 0; j < CD_NNUE_FT_OUT * 2; j++) v += x0[j] * row[j];
        if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
        h1[r] = v * v;
    }
    float out = net->out_b;
    for (int r = 0; r < CD_NNUE_L2; r++) {
        const float *row = net->l2_w + (size_t)r * CD_NNUE_L1;
        float v = net->l2_b[r];
        for (int j = 0; j < CD_NNUE_L1; j++) v += h1[j] * row[j];
        if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
        out += net->out_w[r] * (v * v);
    }
    return out * net->eval_scale;
#endif
}

#endif /* CD_NNUE_EVAL_H */

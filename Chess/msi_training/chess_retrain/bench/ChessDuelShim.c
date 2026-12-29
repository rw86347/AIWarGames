#include "ChessDuelBridge.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nnue_eval.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define CD_USE_NEON 1
#else
#define CD_USE_NEON 0
#endif

#define NET_IN        773
#define NET_H_MAX     4096
#define NET_H2_MAX    256

/* Activation types */
#define CD_ACT_RELU   0
#define CD_ACT_SCRELU 1

/* Feature-major float32 neural network (773 -> h1 -> 1 or 773 -> h1 -> h2 -> 1).
 * Weights are 16-byte aligned and padded to multiples of 16 for NEON SIMD. */
typedef struct {
    int h;        /* hidden1 size */
    int h_pad;    /* padded to multiple of 16 */
    int h2;       /* optional hidden2 size (0 = 1-hidden-layer legacy format) */
    int h2_pad;   /* padded to multiple of 16 */
    int act;      /* CD_ACT_RELU or CD_ACT_SCRELU */
    float *w1_t;  /* [NET_IN * h_pad], feature-major: w1_t[feat * h_pad + j] */
    float *b1;    /* [h_pad] */
    float *w2;    /* if h2==0: [h_pad]; if h2>0: [h2 * h_pad] (row-major per h2 neuron) */
    float *b2;    /* if h2==0: [1];     if h2>0: [h2_pad] */
    float *w3;    /* if h2>0:  [h2_pad] */
    float b3;     /* if h2>0: scalar output bias */
} CDEvalNet;

/* ---------------- Transposition Table ---------------- */
#define CD_TT_BITS  20
#define CD_TT_SIZE  (1u << CD_TT_BITS)
#define CD_TT_MASK  (CD_TT_SIZE - 1u)

enum {
    CD_TT_NONE  = 0,
    CD_TT_EXACT = 1,
    CD_TT_LOWER = 2,
    CD_TT_UPPER = 3
};

typedef struct {
    uint64_t key;
    float    score;
    uint16_t move;
    int8_t   depth;
    uint8_t  flag;
    uint8_t  gen;
    uint8_t  _pad[3];
} CDTTEntry;

typedef struct {
    CDTTEntry *entries;
    uint8_t    gen;
} CDTransTable;

struct CDWeightsModel {
    CDEvalNet     white;
    CDEvalNet     black;
    int           games_trained;
    float         eval_scale;  /* multiplies raw net output into centipawns */
    CDTransTable *tt;
    int           is_nnue;     /* 1 = HalfKP NNUE loaded from a CDNNUE01 .bin file */
    CDNNUENet     nnue;
};

/* ---------------- JSON Parser Helpers ---------------- */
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

static int parse_double_field(const char *json, const char *key, double *out_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p) return -1;
    p = skip_ws(p + 1);
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return -1;
    *out_val = v;
    return 0;
}

static int parse_string_field(const char *json, const char *key, char *out, size_t out_sz) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p) return -1;
    p = skip_ws(p + 1);
    if (*p != '"') return -1;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_sz) {
        out[i++] = *p++;
    }
    out[i] = '\0';
    return (*p == '"') ? 0 : -1;
}

static int parse_float_array(const char *start, const char *key, float *out, int expected) {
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
        out[i] = strtof(p, &end);
        if (end == p) return -1;
        p = skip_ws(end);
        if (i + 1 < expected) {
            if (*p != ',') return -1;
            p++;
        }
    }
    return 0;
}

static float *alloc_aligned_floats(size_t count) {
    void *ptr = NULL;
    size_t bytes = count * sizeof(float);
    if (bytes == 0) bytes = 16;
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (float *)ptr;
}

static void free_net(CDEvalNet *net) {
    free(net->w1_t);
    free(net->b1);
    free(net->w2);
    free(net->b2);
    free(net->w3);
    memset(net, 0, sizeof(*net));
}

static int load_net_block(const char *json, const char *block_key, CDEvalNet *net,
                          int hidden, int hidden2, int act) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", block_key);
    const char *p = strstr(json, pat);
    if (!p) return -1;

    int h_pad = (hidden + 15) & ~15;
    int h2_pad = hidden2 > 0 ? ((hidden2 + 15) & ~15) : 0;

    net->h = hidden;
    net->h_pad = h_pad;
    net->h2 = hidden2;
    net->h2_pad = h2_pad;
    net->act = act;

    float *tmp_w1 = (float *)malloc(sizeof(float) * (size_t)hidden * NET_IN);
    net->w1_t = alloc_aligned_floats((size_t)NET_IN * (size_t)h_pad);
    net->b1   = alloc_aligned_floats((size_t)h_pad);
    if (!tmp_w1 || !net->w1_t || !net->b1) {
        free(tmp_w1);
        return -1;
    }

    if (parse_float_array(p, "w1", tmp_w1, hidden * NET_IN) != 0) {
        free(tmp_w1);
        return -1;
    }
    /* Transpose w1 from neuron-major [hidden][NET_IN] to feature-major [NET_IN][h_pad] */
    for (int j = 0; j < hidden; j++) {
        const float *src = tmp_w1 + (size_t)j * NET_IN;
        for (int i = 0; i < NET_IN; i++) {
            net->w1_t[(size_t)i * (size_t)h_pad + (size_t)j] = src[i];
        }
    }
    free(tmp_w1);

    if (parse_float_array(p, "b1", net->b1, hidden) != 0) return -1;

    if (hidden2 == 0) {
        net->w2 = alloc_aligned_floats((size_t)h_pad);
        net->b2 = alloc_aligned_floats(4);
        if (!net->w2 || !net->b2) return -1;
        if (parse_float_array(p, "w2", net->w2, hidden) != 0) return -1;
        if (parse_float_array(p, "b2", net->b2, 1) != 0) return -1;
    } else {
        float *tmp_w2 = (float *)malloc(sizeof(float) * (size_t)hidden2 * (size_t)hidden);
        net->w2 = alloc_aligned_floats((size_t)hidden2 * (size_t)h_pad);
        net->b2 = alloc_aligned_floats((size_t)h2_pad);
        net->w3 = alloc_aligned_floats((size_t)h2_pad);
        if (!tmp_w2 || !net->w2 || !net->b2 || !net->w3) {
            free(tmp_w2);
            return -1;
        }
        if (parse_float_array(p, "w2", tmp_w2, hidden2 * hidden) != 0) {
            free(tmp_w2);
            return -1;
        }
        for (int r = 0; r < hidden2; r++) {
            memcpy(net->w2 + (size_t)r * (size_t)h_pad,
                   tmp_w2 + (size_t)r * (size_t)hidden,
                   sizeof(float) * (size_t)hidden);
        }
        free(tmp_w2);
        if (parse_float_array(p, "b2", net->b2, hidden2) != 0) return -1;
        if (parse_float_array(p, "w3", net->w3, hidden2) != 0) return -1;
        if (parse_float_array(p, "b3", &net->b3, 1) != 0) return -1;
    }
    return 0;
}

/* Load a HalfKP NNUE "CDNNUE01" binary (nnue_eval.h format). */
static int cd_load_nnue_model(const char *path, CDWeightsModel **out_model, char *err_buf, size_t err_size) {
    CDWeightsModel *m = (CDWeightsModel *)calloc(1, sizeof(CDWeightsModel));
    if (!m) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Out of memory");
        return -1;
    }
    if (cd_nnue_load(path, &m->nnue) != 0) {
        free(m);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid or truncated HalfKP NNUE (.bin) file");
        return -1;
    }
    m->is_nnue = 1;
    m->games_trained = 0; /* .bin header stores no game count */
    m->eval_scale = m->nnue.eval_scale;

    m->tt = (CDTransTable *)calloc(1, sizeof(CDTransTable));
    if (m->tt) {
        m->tt->entries = (CDTTEntry *)calloc(CD_TT_SIZE, sizeof(CDTTEntry));
        m->tt->gen = 1;
        if (!m->tt->entries) {
            free(m->tt);
            m->tt = NULL;
        }
    }
    *out_model = m;
    return 0;
}

static int cd_file_is_nnue_bin(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[8] = {0};
    size_t n = fread(magic, 1, 8, f);
    fclose(f);
    return n == 8 && memcmp(magic, "CDNNUE01", 8) == 0;
}

int cd_weights_load(const char *path, CDWeightsModel **out_model, char *err_buf, size_t err_size) {
    if (!path || !out_model) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid arguments");
        return -1;
    }
    *out_model = NULL;
    /* Detect by magic bytes: "CDNNUE01" => HalfKP NNUE .bin, otherwise legacy JSON MLP. */
    if (cd_file_is_nnue_bin(path)) {
        return cd_load_nnue_model(path, out_model, err_buf, err_size);
    }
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
    if (sz <= 0 || sz > 128L * 1024L * 1024L) {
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

    int inputs = NET_IN;
    if (parse_int_field(buf, "inputs", &inputs) == 0 && inputs != NET_IN) {
        free(m);
        free(buf);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Unsupported input size");
        return -1;
    }
    int hidden = 64;
    if (parse_int_field(buf, "hidden", &hidden) != 0) hidden = 64;
    if (hidden < 1 || hidden > NET_H_MAX) {
        free(m);
        free(buf);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Unsupported hidden size");
        return -1;
    }
    int hidden2 = 0;
    if (parse_int_field(buf, "hidden2", &hidden2) == 0) {
        if (hidden2 < 0 || hidden2 > NET_H2_MAX) {
            free(m);
            free(buf);
            if (err_buf && err_size) snprintf(err_buf, err_size, "Unsupported hidden2 size");
            return -1;
        }
    }

    int act = CD_ACT_RELU;
    char act_str[32] = {0};
    if (parse_string_field(buf, "activation", act_str, sizeof(act_str)) == 0) {
        if (strcmp(act_str, "screlu") == 0) act = CD_ACT_SCRELU;
    }

    double scale = 1200.0; /* Legacy [-1, 1] weights: 1 pawn ~ 0.08 -> ~100 cp */
    if (parse_double_field(buf, "eval_scale", &scale) == 0 && scale > 0.0) {
        m->eval_scale = (float)scale;
    } else {
        m->eval_scale = 1200.0f;
    }

    if (load_net_block(buf, "net_white", &m->white, hidden, hidden2, act) != 0) {
        free_net(&m->white);
        free(m);
        free(buf);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid or missing net_white weights");
        return -1;
    }
    if (load_net_block(buf, "net_black", &m->black, hidden, hidden2, act) != 0) {
        free_net(&m->white);
        free_net(&m->black);
        free(m);
        free(buf);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid or missing net_black weights");
        return -1;
    }

    free(buf);

    m->tt = (CDTransTable *)calloc(1, sizeof(CDTransTable));
    if (m->tt) {
        m->tt->entries = (CDTTEntry *)calloc(CD_TT_SIZE, sizeof(CDTTEntry));
        m->tt->gen = 1;
        if (!m->tt->entries) {
            free(m->tt);
            m->tt = NULL;
        }
    }

    *out_model = m;
    return 0;
}

void cd_weights_free(CDWeightsModel *model) {
    if (!model) return;
    if (model->is_nnue) cd_nnue_free(&model->nnue);
    free_net(&model->white);
    free_net(&model->black);
    if (model->tt) {
        free(model->tt->entries);
        free(model->tt);
    }
    free(model);
}

int cd_weights_games_trained(const CDWeightsModel *model) {
    return model ? model->games_trained : 0;
}

int cd_weights_is_nnue(const CDWeightsModel *model) {
    return model ? model->is_nnue : 0;
}

/* ---------------- NEON SIMD Neural Evaluation ---------------- */
static float eval_afterstate_fast(const CDEvalNet *net, const ChessBoard *b) {
    const int color = b->side;
    int active[40];
    int n_act = 0;

    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (!pc) continue;
        int r = sq >> 3;
        int c = sq & 7;
        if (color == CHESS_BLACK) r = 7 - r;
        int mapped = (r << 3) | c;
        int is_black_pc = (pc > CHESS_WK);
        int pt = (is_black_pc ? (pc - 6) : pc) - 1;
        int plane = (is_black_pc == color) ? pt : (6 + pt);
        active[n_act++] = (plane << 6) | mapped;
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

    const int h_pad = net->h_pad;
    float acc_buf[NET_H_MAX] __attribute__((aligned(64)));
    memcpy(acc_buf, net->b1, sizeof(float) * (size_t)h_pad);

#if CD_USE_NEON
    /* Layer 1 sparse accumulation: acc += w1_t[feat] */
    for (int k = 0; k < n_act; k++) {
        const float *row = net->w1_t + (size_t)active[k] * (size_t)h_pad;
        for (int j = 0; j < h_pad; j += 16) {
            float32x4_t a0 = vld1q_f32(acc_buf + j);
            float32x4_t a1 = vld1q_f32(acc_buf + j + 4);
            float32x4_t a2 = vld1q_f32(acc_buf + j + 8);
            float32x4_t a3 = vld1q_f32(acc_buf + j + 12);
            float32x4_t w0 = vld1q_f32(row + j);
            float32x4_t w1 = vld1q_f32(row + j + 4);
            float32x4_t w2 = vld1q_f32(row + j + 8);
            float32x4_t w3 = vld1q_f32(row + j + 12);
            vst1q_f32(acc_buf + j,      vaddq_f32(a0, w0));
            vst1q_f32(acc_buf + j + 4,  vaddq_f32(a1, w1));
            vst1q_f32(acc_buf + j + 8,  vaddq_f32(a2, w2));
            vst1q_f32(acc_buf + j + 12, vaddq_f32(a3, w3));
        }
    }

    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);

    if (net->h2 == 0) {
        float32x4_t s0 = vzero, s1 = vzero, s2 = vzero, s3 = vzero;
        const float *w2 = net->w2;
        if (net->act == CD_ACT_SCRELU) {
            for (int j = 0; j < h_pad; j += 16) {
                float32x4_t a0 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j),      vzero), vone);
                float32x4_t a1 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j + 4),  vzero), vone);
                float32x4_t a2 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j + 8),  vzero), vone);
                float32x4_t a3 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j + 12), vzero), vone);
                a0 = vmulq_f32(a0, a0);
                a1 = vmulq_f32(a1, a1);
                a2 = vmulq_f32(a2, a2);
                a3 = vmulq_f32(a3, a3);
                s0 = vfmaq_f32(s0, a0, vld1q_f32(w2 + j));
                s1 = vfmaq_f32(s1, a1, vld1q_f32(w2 + j + 4));
                s2 = vfmaq_f32(s2, a2, vld1q_f32(w2 + j + 8));
                s3 = vfmaq_f32(s3, a3, vld1q_f32(w2 + j + 12));
            }
        } else {
            for (int j = 0; j < h_pad; j += 16) {
                float32x4_t a0 = vmaxq_f32(vld1q_f32(acc_buf + j),      vzero);
                float32x4_t a1 = vmaxq_f32(vld1q_f32(acc_buf + j + 4),  vzero);
                float32x4_t a2 = vmaxq_f32(vld1q_f32(acc_buf + j + 8),  vzero);
                float32x4_t a3 = vmaxq_f32(vld1q_f32(acc_buf + j + 12), vzero);
                s0 = vfmaq_f32(s0, a0, vld1q_f32(w2 + j));
                s1 = vfmaq_f32(s1, a1, vld1q_f32(w2 + j + 4));
                s2 = vfmaq_f32(s2, a2, vld1q_f32(w2 + j + 8));
                s3 = vfmaq_f32(s3, a3, vld1q_f32(w2 + j + 12));
            }
        }
        float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        return net->b2[0] + vaddvq_f32(s);
    } else {
        /* Apply activation in-place to acc_buf */
        if (net->act == CD_ACT_SCRELU) {
            for (int j = 0; j < h_pad; j += 16) {
                float32x4_t a0 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j),      vzero), vone);
                float32x4_t a1 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j + 4),  vzero), vone);
                float32x4_t a2 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j + 8),  vzero), vone);
                float32x4_t a3 = vminq_f32(vmaxq_f32(vld1q_f32(acc_buf + j + 12), vzero), vone);
                vst1q_f32(acc_buf + j,      vmulq_f32(a0, a0));
                vst1q_f32(acc_buf + j + 4,  vmulq_f32(a1, a1));
                vst1q_f32(acc_buf + j + 8,  vmulq_f32(a2, a2));
                vst1q_f32(acc_buf + j + 12, vmulq_f32(a3, a3));
            }
        } else {
            for (int j = 0; j < h_pad; j += 16) {
                vst1q_f32(acc_buf + j,      vmaxq_f32(vld1q_f32(acc_buf + j),      vzero));
                vst1q_f32(acc_buf + j + 4,  vmaxq_f32(vld1q_f32(acc_buf + j + 4),  vzero));
                vst1q_f32(acc_buf + j + 8,  vmaxq_f32(vld1q_f32(acc_buf + j + 8),  vzero));
                vst1q_f32(acc_buf + j + 12, vmaxq_f32(vld1q_f32(acc_buf + j + 12), vzero));
            }
        }
        float out = net->b3;
        for (int r = 0; r < net->h2; r++) {
            const float *row = net->w2 + (size_t)r * (size_t)h_pad;
            float32x4_t s0 = vzero, s1 = vzero, s2 = vzero, s3 = vzero;
            for (int j = 0; j < h_pad; j += 16) {
                s0 = vfmaq_f32(s0, vld1q_f32(acc_buf + j),      vld1q_f32(row + j));
                s1 = vfmaq_f32(s1, vld1q_f32(acc_buf + j + 4),  vld1q_f32(row + j + 4));
                s2 = vfmaq_f32(s2, vld1q_f32(acc_buf + j + 8),  vld1q_f32(row + j + 8));
                s3 = vfmaq_f32(s3, vld1q_f32(acc_buf + j + 12), vld1q_f32(row + j + 12));
            }
            float v = net->b2[r] + vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
            if (net->act == CD_ACT_SCRELU) {
                if (v > 0.0f) {
                    if (v > 1.0f) v = 1.0f;
                    out += net->w3[r] * (v * v);
                }
            } else {
                if (v > 0.0f) out += net->w3[r] * v;
            }
        }
        return out;
    }
#else
    for (int k = 0; k < n_act; k++) {
        const float *row = net->w1_t + (size_t)active[k] * (size_t)h_pad;
        for (int j = 0; j < net->h; j++) acc_buf[j] += row[j];
    }
    if (net->h2 == 0) {
        float out = net->b2[0];
        for (int j = 0; j < net->h; j++) {
            float v = acc_buf[j];
            if (v > 0.0f) {
                if (net->act == CD_ACT_SCRELU) {
                    if (v > 1.0f) v = 1.0f;
                    v = v * v;
                }
                out += net->w2[j] * v;
            }
        }
        return out;
    } else {
        for (int j = 0; j < net->h; j++) {
            float v = acc_buf[j];
            if (v <= 0.0f) v = 0.0f;
            else if (net->act == CD_ACT_SCRELU) {
                if (v > 1.0f) v = 1.0f;
                v = v * v;
            }
            acc_buf[j] = v;
        }
        float out = net->b3;
        for (int r = 0; r < net->h2; r++) {
            const float *row = net->w2 + (size_t)r * (size_t)h_pad;
            float v = net->b2[r];
            for (int j = 0; j < net->h; j++) v += acc_buf[j] * row[j];
            if (v > 0.0f) {
                if (net->act == CD_ACT_SCRELU) {
                    if (v > 1.0f) v = 1.0f;
                    v = v * v;
                }
                out += net->w3[r] * v;
            }
        }
        return out;
    }
#endif
}

/* Evaluate position from side-to-move perspective in centipawns. */
static float cd_eval_leaf_stm(const CDWeightsModel *model, const ChessBoard *b) {
    if (model->is_nnue) {
        /* nnue_eval.h: refresh both perspectives, forward pass returns cp for b->side. */
        CDNNUEAcc acc;
        cd_nnue_refresh(&model->nnue, b, &acc);
        float ncp = cd_nnue_eval(&model->nnue, &acc, b->side);
        if (ncp > 25000.0f) ncp = 25000.0f;
        if (ncp < -25000.0f) ncp = -25000.0f;
        return ncp;
    }
    ChessBoard view = *b;
    view.side ^= 1;
    const CDEvalNet *net = (view.side == CHESS_WHITE) ? &model->white : &model->black;
    float raw = -eval_afterstate_fast(net, &view);
    float cp = raw * model->eval_scale;
    if (cp > 25000.0f) cp = 25000.0f;
    if (cp < -25000.0f) cp = -25000.0f;
    return cp;
}

/* ---------------- Tournament-Grade Alpha-Beta Search Engine ---------------- */
#define CD_MATE_SCORE        30000.0f
#define CD_MATE_THRESHOLD    29000.0f
#define CD_INF_SCORE         32000.0f
#define CD_SEARCH_MAX_DEPTH  64
#define CD_SEARCH_MAX_PLY    64
#define CD_SEARCH_MAX_QDEPTH 12
#define CD_DEFAULT_BUDGET    1.10

typedef struct {
    const CDWeightsModel *model;
    double        start_time;
    double        deadline;
    unsigned long nodes;
    unsigned long max_nodes;
    int           aborted;
    int           allow_abort;
    uint16_t      killers[CD_SEARCH_MAX_PLY][2];
    int           history[2][64][64];
} CDSearchCtx;

static double cd_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const int cd_piece_val[7] = { 0, 100, 320, 330, 500, 900, 20000 };

static inline uint16_t cd_pack_move(const ChessMove *m) {
    int pt = m->promo ? chess_piece_type(m->promo) : 0;
    return (uint16_t)((m->from & 63) | ((m->to & 63) << 6) | ((pt & 7) << 12));
}

static inline uint64_t cd_cur_hash(const ChessBoard *b) {
    if (b->history_len > 0) return b->history_hashes[b->history_len - 1];
    return chess_board_hash(b);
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

static int cd_has_non_pawn_material(const ChessBoard *b, int color) {
    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (!pc) continue;
        if (chess_piece_color(pc) == color) {
            int pt = chess_piece_type(pc);
            if (pt >= 2 && pt <= 5) return 1;
        }
    }
    return 0;
}

static int cd_is_insufficient_material(const ChessBoard *b) {
    int minors = 0;
    for (int sq = 0; sq < 64; sq++) {
        int pc = b->sq[sq];
        if (!pc) continue;
        int pt = chess_piece_type(pc);
        if (pt == 1 || pt == 4 || pt == 5) return 0; /* P, R, Q */
        if (pt == 2 || pt == 3) {
            minors++;
            if (minors > 1) return 0;
        }
    }
    return 1; /* K vs K, K+N vs K, K+B vs K */
}

static inline int cd_is_tactical(const ChessBoard *b, const ChessMove *m) {
    return b->sq[m->to] != CHESS_EMPTY || (m->flags & CHESS_MOVE_EP) != 0 || m->promo != 0;
}

static int cd_score_move(const CDSearchCtx *ctx, const ChessBoard *b, const ChessMove *m,
                         uint16_t tt_move, int ply) {
    uint16_t pm = cd_pack_move(m);
    if (tt_move && pm == tt_move) return 2000000;

    int s = 0;
    int captured = b->sq[m->to];
    if (captured != CHESS_EMPTY || (m->flags & CHESS_MOVE_EP)) {
        int vic = (m->flags & CHESS_MOVE_EP) ? 1 : chess_piece_type(captured);
        int att = chess_piece_type(b->sq[m->from]);
        s = 1000000 + 16 * cd_piece_val[vic] - cd_piece_val[att];
        if (m->promo != 0) s += cd_piece_val[chess_piece_type(m->promo)];
        return s;
    }
    if (m->promo != 0) {
        return 950000 + cd_piece_val[chess_piece_type(m->promo)];
    }
    if (ply < CD_SEARCH_MAX_PLY) {
        if (pm == ctx->killers[ply][0]) return 900000;
        if (pm == ctx->killers[ply][1]) return 890000;
    }
    return ctx->history[b->side][m->from][m->to];
}

static void cd_pick_best(ChessMove *list, int *scores, int n, int idx) {
    int best = idx;
    int best_s = scores[idx];
    for (int j = idx + 1; j < n; j++) {
        if (scores[j] > best_s) {
            best_s = scores[j];
            best = j;
        }
    }
    if (best != idx) {
        ChessMove tm = list[idx]; list[idx] = list[best]; list[best] = tm;
        scores[best] = scores[idx]; scores[idx] = best_s;
    }
}

static inline void cd_check_time(CDSearchCtx *ctx) {
    ctx->nodes++;
    if (ctx->max_nodes > 0 && ctx->nodes >= ctx->max_nodes && ctx->allow_abort) {
        ctx->aborted = 1;
        return;
    }
    if (ctx->allow_abort && (ctx->nodes & 2047UL) == 0) {
        if (cd_now_sec() >= ctx->deadline) ctx->aborted = 1;
    }
}

/* TT score mate-ply normalization */
static inline float cd_score_to_tt(float score, int ply) {
    if (score > CD_MATE_THRESHOLD)  return score + (float)ply;
    if (score < -CD_MATE_THRESHOLD) return score - (float)ply;
    return score;
}

static inline float cd_score_from_tt(float score, int ply) {
    if (score > CD_MATE_THRESHOLD)  return score - (float)ply;
    if (score < -CD_MATE_THRESHOLD) return score + (float)ply;
    return score;
}

static void cd_tt_store(const CDWeightsModel *model, uint64_t key, int depth,
                        float score, uint8_t flag, uint16_t move, int ply) {
    if (!model->tt || !model->tt->entries) return;
    CDTTEntry *e = &model->tt->entries[key & CD_TT_MASK];
    if (e->key == key && e->gen == model->tt->gen && e->depth > depth && flag != CD_TT_EXACT) {
        return;
    }
    e->key   = key;
    e->score = cd_score_to_tt(score, ply);
    e->move  = move ? move : (e->key == key ? e->move : 0);
    e->depth = (int8_t)(depth > 120 ? 120 : (depth < -120 ? -120 : depth));
    e->flag  = flag;
    e->gen   = model->tt->gen;
}

static float cd_qsearch(CDSearchCtx *ctx, ChessBoard *b, float alpha, float beta, int ply, int qdepth) {
    cd_check_time(ctx);
    if (ctx->aborted) return 0.0f;

    if (b->halfmove >= 100 || cd_is_repetition(b) || cd_is_insufficient_material(b)) return 0.0f;
    if (ply >= CD_SEARCH_MAX_PLY - 1) return cd_eval_leaf_stm(ctx->model, b);

    int in_chk = chess_in_check(b, b->side);
    float stand = -CD_INF_SCORE;
    if (!in_chk) {
        stand = cd_eval_leaf_stm(ctx->model, b);
        if (stand >= beta) return beta;
        if (stand > alpha) alpha = stand;
        if (qdepth <= 0) return alpha;
    } else if (qdepth <= 0) {
        return cd_eval_leaf_stm(ctx->model, b);
    }

    ChessMove legal[CHESS_MAX_MOVES];
    int nmoves = chess_gen_legal(b, legal);
    if (nmoves == 0) {
        return in_chk ? (-CD_MATE_SCORE + (float)ply) : 0.0f;
    }

    ChessMove tac[CHESS_MAX_MOVES];
    int scores[CHESS_MAX_MOVES];
    int ntac = 0;
    for (int i = 0; i < nmoves; i++) {
        if (in_chk || cd_is_tactical(b, &legal[i])) {
            /* Delta pruning for non-check captures (never prune promotions) */
            if (!in_chk && legal[i].promo == 0) {
                int cap = b->sq[legal[i].to];
                int vic = (legal[i].flags & CHESS_MOVE_EP) ? 1 : chess_piece_type(cap);
                if (stand + (float)cd_piece_val[vic] + 250.0f < alpha) continue;
            }
            tac[ntac] = legal[i];
            scores[ntac] = cd_score_move(ctx, b, &legal[i], 0, ply);
            ntac++;
        }
    }

    ChessUndo u;
    for (int i = 0; i < ntac; i++) {
        cd_pick_best(tac, scores, ntac, i);
        chess_make_move(b, &tac[i], &u);
        float sc = -cd_qsearch(ctx, b, -beta, -alpha, ply + 1, qdepth - 1);
        chess_unmake_move(b, &tac[i], &u);
        if (ctx->aborted) return 0.0f;
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

static float cd_negamax(CDSearchCtx *ctx, ChessBoard *b, int depth, float alpha, float beta,
                        int ply, int allow_null) {
    cd_check_time(ctx);
    if (ctx->aborted) return 0.0f;

    if (ply > 0) {
        if (b->halfmove >= 100 || cd_is_repetition(b) || cd_is_insufficient_material(b)) return 0.0f;
        /* Mate distance pruning */
        float r_alpha = -CD_MATE_SCORE + (float)ply;
        float r_beta  =  CD_MATE_SCORE - (float)(ply + 1);
        if (r_alpha > alpha) alpha = r_alpha;
        if (r_beta  < beta)  beta  = r_beta;
        if (alpha >= beta) return alpha;
    }
    if (ply >= CD_SEARCH_MAX_PLY - 1) return cd_eval_leaf_stm(ctx->model, b);

    int in_chk = chess_in_check(b, b->side);
    if (in_chk && ply < CD_SEARCH_MAX_PLY - 4) depth++; /* Check extension */

    if (depth <= 0) {
        return cd_qsearch(ctx, b, alpha, beta, ply, CD_SEARCH_MAX_QDEPTH);
    }

    int is_pv = (beta - alpha > 1.5f);
    uint64_t key = cd_cur_hash(b);
    uint16_t tt_move = 0;

    /* Transposition Table Probe */
    if (ctx->model->tt && ctx->model->tt->entries) {
        const CDTTEntry *e = &ctx->model->tt->entries[key & CD_TT_MASK];
        if (e->key == key && e->flag != CD_TT_NONE) {
            tt_move = e->move;
            if (!is_pv && e->depth >= depth) {
                float tt_sc = cd_score_from_tt(e->score, ply);
                if (e->flag == CD_TT_EXACT) return tt_sc;
                if (e->flag == CD_TT_LOWER && tt_sc >= beta)  return tt_sc;
                if (e->flag == CD_TT_UPPER && tt_sc <= alpha) return tt_sc;
            }
        }
    }

    float static_eval = 0.0f;
    int have_eval = 0;
    if (!in_chk && !is_pv) {
        static_eval = cd_eval_leaf_stm(ctx->model, b);
        have_eval = 1;

        /* Reverse Futility Pruning (Static Null Move) */
        if (depth <= 3 && fabsf(beta) < CD_MATE_THRESHOLD) {
            float margin = 130.0f * (float)depth;
            if (static_eval - margin >= beta) return static_eval;
        }

        /* Null-Move Pruning */
        if (allow_null && depth >= 3 && static_eval >= beta &&
            fabsf(beta) < CD_MATE_THRESHOLD && cd_has_non_pawn_material(b, b->side)) {
            int R = 2 + (depth >= 6 ? 1 : 0);
            int saved_ep = b->ep;
            int saved_hm = b->halfmove;
            int saved_hl = b->history_len;

            b->side ^= 1;
            b->ep = -1;
            b->halfmove = 0;
            uint64_t nh = chess_board_hash(b);
            if (b->history_len < CHESS_MAX_HISTORY) {
                b->history_hashes[b->history_len++] = nh;
            }

            float nsc = -cd_negamax(ctx, b, depth - 1 - R, -beta, -beta + 1.0f, ply + 1, 0);

            b->side ^= 1;
            b->ep = saved_ep;
            b->halfmove = saved_hm;
            b->history_len = saved_hl;

            if (ctx->aborted) return 0.0f;
            if (nsc >= beta) {
                if (nsc > CD_MATE_THRESHOLD) nsc = beta;
                return nsc;
            }
        }
    }

    ChessMove legal[CHESS_MAX_MOVES];
    int nmoves = chess_gen_legal(b, legal);
    if (nmoves == 0) {
        return in_chk ? (-CD_MATE_SCORE + (float)ply) : 0.0f;
    }

    int scores[CHESS_MAX_MOVES];
    for (int i = 0; i < nmoves; i++) {
        scores[i] = cd_score_move(ctx, b, &legal[i], tt_move, ply);
    }

    float orig_alpha = alpha;
    float best_sc = -CD_INF_SCORE;
    uint16_t best_packed = 0;
    ChessUndo u;

    for (int i = 0; i < nmoves; i++) {
        cd_pick_best(legal, scores, nmoves, i);
        const ChessMove *m = &legal[i];
        int tactical = cd_is_tactical(b, m);
        uint16_t pm = cd_pack_move(m);
        int is_killer = (ply < CD_SEARCH_MAX_PLY) &&
                        (pm == ctx->killers[ply][0] || pm == ctx->killers[ply][1]);

        /* Futility pruning at frontier nodes (depth == 1) */
        if (depth == 1 && !is_pv && !in_chk && i > 0 && !tactical && !is_killer &&
            have_eval && static_eval + 180.0f <= alpha) {
            chess_make_move(b, m, &u);
            int gives_chk = chess_in_check(b, b->side);
            chess_unmake_move(b, m, &u);
            if (!gives_chk) continue;
        }

        chess_make_move(b, m, &u);
        int gives_chk = chess_in_check(b, b->side);

        float sc;
        if (i == 0) {
            sc = -cd_negamax(ctx, b, depth - 1, -beta, -alpha, ply + 1, 1);
        } else {
            int red = 0;
            /* Late Move Reductions (LMR) */
            if (depth >= 3 && i >= 3 && !tactical && !in_chk && !gives_chk && !is_killer) {
                red = 1 + ((depth >= 6 && i >= 8) ? 1 : 0);
                if (red >= depth) red = depth - 1;
            }

            /* PVS zero-window search */
            sc = -cd_negamax(ctx, b, depth - 1 - red, -alpha - 1.0f, -alpha, ply + 1, 1);

            /* Re-search at full depth if reduced search beat alpha */
            if (red > 0 && sc > alpha && !ctx->aborted) {
                sc = -cd_negamax(ctx, b, depth - 1, -alpha - 1.0f, -alpha, ply + 1, 1);
            }
            /* Re-search with full window if zero-window beat alpha on PV node */
            if (sc > alpha && sc < beta && !ctx->aborted) {
                sc = -cd_negamax(ctx, b, depth - 1, -beta, -alpha, ply + 1, 1);
            }
        }

        chess_unmake_move(b, m, &u);
        if (ctx->aborted) return 0.0f;

        if (sc > best_sc) {
            best_sc = sc;
            best_packed = pm;
        }
        if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) {
                if (!tactical && ply < CD_SEARCH_MAX_PLY) {
                    if (ctx->killers[ply][0] != pm) {
                        ctx->killers[ply][1] = ctx->killers[ply][0];
                        ctx->killers[ply][0] = pm;
                    }
                    int bonus = depth * depth;
                    int *hval = &ctx->history[b->side][m->from][m->to];
                    *hval += bonus;
                    if (*hval > 500000) {
                        for (int f = 0; f < 64; f++)
                            for (int t = 0; t < 64; t++)
                                ctx->history[b->side][f][t] >>= 1;
                    }
                }
                break;
            }
        }
    }

    uint8_t flag = (best_sc <= orig_alpha) ? CD_TT_UPPER
                 : (best_sc >= beta)       ? CD_TT_LOWER
                                           : CD_TT_EXACT;
    cd_tt_store(ctx->model, key, depth, best_sc, flag, best_packed, ply);
    return best_sc;
}

static int cd_move_equal(const ChessMove *a, const ChessMove *b) {
    return a->from == b->from && a->to == b->to && a->promo == b->promo;
}

static double cd_get_budget_sec(void) {
    const char *env = getenv("CD_SEARCH_BUDGET_SEC");
    if (env && *env) {
        double v = atof(env);
        if (v > 0.01 && v <= 60.0) return v;
    }
    return CD_DEFAULT_BUDGET;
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
        int idx = rand() % n;
        chess_move_to_uci(&legal[idx], out_uci);
        return 0;
    }

    if (model->tt) {
        model->tt->gen++;
        if (model->tt->gen == 0) model->tt->gen = 1;
    }

    CDSearchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.model = model;
    double budget = cd_get_budget_sec();
    ctx.start_time = cd_now_sec();
    ctx.deadline = ctx.start_time + budget;

    const char *mn_env = getenv("CD_SEARCH_MAX_NODES");
    if (mn_env && *mn_env) {
        long mn = atol(mn_env);
        if (mn > 0) ctx.max_nodes = (unsigned long)mn;
    }

    ChessMove best_move = legal[0];
    int have_best = 0;
    float prev_score = 0.0f;
    int scores[CHESS_MAX_MOVES];
    ChessUndo u;

    int completed_depth = 0;
    for (int depth = 1; depth <= CD_SEARCH_MAX_DEPTH; depth++) {
        ctx.allow_abort = (depth >= 2);
        ctx.aborted = 0;

        /* Aspiration windows for depth >= 4 */
        float delta = 50.0f;
        float alpha = -CD_INF_SCORE;
        float beta  =  CD_INF_SCORE;
        if (depth >= 4 && fabsf(prev_score) < CD_MATE_THRESHOLD) {
            alpha = prev_score - delta;
            beta  = prev_score + delta;
        }

        ChessMove iter_best = best_move;
        float iter_best_v = -CD_INF_SCORE;

        for (;;) {
            for (int i = 0; i < n; i++) {
                scores[i] = cd_score_move(&ctx, &copy, &legal[i], 0, 0);
                if (have_best && cd_move_equal(&legal[i], &best_move)) {
                    scores[i] = 3000000;
                }
            }

            float cur_alpha = alpha;
            iter_best_v = -CD_INF_SCORE;
            iter_best = legal[0];

            for (int i = 0; i < n; i++) {
                cd_pick_best(legal, scores, n, i);
                chess_make_move(&copy, &legal[i], &u);
                float sc;
                if (i == 0) {
                    sc = -cd_negamax(&ctx, &copy, depth - 1, -beta, -cur_alpha, 1, 1);
                } else {
                    sc = -cd_negamax(&ctx, &copy, depth - 1, -cur_alpha - 1.0f, -cur_alpha, 1, 1);
                    if (sc > cur_alpha && sc < beta && !ctx.aborted) {
                        sc = -cd_negamax(&ctx, &copy, depth - 1, -beta, -cur_alpha, 1, 1);
                    }
                }
                chess_unmake_move(&copy, &legal[i], &u);
                if (ctx.aborted) break;

                if (sc > iter_best_v) {
                    iter_best_v = sc;
                    iter_best = legal[i];
                }
                if (sc > cur_alpha) cur_alpha = sc;
                if (cur_alpha >= beta) break;
            }

            if (ctx.aborted) break;

            if (iter_best_v <= alpha) {
                delta *= 2.5f;
                alpha = (delta > 2000.0f) ? -CD_INF_SCORE : (prev_score - delta);
                beta  = (delta > 2000.0f) ?  CD_INF_SCORE : (prev_score + delta);
            } else if (iter_best_v >= beta) {
                delta *= 2.5f;
                alpha = (delta > 2000.0f) ? -CD_INF_SCORE : (prev_score - delta);
                beta  = (delta > 2000.0f) ?  CD_INF_SCORE : (prev_score + delta);
            } else {
                break;
            }
        }

        if (!ctx.aborted) {
            best_move = iter_best;
            have_best = 1;
            prev_score = iter_best_v;
            completed_depth = depth;
            if (fabsf(iter_best_v) > CD_MATE_THRESHOLD) break;
        } else {
            break;
        }

        double elapsed = cd_now_sec() - ctx.start_time;
        if (elapsed >= budget * 0.65 && depth >= 4) break;
        if (cd_now_sec() >= ctx.deadline) break;
    }

    if (getenv("CD_SEARCH_DEBUG")) {
        double elapsed = cd_now_sec() - ctx.start_time;
        char uci_tmp[6];
        chess_move_to_uci(&best_move, uci_tmp);
        fprintf(stderr, "[search] move=%s depth=%d score=%.1fcp nodes=%lu time=%.3fs nps=%.0f\n",
                uci_tmp, completed_depth, prev_score, ctx.nodes, elapsed,
                elapsed > 1e-6 ? (double)ctx.nodes / elapsed : 0.0);
    }

    chess_move_to_uci(&best_move, out_uci);
    return 0;
}

float cd_weights_eval_stm(const CDWeightsModel *model, const ChessBoard *board) {
    if (!model || !board) return 0.0f;
    return cd_eval_leaf_stm(model, board);
}

/* ---------------- Board & ShortMSG Convenience Wrappers ---------------- */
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

// SPDX-License-Identifier: MIT
// Host quantization & dequantization bridge for PS5-MuseGlimmer-1.5 Profile B.
// Links directly against upstream ggml/src/ggml-quants.c so Q8_0, IQ4_XS,
// IQ3_XXS, IQ2_S, and imatrix-guided IQ2_XS match llama.cpp bit-for-bit.

#define GGML_COMMON_DECL_C
#include "ggml.h"
#include "ggml-common.h"
#include "ggml-quants.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define GLIMMER15_EXPORT __declspec(dllexport)
#else
#define GLIMMER15_EXPORT __attribute__((visibility("default")))
#endif

// Minimal ggml type-trait helpers required by standalone ggml-quants.c.
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "ggml_abort at %s:%d (%s)\n", file ? file : "?", line, fmt ? fmt : "");
    abort();
}

const char * ggml_type_name(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:     return "f32";
        case GGML_TYPE_F16:     return "f16";
        case GGML_TYPE_BF16:    return "bf16";
        case GGML_TYPE_Q4_0:    return "q4_0";
        case GGML_TYPE_Q4_1:    return "q4_1";
        case GGML_TYPE_Q5_0:    return "q5_0";
        case GGML_TYPE_Q5_1:    return "q5_1";
        case GGML_TYPE_Q8_0:    return "q8_0";
        case GGML_TYPE_Q8_1:    return "q8_1";
        case GGML_TYPE_Q2_K:    return "q2_K";
        case GGML_TYPE_Q3_K:    return "q3_K";
        case GGML_TYPE_Q4_K:    return "q4_K";
        case GGML_TYPE_Q5_K:    return "q5_K";
        case GGML_TYPE_Q6_K:    return "q6_K";
        case GGML_TYPE_Q8_K:    return "q8_K";
        case GGML_TYPE_IQ2_XXS: return "iq2_xxs";
        case GGML_TYPE_IQ2_XS:  return "iq2_xs";
        case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
        case GGML_TYPE_IQ1_S:   return "iq1_s";
        case GGML_TYPE_IQ4_NL:  return "iq4_nl";
        case GGML_TYPE_IQ3_S:   return "iq3_s";
        case GGML_TYPE_IQ2_S:   return "iq2_s";
        case GGML_TYPE_IQ4_XS:  return "iq4_xs";
        case GGML_TYPE_IQ1_M:   return "iq1_m";
        default:                return "unknown";
    }
}

size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:     return sizeof(float);
        case GGML_TYPE_F16:     return sizeof(ggml_fp16_t);
        case GGML_TYPE_BF16:    return sizeof(ggml_bf16_t);
        case GGML_TYPE_Q4_0:    return sizeof(block_q4_0);
        case GGML_TYPE_Q4_1:    return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0:    return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1:    return sizeof(block_q5_1);
        case GGML_TYPE_Q8_0:    return sizeof(block_q8_0);
        case GGML_TYPE_Q8_1:    return sizeof(block_q8_1);
        case GGML_TYPE_Q2_K:    return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K:    return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K:    return sizeof(block_q6_K);
        case GGML_TYPE_Q8_K:    return sizeof(block_q8_K);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
        case GGML_TYPE_IQ4_NL:  return sizeof(block_iq4_nl);
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
        default:                return 0;
    }
}

int64_t ggml_blck_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:
            return 32;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
            return 256;
        default:
            return 0;
    }
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    const int64_t bs = ggml_blck_size(type);
    const size_t ts = ggml_type_size(type);
    if (bs <= 0 || ts == 0 || ne < 0 || (ne % bs) != 0) {
        return 0;
    }
    return (size_t)(ne / bs) * ts;
}

static int g_glimmer15_grids_initialized = 0;

GLIMMER15_EXPORT int glimmer15_quantizers_init(void) {
    if (!g_glimmer15_grids_initialized) {
        iq2xs_init_impl(GGML_TYPE_IQ2_XXS);
        iq2xs_init_impl(GGML_TYPE_IQ2_XS);
        iq2xs_init_impl(GGML_TYPE_IQ2_S);
        iq3xs_init_impl(256);
        iq3xs_init_impl(512);
        g_glimmer15_grids_initialized = 1;
    }
    return 0;
}

GLIMMER15_EXPORT size_t glimmer15_quantize_f32_rows(
    int ggml_type_id,
    const float * src,
    void * dst,
    int64_t nrows,
    int64_t n_per_row,
    const float * imatrix
) {
    if (!src || !dst || nrows <= 0 || n_per_row <= 0) {
        return 0;
    }
    glimmer15_quantizers_init();
    switch ((enum ggml_type)ggml_type_id) {
        case GGML_TYPE_Q8_0:
            if ((n_per_row % 32) != 0) return 0;
            return quantize_q8_0(src, dst, nrows, n_per_row, imatrix);
        case GGML_TYPE_IQ4_XS:
            if ((n_per_row % 256) != 0) return 0;
            return quantize_iq4_xs(src, dst, nrows, n_per_row, imatrix);
        case GGML_TYPE_IQ3_XXS:
            if ((n_per_row % 256) != 0) return 0;
            return quantize_iq3_xxs(src, dst, nrows, n_per_row, imatrix);
        case GGML_TYPE_IQ2_S:
            if ((n_per_row % 256) != 0) return 0;
            return quantize_iq2_s(src, dst, nrows, n_per_row, imatrix);
        case GGML_TYPE_IQ2_XS: {
            if ((n_per_row % 256) != 0) return 0;
            // upstream quantize_iq2_xs requires a non-null imatrix vector of length n_per_row
            float * unit_imatrix = NULL;
            const float * eff_imatrix = imatrix;
            if (!eff_imatrix) {
                unit_imatrix = (float *)malloc((size_t)n_per_row * sizeof(float));
                if (!unit_imatrix) return 0;
                for (int64_t j = 0; j < n_per_row; ++j) unit_imatrix[j] = 1.0f;
                eff_imatrix = unit_imatrix;
            }
            const size_t out_bytes = quantize_iq2_xs(src, dst, nrows, n_per_row, eff_imatrix);
            free(unit_imatrix);
            return out_bytes;
        }
        default:
            return 0;
    }
}

#if !defined(_WIN32)
typedef struct {
    int ggml_type_id;
    const uint16_t * bf16_src;
    uint8_t * dst_bytes;
    int64_t row_begin;
    int64_t row_end;
    int64_t n_per_row;
    size_t out_row_bytes;
    const float * imatrix;
    size_t written;
    int failed;
} glimmer15_mt_worker_t;

static void * glimmer15_quantize_bf16_worker(void * arg) {
    glimmer15_mt_worker_t * w = (glimmer15_mt_worker_t *)arg;
    const int64_t total_rows = w->row_end - w->row_begin;
    if (total_rows <= 0) {
        w->written = 0;
        return NULL;
    }
    const int64_t chunk_cap = total_rows < 64 ? total_rows : 64;
    float * tmp = (float *)malloc((size_t)chunk_cap * (size_t)w->n_per_row * sizeof(float));
    if (!tmp) {
        w->failed = 1;
        return NULL;
    }
    size_t acc = 0;
    for (int64_t r = w->row_begin; r < w->row_end; r += chunk_cap) {
        const int64_t cur = (w->row_end - r) < chunk_cap ? (w->row_end - r) : chunk_cap;
        const size_t n_elems = (size_t)cur * (size_t)w->n_per_row;
        const uint16_t * s = w->bf16_src + (size_t)r * (size_t)w->n_per_row;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint32_t bits = ((uint32_t)s[i]) << 16;
            float val = 0.0f;
            memcpy(&val, &bits, sizeof(float));
            tmp[i] = val;
        }
        uint8_t * d = w->dst_bytes + (size_t)r * w->out_row_bytes;
        const size_t got = glimmer15_quantize_f32_rows(
            w->ggml_type_id, tmp, d, cur, w->n_per_row, w->imatrix);
        if (got != (size_t)cur * w->out_row_bytes) {
            w->failed = 1;
            break;
        }
        acc += got;
    }
    free(tmp);
    w->written = acc;
    return NULL;
}
#endif

GLIMMER15_EXPORT size_t glimmer15_quantize_bf16_rows(
    int ggml_type_id,
    const uint16_t * bf16_src,
    void * dst,
    int64_t nrows,
    int64_t n_per_row,
    const float * imatrix
) {
    if (!bf16_src || !dst || nrows <= 0 || n_per_row <= 0) {
        return 0;
    }
    glimmer15_quantizers_init();
    const size_t out_row_bytes = ggml_row_size((enum ggml_type)ggml_type_id, n_per_row);
    if (out_row_bytes == 0) {
        return 0;
    }
#if !defined(_WIN32)
    if (nrows >= 16) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) ncpu = 4;
        if (ncpu > 16) ncpu = 16;
        if ((int64_t)ncpu > nrows) ncpu = (long)nrows;

        float * unit_imatrix = NULL;
        const float * eff_imatrix = imatrix;
        if ((enum ggml_type)ggml_type_id == GGML_TYPE_IQ2_XS && !eff_imatrix) {
            unit_imatrix = (float *)malloc((size_t)n_per_row * sizeof(float));
            if (!unit_imatrix) return 0;
            for (int64_t j = 0; j < n_per_row; ++j) unit_imatrix[j] = 1.0f;
            eff_imatrix = unit_imatrix;
        }

        pthread_t threads[16];
        glimmer15_mt_worker_t workers[16];
        const int64_t base_rows = nrows / (int64_t)ncpu;
        const int64_t rem_rows = nrows % (int64_t)ncpu;
        int64_t cursor = 0;
        int spawned = 0;
        for (long t = 0; t < ncpu; ++t) {
            const int64_t cnt = base_rows + (t < rem_rows ? 1 : 0);
            memset(&workers[t], 0, sizeof(workers[t]));
            workers[t].ggml_type_id = ggml_type_id;
            workers[t].bf16_src = bf16_src;
            workers[t].dst_bytes = (uint8_t *)dst;
            workers[t].row_begin = cursor;
            workers[t].row_end = cursor + cnt;
            workers[t].n_per_row = n_per_row;
            workers[t].out_row_bytes = out_row_bytes;
            workers[t].imatrix = eff_imatrix;
            cursor += cnt;
            if (pthread_create(&threads[t], NULL, glimmer15_quantize_bf16_worker, &workers[t]) != 0) {
                workers[t].failed = 1;
                break;
            }
            ++spawned;
        }
        size_t total_written = 0;
        int any_failed = (spawned != (int)ncpu);
        for (int t = 0; t < spawned; ++t) {
            pthread_join(threads[t], NULL);
            if (workers[t].failed) any_failed = 1;
            total_written += workers[t].written;
        }
        free(unit_imatrix);
        if (!any_failed && total_written == (size_t)nrows * out_row_bytes) {
            return total_written;
        }
    }
#endif
    const size_t total = (size_t)nrows * (size_t)n_per_row;
    float * tmp = (float *)malloc(total * sizeof(float));
    if (!tmp) {
        return 0;
    }
    for (size_t i = 0; i < total; ++i) {
        const uint32_t bits = ((uint32_t)bf16_src[i]) << 16;
        float val = 0.0f;
        memcpy(&val, &bits, sizeof(float));
        tmp[i] = val;
    }
    const size_t written = glimmer15_quantize_f32_rows(ggml_type_id, tmp, dst, nrows, n_per_row, imatrix);
    free(tmp);
    return written;
}

GLIMMER15_EXPORT int glimmer15_dequantize_row(
    int ggml_type_id,
    const void * src,
    float * dst,
    int64_t k
) {
    if (!src || !dst || k <= 0) {
        return -1;
    }
    glimmer15_quantizers_init();
    switch ((enum ggml_type)ggml_type_id) {
        case GGML_TYPE_Q8_0:
            if ((k % 32) != 0) return -1;
            dequantize_row_q8_0((const block_q8_0 *)src, dst, k);
            return 0;
        case GGML_TYPE_IQ4_XS:
            if ((k % 256) != 0) return -1;
            dequantize_row_iq4_xs((const block_iq4_xs *)src, dst, k);
            return 0;
        case GGML_TYPE_IQ3_XXS:
            if ((k % 256) != 0) return -1;
            dequantize_row_iq3_xxs((const block_iq3_xxs *)src, dst, k);
            return 0;
        case GGML_TYPE_IQ2_S:
            if ((k % 256) != 0) return -1;
            dequantize_row_iq2_s((const block_iq2_s *)src, dst, k);
            return 0;
        case GGML_TYPE_IQ2_XS:
            if ((k % 256) != 0) return -1;
            dequantize_row_iq2_xs((const block_iq2_xs *)src, dst, k);
            return 0;
        default:
            return -1;
    }
}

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

static void glimmer15_transpose_iq2_xs_4rows(const uint8_t * src4, uint8_t * dst4, uint32_t num_blocks_per_row) {
    const size_t row_bytes = (size_t)num_blocks_per_row * 74u;
    uint32_t * dst_u32 = (uint32_t *)dst4;
    const uint32_t n_pairs = num_blocks_per_row >> 1u;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        uint32_t * tile = dst_u32 + (size_t)p * 148u;
        const block_iq2_xs * blk[4][2];
        for (uint32_t r = 0; r < 4; ++r) {
            const block_iq2_xs * rbase = (const block_iq2_xs *)(src4 + (size_t)r * row_bytes);
            blk[r][0] = &rbase[2u * p + 0u];
            blk[r][1] = &rbase[2u * p + 1u];
        }
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const uint32_t ix2    = lane >> 5u;
            const uint32_t itid32 = lane & 31u;
            tile[2u * lane + 0u] = (uint32_t)(blk[0][ix2]->qs[itid32]) | ((uint32_t)(blk[1][ix2]->qs[itid32]) << 16u);
            tile[2u * lane + 1u] = (uint32_t)(blk[2][ix2]->qs[itid32]) | ((uint32_t)(blk[3][ix2]->qs[itid32]) << 16u);
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            for (uint32_t w = 0; w < 8; ++w) {
                uint32_t packed = 0;
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t sub16 = 2u * w + half;
                    const uint32_t ib32  = sub16 >> 1u;
                    const uint32_t nsh   = 4u * (sub16 & 1u);
                    uint32_t nib4 = 0;
                    for (uint32_t r = 0; r < 4; ++r) {
                        const uint32_t nib = ((uint32_t)(blk[r][ix2]->scales[ib32]) >> nsh) & 0xFu;
                        nib4 |= (nib << (4u * r));
                    }
                    packed |= (nib4 << (16u * half));
                }
                tile[128u + ix2 * 8u + w] = packed;
            }
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            uint16_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            memcpy(&d0, &blk[0][ix2]->d, 2);
            memcpy(&d1, &blk[1][ix2]->d, 2);
            memcpy(&d2, &blk[2][ix2]->d, 2);
            memcpy(&d3, &blk[3][ix2]->d, 2);
            tile[144u + 2u * ix2 + 0u] = (uint32_t)d0 | ((uint32_t)d1 << 16u);
            tile[144u + 2u * ix2 + 1u] = (uint32_t)d2 | ((uint32_t)d3 << 16u);
        }
    }
}

static void glimmer15_transpose_iq3_xxs_4rows(const uint8_t * src4, uint8_t * dst4, uint32_t num_blocks_per_row) {
    const size_t row_bytes = (size_t)num_blocks_per_row * 98u;
    uint32_t * dst_u32 = (uint32_t *)dst4;
    const uint32_t n_pairs = num_blocks_per_row >> 1u;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        uint32_t * tile = dst_u32 + (size_t)p * 196u;
        const block_iq3_xxs * blk[4][2];
        for (uint32_t r = 0; r < 4; ++r) {
            const block_iq3_xxs * rbase = (const block_iq3_xxs *)(src4 + (size_t)r * row_bytes);
            blk[r][0] = &rbase[2u * p + 0u];
            blk[r][1] = &rbase[2u * p + 1u];
        }
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const uint32_t ix2    = lane >> 5u;
            const uint32_t itid32 = lane & 31u;
            uint16_t q[4];
            for (uint32_t r = 0; r < 4; ++r) {
                memcpy(&q[r], &blk[r][ix2]->qs[2u * itid32], 2);
            }
            tile[2u * lane + 0u] = (uint32_t)q[0] | ((uint32_t)q[1] << 16u);
            tile[2u * lane + 1u] = (uint32_t)q[2] | ((uint32_t)q[3] << 16u);
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            for (uint32_t ib32 = 0; ib32 < 8; ++ib32) {
                for (uint32_t r = 0; r < 4; ++r) {
                    uint32_t ss = 0;
                    memcpy(&ss, &blk[r][ix2]->qs[64u + 4u * ib32], 4);
                    tile[128u + (ix2 * 8u + ib32) * 4u + r] = ss;
                }
            }
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            uint16_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            memcpy(&d0, &blk[0][ix2]->d, 2);
            memcpy(&d1, &blk[1][ix2]->d, 2);
            memcpy(&d2, &blk[2][ix2]->d, 2);
            memcpy(&d3, &blk[3][ix2]->d, 2);
            tile[192u + 2u * ix2 + 0u] = (uint32_t)d0 | ((uint32_t)d1 << 16u);
            tile[192u + 2u * ix2 + 1u] = (uint32_t)d2 | ((uint32_t)d3 << 16u);
        }
    }
}

GLIMMER15_EXPORT int glimmer15_transpose_soa4_rows(
    int ggml_type_id,
    const void * src,
    void * dst,
    int64_t nrows,
    int64_t n_per_row
) {
    if (!src || !dst || nrows <= 0 || n_per_row <= 0 || (nrows & 3) != 0 || (n_per_row & 511) != 0) {
        return -1;
    }
    const size_t row_bytes = ggml_row_size((enum ggml_type)ggml_type_id, n_per_row);
    if (row_bytes == 0) {
        return -1;
    }
    const uint32_t nblk_row = (uint32_t)(n_per_row / 256);
    const size_t row4_bytes = 4u * row_bytes;
    const int64_t n_r4 = nrows / 4;
    const uint8_t * s_ptr = (const uint8_t *)src;
    uint8_t * d_ptr = (uint8_t *)dst;

    for (int64_t g = 0; g < n_r4; ++g) {
        const uint8_t * gs = s_ptr + (size_t)g * row4_bytes;
        uint8_t * gd = d_ptr + (size_t)g * row4_bytes;
        switch ((enum ggml_type)ggml_type_id) {
            case GGML_TYPE_IQ2_XS:
                glimmer15_transpose_iq2_xs_4rows(gs, gd, nblk_row);
                break;
            case GGML_TYPE_IQ3_XXS:
                glimmer15_transpose_iq3_xxs_4rows(gs, gd, nblk_row);
                break;
            default:
                return -1;
        }
    }
    return 0;
}

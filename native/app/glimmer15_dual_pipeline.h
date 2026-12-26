// SPDX-License-Identifier: MIT
// Dual-PS5 Persistent TCP_NODELAY Asymmetric Pipeline Runtime (28L Head + 24L Tail)
// + Remote 5-Layer Official DFlash-2 Block-Diffusion Speculative Verification Coordinator
// for PS5-MuseGlimmer-1.5 (Title PPSA99195, :8088 HTTP / :8089 Binary RPC, 128K Context).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace glimmer15_dual {

enum class PipelineRole : std::uint8_t {
    Standalone = 0,
    Head       = 1,
    Tail       = 2,
};

inline const char * pipeline_role_name(PipelineRole r) noexcept {
    switch (r) {
        case PipelineRole::Head: return "head";
        case PipelineRole::Tail: return "tail";
        default:                 return "standalone";
    }
}

inline PipelineRole parse_pipeline_role(const std::string & s) noexcept {
    if (s == "head" || s == "HEAD" || s == "Head") return PipelineRole::Head;
    if (s == "tail" || s == "TAIL" || s == "Tail") return PipelineRole::Tail;
    return PipelineRole::Standalone;
}

struct DualPipelineConfig {
    PipelineRole role                 = PipelineRole::Standalone;
    int          rpc_port             = 8089;
    std::string  peer_host;
    int          peer_port            = 8089;
    bool         dflash2_enabled      = true;
    std::uint32_t dflash2_block_tokens = 4u; // B in [2..16] (1 anchor + B-1 draft tokens; B=4 targets narrow _c4 Wave64 fusion)
    float        dflash2_p_min        = 0.06f;
    std::string  dflash2_bundle_path;
};

static constexpr std::uint32_t kDualReqMagic      = 0x3244474Du; // "MGD2"
static constexpr std::uint32_t kDualRespMagic     = 0x32444752u; // "RGD2"
static constexpr std::uint32_t kDualMaxPrefill    = 512u;
static constexpr std::uint32_t kDualMaxVerifyCols = 16u;
static constexpr std::uint32_t kDualEmbdDim       = 6656u;
static constexpr std::uint32_t kDualVocabSize     = 202048u;
static constexpr std::uint32_t kDualQ4amFloats    = 1028u;
static constexpr std::uint32_t kDualQ4amBytes     = kDualQ4amFloats * sizeof(float); // 4,112 B
static constexpr std::uint32_t kDualTapFloats     = 3u * kDualEmbdDim;               // 19,968 floats
static constexpr std::uint32_t kDualTapQ8Blocks   = kDualTapFloats / 32u;            // 624 Q8_0 blocks
static constexpr std::uint32_t kDualTapQ8Bytes    = kDualTapQ8Blocks * 34u;          // 21,216 B/token

// Wire commands
static constexpr std::uint16_t kDualCmdPingStatus   = 1u;
static constexpr std::uint16_t kDualCmdKvOp         = 2u;
static constexpr std::uint16_t kDualCmdPrefillChunk = 3u;
static constexpr std::uint16_t kDualCmdDecodeVerify = 4u;

// KV sub-operations (DualRpcReqHeader::arg0)
static constexpr std::int32_t kDualKvClear                 = 1;
static constexpr std::int32_t kDualKvTrim                  = 2;
static constexpr std::int32_t kDualKvRestoreLiveSwaAndTrim = 3;
static constexpr std::int32_t kDualKvSlotSave              = 4;
static constexpr std::int32_t kDualKvSlotRestore           = 5;
static constexpr std::int32_t kDualKvFinishRequest         = 6;

// Response status codes
static constexpr std::uint16_t kDualStatusOk   = 0u;
static constexpr std::uint16_t kDualStatusMiss = 1u;
static constexpr std::uint16_t kDualStatusErr  = 2u;

// PrefillChunk flags
static constexpr std::uint16_t kDualPrefillFlagFinalChunk  = (1u << 0);
static constexpr std::uint16_t kDualPrefillFlagFullLogits  = (1u << 1);
static constexpr std::uint16_t kDualPrefillFlagSaveLiveSwa = (1u << 2);
static constexpr std::uint16_t kDualPrefillFlagWantDflash  = (1u << 3);

// DecodeVerify flags
static constexpr std::uint16_t kDualDecodeFlagFullLogits = (1u << 0);
static constexpr std::uint16_t kDualDecodeFlagWantDflash = (1u << 1);

#pragma pack(push, 1)
struct DualRpcReqHeader {
    std::uint32_t magic;         // kDualReqMagic
    std::uint16_t cmd;           // kDualCmd*
    std::uint16_t flags;
    std::uint32_t seq_no;
    std::uint32_t payload_bytes;
    std::int32_t  arg0;
    std::int32_t  arg1;
    std::uint32_t arg2;
    std::uint32_t arg3;
};
static_assert(sizeof(DualRpcReqHeader) == 32, "DualRpcReqHeader must be 32 bytes");

struct DualRpcRespHeader {
    std::uint32_t magic;         // kDualRespMagic
    std::uint16_t cmd;
    std::uint16_t status;        // kDualStatus*
    std::uint32_t seq_no;
    std::uint32_t payload_bytes;
    std::int32_t  res0;
    std::int32_t  res1;
    std::uint32_t res2;
    std::uint32_t res3;
};
static_assert(sizeof(DualRpcRespHeader) == 32, "DualRpcRespHeader must be 32 bytes");

struct DualKvSlotKeyPayload {
    std::uint64_t token_hash;
    std::uint32_t token_count;
    std::uint32_t reserved;
};
static_assert(sizeof(DualKvSlotKeyPayload) == 16, "DualKvSlotKeyPayload must be 16 bytes");

struct DualDecodeMetaPayload {
    std::uint32_t block_tokens;
    float         p_min;
    std::int32_t  draft_ids[kDualMaxVerifyCols]; // draft_ids[0 .. M-2]
};
static_assert(sizeof(DualDecodeMetaPayload) == 72, "DualDecodeMetaPayload must be 72 bytes");

struct DualDraftBlockTail {
    std::int32_t  anchor_tok;
    std::uint32_t n_draft;
    std::int32_t  draft_ids[kDualMaxVerifyCols];
};
static_assert(sizeof(DualDraftBlockTail) == 72, "DualDraftBlockTail must be 72 bytes");

struct DualTailStatusPayload {
    std::uint32_t n_ctx;
    std::uint32_t trunk_layers;
    std::int32_t  seq_pos_min;
    std::int32_t  seq_pos_max;
    std::uint64_t available_direct_bytes;
    std::uint64_t available_flexible_bytes;
    std::uint64_t tail_prefill_chunks;
    std::uint64_t tail_decode_steps;
    std::uint64_t tail_live_swa_bytes;
    std::uint64_t tail_slot_bytes;
    std::uint64_t dflash2_stats[9]; // loaded, direct_b, flex_b, inj_calls, inj_toks, inj_us, dft_calls, dft_toks, dft_us
};
static_assert(sizeof(DualTailStatusPayload) == 136, "DualTailStatusPayload must be 136 bytes");
#pragma pack(pop)

// =============================================================================
// Portable IEEE FP16 <-> FP32 + Zen 2 AVX2/F16C Q8_0 Tap Codec (19,968 floats)
// =============================================================================
inline std::uint16_t fp32_to_fp16_scalar(float f) noexcept {
    std::uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16u) & 0x8000u;
    std::int32_t exp = static_cast<std::int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    std::uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant = (mant | 0x00800000u) >> static_cast<std::uint32_t>(1 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + 0x00001000u) >> 13u));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    mant += 0x00001000u;
    if (mant & 0x00800000u) {
        mant = 0u;
        if (++exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10u) | (mant >> 13u));
}

inline float fp16_to_fp32_scalar(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp  = (h >> 10u) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            std::uint32_t m = mant;
            std::int32_t e = -14 + 127;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<std::uint32_t>(e) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13u);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__)
__attribute__((target("avx2,f16c")))
inline void quantize_q8_0_span_f32(const float * src, std::uint32_t n_floats, std::uint8_t * dst) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const float * x = src + (std::size_t(b) << 5u);
        __m256 v0 = _mm256_loadu_ps(x +  0);
        __m256 v1 = _mm256_loadu_ps(x +  8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);

        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 m   = _mm256_max_ps(m01, m23);
        __m128 h   = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);

        std::uint8_t * out = dst + std::size_t(b) * 34u;
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            std::memset(out, 0, 34u);
            continue;
        }
        const float d = amax / 127.0f;
        const std::uint16_t d_f16 = static_cast<std::uint16_t>(
            _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT), 0));
        const float d_round = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(d_f16))));
        const float id = (d_round > 0.0f) ? (1.0f / d_round) : (1.0f / d);
        std::memcpy(out, &d_f16, sizeof(d_f16));

        const __m256 vid = _mm256_set1_ps(id);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

        // Pack 32 int32 -> int8 preserving exact lane order [0..31]
        __m256i p01 = _mm256_packs_epi32(q0, q1);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8);
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8);
        __m256i p8  = _mm256_packs_epi16(p01, p23);
        p8 = _mm256_permute4x64_epi64(p8, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + 2u), p8);
    }
}

__attribute__((target("avx2,f16c")))
inline void dequantize_q8_0_span_f32(const std::uint8_t * src, std::uint32_t n_floats, float * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::uint8_t * in = src + std::size_t(b) * 34u;
        std::uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, in, sizeof(d_f16));
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(d_f16))));
        const __m256 vd = _mm256_set1_ps(d);

        float * out = dst + (std::size_t(b) << 5u);
        const __m128i bytes_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 2u));
        const __m128i bytes_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 18u));

        const __m256i i0 = _mm256_cvtepi8_epi32(bytes_lo);
        const __m256i i1 = _mm256_cvtepi8_epi32(_mm_srli_si128(bytes_lo, 8));
        const __m256i i2 = _mm256_cvtepi8_epi32(bytes_hi);
        const __m256i i3 = _mm256_cvtepi8_epi32(_mm_srli_si128(bytes_hi, 8));

        _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(i0), vd));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(i1), vd));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(i2), vd));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(i3), vd));
    }
}
#else
inline void quantize_q8_0_span_f32(const float * src, std::uint32_t n_floats, std::uint8_t * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const float * x = src + (std::size_t(b) << 5u);
        float amax = 0.0f;
        for (unsigned j = 0u; j < 32u; ++j) {
            const float a = std::fabs(x[j]);
            if (a > amax) amax = a;
        }
        std::uint8_t * out = dst + std::size_t(b) * 34u;
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            std::memset(out, 0, 34u);
            continue;
        }
        const std::uint16_t d_f16 = fp32_to_fp16_scalar(amax / 127.0f);
        const float d_round = fp16_to_fp32_scalar(d_f16);
        const float id = (d_round > 0.0f) ? (1.0f / d_round) : (127.0f / amax);
        std::memcpy(out, &d_f16, sizeof(d_f16));
        auto * qs = reinterpret_cast<std::int8_t *>(out + 2u);
        for (unsigned j = 0u; j < 32u; ++j) {
            int q = static_cast<int>(std::nearbyint(x[j] * id));
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            qs[j] = static_cast<std::int8_t>(q);
        }
    }
}

inline void dequantize_q8_0_span_f32(const std::uint8_t * src, std::uint32_t n_floats, float * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::uint8_t * in = src + std::size_t(b) * 34u;
        std::uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, in, sizeof(d_f16));
        const float d = fp16_to_fp32_scalar(d_f16);
        const auto * qs = reinterpret_cast<const std::int8_t *>(in + 2u);
        float * out = dst + (std::size_t(b) << 5u);
        for (unsigned j = 0u; j < 32u; ++j) {
            out[j] = static_cast<float>(qs[j]) * d;
        }
    }
}
#endif

inline void quantize_taps_3x6656_q8_0(
    const float * s0,
    const float * s1,
    const float * s2,
    std::uint32_t col_offset,
    std::uint32_t tap_count,
    std::uint8_t * dst_q8) noexcept
{
    constexpr std::uint32_t kSingleTapQ8Bytes = (kDualEmbdDim / 32u) * 34u; // 7,072 B
    for (std::uint32_t c = 0u; c < tap_count; ++c) {
        const std::size_t col = std::size_t(col_offset + c) * kDualEmbdDim;
        std::uint8_t * row_out = dst_q8 + std::size_t(c) * kDualTapQ8Bytes;
        quantize_q8_0_span_f32(s0 + col, kDualEmbdDim, row_out + 0u * kSingleTapQ8Bytes);
        quantize_q8_0_span_f32(s1 + col, kDualEmbdDim, row_out + 1u * kSingleTapQ8Bytes);
        quantize_q8_0_span_f32(s2 + col, kDualEmbdDim, row_out + 2u * kSingleTapQ8Bytes);
    }
}

inline void dequantize_taps_3x6656_q8_0(
    const std::uint8_t * src_q8,
    std::uint32_t tap_count,
    float * dst_f32) noexcept
{
    for (std::uint32_t c = 0u; c < tap_count; ++c) {
        dequantize_q8_0_span_f32(
            src_q8 + std::size_t(c) * kDualTapQ8Bytes,
            kDualTapFloats,
            dst_f32 + std::size_t(c) * kDualTapFloats);
    }
}

// =============================================================================
// Exact 256-Bucket Q4AM Top-2 Packet Codec (4,112 B = 1,028 floats)
// =============================================================================
inline bool is_q4am_packet(const float * logits, std::uint32_t n_vocab) noexcept {
    if (!logits || n_vocab < kDualQ4amFloats) return false;
    std::uint32_t hdr[4]{};
    std::memcpy(hdr, logits, sizeof(hdr));
    return hdr[0] == 0x5134414Du &&
           hdr[1] == 0x34514D41u &&
           hdr[2] == n_vocab &&
           hdr[3] == 0xA55AA55Au;
}

inline bool decode_q4am_greedy_id(
    const float * logits,
    std::uint32_t n_vocab,
    std::int32_t * out_id,
    float * out_margin = nullptr) noexcept
{
    if (!is_q4am_packet(logits, n_vocab) || !out_id) return false;
    float best1 = -std::numeric_limits<float>::infinity();
    float best2 = -std::numeric_limits<float>::infinity();
    std::int32_t best_id = 2147483647;
    std::uint32_t bad_acc = 0u;
    for (unsigned wg = 0u; wg < 256u; ++wg) {
        std::uint32_t pkt[4]{};
        std::memcpy(pkt, logits + 4u + wg * 4u, sizeof(pkt));
        bad_acc |= pkt[3];
        const std::int32_t j1 = static_cast<std::int32_t>(pkt[2]);
        if (j1 < 0 || static_cast<std::uint32_t>(j1) >= n_vocab) continue;
        float v1 = 0.0f;
        float v2 = 0.0f;
        std::memcpy(&v1, &pkt[0], sizeof(float));
        std::memcpy(&v2, &pkt[1], sizeof(float));
        if (v1 > best1 || (v1 == best1 && j1 < best_id)) {
            best2 = std::max(best1, v2);
            best1 = v1;
            best_id = j1;
        } else {
            best2 = std::max(best2, v1);
        }
    }
    if (bad_acc != 0u || !std::isfinite(best1) || best_id < 0 || static_cast<std::uint32_t>(best_id) >= n_vocab) {
        return false;
    }
    *out_id = best_id;
    if (out_margin) {
        *out_margin = std::isfinite(best2) ? (best1 - best2) : 0.0f;
    }
    return true;
}

inline bool encode_q4am_packet_from_logits(
    const float * raw_logits,
    std::uint32_t n_vocab,
    float * out_1028,
    std::int32_t * out_best_id = nullptr,
    float * out_margin = nullptr) noexcept
{
    if (!raw_logits || !out_1028 || n_vocab < kDualQ4amFloats) return false;
    if (is_q4am_packet(raw_logits, n_vocab)) {
        if (out_1028 != raw_logits) {
            std::memcpy(out_1028, raw_logits, kDualQ4amBytes);
        }
        std::int32_t bid = 0;
        const bool ok = decode_q4am_greedy_id(out_1028, n_vocab, &bid, out_margin);
        if (out_best_id) *out_best_id = bid;
        return ok;
    }
    const std::uint32_t hdr[4] = { 0x5134414Du, 0x34514D41u, n_vocab, 0xA55AA55Au };
    std::memcpy(out_1028, hdr, sizeof(hdr));
    const std::uint32_t chunk = (n_vocab + 255u) / 256u;
    std::uint32_t any_bad = 0u;

    for (std::uint32_t wg = 0u; wg < 256u; ++wg) {
        const std::uint32_t s = wg * chunk;
        const std::uint32_t e = std::min<std::uint32_t>(n_vocab, s + chunk);
        float b1 = -std::numeric_limits<float>::infinity();
        float b2 = -std::numeric_limits<float>::infinity();
        std::uint32_t id1 = 0xFFFFFFFFu;
        std::uint32_t bad = 0u;
        for (std::uint32_t j = s; j < e; ++j) {
            const float v = raw_logits[j];
            if (!std::isfinite(v)) {
                bad = 1u;
                continue;
            }
            if (v > b1) {
                b2 = b1;
                b1 = v;
                id1 = j;
            } else if (v > b2) {
                b2 = v;
            }
        }
        any_bad |= bad;
        std::uint32_t pkt[4]{};
        std::memcpy(&pkt[0], &b1, sizeof(float));
        std::memcpy(&pkt[1], &b2, sizeof(float));
        pkt[2] = id1;
        pkt[3] = bad;
        std::memcpy(out_1028 + 4u + wg * 4u, pkt, sizeof(pkt));
    }
    if (any_bad != 0u) return false;
    std::int32_t bid = 0;
    if (!decode_q4am_greedy_id(out_1028, n_vocab, &bid, out_margin)) return false;
    if (out_best_id) *out_best_id = bid;
    return true;
}

// =============================================================================
// Persistent TCP_NODELAY Socket Helpers
// =============================================================================
#if !defined(_WIN32)
inline std::atomic<int> & active_tail_rpc_cfd() noexcept {
    static std::atomic<int> s_fd{-1};
    return s_fd;
}

inline void close_active_tail_rpc_cfd_on_fault() noexcept {
    const int fd = active_tail_rpc_cfd().exchange(-1, std::memory_order_acq_rel);
    if (fd >= 0) {
        (void)::shutdown(fd, SHUT_RDWR);
        (void)::close(fd);
    }
}

inline void ignore_sigpipe_once() noexcept {
    static std::atomic<bool> s_done{false};
    if (!s_done.exchange(true, std::memory_order_relaxed)) {
#if defined(SIGPIPE)
        (void)::signal(SIGPIPE, SIG_IGN);
#endif
    }
}

inline void configure_pipeline_socket(int fd) noexcept {
    if (fd < 0) return;
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    (void)::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int buf_sz = 4 * 1024 * 1024;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

inline bool send_all_exact(int fd, const void * src, std::size_t len) noexcept {
    if (fd < 0) return false;
    const auto * p = static_cast<const std::uint8_t *>(src);
    std::size_t done = 0u;
    int flags = 0;
#if defined(MSG_NOSIGNAL)
    flags |= MSG_NOSIGNAL;
#endif
    while (done < len) {
        const std::size_t chunk = std::min<std::size_t>(len - done, 8u << 20);
        const ssize_t w = ::send(fd, p + done, chunk, flags);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<std::size_t>(w);
    }
    return true;
}

inline bool send_iov_exact(int fd, struct iovec * iov, int iovcnt) noexcept {
    if (fd < 0 || !iov || iovcnt <= 0) return false;
    int cur = 0;
    while (cur < iovcnt) {
        while (cur < iovcnt && iov[cur].iov_len == 0u) ++cur;
        if (cur >= iovcnt) break;
#if defined(MSG_NOSIGNAL)
        struct msghdr msg{};
        msg.msg_iov = iov + cur;
        msg.msg_iovlen = static_cast<std::size_t>(iovcnt - cur);
        const ssize_t w = ::sendmsg(fd, &msg, MSG_NOSIGNAL);
#else
        const ssize_t w = ::writev(fd, iov + cur, iovcnt - cur);
#endif
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        std::size_t rem = static_cast<std::size_t>(w);
        while (rem > 0u && cur < iovcnt) {
            if (rem >= iov[cur].iov_len) {
                rem -= iov[cur].iov_len;
                iov[cur].iov_len = 0u;
                ++cur;
            } else {
                iov[cur].iov_base = static_cast<std::uint8_t *>(iov[cur].iov_base) + rem;
                iov[cur].iov_len -= rem;
                rem = 0u;
            }
        }
    }
    return true;
}

inline bool recv_all_exact(int fd, void * dst, std::size_t len) noexcept {
    if (fd < 0) return false;
    auto * p = static_cast<std::uint8_t *>(dst);
    std::size_t done = 0u;
    while (done < len) {
        const std::size_t chunk = std::min<std::size_t>(len - done, 8u << 20);
        const ssize_t r = ::recv(fd, p + done, chunk, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<std::size_t>(r);
    }
    return true;
}

inline int connect_tcp_nodelay(const std::string & host, int port) noexcept {
    if (host.empty() || port <= 0 || port > 65535) return -1;
    ignore_sigpipe_once();
    char port_str[16];
    std::snprintf(port_str, sizeof(port_str), "%d", port);

    struct addrinfo hints{};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    struct addrinfo * res = nullptr;
    if (::getaddrinfo(host.c_str(), port_str, &hints, &res) != 0 || !res) {
        return -1;
    }
    int fd = -1;
    for (struct addrinfo * ai = res; ai != nullptr; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        configure_pipeline_socket(fd);
        if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
            break;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    return fd;
}
#endif // !_WIN32

// =============================================================================
// Head Pipeline Client (Pipelined Async Prefill + 1-RTT DFlash-2 Decode Verify)
// =============================================================================
class DualPipelineClient {
#if !defined(_WIN32)
    struct PrefillUploadSlot {
        bool                     busy = false;
        std::int32_t             pos_base = 0;
        std::uint32_t            count = 0u;
        std::uint32_t            tap_col_offset = 0u;
        std::uint32_t            tap_count = 0u;
        std::uint16_t            flags = 0u;
        std::vector<float>       x27;    // [count * 6656]
        std::vector<std::uint8_t> taps_q8; // [tap_count * 21216]
    };

    DualPipelineConfig cfg_{};
    mutable std::mutex sock_mtx_;
    int                fd_ = -1;
    std::uint32_t      seq_no_ = 0u;
    std::uint64_t      conn_epoch_ = 0u;
    std::atomic<bool>  reconnected_since_check_{false};

    // Async prefill pump (double-buffered so Head GPU computes Chunk k+1 while TCP + Tail GPU run Chunk k)
    std::mutex              pf_mtx_;
    std::condition_variable pf_cv_;
    bool                    pf_stop_ = false;
    int                     pf_queued_slot_ = -1;
    int                     pf_inflight_slot_ = -1;
    bool                    pf_error_ = false;
    std::string             pf_error_msg_;
    PrefillUploadSlot       pf_slots_[2];
    std::thread             pf_thread_;

    // Reusable decode buffers (zero per-step heap allocations)
    std::vector<std::uint8_t> dec_taps_q8_;
    std::vector<float>        dec_rx_logits_;

    // Staged next-step DFlash-2 draft block returned by Tail at end of prefill / decode step
    bool          staged_valid_ = false;
    std::int32_t  staged_anchor_tok_ = -1;
    std::int32_t  staged_anchor_pos_ = -1;
    std::uint32_t staged_count_ = 0u;
    std::array<std::int32_t, kDualMaxVerifyCols> staged_ids_{};

    mutable std::mutex    status_mtx_;
    DualTailStatusPayload cached_tail_status_{};
    bool                  have_tail_status_ = false;

    void close_locked() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool ensure_connected_locked() noexcept {
        if (fd_ >= 0) return true;
        for (int attempt = 0; attempt < 12; ++attempt) {
            fd_ = connect_tcp_nodelay(cfg_.peer_host, cfg_.peer_port);
            if (fd_ >= 0) {
                ++conn_epoch_;
                if (conn_epoch_ > 1u) {
                    reconnected_since_check_.store(true, std::memory_order_release);
                }
                return true;
            }
            ::usleep(150000);
        }
        return false;
    }

    bool send_prefill_slot_blocking(const PrefillUploadSlot & s) noexcept {
        std::lock_guard<std::mutex> lk(sock_mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked()) return false;
            const std::size_t x27_bytes = std::size_t(s.count) * kDualEmbdDim * sizeof(float);
            const std::size_t tap_bytes = std::size_t(s.tap_count) * kDualTapQ8Bytes;
            DualRpcReqHeader req{};
            req.magic         = kDualReqMagic;
            req.cmd           = kDualCmdPrefillChunk;
            req.flags         = s.flags;
            req.seq_no        = ++seq_no_;
            req.payload_bytes = static_cast<std::uint32_t>(x27_bytes + tap_bytes);
            req.arg0          = s.pos_base;
            req.arg1          = static_cast<std::int32_t>(s.count);
            req.arg2          = (s.tap_col_offset & 0xFFFu) | ((s.tap_count & 0xFFFu) << 12u) | ((cfg_.dflash2_block_tokens & 0xFFu) << 24u);
            req.arg3          = 0u;

            struct iovec iov[3]{};
            int niov = 0;
            iov[niov++] = { &req, sizeof(req) };
            iov[niov++] = { const_cast<float *>(s.x27.data()), x27_bytes };
            if (tap_bytes > 0u) {
                iov[niov++] = { const_cast<std::uint8_t *>(s.taps_q8.data()), tap_bytes };
            }
            DualRpcRespHeader resp{};
            if (send_iov_exact(fd_, iov, niov) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdPrefillChunk &&
                resp.seq_no == req.seq_no &&
                resp.status == kDualStatusOk &&
                resp.payload_bytes == 0u) {
                bytes_tx.fetch_add(sizeof(req) + x27_bytes + tap_bytes, std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
                prefill_chunks_sent.fetch_add(1u, std::memory_order_relaxed);
                prefill_pipelined_chunks.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            close_locked();
            if (s.pos_base > 0) {
                // Mid-request disconnect invalidates Tail partial prefill state; fail cleanly so caller retries
                return false;
            }
        }
        return false;
    }

    void prefill_worker_loop() noexcept {
        for (;;) {
            int slot_idx = -1;
            {
                std::unique_lock<std::mutex> lk(pf_mtx_);
                pf_cv_.wait(lk, [&]() { return pf_stop_ || pf_queued_slot_ >= 0; });
                if (pf_stop_ && pf_queued_slot_ < 0) return;
                slot_idx = pf_queued_slot_;
                pf_queued_slot_ = -1;
                pf_inflight_slot_ = slot_idx;
            }
            const bool ok = send_prefill_slot_blocking(pf_slots_[slot_idx]);
            {
                std::lock_guard<std::mutex> lk(pf_mtx_);
                pf_slots_[slot_idx].busy = false;
                pf_inflight_slot_ = -1;
                if (!ok && !pf_error_) {
                    pf_error_ = true;
                    pf_error_msg_ = "Dual-PS5 async prefill chunk RPC to Tail failed";
                }
            }
            pf_cv_.notify_all();
        }
    }
#endif

public:
    std::atomic<std::uint64_t> prefill_chunks_sent{0};
    std::atomic<std::uint64_t> prefill_pipelined_chunks{0};
    std::atomic<std::uint64_t> decode_steps{0};
    std::atomic<std::uint64_t> bytes_tx{0};
    std::atomic<std::uint64_t> bytes_rx{0};
    std::atomic<std::uint64_t> last_decode_rpc_us{0};
    std::atomic<std::uint64_t> total_decode_rpc_us{0};
    std::atomic<std::uint64_t> dflash2_steps{0};

    DualPipelineClient() = default;
    ~DualPipelineClient() { shutdown(); }
    DualPipelineClient(const DualPipelineClient &) = delete;
    DualPipelineClient & operator=(const DualPipelineClient &) = delete;

    bool init(const DualPipelineConfig & cfg) {
#if !defined(_WIN32)
        shutdown();
        cfg_ = cfg;
        if (cfg_.role != PipelineRole::Head || cfg_.peer_host.empty()) return false;
        if (cfg_.dflash2_block_tokens < 2u) cfg_.dflash2_block_tokens = 2u;
        if (cfg_.dflash2_block_tokens > kDualMaxVerifyCols) cfg_.dflash2_block_tokens = kDualMaxVerifyCols;
        for (int i = 0; i < 2; ++i) {
            pf_slots_[i].x27.resize(std::size_t(kDualMaxPrefill) * kDualEmbdDim);
            pf_slots_[i].taps_q8.resize(std::size_t(kDualMaxPrefill) * kDualTapQ8Bytes);
            pf_slots_[i].busy = false;
        }
        dec_taps_q8_.resize(std::size_t(kDualMaxVerifyCols) * kDualTapQ8Bytes);
        dec_rx_logits_.resize(std::size_t(kDualMaxVerifyCols) * kDualVocabSize);
        pf_stop_ = false;
        pf_queued_slot_ = -1;
        pf_inflight_slot_ = -1;
        pf_error_ = false;
        pf_thread_ = std::thread([this]() { prefill_worker_loop(); });
        (void)ping_tail_status();
        return true;
#else
        (void)cfg;
        return false;
#endif
    }

    void shutdown() noexcept {
#if !defined(_WIN32)
        if (pf_thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mtx_);
                pf_stop_ = true;
            }
            pf_cv_.notify_all();
            pf_thread_.join();
        }
        std::lock_guard<std::mutex> lk(sock_mtx_);
        close_locked();
#endif
    }

    const DualPipelineConfig & config() const noexcept {
#if !defined(_WIN32)
        return cfg_;
#else
        static const DualPipelineConfig kEmpty{};
        return kEmpty;
#endif
    }

    bool dflash2_enabled() const noexcept {
#if !defined(_WIN32)
        return cfg_.dflash2_enabled;
#else
        return false;
#endif
    }

    bool consume_reconnected_flag() noexcept {
#if !defined(_WIN32)
        return reconnected_since_check_.exchange(false, std::memory_order_acq_rel);
#else
        return false;
#endif
    }

    void clear_staged_draft() noexcept {
#if !defined(_WIN32)
        staged_valid_ = false;
        staged_count_ = 0u;
        staged_anchor_tok_ = -1;
        staged_anchor_pos_ = -1;
#endif
    }

    std::uint32_t take_staged_draft(
        std::int32_t expected_anchor_tok,
        std::int32_t expected_anchor_pos,
        std::uint32_t max_draft,
        std::int32_t * out_ids) noexcept
    {
#if !defined(_WIN32)
        if (!staged_valid_ || staged_count_ == 0u || !out_ids ||
            staged_anchor_tok_ != expected_anchor_tok ||
            staged_anchor_pos_ != expected_anchor_pos) {
            clear_staged_draft();
            return 0u;
        }
        const std::uint32_t n = std::min<std::uint32_t>(staged_count_, max_draft);
        for (std::uint32_t i = 0u; i < n; ++i) {
            out_ids[i] = staged_ids_[i];
        }
        clear_staged_draft();
        return n;
#else
        (void)expected_anchor_tok; (void)expected_anchor_pos; (void)max_draft; (void)out_ids;
        return 0u;
#endif
    }

    void flush_prefill_pipeline() {
#if !defined(_WIN32)
        std::unique_lock<std::mutex> lk(pf_mtx_);
        pf_cv_.wait(lk, [&]() { return pf_queued_slot_ < 0 && pf_inflight_slot_ < 0; });
        if (pf_error_) {
            const std::string msg = pf_error_msg_;
            pf_error_ = false;
            pf_error_msg_.clear();
            throw std::runtime_error(msg);
        }
#endif
    }

    bool ping_tail_status(DualTailStatusPayload * out = nullptr) noexcept {
#if !defined(_WIN32)
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        std::lock_guard<std::mutex> lk(sock_mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked()) return false;
            DualRpcReqHeader req{};
            req.magic  = kDualReqMagic;
            req.cmd    = kDualCmdPingStatus;
            req.seq_no = ++seq_no_;

            DualRpcRespHeader resp{};
            DualTailStatusPayload st{};
            if (send_all_exact(fd_, &req, sizeof(req)) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdPingStatus &&
                resp.seq_no == req.seq_no &&
                resp.status == kDualStatusOk &&
                resp.payload_bytes == sizeof(st) &&
                recv_all_exact(fd_, &st, sizeof(st))) {
                bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp) + sizeof(st), std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> slk(status_mtx_);
                    cached_tail_status_ = st;
                    have_tail_status_ = true;
                }
                if (out) *out = st;
                return true;
            }
            close_locked();
        }
        return false;
#else
        (void)out;
        return false;
#endif
    }

    bool get_cached_tail_status(DualTailStatusPayload * out) const noexcept {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> slk(status_mtx_);
        if (!have_tail_status_ || !out) return false;
        *out = cached_tail_status_;
        return true;
#else
        (void)out;
        return false;
#endif
    }

    bool kv_op_simple(std::int32_t subop, std::int32_t arg1 = 0, std::uint32_t arg2 = 0u) noexcept {
#if !defined(_WIN32)
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        clear_staged_draft();
        std::lock_guard<std::mutex> lk(sock_mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked()) return false;
            DualRpcReqHeader req{};
            req.magic  = kDualReqMagic;
            req.cmd    = kDualCmdKvOp;
            req.seq_no = ++seq_no_;
            req.arg0   = subop;
            req.arg1   = arg1;
            req.arg2   = arg2;

            DualRpcRespHeader resp{};
            if (send_all_exact(fd_, &req, sizeof(req)) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdKvOp &&
                resp.seq_no == req.seq_no &&
                resp.payload_bytes == 0u) {
                bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
                return resp.status == kDualStatusOk;
            }
            close_locked();
            if (subop != kDualKvClear) {
                return false;
            }
        }
        return false;
#else
        (void)subop; (void)arg1; (void)arg2;
        return false;
#endif
    }

    bool kv_clear(bool reset_dflash = true) noexcept {
        return kv_op_simple(kDualKvClear, reset_dflash ? 1 : 0);
    }

    bool kv_trim(std::int32_t new_len, std::int32_t req_swa_min = 0) noexcept {
        return kv_op_simple(kDualKvTrim, new_len, static_cast<std::uint32_t>(std::max<std::int32_t>(0, req_swa_min)));
    }

    bool kv_restore_live_swa_and_trim(std::int32_t new_len, std::int32_t req_swa_min) noexcept {
        return kv_op_simple(
            kDualKvRestoreLiveSwaAndTrim,
            new_len,
            static_cast<std::uint32_t>(std::max<std::int32_t>(0, req_swa_min)));
    }

    bool kv_finish_request(std::int32_t final_kv_len, bool keep_live) noexcept {
        return kv_op_simple(kDualKvFinishRequest, final_kv_len, keep_live ? 1u : 0u);
    }

    bool kv_slot_op(std::int32_t subop, std::uint64_t token_hash, std::uint32_t token_count) noexcept {
#if !defined(_WIN32)
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        clear_staged_draft();
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!ensure_connected_locked()) return false;

        DualKvSlotKeyPayload key{ token_hash, token_count, 0u };
        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdKvOp;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = sizeof(key);
        req.arg0          = subop;
        req.arg1          = static_cast<std::int32_t>(token_count);

        struct iovec iov[2] = {
            { &req, sizeof(req) },
            { &key, sizeof(key) },
        };
        DualRpcRespHeader resp{};
        if (send_iov_exact(fd_, iov, 2) &&
            recv_all_exact(fd_, &resp, sizeof(resp)) &&
            resp.magic == kDualRespMagic &&
            resp.cmd == kDualCmdKvOp &&
            resp.seq_no == req.seq_no &&
            resp.payload_bytes == 0u) {
            bytes_tx.fetch_add(sizeof(req) + sizeof(key), std::memory_order_relaxed);
            bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
            return resp.status == kDualStatusOk;
        }
        close_locked();
        return false;
#else
        (void)subop; (void)token_hash; (void)token_count;
        return false;
#endif
    }

    bool kv_slot_save(std::uint64_t token_hash, std::uint32_t token_count) noexcept {
        return kv_slot_op(kDualKvSlotSave, token_hash, token_count);
    }

    bool kv_slot_restore(std::uint64_t token_hash, std::uint32_t token_count) noexcept {
        return kv_slot_op(kDualKvSlotRestore, token_hash, token_count);
    }

    void submit_prefill_chunk(
        std::int32_t pos_base,
        std::uint32_t count,
        const float * x27_f32,
        const float * tap1_f32,
        const float * tap13_f32,
        const float * tap25_f32,
        std::uint32_t tap_col_offset,
        std::uint32_t tap_count,
        bool is_final_chunk,
        bool need_full_logits,
        bool save_live_swa,
        bool want_init_dflash,
        float * dst_final_logits,
        std::uint32_t n_vocab)
    {
#if !defined(_WIN32)
        if (!x27_f32 || count == 0u || count > kDualMaxPrefill) {
            throw std::invalid_argument("Invalid Dual-PS5 prefill chunk dimensions");
        }
        if (tap_count > 0u && (!tap1_f32 || !tap13_f32 || !tap25_f32 || tap_col_offset + tap_count > count)) {
            throw std::invalid_argument("Invalid Dual-PS5 prefill DFlash-2 tap slice");
        }
        std::uint16_t flags = 0u;
        if (is_final_chunk)  flags |= kDualPrefillFlagFinalChunk;
        if (need_full_logits) flags |= kDualPrefillFlagFullLogits;
        if (save_live_swa)   flags |= kDualPrefillFlagSaveLiveSwa;
        if (want_init_dflash && cfg_.dflash2_enabled) flags |= kDualPrefillFlagWantDflash;

        if (!is_final_chunk) {
            int free_slot = -1;
            {
                std::unique_lock<std::mutex> lk(pf_mtx_);
                pf_cv_.wait(lk, [&]() {
                    return pf_error_ || (pf_queued_slot_ < 0 && (!pf_slots_[0].busy || !pf_slots_[1].busy));
                });
                if (pf_error_) {
                    const std::string msg = pf_error_msg_;
                    pf_error_ = false;
                    pf_error_msg_.clear();
                    throw std::runtime_error(msg);
                }
                free_slot = !pf_slots_[0].busy ? 0 : 1;
                pf_slots_[free_slot].busy = true;
            }
            PrefillUploadSlot & s = pf_slots_[free_slot];
            s.pos_base       = pos_base;
            s.count          = count;
            s.tap_col_offset = tap_col_offset;
            s.tap_count      = tap_count;
            s.flags          = flags;
            std::memcpy(s.x27.data(), x27_f32, std::size_t(count) * kDualEmbdDim * sizeof(float));
            if (tap_count > 0u) {
                quantize_taps_3x6656_q8_0(tap1_f32, tap13_f32, tap25_f32, tap_col_offset, tap_count, s.taps_q8.data());
            }
            {
                std::lock_guard<std::mutex> lk(pf_mtx_);
                pf_queued_slot_ = free_slot;
            }
            pf_cv_.notify_one();
            return;
        }

        // Final prefill chunk: wait for in-flight async chunks, send final chunk, receive logits + initial DFlash-2 draft
        flush_prefill_pipeline();
        clear_staged_draft();
        if (!dst_final_logits || n_vocab < kDualQ4amFloats) {
            throw std::runtime_error("Missing destination buffer for Dual-PS5 final prefill logits");
        }
        if (tap_count > 0u) {
            quantize_taps_3x6656_q8_0(tap1_f32, tap13_f32, tap25_f32, tap_col_offset, tap_count, pf_slots_[0].taps_q8.data());
        }

        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!ensure_connected_locked()) {
            throw std::runtime_error("Failed to connect to Dual-PS5 Tail RPC server");
        }
        const std::size_t x27_bytes = std::size_t(count) * kDualEmbdDim * sizeof(float);
        const std::size_t tap_bytes = std::size_t(tap_count) * kDualTapQ8Bytes;
        std::uint32_t p_min_bits = 0u;
        std::memcpy(&p_min_bits, &cfg_.dflash2_p_min, sizeof(float));

        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdPrefillChunk;
        req.flags         = flags;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = static_cast<std::uint32_t>(x27_bytes + tap_bytes);
        req.arg0          = pos_base;
        req.arg1          = static_cast<std::int32_t>(count);
        req.arg2          = (tap_col_offset & 0xFFFFu) | ((tap_count & 0xFFFFu) << 16u) | ((cfg_.dflash2_block_tokens & 0xFFu) << 24u);
        req.arg3          = p_min_bits;

        // Note: arg2 packs tap_col_offset (bits 0..11), tap_count (bits 12..23), block_tokens (bits 24..31)!
        req.arg2 = (tap_col_offset & 0xFFFu) | ((tap_count & 0xFFFu) << 12u) | ((cfg_.dflash2_block_tokens & 0xFFu) << 24u);

        struct iovec iov[3]{};
        int niov = 0;
        iov[niov++] = { &req, sizeof(req) };
        iov[niov++] = { const_cast<float *>(x27_f32), x27_bytes };
        if (tap_bytes > 0u) {
            iov[niov++] = { pf_slots_[0].taps_q8.data(), tap_bytes };
        }
        DualRpcRespHeader resp{};
        if (!send_iov_exact(fd_, iov, niov) ||
            !recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdPrefillChunk ||
            resp.seq_no != req.seq_no ||
            resp.status != kDualStatusOk) {
            close_locked();
            throw std::runtime_error("Dual-PS5 final prefill chunk RPC failed");
        }
        const std::size_t logit_bytes = need_full_logits
            ? (std::size_t(n_vocab) * sizeof(float))
            : kDualQ4amBytes;
        const std::size_t expected_payload = logit_bytes + sizeof(DualDraftBlockTail);
        if (resp.payload_bytes != expected_payload) {
            close_locked();
            throw std::runtime_error("Dual-PS5 final prefill chunk payload size mismatch");
        }
        DualDraftBlockTail dtail{};
        if (!recv_all_exact(fd_, dst_final_logits, logit_bytes) ||
            !recv_all_exact(fd_, &dtail, sizeof(dtail))) {
            close_locked();
            throw std::runtime_error("Dual-PS5 final prefill chunk readback failed");
        }
        bytes_tx.fetch_add(sizeof(req) + x27_bytes + tap_bytes, std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(resp) + expected_payload, std::memory_order_relaxed);
        prefill_chunks_sent.fetch_add(1u, std::memory_order_relaxed);

        if (dtail.n_draft > 0u && dtail.n_draft < kDualMaxVerifyCols && dtail.anchor_tok >= 0) {
            staged_valid_      = true;
            staged_anchor_tok_ = dtail.anchor_tok;
            staged_anchor_pos_ = pos_base + static_cast<std::int32_t>(count);
            staged_count_      = dtail.n_draft;
            for (std::uint32_t j = 0u; j < dtail.n_draft; ++j) {
                staged_ids_[j] = dtail.draft_ids[j];
            }
        }
#else
        (void)pos_base; (void)count; (void)x27_f32; (void)tap1_f32; (void)tap13_f32; (void)tap25_f32;
        (void)tap_col_offset; (void)tap_count; (void)is_final_chunk; (void)need_full_logits;
        (void)save_live_swa; (void)want_init_dflash; (void)dst_final_logits; (void)n_vocab;
#endif
    }

    // Returns pointer to M rows of logits (stride = row_floats: 1028 in Q4AM mode, n_vocab in full-logits mode)
    const float * decode_verify_step(
        std::int32_t cur_pos,
        std::uint32_t n_cols,
        const std::int32_t * draft_ids,
        const float * x27_f32,
        const float * tap1_f32,
        const float * tap13_f32,
        const float * tap25_f32,
        bool need_full_logits,
        bool want_dflash,
        std::uint32_t n_vocab,
        std::uint32_t * out_row_stride)
    {
#if !defined(_WIN32)
        if (!x27_f32 || n_cols == 0u || n_cols > kDualMaxVerifyCols || !out_row_stride) {
            throw std::invalid_argument("Invalid Dual-PS5 decode_verify_step parameters");
        }
        const auto t0 = std::chrono::steady_clock::now();
        clear_staged_draft();
        const bool send_taps = want_dflash && cfg_.dflash2_enabled && !need_full_logits &&
                               tap1_f32 != nullptr && tap13_f32 != nullptr && tap25_f32 != nullptr;
        if (send_taps) {
            quantize_taps_3x6656_q8_0(tap1_f32, tap13_f32, tap25_f32, 0u, n_cols, dec_taps_q8_.data());
        }

        DualDecodeMetaPayload meta{};
        meta.block_tokens = cfg_.dflash2_block_tokens;
        meta.p_min        = cfg_.dflash2_p_min;
        for (std::uint32_t j = 0u; j + 1u < n_cols; ++j) {
            meta.draft_ids[j] = draft_ids ? draft_ids[j] : -1;
        }

        const std::size_t x27_bytes = std::size_t(n_cols) * kDualEmbdDim * sizeof(float);
        const std::size_t tap_bytes = send_taps ? (std::size_t(n_cols) * kDualTapQ8Bytes) : 0u;

        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!ensure_connected_locked()) {
            throw std::runtime_error("Dual-PS5 Tail RPC disconnected during decode");
        }
        std::uint16_t flags = 0u;
        if (need_full_logits) flags |= kDualDecodeFlagFullLogits;
        if (send_taps)        flags |= kDualDecodeFlagWantDflash;

        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdDecodeVerify;
        req.flags         = flags;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = static_cast<std::uint32_t>(sizeof(meta) + x27_bytes + tap_bytes);
        req.arg0          = cur_pos;
        req.arg1          = static_cast<std::int32_t>(n_cols);

        struct iovec iov[4]{};
        int niov = 0;
        iov[niov++] = { &req, sizeof(req) };
        iov[niov++] = { &meta, sizeof(meta) };
        iov[niov++] = { const_cast<float *>(x27_f32), x27_bytes };
        if (tap_bytes > 0u) {
            iov[niov++] = { dec_taps_q8_.data(), tap_bytes };
        }

        DualRpcRespHeader resp{};
        if (!send_iov_exact(fd_, iov, niov) ||
            !recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdDecodeVerify ||
            resp.seq_no != req.seq_no ||
            resp.status != kDualStatusOk) {
            close_locked();
            throw std::runtime_error("Dual-PS5 decode_verify RPC failed");
        }

        const std::uint32_t row_floats = need_full_logits ? n_vocab : kDualQ4amFloats;
        const std::size_t logits_bytes = std::size_t(n_cols) * row_floats * sizeof(float);
        const std::size_t expected_payload = logits_bytes + sizeof(DualDraftBlockTail);
        if (resp.payload_bytes != expected_payload) {
            close_locked();
            throw std::runtime_error("Dual-PS5 decode_verify payload size mismatch");
        }
        if (dec_rx_logits_.size() < std::size_t(n_cols) * row_floats) {
            dec_rx_logits_.resize(std::size_t(n_cols) * row_floats);
        }
        DualDraftBlockTail dtail{};
        if (!recv_all_exact(fd_, dec_rx_logits_.data(), logits_bytes) ||
            !recv_all_exact(fd_, &dtail, sizeof(dtail))) {
            close_locked();
            throw std::runtime_error("Dual-PS5 decode_verify readback failed");
        }

        const std::uint64_t us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        bytes_tx.fetch_add(sizeof(req) + sizeof(meta) + x27_bytes + tap_bytes, std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(resp) + expected_payload, std::memory_order_relaxed);
        decode_steps.fetch_add(1u, std::memory_order_relaxed);
        last_decode_rpc_us.store(us, std::memory_order_relaxed);
        total_decode_rpc_us.fetch_add(us, std::memory_order_relaxed);
        if (send_taps) {
            dflash2_steps.fetch_add(1u, std::memory_order_relaxed);
        }

        const std::int32_t tail_n_acc = resp.res0;
        if (dtail.n_draft > 0u && dtail.n_draft < kDualMaxVerifyCols && dtail.anchor_tok >= 0 && tail_n_acc >= 0) {
            staged_valid_      = true;
            staged_anchor_tok_ = dtail.anchor_tok;
            staged_anchor_pos_ = cur_pos + 1 + tail_n_acc;
            staged_count_      = dtail.n_draft;
            for (std::uint32_t j = 0u; j < dtail.n_draft; ++j) {
                staged_ids_[j] = dtail.draft_ids[j];
            }
        }
        *out_row_stride = row_floats;
        return dec_rx_logits_.data();
#else
        (void)cur_pos; (void)n_cols; (void)draft_ids; (void)x27_f32; (void)tap1_f32; (void)tap13_f32; (void)tap25_f32;
        (void)need_full_logits; (void)want_dflash; (void)n_vocab; (void)out_row_stride;
        return nullptr;
#endif
    }
};

} // namespace glimmer15_dual

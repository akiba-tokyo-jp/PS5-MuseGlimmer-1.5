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
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(__ELF__)
extern "C" bool qwen_glim_vault_drafter_init(const char * runtime_dir) noexcept __attribute__((weak));
extern "C" void qwen_glim_vault_drafter_reset(std::int32_t trim_len) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_vault_drafter_lookahead(
    std::uint32_t flags,
    std::int32_t  commit_pos_base,
    std::uint32_t n_commit,
    const std::int32_t * commit_toks,
    const float * commit_taps_3x6656,
    std::int32_t  cur_pos,
    std::int32_t  pending_tok,
    std::uint32_t cur_na,
    const std::int32_t * cur_a,
    std::uint32_t cur_split_b,
    std::uint32_t cur_nb,
    const std::int32_t * cur_b,
    std::int32_t * out_entries4x12) noexcept __attribute__((weak));
extern "C" void qwen_glim_vault_drafter_stats(std::uint64_t * out4) noexcept __attribute__((weak));
#endif

namespace glimmer15_dual {

enum class PipelineRole : std::uint8_t {
    Standalone = 0,
    Head       = 1,
    Tail       = 2,
    KvVault    = 3,
};

inline const char * pipeline_role_name(PipelineRole r) noexcept {
    switch (r) {
        case PipelineRole::Head:    return "head";
        case PipelineRole::Tail:    return "tail";
        case PipelineRole::KvVault: return "kv_vault";
        default:                    return "standalone";
    }
}

inline PipelineRole parse_pipeline_role(const std::string & s) noexcept {
    if (s == "head" || s == "HEAD" || s == "Head") return PipelineRole::Head;
    if (s == "tail" || s == "TAIL" || s == "Tail") return PipelineRole::Tail;
    if (s == "kv_vault" || s == "KV_VAULT" || s == "KvVault" || s == "vault") return PipelineRole::KvVault;
    return PipelineRole::Standalone;
}

struct DualPipelineConfig {
    PipelineRole  role                 = PipelineRole::Standalone;
    int           rpc_port             = 8089;
    std::string   peer_host;
    int           peer_port            = 8089;
    bool          dflash2_enabled      = true;
    std::uint32_t dflash2_block_tokens = 4u; // B in [2..16] (Tree-4 + Packed FP16 _c4 default B=4, p_min=0.60)
    float         dflash2_p_min        = 0.60f;
    std::string   dflash2_bundle_path;
    std::uint64_t kv_vault_max_bytes           = (5632ull << 20); // 5.5 GiB Gigabit RAM Prefix KV Vault ceiling
    std::uint64_t kv_vault_min_free_flex_bytes = (1280ull << 20); // >= 1,280 MiB live OS Flexible RAM safety floor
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
static constexpr std::uint16_t kDualCmdVaultPing       = 10u;
static constexpr std::uint16_t kDualCmdVaultPut        = 11u;
static constexpr std::uint16_t kDualCmdVaultGet        = 12u;
static constexpr std::uint16_t kDualCmdVaultDelete     = 13u;
static constexpr std::uint16_t kDualCmdLookaheadDraft  = 14u;
static constexpr std::uint16_t kDualCmdLookaheadReset  = 15u;

static constexpr std::uint32_t kDualKvVaultMaxSlots = 32u;
static constexpr std::size_t   kDualKvVaultMaxBlobBytes = (384ull << 20);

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

struct DualKvVaultStatusPayload {
    std::uint64_t max_bytes;
    std::uint64_t used_bytes;
    std::uint64_t avail_flex_bytes;
    std::uint64_t put_calls;
    std::uint64_t get_hits;
    std::uint64_t get_misses;
    std::uint64_t evictions;
    std::uint64_t bytes_rx;
    std::uint64_t bytes_tx;
    std::uint32_t active_slots;
    std::uint32_t max_slots;
};
static_assert(sizeof(DualKvVaultStatusPayload) == 80, "DualKvVaultStatusPayload must be 80 bytes");

struct DualLookaheadReqPayloadHdr {
    std::uint32_t flags;           // bit 0: reset KV ring before commit
    std::int32_t  commit_pos_base;
    std::uint32_t n_commit;        // 1..8
    std::int32_t  commit_toks[8];
    std::int32_t  cur_pos;
    std::int32_t  pending_tok;
    std::uint32_t cur_na;          // 0..7
    std::int32_t  cur_a[7];
    std::uint32_t cur_split_b;
    std::uint32_t cur_nb;          // 0..4
    std::int32_t  cur_b[4];
};
static_assert(sizeof(DualLookaheadReqPayloadHdr) == 108, "DualLookaheadReqPayloadHdr must be 108 bytes");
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
        const std::size_t chunk = std::min<std::size_t>(len - done, 1u << 20);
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
        const std::size_t chunk = std::min<std::size_t>(len - done, 1u << 20);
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

// =============================================================================
// Gigabit Remote 128K Prefix KV Cache Vault (0 B GPU-Wired RAM, Anonymous mmap)
// =============================================================================
class RemoteKvVaultStore {
    struct VaultSlot {
        bool           valid      = false;
        std::uint8_t * ptr        = nullptr;
        std::size_t    map_bytes  = 0u;
        std::size_t    blob_bytes = 0u;
        std::uint64_t  last_used  = 0u;
    };

    mutable std::mutex mtx_;
    std::array<VaultSlot, kDualKvVaultMaxSlots> slots_{};
    std::uint64_t max_bytes_           = (5632ull << 20);
    std::uint64_t min_free_flex_bytes_ = (1280ull << 20);
    std::uint64_t (*avail_flex_fn_)() noexcept = nullptr;
    std::uint64_t used_bytes_ = 0u;
    std::uint64_t lru_tick_   = 0u;
    std::uint64_t put_calls_  = 0u;
    std::uint64_t get_hits_   = 0u;
    std::uint64_t get_misses_ = 0u;
    std::uint64_t evictions_  = 0u;
    std::uint64_t bytes_rx_   = 0u;
    std::uint64_t bytes_tx_   = 0u;

    static std::size_t align_map_size(std::size_t n) noexcept {
        constexpr std::size_t kGran = (2ull << 20);
        return ((n + kGran - 1u) / kGran) * kGran;
    }

    void free_slot_locked(VaultSlot & s) noexcept {
        if (s.ptr && s.map_bytes > 0u) {
#if !defined(_WIN32)
            (void)::munmap(s.ptr, s.map_bytes);
#else
            delete[] s.ptr;
#endif
            if (used_bytes_ >= s.map_bytes) used_bytes_ -= s.map_bytes;
            else used_bytes_ = 0u;
        }
        s = VaultSlot{};
    }

    std::uint64_t query_flex_locked() const noexcept {
        return avail_flex_fn_ ? avail_flex_fn_() : std::numeric_limits<std::uint64_t>::max();
    }

    bool evict_oldest_locked(int avoid_idx) noexcept {
        int victim = -1;
        for (std::uint32_t i = 0u; i < kDualKvVaultMaxSlots; ++i) {
            if (static_cast<int>(i) == avoid_idx || !slots_[i].valid) continue;
            if (victim < 0 || slots_[i].last_used < slots_[std::size_t(victim)].last_used) {
                victim = static_cast<int>(i);
            }
        }
        if (victim < 0) return false;
        free_slot_locked(slots_[std::size_t(victim)]);
        ++evictions_;
        return true;
    }

public:
    RemoteKvVaultStore(
        std::uint64_t max_bytes = (5632ull << 20),
        std::uint64_t min_free_flex_bytes = (1280ull << 20),
        std::uint64_t (*avail_flex_fn)() noexcept = nullptr) noexcept
        : max_bytes_(max_bytes),
          min_free_flex_bytes_(min_free_flex_bytes),
          avail_flex_fn_(avail_flex_fn) {}

    ~RemoteKvVaultStore() {
        clear_all();
    }

    RemoteKvVaultStore(const RemoteKvVaultStore &) = delete;
    RemoteKvVaultStore & operator=(const RemoteKvVaultStore &) = delete;

    void clear_all() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto & s : slots_) free_slot_locked(s);
        used_bytes_ = 0u;
    }

    bool delete_slot(std::int32_t slot_idx) noexcept {
        if (slot_idx < 0) {
            clear_all();
            return true;
        }
        if (static_cast<std::uint32_t>(slot_idx) >= kDualKvVaultMaxSlots) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        free_slot_locked(slots_[std::size_t(slot_idx)]);
        return true;
    }

    void add_wire_rx(std::uint64_t b) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        bytes_rx_ += b;
    }

    void add_wire_tx(std::uint64_t b) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        bytes_tx_ += b;
    }

#if !defined(_WIN32)
    bool put_slot_from_socket(int cfd, std::uint32_t slot_idx, std::size_t blob_bytes) noexcept {
        if (cfd < 0 || slot_idx >= kDualKvVaultMaxSlots || blob_bytes == 0u || blob_bytes > kDualKvVaultMaxBlobBytes) {
            return false;
        }
        const std::size_t need_map = align_map_size(blob_bytes);
        if (need_map > max_bytes_) {
            // Drain socket payload to keep stream framed if caller sent oversized blob
            std::uint8_t drain[65536];
            std::size_t rem = blob_bytes;
            while (rem > 0u) {
                const std::size_t take = std::min<std::size_t>(rem, sizeof(drain));
                if (!recv_all_exact(cfd, drain, take)) return false;
                rem -= take;
            }
            return false;
        }

        // Allocate outside lock? No: first evict under lock so budget + OS Flexible RAM floor hold strictly,
        // then mmap, receive payload outside lock into newly mapped private buffer so concurrent GETs never stall,
        // and commit under lock!
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ++put_calls_;
            if (slots_[slot_idx].valid) {
                free_slot_locked(slots_[slot_idx]);
            }
            while (used_bytes_ + need_map > max_bytes_ ||
                   (avail_flex_fn_ != nullptr && query_flex_locked() < need_map + min_free_flex_bytes_)) {
                if (!evict_oldest_locked(static_cast<int>(slot_idx))) {
                    break;
                }
            }
            if (used_bytes_ + need_map > max_bytes_ ||
                (avail_flex_fn_ != nullptr && query_flex_locked() < need_map + min_free_flex_bytes_)) {
                // Drain payload cleanly and report miss/oom
                std::uint8_t drain[65536];
                std::size_t rem = blob_bytes;
                while (rem > 0u) {
                    const std::size_t take = std::min<std::size_t>(rem, sizeof(drain));
                    if (!recv_all_exact(cfd, drain, take)) return false;
                    rem -= take;
                }
                return false;
            }
            used_bytes_ += need_map; // reserve quota while receiving
        }

        void * mem = ::mmap(nullptr, need_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED || mem == nullptr) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (used_bytes_ >= need_map) used_bytes_ -= need_map;
                else used_bytes_ = 0u;
            }
            std::uint8_t drain[65536];
            std::size_t rem = blob_bytes;
            while (rem > 0u) {
                const std::size_t take = std::min<std::size_t>(rem, sizeof(drain));
                if (!recv_all_exact(cfd, drain, take)) return false;
                rem -= take;
            }
            return false;
        }

        if (!recv_all_exact(cfd, mem, blob_bytes)) {
            (void)::munmap(mem, need_map);
            std::lock_guard<std::mutex> lk(mtx_);
            if (used_bytes_ >= need_map) used_bytes_ -= need_map;
            else used_bytes_ = 0u;
            return false;
        }

        std::lock_guard<std::mutex> lk(mtx_);
        if (avail_flex_fn_ != nullptr && query_flex_locked() < (min_free_flex_bytes_ * 3ull) / 4ull) {
            (void)::munmap(mem, need_map);
            if (used_bytes_ >= need_map) used_bytes_ -= need_map;
            else used_bytes_ = 0u;
            return false;
        }
        auto & dst = slots_[slot_idx];
        if (dst.valid) {
            free_slot_locked(dst);
        }
        dst.valid      = true;
        dst.ptr        = static_cast<std::uint8_t *>(mem);
        dst.map_bytes  = need_map;
        dst.blob_bytes = blob_bytes;
        dst.last_used  = ++lru_tick_;
        bytes_rx_     += blob_bytes;
        return true;
    }

    // Stream slot (or prefix slice up to max_read_bytes when max_read_bytes > 0) directly to cfd
    bool send_slot_to_socket(int cfd, std::uint32_t slot_idx, std::uint32_t seq_no, std::size_t max_read_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (slot_idx >= kDualKvVaultMaxSlots || !slots_[slot_idx].valid || !slots_[slot_idx].ptr || slots_[slot_idx].blob_bytes == 0u) {
            ++get_misses_;
            DualRpcRespHeader miss{ kDualRespMagic, kDualCmdVaultGet, kDualStatusMiss, seq_no, 0u, 0, 0, 0u, 0u };
            return send_all_exact(cfd, &miss, sizeof(miss));
        }
        auto & s = slots_[slot_idx];
        if (max_read_bytes == 0u) {
            s.last_used = ++lru_tick_;
            ++get_hits_;
        }
        const std::size_t send_len = (max_read_bytes > 0u)
            ? std::min<std::size_t>(s.blob_bytes, max_read_bytes)
            : s.blob_bytes;
        DualRpcRespHeader resp{};
        resp.magic         = kDualRespMagic;
        resp.cmd           = kDualCmdVaultGet;
        resp.status        = kDualStatusOk;
        resp.seq_no        = seq_no;
        resp.payload_bytes = static_cast<std::uint32_t>(send_len);
        resp.res0          = static_cast<std::int32_t>(s.blob_bytes);
        const bool ok = send_all_exact(cfd, &resp, sizeof(resp)) &&
                        (send_len == 0u || send_all_exact(cfd, s.ptr, send_len));
        if (ok) {
            bytes_tx_ += sizeof(resp) + send_len;
        }
        return ok;
    }
#endif

    DualKvVaultStatusPayload snapshot_status() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        DualKvVaultStatusPayload st{};
        st.max_bytes        = max_bytes_;
        st.used_bytes       = used_bytes_;
        st.avail_flex_bytes = avail_flex_fn_ ? avail_flex_fn_() : 0ull;
        st.put_calls        = put_calls_;
        st.get_hits         = get_hits_;
        st.get_misses       = get_misses_;
        st.evictions        = evictions_;
        st.bytes_rx         = bytes_rx_;
        st.bytes_tx         = bytes_tx_;
        std::uint32_t cnt   = 0u;
        for (const auto & s : slots_) {
            if (s.valid) ++cnt;
        }
        st.active_slots = cnt;
        st.max_slots    = kDualKvVaultMaxSlots;
        return st;
    }
};

#if !defined(_WIN32)
inline void configure_vault_client_timeouts(int fd, int timeout_ms = 2500) noexcept {
    if (fd < 0 || timeout_ms <= 0) return;
    struct timeval tv{};
    tv.tv_sec  = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

inline int bind_listen_tcp_port(int port, int * out_bound_port = nullptr) noexcept {
    ignore_sigpipe_once();
    const int lfd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (lfd < 0) return -1;
    int one = 1;
    (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port        = htons(static_cast<std::uint16_t>(port >= 0 ? port : 0));
    if (::bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::listen(lfd, 16) != 0) {
        ::close(lfd);
        return -1;
    }
    if (out_bound_port) {
        socklen_t alen = sizeof(addr);
        if (::getsockname(lfd, reinterpret_cast<sockaddr *>(&addr), &alen) == 0) {
            *out_bound_port = ntohs(addr.sin_port);
        }
    }
    return lfd;
}

inline bool serve_vault_rpc_one_request(int cfd, RemoteKvVaultStore * store) noexcept {
    DualRpcReqHeader req{};
    if (!recv_all_exact(cfd, &req, sizeof(req))) return false;
    if (req.magic != kDualReqMagic) return false;
    store->add_wire_rx(sizeof(req));

    if (req.cmd == kDualCmdVaultPing) {
        if (req.payload_bytes != 0u) return false;
        const DualKvVaultStatusPayload st = store->snapshot_status();
        DualRpcRespHeader resp{
            kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no,
            static_cast<std::uint32_t>(sizeof(st)),
            static_cast<std::int32_t>(st.active_slots), 0, 0u, 0u
        };
        if (!send_all_exact(cfd, &resp, sizeof(resp)) || !send_all_exact(cfd, &st, sizeof(st))) {
            return false;
        }
        store->add_wire_tx(sizeof(resp) + sizeof(st));
        return true;
    }
    if (req.cmd == kDualCmdVaultPut) {
        const std::int32_t slot_i = req.arg0;
        if (slot_i < 0 || static_cast<std::uint32_t>(slot_i) >= kDualKvVaultMaxSlots || req.payload_bytes == 0u) {
            return false;
        }
        const bool ok = store->put_slot_from_socket(cfd, static_cast<std::uint32_t>(slot_i), req.payload_bytes);
        DualRpcRespHeader resp{
            kDualRespMagic, req.cmd, ok ? kDualStatusOk : kDualStatusMiss, req.seq_no,
            0u, slot_i, 0, 0u, 0u
        };
        if (!send_all_exact(cfd, &resp, sizeof(resp))) return false;
        store->add_wire_tx(sizeof(resp));
        return true;
    }
    if (req.cmd == kDualCmdVaultGet) {
        if (req.payload_bytes != 0u) return false;
        const std::int32_t slot_i = req.arg0;
        const std::size_t max_read = static_cast<std::size_t>(req.arg2);
        if (slot_i < 0 || static_cast<std::uint32_t>(slot_i) >= kDualKvVaultMaxSlots) {
            DualRpcRespHeader miss{ kDualRespMagic, req.cmd, kDualStatusMiss, req.seq_no, 0u, 0, 0, 0u, 0u };
            return send_all_exact(cfd, &miss, sizeof(miss));
        }
        return store->send_slot_to_socket(cfd, static_cast<std::uint32_t>(slot_i), req.seq_no, max_read);
    }
    if (req.cmd == kDualCmdVaultDelete) {
        if (req.payload_bytes != 0u) return false;
        const bool ok = store->delete_slot(req.arg0);
        DualRpcRespHeader resp{
            kDualRespMagic, req.cmd, ok ? kDualStatusOk : kDualStatusErr, req.seq_no,
            0u, 0, 0, 0u, 0u
        };
        if (!send_all_exact(cfd, &resp, sizeof(resp))) return false;
        store->add_wire_tx(sizeof(resp));
        return true;
    }
    if (req.cmd == kDualCmdLookaheadReset) {
        if (req.payload_bytes != 0u) return false;
#if defined(__ELF__)
        if (qwen_glim_vault_drafter_reset) {
            qwen_glim_vault_drafter_reset(req.arg0);
        }
#endif
        DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, 0u, 0, 0, 0u, 0u };
        if (!send_all_exact(cfd, &resp, sizeof(resp))) return false;
        store->add_wire_tx(sizeof(resp));
        return true;
    }
    if (req.cmd == kDualCmdLookaheadDraft) {
        if (req.payload_bytes < sizeof(DualLookaheadReqPayloadHdr) ||
            req.payload_bytes > sizeof(DualLookaheadReqPayloadHdr) + 8u * kDualTapQ8Bytes) {
            return false;
        }
        DualLookaheadReqPayloadHdr lhdr{};
        if (!recv_all_exact(cfd, &lhdr, sizeof(lhdr))) return false;
        const std::size_t rem_q8 = req.payload_bytes - sizeof(lhdr);
        if (lhdr.n_commit > 8u || rem_q8 != std::size_t(lhdr.n_commit) * kDualTapQ8Bytes) {
            return false;
        }
        static thread_local std::vector<std::uint8_t> rx_q8(8u * kDualTapQ8Bytes);
        static thread_local std::vector<float>        f32_taps(8u * kDualTapFloats);
        if (rem_q8 > 0u && !recv_all_exact(cfd, rx_q8.data(), rem_q8)) {
            return false;
        }
        store->add_wire_rx(req.payload_bytes);
        if (lhdr.n_commit > 0u) {
            dequantize_taps_3x6656_q8_0(rx_q8.data(), lhdr.n_commit, f32_taps.data());
        }
        std::int32_t entries[48]{};
        std::uint32_t n_ent = 0u;
#if defined(__ELF__)
        if (qwen_glim_vault_drafter_lookahead) {
            n_ent = qwen_glim_vault_drafter_lookahead(
                lhdr.flags,
                lhdr.commit_pos_base,
                lhdr.n_commit,
                lhdr.commit_toks,
                f32_taps.data(),
                lhdr.cur_pos,
                lhdr.pending_tok,
                lhdr.cur_na,
                lhdr.cur_a,
                lhdr.cur_split_b,
                lhdr.cur_nb,
                lhdr.cur_b,
                entries);
        }
#endif
        const std::uint32_t pay_b = (n_ent > 0u) ? static_cast<std::uint32_t>(sizeof(entries)) : 0u;
        DualRpcRespHeader resp{
            kDualRespMagic, req.cmd, (n_ent > 0u) ? kDualStatusOk : kDualStatusMiss,
            req.seq_no, pay_b, static_cast<std::int32_t>(n_ent), 0, 0u, 0u
        };
        if (!send_all_exact(cfd, &resp, sizeof(resp))) return false;
        if (pay_b > 0u && !send_all_exact(cfd, entries, pay_b)) return false;
        store->add_wire_tx(sizeof(resp) + pay_b);
        return true;
    }
    return false;
}

inline void serve_vault_http_once(
    int cfd,
    int rpc_port,
    RemoteKvVaultStore * store,
    const std::chrono::steady_clock::time_point & t_boot) noexcept
{
    configure_vault_client_timeouts(cfd, 2000);
    char req_buf[2048]{};
    const ssize_t got = ::recv(cfd, req_buf, sizeof(req_buf) - 1u, 0);
    if (got > 0) {
        const DualKvVaultStatusPayload st = store->snapshot_status();
        std::uint64_t vd_st[4]{0ull, 0ull, 0ull, 0ull};
#if defined(__ELF__)
        if (qwen_glim_vault_drafter_stats) {
            qwen_glim_vault_drafter_stats(vd_st);
        }
#endif
        const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot).count();
        char body[1792];
        const int body_len = std::snprintf(
            body, sizeof(body),
            "{\"status\":\"ok\",\"state\":\"READY\",\"ready\":true,\"busy\":false,"
            "\"title_id\":\"PPSA99195\",\"model\":\"muse-glimmer-1.5-30b\",\"n_ctx\":131072,"
            "\"pipeline_role\":\"kv_vault\",\"rpc_port\":%d,\"uptime_s\":%.3f,"
            "\"kv_vault\":{\"max_bytes\":%llu,\"used_bytes\":%llu,\"available_flexible_bytes\":%llu,"
            "\"active_slots\":%u,\"max_slots\":%u,\"put_calls\":%llu,\"get_hits\":%llu,"
            "\"get_misses\":%llu,\"evictions\":%llu,\"bytes_rx\":%llu,\"bytes_tx\":%llu},"
            "\"vault_gpu_drafter\":{\"ready\":%s,\"lookahead_calls\":%llu,\"lookahead_entries\":%llu,\"lookahead_us\":%llu},"
            "\"extra\":{\"title_id\":\"PPSA99195\",\"n_ctx\":131072,\"pipeline_role\":\"kv_vault\","
            "\"profile\":\"profile_remote_kv_vault\"}}\n",
            rpc_port,
            up_s,
            static_cast<unsigned long long>(st.max_bytes),
            static_cast<unsigned long long>(st.used_bytes),
            static_cast<unsigned long long>(st.avail_flex_bytes),
            st.active_slots,
            st.max_slots,
            static_cast<unsigned long long>(st.put_calls),
            static_cast<unsigned long long>(st.get_hits),
            static_cast<unsigned long long>(st.get_misses),
            static_cast<unsigned long long>(st.evictions),
            static_cast<unsigned long long>(st.bytes_rx),
            static_cast<unsigned long long>(st.bytes_tx),
            vd_st[0] ? "true" : "false",
            static_cast<unsigned long long>(vd_st[1]),
            static_cast<unsigned long long>(vd_st[2]),
            static_cast<unsigned long long>(vd_st[3]));
        const int safe_blen = (body_len > 0 && body_len < static_cast<int>(sizeof(body))) ? body_len : 0;
        char hdr[384];
        const int hdr_len = std::snprintf(
            hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            "Content-Length: %d\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n",
            safe_blen);
        if (hdr_len > 0) {
            (void)send_all_exact(cfd, hdr, static_cast<std::size_t>(hdr_len));
            if (safe_blen > 0) {
                (void)send_all_exact(cfd, body, static_cast<std::size_t>(safe_blen));
            }
        }
    }
    ::close(cfd);
}

inline int run_remote_kv_vault_daemon(
    int http_port,
    int rpc_port,
    std::uint64_t max_bytes = (5632ull << 20),
    std::uint64_t min_free_flex_bytes = (1280ull << 20),
    std::uint64_t (*avail_flex_fn)() noexcept = nullptr,
    std::atomic<bool> * stop_flag = nullptr,
    int * out_bound_http_port = nullptr,
    int * out_bound_rpc_port = nullptr,
    std::atomic<bool> * ready_flag = nullptr) noexcept
{
    int bound_rpc = rpc_port;
    const int rfd = bind_listen_tcp_port(rpc_port, &bound_rpc);
    if (rfd < 0) return 1;
    if (out_bound_rpc_port) *out_bound_rpc_port = bound_rpc;

    int bound_http = http_port;
    int hfd = -1;
    if (http_port >= 0) {
        hfd = bind_listen_tcp_port(http_port, &bound_http);
        if (hfd < 0) {
            ::close(rfd);
            return 1;
        }
        if (out_bound_http_port) *out_bound_http_port = bound_http;
    }

    // Single-threaded event loop (0 pthread_create / 0 __emutls thread-exit hooks / 0 ps5_heap allocations!)
    RemoteKvVaultStore store(max_bytes, min_free_flex_bytes, avail_flex_fn);
    const auto t_boot = std::chrono::steady_clock::now();
    std::array<int, 8> rpc_clients{};
    rpc_clients.fill(-1);
    std::size_t next_evict_client = 0u;

    if (ready_flag) {
        ready_flag->store(true, std::memory_order_release);
    }

    while (!stop_flag || !stop_flag->load(std::memory_order_acquire)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(rfd, &rfds);
        int max_fd = rfd;
        if (hfd >= 0) {
            FD_SET(hfd, &rfds);
            if (hfd > max_fd) max_fd = hfd;
        }
        for (int cfd : rpc_clients) {
            if (cfd >= 0) {
                FD_SET(cfd, &rfds);
                if (cfd > max_fd) max_fd = cfd;
            }
        }
        struct timeval tv{};
        tv.tv_sec  = 0;
        tv.tv_usec = 200000; // 200 ms poll granularity for clean stop_flag shutdown
        const int nready = ::select(max_fd + 1, &rfds, nullptr, nullptr, &tv);
        if (nready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (nready == 0) continue;

        if (stop_flag && stop_flag->load(std::memory_order_acquire)) {
            break;
        }

        if (hfd >= 0 && FD_ISSET(hfd, &rfds)) {
            const int hcfd = ::accept(hfd, nullptr, nullptr);
            if (hcfd >= 0) {
                serve_vault_http_once(hcfd, bound_rpc, &store, t_boot);
            }
        }

        if (FD_ISSET(rfd, &rfds)) {
            const int cfd = ::accept(rfd, nullptr, nullptr);
            if (cfd >= 0) {
                configure_pipeline_socket(cfd);
                configure_vault_client_timeouts(cfd, 15000);
                bool placed = false;
                for (int & slot_fd : rpc_clients) {
                    if (slot_fd < 0) {
                        slot_fd = cfd;
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    const std::size_t victim = (next_evict_client++) % rpc_clients.size();
                    ::close(rpc_clients[victim]);
                    rpc_clients[victim] = cfd;
                }
            }
        }

        for (int & cfd : rpc_clients) {
            if (cfd >= 0 && FD_ISSET(cfd, &rfds)) {
                if (!serve_vault_rpc_one_request(cfd, &store)) {
                    ::close(cfd);
                    cfd = -1;
                }
            }
        }
    }

    for (int & cfd : rpc_clients) {
        if (cfd >= 0) {
            ::close(cfd);
            cfd = -1;
        }
    }
    ::close(rfd);
    if (hfd >= 0) {
        (void)::shutdown(hfd, SHUT_RDWR);
        ::close(hfd);
    }
    return 0;
}
#endif // !_WIN32

class RemoteKvVaultClient {
#if !defined(_WIN32)
    std::string        peer_host_;
    int                peer_port_ = 8089;
    mutable std::mutex mtx_;
    int                fd_        = -1;
    std::uint32_t      seq_no_    = 0u;
    bool               configured_ = false;
    DualKvVaultStatusPayload cached_status_{};
    bool               have_cached_status_ = false;

    void close_locked() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool ensure_connected_locked() noexcept {
        if (!configured_) return false;
        if (fd_ >= 0) return true;
        fd_ = connect_tcp_nodelay(peer_host_, peer_port_);
        if (fd_ >= 0) {
            configure_vault_client_timeouts(fd_, 15000);
            return true;
        }
        return false;
    }
#endif

public:
    std::atomic<std::uint64_t> put_calls{0};
    std::atomic<std::uint64_t> put_ok{0};
    std::atomic<std::uint64_t> get_hits{0};
    std::atomic<std::uint64_t> get_misses{0};
    std::atomic<std::uint64_t> bytes_tx{0};
    std::atomic<std::uint64_t> bytes_rx{0};

    RemoteKvVaultClient() = default;
    ~RemoteKvVaultClient() { shutdown(); }
    RemoteKvVaultClient(const RemoteKvVaultClient &) = delete;
    RemoteKvVaultClient & operator=(const RemoteKvVaultClient &) = delete;

    bool init(const std::string & host, int port) noexcept {
#if !defined(_WIN32)
        if (host.empty() || port <= 0 || port > 65535) return false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            close_locked();
            peer_host_  = host;
            peer_port_  = port;
            configured_ = true;
        }
        (void)ping_status();
        return true;
#else
        (void)host; (void)port;
        return false;
#endif
    }

    void shutdown() noexcept {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(mtx_);
        close_locked();
        configured_ = false;
#endif
    }

    bool is_configured() const noexcept {
#if !defined(_WIN32)
        return configured_;
#else
        return false;
#endif
    }

    bool ping_status(DualKvVaultStatusPayload * out = nullptr) noexcept {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked()) return false;
            DualRpcReqHeader req{};
            req.magic  = kDualReqMagic;
            req.cmd    = kDualCmdVaultPing;
            req.seq_no = ++seq_no_;
            DualRpcRespHeader resp{};
            DualKvVaultStatusPayload st{};
            if (send_all_exact(fd_, &req, sizeof(req)) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdVaultPing &&
                resp.seq_no == req.seq_no &&
                resp.status == kDualStatusOk &&
                resp.payload_bytes == sizeof(st) &&
                recv_all_exact(fd_, &st, sizeof(st))) {
                cached_status_      = st;
                have_cached_status_ = true;
                bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp) + sizeof(st), std::memory_order_relaxed);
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

    bool get_cached_status(DualKvVaultStatusPayload * out) const noexcept {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(mtx_);
        if (!have_cached_status_) return false;
        if (out) *out = cached_status_;
        return true;
#else
        (void)out;
        return false;
#endif
    }

    bool put_slot_segments(
        std::uint32_t slot_idx,
        const void * const * ptrs,
        const std::size_t * lens,
        std::size_t n_segs) noexcept
    {
#if !defined(_WIN32)
        if (slot_idx >= kDualKvVaultMaxSlots || !ptrs || !lens || n_segs == 0u || n_segs > 8u) return false;
        std::size_t total_len = 0u;
        for (std::size_t i = 0u; i < n_segs; ++i) {
            if (lens[i] > 0u && !ptrs[i]) return false;
            total_len += lens[i];
        }
        if (total_len == 0u || total_len > kDualKvVaultMaxBlobBytes) return false;

        put_calls.fetch_add(1u, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked()) return false;
            DualRpcReqHeader req{};
            req.magic         = kDualReqMagic;
            req.cmd           = kDualCmdVaultPut;
            req.seq_no        = ++seq_no_;
            req.payload_bytes = static_cast<std::uint32_t>(total_len);
            req.arg0          = static_cast<std::int32_t>(slot_idx);

            bool tx_ok = send_all_exact(fd_, &req, sizeof(req));
            for (std::size_t i = 0u; tx_ok && i < n_segs; ++i) {
                if (lens[i] > 0u) {
                    tx_ok = send_all_exact(fd_, ptrs[i], lens[i]);
                }
            }
            DualRpcRespHeader resp{};
            if (tx_ok &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdVaultPut &&
                resp.seq_no == req.seq_no) {
                bytes_tx.fetch_add(sizeof(req) + total_len, std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
                if (resp.status == kDualStatusOk) {
                    put_ok.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
                return false;
            }
            close_locked();
        }
        return false;
#else
        (void)slot_idx; (void)ptrs; (void)lens; (void)n_segs;
        return false;
#endif
    }

    // Fetch up to max_read_bytes (0 = full blob) of slot_idx into out_buf (or resized vector)
    bool get_slot_prefix(
        std::uint32_t slot_idx,
        std::size_t max_read_bytes,
        std::vector<std::uint8_t> & out_bytes,
        std::size_t * out_full_blob_bytes = nullptr) noexcept
    {
#if !defined(_WIN32)
        if (slot_idx >= kDualKvVaultMaxSlots) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked()) return false;
            DualRpcReqHeader req{};
            req.magic  = kDualReqMagic;
            req.cmd    = kDualCmdVaultGet;
            req.seq_no = ++seq_no_;
            req.arg0   = static_cast<std::int32_t>(slot_idx);
            req.arg2   = static_cast<std::uint32_t>(max_read_bytes);

            DualRpcRespHeader resp{};
            if (send_all_exact(fd_, &req, sizeof(req)) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdVaultGet &&
                resp.seq_no == req.seq_no) {
                bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
                if (resp.status != kDualStatusOk || resp.payload_bytes == 0u || resp.payload_bytes > kDualKvVaultMaxBlobBytes) {
                    if (max_read_bytes == 0u) get_misses.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                try {
                    out_bytes.resize(resp.payload_bytes);
                } catch (...) {
                    close_locked();
                    return false;
                }
                if (!recv_all_exact(fd_, out_bytes.data(), resp.payload_bytes)) {
                    close_locked();
                    return false;
                }
                bytes_rx.fetch_add(resp.payload_bytes, std::memory_order_relaxed);
                if (out_full_blob_bytes) {
                    *out_full_blob_bytes = (resp.res0 > 0) ? static_cast<std::size_t>(resp.res0) : resp.payload_bytes;
                }
                if (max_read_bytes == 0u) {
                    get_hits.fetch_add(1u, std::memory_order_relaxed);
                }
                return true;
            }
            close_locked();
        }
        return false;
#else
        (void)slot_idx; (void)max_read_bytes; (void)out_bytes; (void)out_full_blob_bytes;
        return false;
#endif
    }

    // Zero-copy streaming GET straight into pre-allocated destination segments!
    bool get_slot_segments(
        std::uint32_t slot_idx,
        void * const * dst_ptrs,
        const std::size_t * dst_lens,
        std::size_t n_segs,
        std::vector<std::uint8_t> * out_trailing = nullptr) noexcept
    {
#if !defined(_WIN32)
        if (slot_idx >= kDualKvVaultMaxSlots || !dst_ptrs || !dst_lens || n_segs == 0u) return false;
        std::size_t min_expected = 0u;
        for (std::size_t i = 0u; i < n_segs; ++i) {
            if (dst_lens[i] > 0u && !dst_ptrs[i]) return false;
            min_expected += dst_lens[i];
        }
        std::lock_guard<std::mutex> lk(mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_connected_locked()) return false;
            DualRpcReqHeader req{};
            req.magic  = kDualReqMagic;
            req.cmd    = kDualCmdVaultGet;
            req.seq_no = ++seq_no_;
            req.arg0   = static_cast<std::int32_t>(slot_idx);
            req.arg2   = 0u;

            DualRpcRespHeader resp{};
            if (send_all_exact(fd_, &req, sizeof(req)) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdVaultGet &&
                resp.seq_no == req.seq_no) {
                bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
                if (resp.status != kDualStatusOk) {
                    get_misses.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (resp.payload_bytes < min_expected || resp.payload_bytes > kDualKvVaultMaxBlobBytes) {
                    close_locked();
                    return false;
                }
                for (std::size_t i = 0u; i < n_segs; ++i) {
                    if (dst_lens[i] > 0u && !recv_all_exact(fd_, dst_ptrs[i], dst_lens[i])) {
                        close_locked();
                        return false;
                    }
                }
                const std::size_t rem = resp.payload_bytes - min_expected;
                if (rem > 0u) {
                    if (out_trailing && rem <= (64ull << 20)) {
                        try {
                            out_trailing->resize(rem);
                        } catch (...) {
                            close_locked();
                            return false;
                        }
                        if (!recv_all_exact(fd_, out_trailing->data(), rem)) {
                            close_locked();
                            return false;
                        }
                    } else {
                        std::uint8_t drain[16384];
                        std::size_t drem = rem;
                        while (drem > 0u) {
                            const std::size_t take = std::min<std::size_t>(drem, sizeof(drain));
                            if (!recv_all_exact(fd_, drain, take)) {
                                close_locked();
                                return false;
                            }
                            drem -= take;
                        }
                    }
                }
                bytes_rx.fetch_add(resp.payload_bytes, std::memory_order_relaxed);
                get_hits.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            close_locked();
        }
        return false;
#else
        (void)slot_idx; (void)dst_ptrs; (void)dst_lens; (void)n_segs; (void)out_trailing;
        return false;
#endif
    }

    bool delete_slot(std::int32_t slot_idx = -1) noexcept {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(mtx_);
        if (!ensure_connected_locked()) return false;
        DualRpcReqHeader req{};
        req.magic  = kDualReqMagic;
        req.cmd    = kDualCmdVaultDelete;
        req.seq_no = ++seq_no_;
        req.arg0   = slot_idx;
        DualRpcRespHeader resp{};
        if (send_all_exact(fd_, &req, sizeof(req)) &&
            recv_all_exact(fd_, &resp, sizeof(resp)) &&
            resp.magic == kDualRespMagic &&
            resp.cmd == kDualCmdVaultDelete &&
            resp.seq_no == req.seq_no &&
            resp.status == kDualStatusOk) {
            return true;
        }
        close_locked();
        return false;
#else
        (void)slot_idx;
        return false;
#endif
    }
};

// Dedicated Non-Blocking Background Lookahead RPC Coordinator (.70 -> .74:8089):
// Runs `.74`'s Full-202,048-Vocab Eagle1L GPU Lookahead CONCURRENTLY during `.70`'s ~50 ms 52-layer verification pass!
class AsyncLookaheadClient {
#if !defined(_WIN32)
    std::string             peer_host_;
    int                     peer_port_ = 8089;
    std::mutex              mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread             worker_;
    int                     fd_        = -1;
    std::uint32_t           seq_no_    = 0u;
    bool                    running_   = false;
    bool                    stop_      = false;
    bool                    remote_gpu_unavailable_ = false;

    std::uint64_t              queued_job_id_ = 0ull;
    std::uint64_t              done_job_id_   = 0ull;
    DualLookaheadReqPayloadHdr pending_hdr_{};
    std::vector<float>         pending_h1_;
    std::vector<float>         pending_h25_;
    std::vector<float>         pending_h51_;

    std::uint32_t              ready_n_entries_ = 0u;
    std::array<std::int32_t, 48> ready_entries_{};

    void close_fd() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool ensure_fd() noexcept {
        if (fd_ >= 0) return true;
        if (peer_host_.empty() || peer_port_ <= 0) return false;
        fd_ = connect_tcp_nodelay(peer_host_, peer_port_);
        if (fd_ >= 0) {
            configure_vault_client_timeouts(fd_, 400);
            return true;
        }
        return false;
    }

    void worker_loop() noexcept {
        DualLookaheadReqPayloadHdr loc_hdr{};
        std::vector<float>         loc_h1(8u * kDualEmbdDim);
        std::vector<float>         loc_h25(8u * kDualEmbdDim);
        std::vector<float>         loc_h51(8u * kDualEmbdDim);
        std::vector<std::uint8_t>  loc_q8(8u * kDualTapQ8Bytes);
        for (;;) {
            std::uint64_t jid = 0ull;
            std::size_t   q8_len = 0u;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || (queued_job_id_ > done_job_id_); });
                if (stop_) break;
                jid = queued_job_id_;
                loc_hdr = pending_hdr_;
                const std::size_t f_bytes = std::size_t(loc_hdr.n_commit) * kDualEmbdDim * sizeof(float);
                if (f_bytes > 0u && pending_h1_.size() * sizeof(float) >= f_bytes) {
                    std::memcpy(loc_h1.data(),  pending_h1_.data(),  f_bytes);
                    std::memcpy(loc_h25.data(), pending_h25_.data(), f_bytes);
                    std::memcpy(loc_h51.data(), pending_h51_.data(), f_bytes);
                }
            }
            if (loc_hdr.n_commit > 0u) {
                quantize_taps_3x6656_q8_0(loc_h1.data(), loc_h25.data(), loc_h51.data(), 0u, loc_hdr.n_commit, loc_q8.data());
                q8_len = std::size_t(loc_hdr.n_commit) * kDualTapQ8Bytes;
            }

            std::uint32_t got_entries = 0u;
            std::array<std::int32_t, 48> loc_ent{};
            if (!remote_gpu_unavailable_ && ensure_fd()) {
                DualRpcReqHeader req{};
                req.magic         = kDualReqMagic;
                req.cmd           = kDualCmdLookaheadDraft;
                req.seq_no        = ++seq_no_;
                req.payload_bytes = static_cast<std::uint32_t>(sizeof(loc_hdr) + q8_len);

                bool ok = send_all_exact(fd_, &req, sizeof(req)) &&
                          send_all_exact(fd_, &loc_hdr, sizeof(loc_hdr)) &&
                          (q8_len == 0u || send_all_exact(fd_, loc_q8.data(), q8_len));
                DualRpcRespHeader resp{};
                if (ok &&
                    recv_all_exact(fd_, &resp, sizeof(resp)) &&
                    resp.magic == kDualRespMagic &&
                    resp.cmd == kDualCmdLookaheadDraft &&
                    resp.seq_no == req.seq_no) {
                    if (resp.status == kDualStatusOk && resp.payload_bytes == sizeof(loc_ent) &&
                        resp.res0 > 0 && resp.res0 <= 4) {
                        if (recv_all_exact(fd_, loc_ent.data(), sizeof(loc_ent))) {
                            got_entries = static_cast<std::uint32_t>(resp.res0);
                        } else {
                            close_fd();
                        }
                    } else if (resp.payload_bytes > 0u) {
                        close_fd();
                    }
                } else {
                    close_fd();
                }
            }

            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (jid >= done_job_id_) {
                    done_job_id_ = jid;
                    ready_n_entries_ = got_entries;
                    ready_entries_   = loc_ent;
                }
            }
            cv_done_.notify_all();
        }
        close_fd();
    }
#endif

public:
    std::atomic<std::uint64_t> sent_jobs{0};
    std::atomic<std::uint64_t> ready_hits{0};
    std::atomic<std::uint64_t> table_matches{0};
    std::atomic<std::uint64_t> drafted_tokens{0};

    AsyncLookaheadClient() = default;
    ~AsyncLookaheadClient() { shutdown(); }
    AsyncLookaheadClient(const AsyncLookaheadClient &) = delete;
    AsyncLookaheadClient & operator=(const AsyncLookaheadClient &) = delete;

    bool init(const std::string & host, int port) noexcept {
#if !defined(_WIN32)
        shutdown();
        if (host.empty() || port <= 0 || port > 65535) return false;
        // Probe /api/status or ping once lazily in worker; start background overlap thread immediately
        {
            std::lock_guard<std::mutex> lk(mtx_);
            peer_host_ = host;
            peer_port_ = port;
            pending_h1_.resize(8u * kDualEmbdDim);
            pending_h25_.resize(8u * kDualEmbdDim);
            pending_h51_.resize(8u * kDualEmbdDim);
            stop_ = false;
            running_ = true;
            remote_gpu_unavailable_ = false;
            queued_job_id_ = 0ull;
            done_job_id_   = 0ull;
            ready_n_entries_ = 0u;
        }
        try {
            worker_ = std::thread(&AsyncLookaheadClient::worker_loop, this);
            return true;
        } catch (...) {
            running_ = false;
            return false;
        }
#else
        (void)host; (void)port;
        return false;
#endif
    }

    void shutdown() noexcept {
#if !defined(_WIN32)
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!running_) return;
            stop_ = true;
        }
        cv_work_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mtx_);
        close_fd();
        running_ = false;
#endif
    }

    bool is_running() const noexcept {
#if !defined(_WIN32)
        return running_ && !remote_gpu_unavailable_;
#else
        return false;
#endif
    }

    std::uint64_t kickoff_async(
        std::uint32_t flags,
        std::int32_t  commit_pos_base,
        std::uint32_t n_commit,
        const std::int32_t * commit_toks,
        const float * h1_f32,
        const float * h25_f32,
        const float * h51_f32,
        std::int32_t  cur_pos,
        std::int32_t  pending_tok,
        std::uint32_t cur_na,
        const std::int32_t * cur_a,
        std::uint32_t cur_split_b,
        std::uint32_t cur_nb,
        const std::int32_t * cur_b) noexcept
    {
#if !defined(_WIN32)
        if (!running_ || remote_gpu_unavailable_ || n_commit == 0u || n_commit > 8u ||
            !commit_toks || !h1_f32 || !h25_f32 || !h51_f32) {
            return 0ull;
        }
        DualLookaheadReqPayloadHdr hdr{};
        hdr.flags           = flags;
        hdr.commit_pos_base = commit_pos_base;
        hdr.n_commit        = n_commit;
        for (std::uint32_t i = 0u; i < n_commit; ++i) hdr.commit_toks[i] = commit_toks[i];
        hdr.cur_pos         = cur_pos;
        hdr.pending_tok     = pending_tok;
        hdr.cur_na          = std::min<std::uint32_t>(cur_na, 7u);
        if (cur_a) {
            for (std::uint32_t i = 0u; i < hdr.cur_na; ++i) hdr.cur_a[i] = cur_a[i];
        }
        hdr.cur_split_b     = cur_split_b;
        hdr.cur_nb          = std::min<std::uint32_t>(cur_nb, 4u);
        if (cur_b) {
            for (std::uint32_t i = 0u; i < hdr.cur_nb; ++i) hdr.cur_b[i] = cur_b[i];
        }

        std::uint64_t jid = 0ull;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            const std::size_t f_cnt = std::size_t(n_commit) * kDualEmbdDim;
            if (pending_h1_.size() < f_cnt) return 0ull;
            std::memcpy(pending_h1_.data(),  h1_f32,  f_cnt * sizeof(float));
            std::memcpy(pending_h25_.data(), h25_f32, f_cnt * sizeof(float));
            std::memcpy(pending_h51_.data(), h51_f32, f_cnt * sizeof(float));
            pending_hdr_ = hdr;
            jid = ++queued_job_id_;
        }
        sent_jobs.fetch_add(1u, std::memory_order_relaxed);
        cv_work_.notify_one();
        return jid;
#else
        (void)flags; (void)commit_pos_base; (void)n_commit; (void)commit_toks;
        (void)h1_f32; (void)h25_f32; (void)h51_f32; (void)cur_pos; (void)pending_tok;
        (void)cur_na; (void)cur_a; (void)cur_split_b; (void)cur_nb; (void)cur_b;
        return 0ull;
#endif
    }

    bool try_consume_tree18(
        std::uint64_t expected_job_id,
        std::uint32_t actual_path,
        std::uint32_t actual_acc,
        std::int32_t  actual_next_pending,
        std::int32_t * out_tree18,
        std::uint32_t max_wait_us = 1500u,
        std::uint32_t min_tier = 1u,
        bool          count_ready_hit = true) noexcept
    {
#if !defined(_WIN32)
        if (!running_ || expected_job_id == 0ull || !out_tree18) return false;
        std::unique_lock<std::mutex> lk(mtx_);
        if (done_job_id_ < expected_job_id && max_wait_us > 0u) {
            cv_done_.wait_for(lk, std::chrono::microseconds(max_wait_us), [&]() {
                return stop_ || done_job_id_ >= expected_job_id;
            });
        }
        if (done_job_id_ != expected_job_id || ready_n_entries_ == 0u) {
            return false;
        }
        if (count_ready_hit) {
            ready_hits.fetch_add(1u, std::memory_order_relaxed);
        }
        for (std::uint32_t e = 0u; e < ready_n_entries_ && e < 4u; ++e) {
            const std::int32_t * ent = ready_entries_.data() + e * 12u;
            const std::uint32_t ent_tier = (ent[7] <= 0) ? 2u : static_cast<std::uint32_t>(ent[7]);
            if (static_cast<std::uint32_t>(ent[0]) == actual_path &&
                static_cast<std::uint32_t>(ent[1]) == actual_acc &&
                ent[2] == actual_next_pending &&
                ent[3] >= 1 && ent[3] <= 7 &&
                ent_tier >= min_tier) {
                std::memset(out_tree18, 0, 18u * sizeof(std::int32_t));
                const std::uint32_t na = static_cast<std::uint32_t>(ent[3]);
                out_tree18[0] = static_cast<std::int32_t>(na);
                for (std::uint32_t i = 0u; i < na && i < 3u; ++i) {
                    out_tree18[1u + i] = ent[4u + i];
                }
                const std::uint32_t nb = (ent[9] >= 1 && ent[9] <= 2) ? static_cast<std::uint32_t>(ent[9]) : 0u;
                if (nb > 0u && static_cast<std::uint32_t>(ent[8]) < na) {
                    out_tree18[8] = ent[8];
                    out_tree18[9] = static_cast<std::int32_t>(nb);
                    for (std::uint32_t i = 0u; i < nb; ++i) {
                        out_tree18[10u + i] = ent[10u + i];
                    }
                }
                table_matches.fetch_add(1u, std::memory_order_relaxed);
                drafted_tokens.fetch_add(na + nb, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
#else
        (void)expected_job_id; (void)actual_path; (void)actual_acc;
        (void)actual_next_pending; (void)out_tree18; (void)max_wait_us;
        (void)min_tier; (void)count_ready_hit;
        return false;
#endif
    }
};

} // namespace glimmer15_dual

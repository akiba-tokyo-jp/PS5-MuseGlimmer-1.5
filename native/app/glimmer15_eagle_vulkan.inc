// SPDX-License-Identifier: MIT
// Direct-Vulkan Single-Submit 1-Layer GPU-Resident EAGLE-DFlash Draft Head (GlimmerEagle1L)
// for PS5-MuseGlimmer-1.5 (Title PPSA99195, :8088, 64K context).
// Included inside qwen_vk_fused_hooks.inc under #if defined(GLIMMER15_NATIVE_TITLE).

#include <fcntl.h>
#include <unistd.h>

extern "C" bool glimmer15_read_tok_embd_rows_f32(
    const ggml_tensor * src0, const int32_t * ids, uint32_t n_ids, float * dst_f32) noexcept;

namespace {

#include "glimmer15_eagle_shortlist_table.inc"

#pragma pack(push, 1)
struct GlimmerEagle1LBundleHeader {
    char     magic[8];           // "MGEAG1L1"
    uint32_t version;            // 1
    uint32_t d_model;            // 6656
    uint32_t d_ff;               // 10240
    uint32_t n_q;                // 32
    uint32_t n_kv;               // 2
    uint32_t head_dim;           // 128
    uint32_t tap_rank;           // 1024
    uint32_t swa_window;         // 1024
    uint64_t payload_bytes;
    uint32_t n_tensors;          // 22
    uint32_t flags;              // 1 = SOA4
    uint8_t  payload_sha256[32];
    uint8_t  reserved0[8];
};
static_assert(sizeof(GlimmerEagle1LBundleHeader) == 96, "GlimmerEagle1LBundleHeader size");

struct GlimmerEagle1LTensorDesc {
    uint32_t slot_id;
    uint32_t ggml_type_id;
    uint32_t ncols;
    uint32_t nrows;
    uint64_t offset;
    uint64_t nbytes;
    char     name[32];
};
static_assert(sizeof(GlimmerEagle1LTensorDesc) == 64, "GlimmerEagle1LTensorDesc size");
#pragma pack(pop)

enum GlimmerEagle1LSlot : uint32_t {
    kEagleSlotTap1Norm     = 0,
    kEagleSlotTap25Norm    = 1,
    kEagleSlotGNorm        = 2,
    kEagleSlotAttnNorm     = 3,
    kEagleSlotAttnQNorm    = 4,
    kEagleSlotAttnKNorm    = 5,
    kEagleSlotPostAttnNorm = 6,
    kEagleSlotFfnNorm      = 7,
    kEagleSlotPostFfwNorm  = 8,
    kEagleSlotOutputNorm   = 9,
    kEagleSlotFcTapV       = 10,
    kEagleSlotFcTapU       = 11,
    kEagleSlotFcG          = 12,
    kEagleSlotFcE          = 13,
    kEagleSlotAttnQ        = 14,
    kEagleSlotAttnK        = 15,
    kEagleSlotAttnV        = 16,
    kEagleSlotAttnGate     = 17,
    kEagleSlotAttnOutput   = 18,
    kEagleSlotFfnGate      = 19,
    kEagleSlotFfnUp        = 20,
    kEagleSlotFfnDown      = 21,
    kEagleSlotCount        = 22
};

// 256-byte (64-float) aligned offsets inside work_buf (4.00 MiB = 1,048,576 floats):
static constexpr uint32_t kEagleWorkPosF32      = 0u;       // [256]     1 KiB (int32_t pos[5])
static constexpr uint32_t kEagleWorkArgmaxF32   = 256u;     // [4096]   16 KiB (2 x 1088 u32 Q4AM packets)
static constexpr uint32_t kEagleWorkEmbdRawF32  = 4352u;    // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkTapCatF32   = 37632u;   // [66560]   5 x 13312
static constexpr uint32_t kEagleWorkTapVF32     = 104192u;  // [5120]    5 x 1024
static constexpr uint32_t kEagleWorkTapSiluF32  = 109312u;  // [5120]    5 x 1024
static constexpr uint32_t kEagleWorkTapDeltaF32 = 114432u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkGNormedF32  = 147712u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkENormedF32  = 180992u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkFcGF32      = 214272u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkFcEF32      = 247552u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkInpLF32     = 280832u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkCurF32      = 314112u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkQkvgF32     = 347392u;  // [43520]   5 x 8704
static constexpr uint32_t kEagleWorkQknrF32     = 390912u;  // [21760]   5 x 4352
static constexpr uint32_t kEagleWorkAttnOutF32  = 412672u;  // [20480]   5 x 4096
static constexpr uint32_t kEagleWorkWogF32      = 433152u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkPnpaF32     = 466432u;  // [66560]   2 x 5 x 6656
static constexpr uint32_t kEagleWorkFguF32      = 532992u;  // [51200]   5 x 10240
static constexpr uint32_t kEagleWorkFfnDownF32  = 584192u;  // [33280]   5 x 6656
static constexpr uint32_t kEagleWorkPnpfF32      = 617472u;  // [66560]   2 x 5 x 6656
static constexpr uint32_t kEagleWorkShortlistF32 = 684032u;  // [6144]    12,288 uint16_t row4_group IDs (24 KiB)
static constexpr uint32_t kEagleWorkSavedGF32    = 690176u;  // [33280]   5 x 6656 saved branch g states
static constexpr uint32_t kEagleVaultTop16S1F32  = 723456u;  // [8192]    4 x 64 x 16 x 2
static constexpr uint32_t kEagleVaultTop16OutF32 = 731648u;  // [256]     4 x 16 x 2
static constexpr uint32_t kEagleVaultLogitsF32   = 731904u;  // [808192]  4 x 202048
static constexpr uint32_t kEagleShortlistMaxGrps = 12288u;

static constexpr size_t kEagleTapBufBytes       = 401408ull;  // >= 3 * 5 * 6656 * 4 (399,360 B)
static constexpr size_t kEagleKvBufBytes        = 1056768ull; // 264,192 u32 (K_ring + V_ring + draft0 + 1024 slot tags)
static constexpr size_t kEagleWorkBufBytes      = 4194304ull; // 4.00 MiB (Standalone 64K)
static constexpr size_t kEagleVaultWorkBufBytes = 8388608ull; // 8.00 MiB (Vault Full 202,048-Vocab Lookahead)

struct GlimmerEagle1LVkState {
    std::mutex mtx;
    bool loaded = false;
    bool vault_full_vocab_mode = false;
    ggml_backend_t vk_be = nullptr;
    ggml_backend_vk_context * vk_ctx = nullptr;
    const ggml_tensor * target_output = nullptr;
    const ggml_tensor * target_tok_embd = nullptr;
    uint32_t n_vocab = 202048u;

    vk_buffer vault_out_w_buf;
    std::array<vk_buffer, 6> vault_embd_bufs;
    bool      vault_bigapp_embd_ram = false;
    int       vault_embd_fd = -1;
    uint64_t  vault_embd_offset = 0ull;
    std::vector<int32_t> vault_embd_cache_ids;
    std::vector<float>   vault_embd_cache_f32;
    std::atomic<uint64_t> vault_lookahead_calls{0};
    std::atomic<uint64_t> vault_lookahead_entries{0};
    std::atomic<uint64_t> vault_lookahead_us{0};

    vk_buffer weights_buf;
    vk_buffer tap_buf;
    vk_buffer kv_buf;
    vk_buffer work_buf;
    vk_command_pool cmd_pool;
    vk_context subctx;
    uint64_t total_direct_bytes = 0;

    std::array<GlimmerEagle1LTensorDesc, kEagleSlotCount> slots{};

    // GPU tap capture state updated inside qwen_glim_pnpf_{1, 25, 51}
    uint32_t tap_mask = 0u;
    std::array<uint32_t, 3> tap_cols{0u, 0u, 0u};
    std::atomic<uint64_t> tap_epoch{0ull};

    // Generation-tagged SWA-1024 KV window [kv_min_pos .. kv_max_pos] (survives Suffix Automaton & cooldown gaps!)
    uint32_t req_gen = 1u;
    int32_t kv_min_pos = 1;
    int32_t kv_max_pos = 0;

    // Static 8,192-group + dynamic session row4_group shortlist
    std::array<uint64_t, 790> sl_base_bits{};
    std::array<uint64_t, 790> sl_live_bits{};
    uint32_t sl_active_groups = kGlimmerEagleStaticShortlistGroups;

    // Telemetry
    std::atomic<uint64_t> step0_calls{0};
    std::atomic<uint64_t> step1_calls{0};
    std::atomic<uint64_t> step2_calls{0};
    std::atomic<uint64_t> total_us{0};
};

static GlimmerEagle1LVkState g_glim_eagle;
static std::atomic<uint64_t> g_qwen_glim_c3_dispatches{0};

static inline void qwen_glim_eagle_observe_tokens_unlocked(const int32_t * ids, uint32_t n_ids) noexcept {
    if (!g_glim_eagle.loaded || !g_glim_eagle.work_buf || !g_glim_eagle.work_buf->ptr || !ids) {
        return;
    }
    uint16_t * grp_u16 = reinterpret_cast<uint16_t *>(
        static_cast<float *>(g_glim_eagle.work_buf->ptr) + kEagleWorkShortlistF32);
    const uint32_t n_vocab = g_glim_eagle.n_vocab;
    for (uint32_t i = 0u; i < n_ids; ++i) {
        const int32_t tid = ids[i];
        if (tid < 0 || uint32_t(tid) >= n_vocab) continue;
        const uint32_t g = uint32_t(tid) >> 2u;
        const uint64_t bit = 1ull << (g & 63u);
        uint64_t & word = g_glim_eagle.sl_live_bits[g >> 6u];
        if ((word & bit) == 0ull && g_glim_eagle.sl_active_groups < kEagleShortlistMaxGrps) {
            word |= bit;
            grp_u16[g_glim_eagle.sl_active_groups++] = static_cast<uint16_t>(g);
        }
    }
}

static inline void qwen_glim_maybe_capture_eagle_tap(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const char * node_name,
    const vk_subbuffer & b_dst,
    uint32_t d_mis,
    uint32_t n_cols) noexcept
{
    if (!g_glim_eagle.loaded || g_glim_eagle.vault_full_vocab_mode ||
        ctx != g_glim_eagle.vk_ctx || !g_glim_eagle.tap_buf ||
        !node_name || !b_dst.buffer || !subctx || !subctx->s || !subctx->s->buffer || n_cols == 0u) {
        return;
    }
    // Match exact "qwen_glim_pnpf_1", "qwen_glim_pnpf_25", "qwen_glim_pnpf_51"
    if (node_name[13] != 'f' || node_name[14] != '_') {
        return;
    }
    int tap_slot = -1;
    if (node_name[15] == '1' && node_name[16] == '\0') {
        tap_slot = 0;
    } else if (node_name[15] == '2' && node_name[16] == '5' && node_name[17] == '\0') {
        tap_slot = 1;
    } else if (node_name[15] == '5' && node_name[16] == '1' && node_name[17] == '\0') {
        tap_slot = 2;
    } else {
        return;
    }

    // On decode/verify passes (n_cols <= 5), all 3 taps have identical n_cols (0 cropping).
    // On prefill passes, Layer 51 is cropped to the final output token (1 col), so capture
    // only the final column (src_col = n_cols - 1 -> dst_col = 0) across all 3 taps!
    const bool is_decode_batch = (qwen_app_route_is_decode() && n_cols <= 5u);
    const uint32_t take = is_decode_batch ? n_cols : 1u;
    constexpr size_t kColBytes = 6656ull * sizeof(float);
    const size_t src_off = b_dst.offset + size_t(d_mis) + size_t(n_cols - take) * kColBytes;
    const size_t dst_off = size_t(tap_slot) * 5ull * kColBytes;
    const size_t copy_sz = size_t(take) * kColBytes;
    if (src_off + copy_sz > b_dst.buffer->size || dst_off + copy_sz > g_glim_eagle.tap_buf->size) {
        return;
    }

    vk::CommandBuffer & cmd = subctx->s->buffer->buf;
    vk::BufferMemoryBarrier b_pre(
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eTransferRead,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        b_dst.buffer->buffer,
        src_off,
        copy_sz);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eTransfer,
        {}, {}, { b_pre }, {});

    vk::BufferCopy bc(src_off, dst_off, copy_sz);
    cmd.copyBuffer(b_dst.buffer->buffer, g_glim_eagle.tap_buf->buffer, { bc });

    vk::BufferMemoryBarrier b_post(
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        g_glim_eagle.tap_buf->buffer,
        dst_off,
        copy_sz);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eComputeShader,
        {}, {}, { b_post }, {});

    if (tap_slot == 0) {
        g_glim_eagle.tap_mask = 1u;
    } else {
        g_glim_eagle.tap_mask |= (1u << uint32_t(tap_slot));
    }
    g_glim_eagle.tap_cols[size_t(tap_slot)] = take;
    if (tap_slot == 2 && g_glim_eagle.tap_mask == 7u &&
        g_glim_eagle.tap_cols[0] == take && g_glim_eagle.tap_cols[1] == take) {
        g_glim_eagle.tap_epoch.fetch_add(1ull, std::memory_order_release);
    }
}

static bool qwen_glim_vault_read_tok_embd_rows_f32(
    GlimmerEagle1LVkState & eg,
    const int32_t * ids,
    uint32_t n_ids,
    float * dst_f32) noexcept
{
    if (!ids || !dst_f32) return false;
    constexpr size_t kRowQ8Bytes = 208ull * 34ull; // 7,072 B
    constexpr uint32_t kRowsPerBuf = 34000u;
    auto dequant_q8_row = [](const uint8_t * raw_q8, float * out_row) noexcept {
        for (uint32_t b = 0u; b < 208u; ++b) {
            const uint8_t * blk = raw_q8 + size_t(b) * 34ull;
            uint16_t d_f16 = 0u;
            std::memcpy(&d_f16, blk, sizeof(d_f16));
#if defined(__F16C__) && defined(__AVX2__)
            const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(d_f16))));
#else
            const uint32_t sgn = uint32_t(d_f16 & 0x8000u) << 16u;
            const uint32_t exp = (d_f16 >> 10u) & 0x1Fu;
            const uint32_t mnt = d_f16 & 0x03FFu;
            uint32_t u = (exp == 0u) ? sgn : ((exp == 31u) ? (sgn | 0x7F800000u | (mnt << 13u))
                                                           : (sgn | ((exp + 112u) << 23u) | (mnt << 13u)));
            float d = 0.0f;
            std::memcpy(&d, &u, sizeof(d));
#endif
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2u);
            float * out32 = out_row + size_t(b) * 32ull;
            for (uint32_t k = 0u; k < 32u; ++k) {
                out32[k] = d * float(qs[k]);
            }
        }
    };

    if (eg.vault_bigapp_embd_ram) {
        for (uint32_t i = 0u; i < n_ids; ++i) {
            const int32_t tid = ids[i];
            if (tid < 0 || uint32_t(tid) >= eg.n_vocab) return false;
            const uint32_t bidx = uint32_t(tid) / kRowsPerBuf;
            const uint32_t lrow = uint32_t(tid) % kRowsPerBuf;
            if (bidx >= eg.vault_embd_bufs.size() || !eg.vault_embd_bufs[bidx] || !eg.vault_embd_bufs[bidx]->ptr) {
                return false;
            }
            const uint8_t * row_q8 =
                static_cast<const uint8_t *>(eg.vault_embd_bufs[bidx]->ptr) + size_t(lrow) * kRowQ8Bytes;
            dequant_q8_row(row_q8, dst_f32 + size_t(i) * 6656ull);
        }
        return true;
    }

    constexpr uint32_t kVaultEmbdCacheRows = 8192u;
    if (eg.vault_embd_fd < 0 || eg.vault_embd_cache_ids.size() != kVaultEmbdCacheRows ||
        eg.vault_embd_cache_f32.size() < size_t(kVaultEmbdCacheRows) * 6656ull) {
        return false;
    }
    alignas(32) uint8_t raw_q8[kRowQ8Bytes];
    for (uint32_t i = 0u; i < n_ids; ++i) {
        const int32_t tid = ids[i];
        if (tid < 0 || uint32_t(tid) >= eg.n_vocab) return false;
        const uint32_t slot = (uint32_t(tid) * 2654435761u) >> 19u;
        float * c_row = eg.vault_embd_cache_f32.data() + size_t(slot) * 6656ull;
        if (eg.vault_embd_cache_ids[slot] != tid) {
            const off_t foff = static_cast<off_t>(eg.vault_embd_offset + uint64_t(tid) * kRowQ8Bytes);
            if (::pread(eg.vault_embd_fd, raw_q8, kRowQ8Bytes, foff) != ssize_t(kRowQ8Bytes)) {
                return false;
            }
            dequant_q8_row(raw_q8, c_row);
            eg.vault_embd_cache_ids[slot] = tid;
        }
        std::memcpy(dst_f32 + size_t(i) * 6656ull, c_row, 6656ull * sizeof(float));
    }
    return true;
}

static bool qwen_glim_decode_q4am_top2(
    const uint32_t * pkt_base,
    uint32_t n_vocab,
    int32_t * out_top1,
    int32_t * out_top2,
    float * out_margin,
    float * out_top2_margin = nullptr) noexcept
{
    if (!pkt_base || pkt_base[0] != 0x5134414Du || pkt_base[1] != 0x34514D41u ||
        pkt_base[2] != n_vocab || pkt_base[3] != 0xA55AA55Au) {
        return false;
    }
    float best1 = -1.0e30f;
    float best2 = -1.0e30f;
    float best3 = -1.0e30f;
    int32_t id1 = -1;
    int32_t id2 = -1;
    uint32_t bad_acc = 0u;

    auto push_cand = [&](float val, int32_t cid) noexcept {
        if (!std::isfinite(val) || cid < 0 || uint32_t(cid) >= n_vocab) return;
        if (cid == id1) {
            if (val > best1) best1 = val;
            return;
        }
        if (cid == id2) {
            if (val > best1 || (val == best1 && cid < id1)) {
                best2 = best1;
                id2   = id1;
                best1 = val;
                id1   = cid;
            } else if (val > best2) {
                best2 = val;
            }
            return;
        }
        if (id1 < 0 || val > best1 || (val == best1 && cid < id1)) {
            best3 = best2;
            best2 = best1;
            id2   = id1;
            best1 = val;
            id1   = cid;
        } else if (id2 < 0 || val > best2 || (val == best2 && cid < id2)) {
            best3 = best2;
            best2 = val;
            id2   = cid;
        } else if (val > best3) {
            best3 = val;
        }
    };

    for (uint32_t wg = 0u; wg < 256u; ++wg) {
        const uint32_t * p = pkt_base + 4u + wg * 4u;
        bad_acc |= (p[3] & 0x80000000u);
        const int32_t j1 = static_cast<int32_t>(p[2]);
        const int32_t j2 = static_cast<int32_t>(p[3] & 0x7FFFFFFFu);
        float v1 = 0.0f;
        float v2 = 0.0f;
        std::memcpy(&v1, &p[0], sizeof(float));
        std::memcpy(&v2, &p[1], sizeof(float));
        push_cand(v1, j1);
        push_cand(v2, j2);
    }
    if (bad_acc != 0u || id1 < 0 || !std::isfinite(best1)) {
        return false;
    }

    if (out_top1) *out_top1 = id1;
    if (out_top2) *out_top2 = id2;
    if (out_margin) *out_margin = std::isfinite(best2) ? std::max(0.0f, best1 - best2) : 0.0f;
    if (out_top2_margin) {
        *out_top2_margin = (id2 >= 0 && std::isfinite(best2) && std::isfinite(best3))
            ? std::max(0.0f, best2 - best3)
            : 0.0f;
    }
    return true;
}

static bool qwen_glim_eagle_submit_step(
    bool is_step0,
    uint32_t M,
    uint32_t n_q,
    uint32_t col_map,
    const int32_t * pos_vals,
    const int32_t * tok_ids,
    int32_t min_kv_pos,
    int32_t max_kv_pos,
    uint32_t swa_flags,
    int32_t * out_top1,
    int32_t * out_top2,
    float * out_margin,
    float * out_top2_margin = nullptr,
    bool write_ring_kv = false,
    uint32_t custom_g_src_off = 0u,
    float * out_prob1 = nullptr,
    float * out_prob2 = nullptr,
    bool compute_logits = true,
    bool prefer_shortlist_lmh = false) noexcept
{
    auto & eg = g_glim_eagle;
    const bool has_out = eg.vault_full_vocab_mode ? bool(eg.vault_out_w_buf) : (eg.target_output != nullptr);
    const bool has_emb = (eg.target_tok_embd != nullptr) ||
                         (eg.vault_full_vocab_mode && (eg.vault_bigapp_embd_ram || eg.vault_embd_fd >= 0));
    if (!eg.loaded || !eg.vk_ctx || !eg.vk_ctx->device || !has_out || !has_emb ||
        M == 0u || M > 5u || n_q == 0u || n_q > 4u || (is_step0 && n_q != 1u) || (!is_step0 && n_q != M)) {
        return false;
    }

    float * work_f32 = static_cast<float *>(eg.work_buf->ptr);
    if (!work_f32) return false;

    // 1. Decode 1..5 token embeddings on CPU via ImmutableRowCache / Vault RowCache directly into coherent UMA work_buf
    const bool emb_ok = (eg.target_tok_embd != nullptr)
        ? glimmer15_read_tok_embd_rows_f32(eg.target_tok_embd, tok_ids, M, work_f32 + kEagleWorkEmbdRawF32)
        : qwen_glim_vault_read_tok_embd_rows_f32(eg, tok_ids, M, work_f32 + kEagleWorkEmbdRawF32);
    if (!emb_ok) {
        return false;
    }
    if (!eg.vault_full_vocab_mode || eg.sl_active_groups > 0u) {
        qwen_glim_eagle_observe_tokens_unlocked(tok_ids, M);
    }
    int32_t * pos_dst = reinterpret_cast<int32_t *>(work_f32 + kEagleWorkPosF32);
    for (uint32_t i = 0u; i < M; ++i) {
        pos_dst[i] = pos_vals[i];
    }
    _mm_sfence();

    ggml_backend_vk_context * ctx = eg.vk_ctx;
    vk_device & dev = ctx->device;
    qwen_ensure_gdn_pipelines(ctx);

    auto w_sub = [&](uint32_t slot) -> vk_subbuffer {
        return { eg.weights_buf, size_t(eg.slots[slot].offset), size_t(eg.slots[slot].nbytes) };
    };
    auto w_f32_off = [&](uint32_t slot) -> uint32_t {
        return static_cast<uint32_t>(eg.slots[slot].offset / sizeof(float));
    };
    const vk_subbuffer b_wnorms = { eg.weights_buf, 0u, 262144u };
    const vk_subbuffer b_taps   = { eg.tap_buf, 0u, eg.tap_buf->size };
    const vk_subbuffer b_kv     = { eg.kv_buf, 0u, eg.kv_buf->size };
    const vk_subbuffer b_work   = { eg.work_buf, 0u, eg.work_buf->size };
    const vk_subbuffer b_lut_q3 = qwen_glim_lut_subbuffer(GGML_TYPE_IQ3_XXS);
    const vk_subbuffer b_lut_q2 = qwen_glim_lut_subbuffer(GGML_TYPE_IQ2_XS);
    const vk_subbuffer b_out_w  = eg.vault_full_vocab_mode
        ? vk_subbuffer{ eg.vault_out_w_buf, 0u, eg.vault_out_w_buf->size }
        : _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, eg.target_output, false);
    if (!b_out_w.buffer || (!eg.vault_full_vocab_mode && get_misalign_bytes(ctx, eg.target_output) != 0u)) {
        return false;
    }

    auto pick_mmv_q3 = [&](uint32_t cols) -> vk_pipeline & {
        return (cols == 1u) ? g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c1
                            : ((cols == 2u) ? g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c2
                                            : ((cols == 3u) ? g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c3
                                                            : ((cols == 4u) ? g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c4
                                                                            : g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c5)));
    };
    auto pick_mmv_q2 = [&](uint32_t cols) -> vk_pipeline & {
        return (cols == 1u) ? g_qwen_gdn_pipes.glim_mmv_iq2_xs_c1
                            : ((cols == 2u) ? g_qwen_gdn_pipes.glim_mmv_iq2_xs_c2
                                            : ((cols == 3u) ? g_qwen_gdn_pipes.glim_mmv_iq2_xs_c3
                                                            : ((cols == 4u) ? g_qwen_gdn_pipes.glim_mmv_iq2_xs_c4
                                                                            : g_qwen_gdn_pipes.glim_mmv_iq2_xs_c5)));
    };
    auto pick_mmv_slot = [&](uint32_t slot, uint32_t cols) -> vk_pipeline & {
        return (eg.slots[slot].ggml_type_id == uint32_t(GGML_TYPE_IQ3_XXS))
            ? pick_mmv_q3(cols)
            : pick_mmv_q2(cols);
    };
    auto pick_lut_slot = [&](uint32_t slot) -> const vk_subbuffer & {
        return (eg.slots[slot].ggml_type_id == uint32_t(GGML_TYPE_IQ3_XXS)) ? b_lut_q3 : b_lut_q2;
    };

    std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
    const uint32_t saved_ds_idx = ctx->descriptor_set_idx;
    const uint32_t saved_ds_req = ctx->pipeline_descriptor_set_requirements;
    // Use reserved prewarmed descriptor slice [3900 .. 3964) so cached decode [0..2800) & prefill [4096..) stay untouched
    if (ctx->descriptor_sets.size() >= 4000u) {
        ctx->descriptor_set_idx = 3900u;
        ctx->pipeline_descriptor_set_requirements = 3900u;
    } else {
        ctx->descriptor_set_idx = 0u;
        ctx->pipeline_descriptor_set_requirements = 0u;
    }

    try {
        if (!eg.subctx) {
            eg.subctx = ggml_vk_create_temporary_context(eg.cmd_pool.pool ? eg.cmd_pool : dev->compute_queue->cmd_pool);
        }
        vk_context & subctx = eg.subctx;
        ggml_vk_ctx_begin(dev, subctx);
        vk::CommandBuffer & cmd = subctx->s->buffer->buf;

        {
            vk::MemoryBarrier mb_host(
                vk::AccessFlagBits::eHostWrite,
                vk::AccessFlagBits::eShaderRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb_host }, {}, {});
        }

        auto barrier_cs = [&]() {
            vk::MemoryBarrier mb(
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb }, {}, {});
        };
        auto req_ds = [&](vk_pipeline & p) {
            _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
                ctx, p, 1u);
        };

        // Optional Step-0 Multi-Depth Tap Adapter: [norm1(h1), norm25(h25)] -> fc_tap_v -> silu -> fc_tap_u -> delta
        if (is_step0) {
            req_ds(g_qwen_gdn_pipes.glim_eagle_prep);
            QwenGlimEaglePrepPushConstants pc_cat{
                0u, M, col_map, 0u,
                0u, 33280u, 0u,
                w_f32_off(kEagleSlotTap1Norm), w_f32_off(kEagleSlotTap25Norm),
                kEagleWorkTapCatF32, 0u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_eagle_prep,
                { b_taps, b_wnorms, b_work }, pc_cat, { M, 1u, 1u });
            barrier_cs();

            vk_pipeline & p_tv = pick_mmv_q3(M);
            req_ds(p_tv);
            QwenGlimMatVecPushConstants pc_tv{
                13312u, 1024u, M,
                kEagleWorkTapCatF32 / 4u, 13312u / 4u,
                kEagleWorkTapVF32, 1024u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_tv,
                { w_sub(kEagleSlotFcTapV), b_work, b_work, b_lut_q3 }, pc_tv, { 1024u, 1u, 1u });
            barrier_cs();

            req_ds(g_qwen_gdn_pipes.glim_eagle_prep);
            QwenGlimEaglePrepPushConstants pc_silu{
                1u, M, 0u, 0u,
                0u, kEagleWorkTapVF32, 0u,
                0u, 0u,
                kEagleWorkTapSiluF32, 0u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_eagle_prep,
                { b_taps, b_wnorms, b_work }, pc_silu, { M, 1u, 1u });
            barrier_cs();

            vk_pipeline & p_tu = pick_mmv_q3(M);
            req_ds(p_tu);
            QwenGlimMatVecPushConstants pc_tu{
                1024u, 6656u, M,
                kEagleWorkTapSiluF32 / 4u, 1024u / 4u,
                kEagleWorkTapDeltaF32, 6656u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_tu,
                { w_sub(kEagleSlotFcTapU), b_work, b_work, b_lut_q3 }, pc_tu, { 6656u, 1u, 1u });
            barrier_cs();
        }

        // Mode 2: g_norm(h51 + delta  OR  g_prev) -> g_normed AND rms_norm_raw(tok_embd_raw) -> e_normed
        {
            const uint32_t g_src_off = is_step0
                ? 66560u
                : ((custom_g_src_off != 0u) ? custom_g_src_off : kEagleWorkPnpfF32);
            req_ds(g_qwen_gdn_pipes.glim_eagle_prep);
            QwenGlimEaglePrepPushConstants pc_ge{
                2u, M, col_map, is_step0 ? 1u : 0u,
                g_src_off,
                kEagleWorkTapDeltaF32,
                kEagleWorkEmbdRawF32,
                w_f32_off(kEagleSlotGNorm), 0u,
                kEagleWorkGNormedF32,
                kEagleWorkENormedF32
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_eagle_prep,
                { is_step0 ? b_taps : b_work, b_wnorms, b_work }, pc_ge, { M, 1u, 1u });
            barrier_cs();
        }

        // Concurrent fc_g and fc_e projections (disjoint inputs & disjoint outputs -> 1 barrier after both!)
        {
            vk_pipeline & p_fg = pick_mmv_slot(kEagleSlotFcG, M);
            vk_pipeline & p_fe = pick_mmv_slot(kEagleSlotFcE, M);
            req_ds(p_fg);
            QwenGlimMatVecPushConstants pc_fg{
                6656u, 6656u, M,
                kEagleWorkGNormedF32 / 4u, 6656u / 4u,
                kEagleWorkFcGF32, 6656u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_fg,
                { w_sub(kEagleSlotFcG), b_work, b_work, pick_lut_slot(kEagleSlotFcG) }, pc_fg, { 6656u, 1u, 1u });

            req_ds(p_fe);
            QwenGlimMatVecPushConstants pc_fe{
                6656u, 6656u, M,
                kEagleWorkENormedF32 / 4u, 6656u / 4u,
                kEagleWorkFcEF32, 6656u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_fe,
                { w_sub(kEagleSlotFcE), b_work, b_work, pick_lut_slot(kEagleSlotFcE) }, pc_fe, { 6656u, 1u, 1u });
            barrier_cs();
        }

        // Mode 3: inpL = fc_g + fc_e -> inpL AND attn_norm(inpL) -> cur
        {
            req_ds(g_qwen_gdn_pipes.glim_eagle_prep);
            QwenGlimEaglePrepPushConstants pc_in{
                3u, M, 0u, 0u,
                0u, kEagleWorkFcGF32, kEagleWorkFcEF32,
                w_f32_off(kEagleSlotAttnNorm), 0u,
                kEagleWorkInpLF32, kEagleWorkCurF32
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_eagle_prep,
                { b_work, b_wnorms, b_work }, pc_in, { M, 1u, 1u });
            barrier_cs();
        }

        // Fused Q + K + V + Gate SOA4 projection (8704 rows x M cols)
        {
            vk_pipeline & p_qkvg = (M == 1u) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c1
                                             : ((M == 2u) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c2
                                                          : ((M == 3u) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c3
                                                                       : ((M == 4u) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c4
                                                                                    : g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c5)));
            req_ds(p_qkvg);
            QwenGlimQkvgPushConstants pc_qkvg{
                6656u, M,
                kEagleWorkCurF32 / 4u, 6656u / 4u,
                kEagleWorkQkvgF32
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_qkvg,
                { b_work,
                  w_sub(kEagleSlotAttnQ),
                  w_sub(kEagleSlotAttnK),
                  w_sub(kEagleSlotAttnV),
                  w_sub(kEagleSlotAttnGate),
                  b_work,
                  b_lut_q3 },
                pc_qkvg,
                { 8704u, 1u, 1u });
            barrier_cs();
        }

        // Fused QK-RMSNorm + NORM RoPE (theta = 10000.0 for SWA-1024)
        {
            req_ds(g_qwen_gdn_pipes.glim_qknr);
            const float theta_scale = std::pow(10000.0f, -2.0f / 128.0f);
            QwenGlimQkNormRopePushConstants pc_qk{
                M,
                kEagleWorkQkvgF32 / 2u, 64u, 2048u,
                (kEagleWorkQkvgF32 + 4096u * M) / 2u, 64u, 128u,
                static_cast<uint32_t>(eg.slots[kEagleSlotAttnQNorm].offset / 8u),
                static_cast<uint32_t>(eg.slots[kEagleSlotAttnKNorm].offset / 8u),
                kEagleWorkPosF32,
                kEagleWorkQknrF32 / 2u,
                1u, 64u,
                1e-5f, theta_scale, 1.0f, 1.0f
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_qknr,
                { b_work, b_work, b_wnorms, b_wnorms, b_work, b_work },
                pc_qk,
                { 34u, M, 1u });
            barrier_cs();
        }

        // On Step 0 (or temporary Vault rollout): write M K/V columns into generation-tagged SWA-1024 KV ring
        const uint32_t req_gen_flag = (eg.req_gen & 0xFFFu) << 8u;
        if (is_step0 || write_ring_kv) {
            req_ds(g_qwen_gdn_pipes.glim_eagle_swa);
            QwenGlimEagleSwaPushConstants pc_wkv{
                0u, M, pos_vals[0],
                0, 0, 0u,
                kEagleWorkQknrF32 / 2u,
                (kEagleWorkQknrF32 + 4096u * M) / 2u,
                (kEagleWorkQkvgF32 + 4352u * M) / 2u,
                kEagleWorkAttnOutF32 / 2u,
                req_gen_flag
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_eagle_swa,
                { b_work, b_work, b_kv, b_work },
                pc_wkv,
                { 2u, M, 1u });
            barrier_cs();
        }

        // Causal SWA-1024 GQA-16 Attention for the active query column(s)
        const uint32_t q_col_base = is_step0 ? (M - 1u) : 0u;
        {
            req_ds(g_qwen_gdn_pipes.glim_eagle_swa);
            QwenGlimEagleSwaPushConstants pc_swa{
                1u, n_q, 0,
                min_kv_pos, max_kv_pos,
                q_col_base,
                kEagleWorkQknrF32 / 2u,
                (kEagleWorkQknrF32 + 4096u * M) / 2u,
                (kEagleWorkQkvgF32 + 4352u * M) / 2u,
                kEagleWorkAttnOutF32 / 2u,
                (swa_flags & 0xFFu) | req_gen_flag
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_eagle_swa,
                { b_work, b_work, b_kv, b_work },
                pc_swa,
                { 32u, n_q, 1u });
            barrier_cs();
        }

        // Fused Sigmoid-Gate * AttnOut @ attn_output (wog)
        {
            vk_pipeline & p_wog = (n_q == 1u) ? g_qwen_gdn_pipes.glim_wog_iq3_xxs_c1
                                              : ((n_q == 2u) ? g_qwen_gdn_pipes.glim_wog_iq3_xxs_c2
                                                             : ((n_q == 3u) ? g_qwen_gdn_pipes.glim_wog_iq3_xxs_c3
                                                                            : g_qwen_gdn_pipes.glim_wog_iq3_xxs_c4));
            req_ds(p_wog);
            QwenGlimWogPushConstants pc_wog{
                4096u, 6656u, n_q,
                kEagleWorkAttnOutF32 / 4u, 4096u / 4u,
                kEagleWorkWogF32, 6656u,
                (kEagleWorkQkvgF32 + 4608u * M + q_col_base * 4096u) / 4u,
                4096u / 4u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_wog,
                { w_sub(kEagleSlotAttnOutput), b_work, b_work, b_work, b_lut_q3 },
                pc_wog,
                { 6656u, 1u, 1u });
            barrier_cs();
        }

        // Fused Post-Attn Norm + Residual Add (inpL) + Pre-FFN Norm (pnpa)
        {
            req_ds(g_qwen_gdn_pipes.glim_pnp);
            QwenGlimPnpPushConstants pc_pnpa{
                n_q,
                kEagleWorkWogF32, 6656u,
                w_f32_off(kEagleSlotPostAttnNorm),
                kEagleWorkInpLF32 + q_col_base * 6656u, 6656u,
                w_f32_off(kEagleSlotFfnNorm),
                kEagleWorkPnpaF32,
                1e-8f, 1e-5f,
                0u, 0u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_pnp,
                { b_work, b_wnorms, b_work, b_wnorms, b_work, b_work },
                pc_pnpa,
                { n_q, 1u, 1u });
            barrier_cs();
        }

        // Fused SwiGLU FFN Gate + Up (6656 -> 10240)
        {
            vk_pipeline & p_fgu = (n_q == 1u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c1
                                              : ((n_q == 2u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c2
                                                             : ((n_q == 3u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c3
                                                                            : g_qwen_gdn_pipes.glim_fgu_iq2_xs_c4));
            req_ds(p_fgu);
            QwenGlimMatVecPushConstants pc_fgu{
                6656u, 10240u, n_q,
                (kEagleWorkPnpaF32 + n_q * 6656u) / 4u, 6656u / 4u,
                kEagleWorkFguF32, 10240u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_fgu,
                { b_work, w_sub(kEagleSlotFfnGate), w_sub(kEagleSlotFfnUp), b_work, b_lut_q2 },
                pc_fgu,
                { 10240u, 1u, 1u });
            barrier_cs();
        }

        // FFN Down (10240 -> 6656)
        {
            vk_pipeline & p_fdn = pick_mmv_q2(n_q);
            req_ds(p_fdn);
            QwenGlimMatVecPushConstants pc_fdn{
                10240u, 6656u, n_q,
                kEagleWorkFguF32 / 4u, 10240u / 4u,
                kEagleWorkFfnDownF32, 6656u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_fdn,
                { w_sub(kEagleSlotFfnDown), b_work, b_work, b_lut_q2 },
                pc_fdn,
                { 6656u, 1u, 1u });
            barrier_cs();
        }

        // Fused Post-FFW Norm + Residual Add (ffn_inp) + Final Output Norm (pnpf)
        // Slab 0 = g_next (preserved for Step 1+); Slab 1 = output_norm(g_next)
        {
            req_ds(g_qwen_gdn_pipes.glim_pnp);
            QwenGlimPnpPushConstants pc_pnpf{
                n_q,
                kEagleWorkFfnDownF32, 6656u,
                w_f32_off(kEagleSlotPostFfwNorm),
                kEagleWorkPnpaF32, 6656u,
                w_f32_off(kEagleSlotOutputNorm),
                kEagleWorkPnpfF32,
                1e-8f, 1e-5f,
                0u, 0u
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_pnp,
                { b_work, b_wnorms, b_work, b_wnorms, b_work, b_work },
                pc_pnpf,
                { n_q, 1u, 1u });
            barrier_cs();
        }

        const bool use_full_vocab_lmh = eg.vault_full_vocab_mode && !prefer_shortlist_lmh;
        if (compute_logits && use_full_vocab_lmh) {
            // Full 202,048-vocab SOA4 IQ3_XXS LM Head + 2-Stage Exact Top-16 Reduction on Secondary Vault GPU
            vk_pipeline & p_lmh = pick_mmv_q3(n_q);
            req_ds(p_lmh);
            QwenGlimMatVecPushConstants pc_lmh{
                6656u,
                eg.n_vocab,
                n_q,
                (kEagleWorkPnpfF32 + n_q * 6656u) / 4u,
                6656u / 4u,
                kEagleVaultLogitsF32,
                eg.n_vocab
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_lmh,
                { b_out_w, b_work, b_work, b_lut_q3 },
                pc_lmh,
                { eg.n_vocab, 1u, 1u });
            barrier_cs();

            req_ds(g_qwen_gdn_pipes.glim_dflash2_ops);
            QwenGlimDflash2OpsPushConstants pc_t1{
                4u, n_q, eg.n_vocab, 0u,
                kEagleVaultLogitsF32, 0u, 0u,
                kEagleVaultTop16S1F32, 0u, 0
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                { b_work, b_work, b_work, b_work },
                pc_t1,
                { 64u, n_q, 1u });
            barrier_cs();

            req_ds(g_qwen_gdn_pipes.glim_dflash2_ops);
            QwenGlimDflash2OpsPushConstants pc_t2{
                5u, n_q, 16u, 0u,
                kEagleVaultTop16S1F32, 0u, 0u,
                kEagleVaultTop16OutF32, 0u, 0
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                { b_work, b_wnorms, b_work, b_work },
                pc_t2,
                { 1u, n_q, 1u });
        } else if (compute_logits) {
            // Fused Indexed SOA4 IQ3_XXS Shortlist LM Head + 0-ULP Top-2 Q4AM Reduction (79.6..99.5 MiB vs 490.5 MiB!)
            for (uint32_t q = 0u; q < n_q; ++q) {
                req_ds(g_qwen_gdn_pipes.glim_eagle_lmh_sl);
                QwenGlimEagleLmhSlPushConstants pc_sl{
                    6656u,
                    eg.n_vocab,
                    eg.sl_active_groups,
                    (kEagleWorkPnpfF32 + (n_q + q) * 6656u) / 4u,
                    kEagleWorkShortlistF32,
                    kEagleWorkArgmaxF32 + q * 1088u
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_eagle_lmh_sl,
                    { b_out_w, b_work, b_work, b_work, b_lut_q3 },
                    pc_sl,
                    { 256u, 1u, 1u });
            }
        }

        {
            vk::MemoryBarrier mb_out(
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eHostRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eHost,
                {}, { mb_out }, {}, {});
        }

        ggml_vk_ctx_end(subctx);
        ggml_vk_submit(subctx, dev->fence);
        VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_eagle1l_step", dev);
        dev->device.resetFences({ dev->fence });
        if (eg.cmd_pool.pool) {
            ggml_vk_command_pool_cleanup(dev, eg.cmd_pool);
        } else {
            ggml_vk_queue_command_pools_cleanup(dev);
        }
    } catch (...) {
        eg.subctx.reset();
        if (eg.cmd_pool.pool) {
            try { ggml_vk_command_pool_cleanup(dev, eg.cmd_pool); } catch (...) {}
        }
        ctx->descriptor_set_idx = saved_ds_idx;
        ctx->pipeline_descriptor_set_requirements = saved_ds_req;
        return false;
    }

    ctx->descriptor_set_idx = saved_ds_idx;
    ctx->pipeline_descriptor_set_requirements = saved_ds_req;
    _mm_mfence();
    if (!compute_logits) {
        return true;
    }

    if (eg.vault_full_vocab_mode && !prefer_shortlist_lmh) {
        alignas(32) uint32_t top16_u32[4u * 32u];
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(top16_u32),
            reinterpret_cast<const uint8_t *>(work_f32),
            size_t(kEagleVaultTop16OutF32) * sizeof(float),
            size_t(n_q) * 32ull * sizeof(uint32_t),
            eg.work_buf->size);
        constexpr float kLogitScale = 0.196116f;
        for (uint32_t q = 0u; q < n_q; ++q) {
            const uint32_t * col = top16_u32 + q * 32u;
            float sc0 = -1.0e30f, sc1 = -1.0e30f, sc2 = -1.0e30f;
            std::memcpy(&sc0, &col[0], sizeof(float));
            std::memcpy(&sc1, &col[2], sizeof(float));
            std::memcpy(&sc2, &col[4], sizeof(float));
            const int32_t id0 = static_cast<int32_t>(col[1]);
            const int32_t id1 = static_cast<int32_t>(col[3]);
            if (id0 < 0 || uint32_t(id0) >= eg.n_vocab || !std::isfinite(sc0)) return false;
            float sum_exp = 0.0f;
            for (uint32_t k = 0u; k < 16u; ++k) {
                float sk = -1.0e30f;
                std::memcpy(&sk, &col[2u * k], sizeof(float));
                const uint32_t cid = col[2u * k + 1u];
                if (cid < eg.n_vocab && std::isfinite(sk)) {
                    sum_exp += std::exp((sk - sc0) * kLogitScale);
                }
            }
            const float p1 = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            const float p2 = (sum_exp > 0.0f && id1 >= 0 && uint32_t(id1) < eg.n_vocab && std::isfinite(sc1))
                ? (std::exp((sc1 - sc0) * kLogitScale) / sum_exp)
                : 0.0f;
            if (out_top1) out_top1[q] = id0;
            if (out_top2) out_top2[q] = (id1 >= 0 && uint32_t(id1) < eg.n_vocab) ? id1 : -1;
            if (out_margin) out_margin[q] = std::isfinite(sc1) ? std::max(0.0f, sc0 - sc1) : 0.0f;
            if (out_top2_margin) out_top2_margin[q] = (std::isfinite(sc1) && std::isfinite(sc2)) ? std::max(0.0f, sc1 - sc2) : 0.0f;
            if (out_prob1) out_prob1[q] = p1;
            if (out_prob2) out_prob2[q] = p2;
        }
        return true;
    }

    alignas(32) uint32_t am_stage[4u * 1088u];
    qwen_wc_stream_copy_span(
        reinterpret_cast<uint8_t *>(am_stage),
        reinterpret_cast<const uint8_t *>(work_f32),
        size_t(kEagleWorkArgmaxF32) * sizeof(float),
        size_t(n_q) * 1088ull * sizeof(uint32_t),
        eg.work_buf->size);
    for (uint32_t q = 0u; q < n_q; ++q) {
        if (!qwen_glim_decode_q4am_top2(
                am_stage + q * 1088u,
                eg.n_vocab,
                out_top1 ? &out_top1[q] : nullptr,
                out_top2 ? &out_top2[q] : nullptr,
                out_margin ? &out_margin[q] : nullptr,
                out_top2_margin ? &out_top2_margin[q] : nullptr)) {
            return false;
        }
    }
    return true;
}

static bool qwen_glim_vault_batch_lmh_top3(
    uint32_t n_q,
    uint32_t normed_g_f32_off,
    int32_t * out_top1,
    int32_t * out_top2,
    int32_t * out_top3,
    float * out_prob1,
    float * out_prob2,
    float * out_prob3) noexcept
{
    auto & eg = g_glim_eagle;
    if (!eg.loaded || !eg.vault_full_vocab_mode || !eg.vk_ctx || !eg.vk_ctx->device ||
        !eg.vault_out_w_buf || !eg.work_buf || !eg.work_buf->ptr ||
        n_q == 0u || n_q > 4u || (normed_g_f32_off & 3u) != 0u) {
        return false;
    }
    ggml_backend_vk_context * ctx = eg.vk_ctx;
    vk_device & dev = ctx->device;
    float * work_f32 = static_cast<float *>(eg.work_buf->ptr);
    qwen_ensure_gdn_pipelines(ctx);

    const vk_subbuffer b_wnorms = { eg.weights_buf, 0u, 262144u };
    const vk_subbuffer b_work   = { eg.work_buf, 0u, eg.work_buf->size };
    const vk_subbuffer b_out_w  = { eg.vault_out_w_buf, 0u, eg.vault_out_w_buf->size };
    const vk_subbuffer b_lut_q3 = qwen_glim_lut_subbuffer(GGML_TYPE_IQ3_XXS);
    vk_pipeline & p_lmh = (n_q == 1u) ? g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c1
                                      : ((n_q == 2u) ? g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c2
                                                     : ((n_q == 3u) ? g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c3
                                                                    : g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c4));

    std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
    const uint32_t saved_ds_idx = ctx->descriptor_set_idx;
    const uint32_t saved_ds_req = ctx->pipeline_descriptor_set_requirements;
    if (ctx->descriptor_sets.size() >= 4000u) {
        ctx->descriptor_set_idx = 3900u;
        ctx->pipeline_descriptor_set_requirements = 3900u;
    } else {
        ctx->descriptor_set_idx = 0u;
        ctx->pipeline_descriptor_set_requirements = 0u;
    }

    try {
        if (!eg.subctx) {
            eg.subctx = ggml_vk_create_temporary_context(eg.cmd_pool.pool ? eg.cmd_pool : dev->compute_queue->cmd_pool);
        }
        vk_context & subctx = eg.subctx;
        ggml_vk_ctx_begin(dev, subctx);
        vk::CommandBuffer & cmd = subctx->s->buffer->buf;

        {
            vk::MemoryBarrier mb_host(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eHost, vk::PipelineStageFlagBits::eComputeShader, {}, { mb_host }, {}, {});
        }
        auto barrier_cs = [&]() {
            vk::MemoryBarrier mb(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eComputeShader, {}, { mb }, {}, {});
        };
        auto req_ds = [&](vk_pipeline & p) {
            _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p, 1u);
        };

        req_ds(p_lmh);
        QwenGlimMatVecPushConstants pc_lmh{
            6656u, eg.n_vocab, n_q,
            normed_g_f32_off / 4u, 6656u / 4u,
            kEagleVaultLogitsF32, eg.n_vocab
        };
        ggml_vk_dispatch_pipeline(ctx, subctx, p_lmh, { b_out_w, b_work, b_work, b_lut_q3 }, pc_lmh, { eg.n_vocab, 1u, 1u });
        barrier_cs();

        req_ds(g_qwen_gdn_pipes.glim_dflash2_ops);
        QwenGlimDflash2OpsPushConstants pc_t1{
            4u, n_q, eg.n_vocab, 0u,
            kEagleVaultLogitsF32, 0u, 0u,
            kEagleVaultTop16S1F32, 0u, 0
        };
        ggml_vk_dispatch_pipeline(ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops, { b_work, b_work, b_work, b_work }, pc_t1, { 64u, n_q, 1u });
        barrier_cs();

        req_ds(g_qwen_gdn_pipes.glim_dflash2_ops);
        QwenGlimDflash2OpsPushConstants pc_t2{
            5u, n_q, 16u, 0u,
            kEagleVaultTop16S1F32, 0u, 0u,
            kEagleVaultTop16OutF32, 0u, 0
        };
        ggml_vk_dispatch_pipeline(ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops, { b_work, b_wnorms, b_work, b_work }, pc_t2, { 1u, n_q, 1u });

        {
            vk::MemoryBarrier mb_out(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, { mb_out }, {}, {});
        }
        ggml_vk_ctx_end(subctx);
        ggml_vk_submit(subctx, dev->fence);
        VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_vault_batch_lmh", dev);
        dev->device.resetFences({ dev->fence });
        if (eg.cmd_pool.pool) {
            ggml_vk_command_pool_cleanup(dev, eg.cmd_pool);
        } else {
            ggml_vk_queue_command_pools_cleanup(dev);
        }
    } catch (...) {
        eg.subctx.reset();
        if (eg.cmd_pool.pool) {
            try { ggml_vk_command_pool_cleanup(dev, eg.cmd_pool); } catch (...) {}
        }
        ctx->descriptor_set_idx = saved_ds_idx;
        ctx->pipeline_descriptor_set_requirements = saved_ds_req;
        return false;
    }
    ctx->descriptor_set_idx = saved_ds_idx;
    ctx->pipeline_descriptor_set_requirements = saved_ds_req;
    _mm_mfence();

    alignas(32) uint32_t top16_u32[4u * 32u];
    qwen_wc_stream_copy_span(
        reinterpret_cast<uint8_t *>(top16_u32),
        reinterpret_cast<const uint8_t *>(work_f32),
        size_t(kEagleVaultTop16OutF32) * sizeof(float),
        size_t(n_q) * 32ull * sizeof(uint32_t),
        eg.work_buf->size);
    constexpr float kLogitScale = 0.196116f;
    for (uint32_t q = 0u; q < n_q; ++q) {
        const uint32_t * col = top16_u32 + q * 32u;
        float sc0 = -1.0e30f, sc1 = -1.0e30f, sc2 = -1.0e30f;
        std::memcpy(&sc0, &col[0], sizeof(float));
        std::memcpy(&sc1, &col[2], sizeof(float));
        std::memcpy(&sc2, &col[4], sizeof(float));
        const int32_t id0 = static_cast<int32_t>(col[1]);
        const int32_t id1 = static_cast<int32_t>(col[3]);
        const int32_t id2 = static_cast<int32_t>(col[5]);
        if (id0 < 0 || uint32_t(id0) >= eg.n_vocab || !std::isfinite(sc0)) return false;
        float sum_exp = 0.0f;
        for (uint32_t k = 0u; k < 16u; ++k) {
            float sk = -1.0e30f;
            std::memcpy(&sk, &col[2u * k], sizeof(float));
            const uint32_t cid = col[2u * k + 1u];
            if (cid < eg.n_vocab && std::isfinite(sk)) {
                sum_exp += std::exp((sk - sc0) * kLogitScale);
            }
        }
        const float p1 = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        const float p2 = (sum_exp > 0.0f && id1 >= 0 && uint32_t(id1) < eg.n_vocab && std::isfinite(sc1))
            ? (std::exp((sc1 - sc0) * kLogitScale) / sum_exp)
            : 0.0f;
        const float p3 = (sum_exp > 0.0f && id2 >= 0 && uint32_t(id2) < eg.n_vocab && std::isfinite(sc2))
            ? (std::exp((sc2 - sc0) * kLogitScale) / sum_exp)
            : 0.0f;
        if (out_top1)  out_top1[q]  = id0;
        if (out_top2)  out_top2[q]  = (id1 >= 0 && uint32_t(id1) < eg.n_vocab) ? id1 : -1;
        if (out_top3)  out_top3[q]  = (id2 >= 0 && uint32_t(id2) < eg.n_vocab) ? id2 : -1;
        if (out_prob1) out_prob1[q] = p1;
        if (out_prob2) out_prob2[q] = p2;
        if (out_prob3) out_prob3[q] = p3;
    }
    return true;
}

} // namespace

extern "C" __attribute__((visibility("default"))) bool qwen_glim_eagle1l_init(
    ggml_backend_t vk_be,
    const ggml_tensor * target_output,
    const ggml_tensor * target_tok_embd,
    const char * bundle_path,
    uint64_t available_direct_bytes) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
    if (g_glim_eagle.loaded) return true;
    if (!vk_be || !target_output || !target_tok_embd || !bundle_path || !*bundle_path) return false;
    auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
    if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u) return false;
    if (target_output->type != GGML_TYPE_IQ3_XXS ||
        static_cast<uint32_t>(target_output->op_params[15]) != kQwenGlimSoa4Magic ||
        target_output->ne[0] != 6656 || target_output->ne[1] != 202048) {
        return false;
    }

    int fd = ::open(bundle_path, O_RDONLY);
    if (fd < 0) return false;

    struct FdGuard {
        int fd;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } fd_guard{ fd };

    uint8_t hdr_buf[4096];
    if (::pread(fd, hdr_buf, sizeof(hdr_buf), 0) != ssize_t(sizeof(hdr_buf))) {
        return false;
    }

    GlimmerEagle1LBundleHeader hdr{};
    std::memcpy(&hdr, hdr_buf, sizeof(hdr));
    if (std::memcmp(hdr.magic, "MGEAG1L1", 8) != 0 ||
        hdr.version != 1u || hdr.d_model != 6656u || hdr.d_ff != 10240u ||
        hdr.n_q != 32u || hdr.n_kv != 2u || hdr.head_dim != 128u ||
        hdr.tap_rank != 1024u || hdr.swa_window != 1024u ||
        hdr.n_tensors != kEagleSlotCount || (hdr.flags & 1u) == 0u ||
        hdr.payload_bytes == 0u || hdr.payload_bytes > (240ull << 20)) {
        return false;
    }

    const off_t file_sz = ::lseek(fd, 0, SEEK_END);
    if (file_sz < 0 || uint64_t(file_sz) != 4096ull + hdr.payload_bytes) {
        return false;
    }

    std::array<GlimmerEagle1LTensorDesc, kEagleSlotCount> parsed_slots{};
    for (uint32_t i = 0u; i < kEagleSlotCount; ++i) {
        GlimmerEagle1LTensorDesc d{};
        std::memcpy(&d, hdr_buf + sizeof(hdr) + size_t(i) * sizeof(d), sizeof(d));
        if (d.slot_id != i || (d.offset & 255ull) != 0ull || d.nbytes == 0ull ||
            d.offset + d.nbytes > hdr.payload_bytes) {
            return false;
        }
        parsed_slots[i] = d;
    }

    const uint64_t total_needed =
        hdr.payload_bytes + kEagleTapBufBytes + kEagleKvBufBytes + kEagleWorkBufBytes;
    // Enforce strict PS5 OS Direct-RAM floor (>= 1,024 MiB remaining after Eagle allocation!)
    if (available_direct_bytes < total_needed + (1024ull << 20)) {
        return false;
    }

    try {
        qwen_ensure_gdn_pipelines(ctx);
        vk_device & dev = ctx->device;

        vk_buffer w_buf = ggml_vk_create_buffer_check(
            dev,
            size_t(hdr.payload_bytes),
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        vk_buffer t_buf = ggml_vk_create_buffer_device(dev, kEagleTapBufBytes);
        vk_buffer k_buf = ggml_vk_create_buffer_check(
            dev,
            kEagleKvBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        vk_buffer wk_buf = ggml_vk_create_buffer_check(
            dev,
            kEagleWorkBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

        if (!w_buf || !w_buf->ptr || !t_buf || !k_buf || !wk_buf || !wk_buf->ptr) {
            if (wk_buf) ggml_vk_destroy_buffer(wk_buf);
            if (k_buf) ggml_vk_destroy_buffer(k_buf);
            if (t_buf) ggml_vk_destroy_buffer(t_buf);
            if (w_buf) ggml_vk_destroy_buffer(w_buf);
            return false;
        }

        // Stream payload directly into Direct-RAM UMA pointer in 1 MiB chunks (0 B Flexible-RAM spike!)
        uint8_t * dst_ptr = static_cast<uint8_t *>(w_buf->ptr);
        uint64_t done = 0ull;
        while (done < hdr.payload_bytes) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(1ull << 20, hdr.payload_bytes - done));
            const ssize_t got = ::pread(fd, dst_ptr + done, chunk, off_t(4096ull + done));
            if (got <= 0) {
                ggml_vk_destroy_buffer(wk_buf);
                ggml_vk_destroy_buffer(k_buf);
                ggml_vk_destroy_buffer(t_buf);
                ggml_vk_destroy_buffer(w_buf);
                return false;
            }
            done += uint64_t(got);
        }
        std::memset(wk_buf->ptr, 0, kEagleWorkBufBytes);
        if (k_buf->ptr) {
            std::memset(k_buf->ptr, 0, kEagleKvBufBytes);
        }
        // Populate static sorted 8,192-group SOA4 shortlist + base bitset once in coherent work_buf
        std::array<uint64_t, 790> base_bits{};
        uint16_t * grp_u16 = reinterpret_cast<uint16_t *>(
            static_cast<float *>(wk_buf->ptr) + kEagleWorkShortlistF32);
        for (uint32_t i = 0u; i < kGlimmerEagleStaticShortlistGroups; ++i) {
            const uint32_t g = kGlimmerEagleBaseRow4Groups[i];
            grp_u16[i] = static_cast<uint16_t>(g);
            base_bits[g >> 6u] |= (1ull << (g & 63u));
        }
        _mm_mfence();

        {
            std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
            g_glim_eagle.cmd_pool.init(dev, dev->compute_queue.get());
            g_glim_eagle.subctx = ggml_vk_create_temporary_context(g_glim_eagle.cmd_pool);
            ggml_vk_ctx_begin(dev, g_glim_eagle.subctx);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            g_glim_eagle.subctx->s->buffer->buf.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb }, {}, {});
            ggml_vk_ctx_end(g_glim_eagle.subctx);
            ggml_vk_submit(g_glim_eagle.subctx, dev->fence);
            VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_eagle1l_upload", dev);
            dev->device.resetFences({ dev->fence });
            ggml_vk_command_pool_cleanup(dev, g_glim_eagle.cmd_pool);
        }

        g_glim_eagle.vk_be = vk_be;
        g_glim_eagle.vk_ctx = ctx;
        g_glim_eagle.target_output = target_output;
        g_glim_eagle.target_tok_embd = target_tok_embd;
        g_glim_eagle.n_vocab = static_cast<uint32_t>(target_output->ne[1]);
        g_glim_eagle.weights_buf = std::move(w_buf);
        g_glim_eagle.tap_buf = std::move(t_buf);
        g_glim_eagle.kv_buf = std::move(k_buf);
        g_glim_eagle.work_buf = std::move(wk_buf);
        g_glim_eagle.total_direct_bytes = total_needed;
        g_glim_eagle.slots = parsed_slots;
        g_glim_eagle.tap_mask = 0u;
        g_glim_eagle.tap_cols = {0u, 0u, 0u};
        g_glim_eagle.tap_epoch.store(0ull, std::memory_order_release);
        g_glim_eagle.req_gen = 1u;
        g_glim_eagle.kv_min_pos = 1;
        g_glim_eagle.kv_max_pos = 0;
        g_glim_eagle.sl_base_bits = base_bits;
        g_glim_eagle.sl_live_bits = base_bits;
        g_glim_eagle.sl_active_groups = kGlimmerEagleStaticShortlistGroups;
        g_glim_eagle.loaded = true;
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_eagle1l_is_ready() noexcept {
    return g_glim_eagle.loaded;
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_glim_eagle1l_tap_epoch() noexcept {
    return g_glim_eagle.tap_epoch.load(std::memory_order_acquire);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_eagle1l_reset_kv() noexcept {
    std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
    if (++g_glim_eagle.req_gen >= 4095u) {
        g_glim_eagle.req_gen = 1u;
        if (g_glim_eagle.kv_buf && g_glim_eagle.kv_buf->ptr) {
            std::memset(static_cast<uint32_t *>(g_glim_eagle.kv_buf->ptr) + 262400u, 0, 1024u * sizeof(uint32_t));
            _mm_sfence();
        }
    }
    g_glim_eagle.kv_min_pos = 1;
    g_glim_eagle.kv_max_pos = 0;
    g_glim_eagle.sl_live_bits = g_glim_eagle.sl_base_bits;
    g_glim_eagle.sl_active_groups = kGlimmerEagleStaticShortlistGroups;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_eagle1l_observe_tokens(
    const int32_t * toks, uint32_t n_toks) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
    qwen_glim_eagle_observe_tokens_unlocked(toks, n_toks);
    _mm_sfence();
}

// Draft 0..2 linear tokens in calibrated _c1 / _c2 / _c3 regimes using fused Shortlist LM Head (~0.8 ms/step).
extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_eagle1l_draft(
    int32_t cur_pos,
    uint32_t avail_taps,
    const uint32_t * tap_cols,
    const int32_t * verified_toks,
    uint32_t max_draft,
    bool allow_tree_branch,
    float tau_min,
    float tau_branch,
    float tau_c5,
    int32_t * out_a,
    uint32_t * out_na,
    int32_t * out_b,
    uint32_t * out_nb) noexcept
{
    if (out_na) *out_na = 0u;
    if (out_nb) *out_nb = 0u;
    if (!g_glim_eagle.loaded || cur_pos < 1 || avail_taps == 0u || avail_taps > 5u ||
        !tap_cols || !verified_toks || max_draft == 0u || !out_a || !out_na || !out_b || !out_nb) {
        return 0u;
    }
    if (g_glim_eagle.tap_mask != 7u) {
        return 0u;
    }
    const uint32_t live_tap_cap = g_glim_eagle.tap_cols[2];
    for (uint32_t i = 0u; i < avail_taps; ++i) {
        if (tap_cols[i] >= live_tap_cap) return 0u;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Live per-step observation: ensure every newly verified target token is immediately in the LM-head shortlist!
    {
        std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
        const uint32_t prev_grps = g_glim_eagle.sl_active_groups;
        qwen_glim_eagle_observe_tokens_unlocked(verified_toks, avail_taps);
        if (g_glim_eagle.sl_active_groups != prev_grps) {
            _mm_sfence();
        }
    }

    const bool has_prior_kv =
        (g_glim_eagle.kv_min_pos <= g_glim_eagle.kv_max_pos) &&
        (g_glim_eagle.kv_max_pos < cur_pos);
    const bool seamless =
        has_prior_kv &&
        (g_glim_eagle.kv_max_pos >= cur_pos - int32_t(avail_taps));

    const uint32_t M = seamless
        ? static_cast<uint32_t>(cur_pos - g_glim_eagle.kv_max_pos)
        : avail_taps;
    const uint32_t start_idx = avail_taps - M;
    const int32_t pos0 = cur_pos - int32_t(M) + 1;

    int32_t pos_s0[5]{};
    int32_t tok_s0[5]{};
    uint32_t col_map_s0 = 0u;
    for (uint32_t j = 0u; j < M; ++j) {
        pos_s0[j] = pos0 + int32_t(j);
        tok_s0[j] = verified_toks[start_idx + j];
        col_map_s0 |= ((tap_cols[start_idx + j] & 0xFu) << (4u * j));
    }

    // Thanks to generation-tagged SWA-1024 KV slots, prior committed KV positions remain valid
    // even across multi-turn SessionSuffixAutomaton bursts or cooldown skips!
    const int32_t new_kv_min = has_prior_kv
        ? std::max<int32_t>(g_glim_eagle.kv_min_pos, cur_pos - 1023)
        : std::max<int32_t>(1, pos0);
    const int32_t new_kv_max = cur_pos;

    int32_t d0_top1 = -1;
    int32_t d0_top2 = -1;
    float margin0 = 0.0f;
    float top2_margin0 = 0.0f;
    if (!qwen_glim_eagle_submit_step(
            /*is_step0=*/true,
            M,
            /*n_q=*/1u,
            col_map_s0,
            pos_s0,
            tok_s0,
            new_kv_min,
            new_kv_max,
            /*swa_flags=*/0u,
            &d0_top1,
            &d0_top2,
            &margin0,
            &top2_margin0)) {
        return 0u;
    }

    g_glim_eagle.kv_min_pos = new_kv_min;
    g_glim_eagle.kv_max_pos = new_kv_max;
    g_glim_eagle.step0_calls.fetch_add(1u, std::memory_order_relaxed);

    auto finish_us = [&]() noexcept -> uint32_t {
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        g_glim_eagle.total_us.fetch_add(us, std::memory_order_relaxed);
        return (*out_na) + (*out_nb);
    };

    if (d0_top1 < 0 || uint32_t(d0_top1) >= g_glim_eagle.n_vocab) {
        return finish_us();
    }

    (void)allow_tree_branch;
    // Use Top-1 margin (`margin0 = L1 - L2`) + exact GPU intra-WG Top-3 gap (`top2_margin0 = L2 - L3`)
    // to reject flat-tail high-entropy distributions (where 10+ tokens share L2) without paying 64K multi-seq tree overhead!
    const float eff_conf0 = margin0 + std::min(top2_margin0, 3.5f) * 0.40f;
    if (margin0 < tau_min || eff_conf0 < (tau_min + 0.8f)) {
        return finish_us();
    }

    out_a[0] = d0_top1;
    *out_na  = 1u;

    // Regime 1 (tau_min <= margin0 < tau_branch): fast single-sequence linear _c2 verification `[pending, a0]`
    if (max_draft == 1u || margin0 < tau_branch) {
        return finish_us();
    }

    // Regime 2 (margin0 >= tau_branch): run Step 1 (~0.65 ms, saving K_draft0/V_draft0 via swa_flags=1|4)
    const int32_t pos_s1 = cur_pos + 1;
    const int32_t min_kv_s1 = std::max<int32_t>(new_kv_min, pos_s1 - 1023);
    int32_t d1_top1 = -1;
    int32_t d1_top2 = -1;
    float margin1 = 0.0f;
    float top2_margin1 = 0.0f;

    if (qwen_glim_eagle_submit_step(
            /*is_step0=*/false,
            /*M=*/1u,
            /*n_q=*/1u,
            /*col_map=*/0u,
            &pos_s1,
            &d0_top1,
            min_kv_s1,
            new_kv_max,
            /*swa_flags=*/(1u | 4u),
            &d1_top1,
            &d1_top2,
            &margin1,
            &top2_margin1)) {
        g_glim_eagle.step1_calls.fetch_add(1u, std::memory_order_relaxed);
        const float eff_conf1 = margin1 + std::min(top2_margin1, 3.5f) * 0.40f;
        if (d1_top1 >= 0 && uint32_t(d1_top1) < g_glim_eagle.n_vocab &&
            margin1 >= tau_c5 && eff_conf1 >= (tau_c5 + 0.7f)) {
            out_a[1] = d1_top1;
            *out_na  = 2u;

            // Regime 3 (Rock-solid deterministic chain -> run Step 2 for 3rd draft token into dedicated _c4!)
            if (max_draft >= 3u && margin0 >= (tau_branch + 4.0f) && margin1 >= (tau_c5 + 4.0f)) {
                const int32_t pos_s2 = cur_pos + 2;
                const int32_t min_kv_s2 = std::max<int32_t>(new_kv_min, pos_s2 - 1023);
                int32_t d2_top1 = -1;
                int32_t d2_top2 = -1;
                float margin2 = 0.0f;
                float top2_margin2 = 0.0f;
                if (qwen_glim_eagle_submit_step(
                        /*is_step0=*/false,
                        /*M=*/1u,
                        /*n_q=*/1u,
                        /*col_map=*/0u,
                        &pos_s2,
                        &d1_top1,
                        min_kv_s2,
                        new_kv_max,
                        /*swa_flags=*/(1u | 2u),
                        &d2_top1,
                        &d2_top2,
                        &margin2,
                        &top2_margin2)) {
                    g_glim_eagle.step2_calls.fetch_add(1u, std::memory_order_relaxed);
                    if (d2_top1 >= 0 && uint32_t(d2_top1) < g_glim_eagle.n_vocab &&
                        margin2 >= (tau_c5 + 1.0f)) {
                        out_a[2] = d2_top1;
                        *out_na  = 3u;
                    }
                }
            }
        }
    }

    return finish_us();
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_eagle1l_stats(uint64_t * out6) noexcept {
    if (!out6) return;
    out6[0] = g_glim_eagle.loaded ? 1ull : 0ull;
    out6[1] = g_glim_eagle.total_direct_bytes;
    out6[2] = g_glim_eagle.step0_calls.load(std::memory_order_relaxed);
    out6[3] = g_glim_eagle.step1_calls.load(std::memory_order_relaxed);
    out6[4] = g_glim_eagle.step2_calls.load(std::memory_order_relaxed);
    out6[5] = g_glim_eagle.total_us.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_glim_c3_dispatch_count() noexcept {
    return g_qwen_glim_c3_dispatches.load(std::memory_order_relaxed);
}

// =============================================================================
// Standalone Vault GPU Full-202,048-Vocab Asynchronous Lookahead Drafter (Secondary Console)
// (~670 MiB vm0 GPU-wired <= 49% of secondary 1,376 MiB safe cap + 4.25 GiB RAM KV Vault)
// =============================================================================
extern "C" bool qwen_glim_vault_dflash2_init(const char * runtime_dir) noexcept;
extern "C" bool qwen_glim_vault_dflash2_is_ready() noexcept;
extern "C" void qwen_glim_vault_dflash2_reset(int32_t trim_len) noexcept;
extern "C" void qwen_glim_vault_dflash2_stats(uint64_t * out5) noexcept;

extern "C" __attribute__((visibility("default"))) bool qwen_glim_vault_drafter_init(
    const char * runtime_dir) noexcept
{
    if (!runtime_dir || !*runtime_dir) return false;
    // On BigApp Vault PS5 (~11.1 GiB Direct-RAM GDDR6), prefer the full 5-Layer Official DFlash-2
    // 2-Stage In-Distribution Block-Diffusion Engine (`glimmer15-dflash2-5l.bin`, 85%+ acceptance, 202,048-vocab)!
    const std::string df_bundle = std::string(runtime_dir) + "/glimmer15-dflash2-5l.bin";
    if (::access(df_bundle.c_str(), R_OK) == 0 && qwen_glim_vault_dflash2_init(runtime_dir)) {
        return true;
    }
    std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
    if (g_glim_eagle.loaded) return g_glim_eagle.vault_full_vocab_mode;

    const std::string rt(runtime_dir);
    const std::string eagle_path  = rt + "/glimmer15-eagle1l.bin";
    const std::string lmhead_path = rt + "/glimmer15-lmhead-iq3xxs.bin";
    const std::string embd_cands[3] = {
        rt + "/model/muse-glimmer-1.5-30b-dual-head-00002-of-00002.gguf",
        rt + "/model/muse-glimmer-1.5-30b-profile-b-00004-of-00004.gguf",
        rt + "/glimmer15-tok-embd-q8.bin",
    };

    int fd_eag = ::open(eagle_path.c_str(), O_RDONLY);
    if (fd_eag < 0) return false;
    int fd_lmh = ::open(lmhead_path.c_str(), O_RDONLY);
    if (fd_lmh < 0) {
        ::close(fd_eag);
        return false;
    }
    int fd_emb = -1;
    uint64_t emb_off = 0ull;
    constexpr uint64_t kEmbdPayloadBytes = 202048ull * 208ull * 34ull; // 1,428,883,456 B
    for (const auto & ep : embd_cands) {
        const int f = ::open(ep.c_str(), O_RDONLY);
        if (f >= 0) {
            const off_t esz = ::lseek(f, 0, SEEK_END);
            if (esz >= off_t(kEmbdPayloadBytes)) {
                fd_emb = f;
                emb_off = uint64_t(esz) - kEmbdPayloadBytes;
                break;
            }
            ::close(f);
        }
    }
    if (fd_emb < 0) {
        ::close(fd_lmh);
        ::close(fd_eag);
        return false;
    }

    struct ScopedFd {
        int fd;
        ~ScopedFd() { if (fd >= 0) ::close(fd); }
    } g_eag{fd_eag}, g_lmh{fd_lmh};

    constexpr uint64_t kLmhBytes = 514818304ull; // [6656, 202048] IQ3_XXS
    const off_t lmh_sz = ::lseek(fd_lmh, 0, SEEK_END);
    bool lmh_pre_soa4 = false;
    uint64_t lmh_data_off = 0ull;
    if (uint64_t(lmh_sz) == kLmhBytes) {
        lmh_pre_soa4 = false;
        lmh_data_off = 0ull;
    } else if (uint64_t(lmh_sz) == kLmhBytes + 16ull) {
        char m8[8]{};
        if (::pread(fd_lmh, m8, 8, 0) == 8 && std::memcmp(m8, "MGLMHS41", 8) == 0) {
            lmh_pre_soa4 = true;
            lmh_data_off = 16ull;
        } else {
            ::close(fd_emb);
            return false;
        }
    } else {
        ::close(fd_emb);
        return false;
    }

    uint8_t hdr_buf[4096];
    if (::pread(fd_eag, hdr_buf, sizeof(hdr_buf), 0) != ssize_t(sizeof(hdr_buf))) {
        ::close(fd_emb);
        return false;
    }
    GlimmerEagle1LBundleHeader hdr{};
    std::memcpy(&hdr, hdr_buf, sizeof(hdr));
    if (std::memcmp(hdr.magic, "MGEAG1L1", 8) != 0 ||
        hdr.version != 1u || hdr.d_model != 6656u || hdr.d_ff != 10240u ||
        hdr.n_tensors != kEagleSlotCount || (hdr.flags & 1u) == 0u ||
        hdr.payload_bytes == 0u || hdr.payload_bytes > (240ull << 20)) {
        ::close(fd_emb);
        return false;
    }
    std::array<GlimmerEagle1LTensorDesc, kEagleSlotCount> parsed_slots{};
    for (uint32_t i = 0u; i < kEagleSlotCount; ++i) {
        GlimmerEagle1LTensorDesc d{};
        std::memcpy(&d, hdr_buf + sizeof(hdr) + size_t(i) * sizeof(d), sizeof(d));
        if (d.slot_id != i || (d.offset & 255ull) != 0ull || d.nbytes == 0ull ||
            d.offset + d.nbytes > hdr.payload_bytes) {
            ::close(fd_emb);
            return false;
        }
        parsed_slots[i] = d;
    }

    try {
        std::fprintf(stderr, "[VAULT_DRAFTER] Initializing Vulkan device 0 ...\n");
        std::fflush(stderr);
        ggml_backend_t vk_be = ggml_backend_vk_init(0);
        if (!vk_be) {
            ::close(fd_emb);
            return false;
        }
        auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
        if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u) {
            std::fprintf(stderr, "[VAULT_DRAFTER] Unexpected subgroup_size=%u\n",
                         (ctx && ctx->device) ? ctx->device->subgroup_size : 0u);
            std::fflush(stderr);
            ::close(fd_emb);
            return false;
        }
        std::fprintf(stderr, "[VAULT_DRAFTER] Compiling custom Wave64 pipelines ...\n");
        std::fflush(stderr);
        qwen_ensure_gdn_pipelines(ctx);
        ctx->pipeline_descriptor_set_requirements = 2048u;
        _Z38ggml_pipeline_allocate_descriptor_setsP23ggml_backend_vk_context(ctx);
        ctx->pipeline_descriptor_set_requirements = 0u;
        ctx->descriptor_set_idx = 0u;
        vk_device & dev = ctx->device;

        std::fprintf(stderr, "[VAULT_DRAFTER] Allocating ~630 MiB UMA buffers ...\n");
        std::fflush(stderr);
        vk_buffer out_buf = ggml_vk_create_buffer_check(
            dev,
            kLmhBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        vk_buffer w_buf = ggml_vk_create_buffer_check(
            dev,
            size_t(hdr.payload_bytes),
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        vk_buffer t_buf = ggml_vk_create_buffer_check(
            dev,
            kEagleTapBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        vk_buffer k_buf = ggml_vk_create_buffer_check(
            dev,
            kEagleKvBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        vk_buffer wk_buf = ggml_vk_create_buffer_check(
            dev,
            kEagleVaultWorkBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

        if (!out_buf || !out_buf->ptr || !w_buf || !w_buf->ptr || !t_buf || !t_buf->ptr ||
            !k_buf || !k_buf->ptr || !wk_buf || !wk_buf->ptr) {
            if (wk_buf) ggml_vk_destroy_buffer(wk_buf);
            if (k_buf) ggml_vk_destroy_buffer(k_buf);
            if (t_buf) ggml_vk_destroy_buffer(t_buf);
            if (w_buf) ggml_vk_destroy_buffer(w_buf);
            if (out_buf) ggml_vk_destroy_buffer(out_buf);
            ::close(fd_emb);
            return false;
        }

        auto pread_full = [](int fd, uint8_t * dst, uint64_t len, uint64_t foff) noexcept -> bool {
            uint64_t done = 0ull;
            while (done < len) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(2ull << 20, len - done));
                const ssize_t got = ::pread(fd, dst + done, chunk, off_t(foff + done));
                if (got <= 0) return false;
                done += uint64_t(got);
            }
            return true;
        };

        std::fprintf(stderr, "[VAULT_DRAFTER] Reading Eagle1L (127.5 MiB) + Full LM Head (491.0 MiB) ...\n");
        std::fflush(stderr);
        if (!pread_full(fd_eag, static_cast<uint8_t *>(w_buf->ptr), hdr.payload_bytes, 4096ull)) {
            ggml_vk_destroy_buffer(wk_buf);
            ggml_vk_destroy_buffer(k_buf);
            ggml_vk_destroy_buffer(t_buf);
            ggml_vk_destroy_buffer(w_buf);
            ggml_vk_destroy_buffer(out_buf);
            ::close(fd_emb);
            return false;
        }

        if (lmh_pre_soa4) {
            if (!pread_full(fd_lmh, static_cast<uint8_t *>(out_buf->ptr), kLmhBytes, lmh_data_off)) {
                ggml_vk_destroy_buffer(wk_buf);
                ggml_vk_destroy_buffer(k_buf);
                ggml_vk_destroy_buffer(t_buf);
                ggml_vk_destroy_buffer(w_buf);
                ggml_vk_destroy_buffer(out_buf);
                ::close(fd_emb);
                return false;
            }
            _mm_sfence();
        } else {
            std::fprintf(stderr, "[VAULT_DRAFTER] Streaming output.weight [6656, 202048] IQ3_XXS -> SOA4 ...\n");
            std::fflush(stderr);
            constexpr uint32_t kNblkRow   = 6656u / 256u; // 26
            constexpr size_t   kRow4Bytes = 4ull * size_t(kNblkRow) * 98ull; // 10,192 B
            constexpr uint32_t kTotalR4   = 202048u / 4u; // 50,512
            uint8_t * base_ptr = static_cast<uint8_t *>(out_buf->ptr);
            std::vector<uint8_t> sc_in(64u * kRow4Bytes);
            std::vector<uint8_t> sc_out(64u * kRow4Bytes);
            for (uint32_t r0 = 0u; r0 < kTotalR4; r0 += 64u) {
                const uint32_t cnt = std::min<uint32_t>(64u, kTotalR4 - r0);
                const size_t boff = size_t(r0) * kRow4Bytes;
                const size_t blen = size_t(cnt) * kRow4Bytes;
                if (!pread_full(fd_lmh, sc_in.data(), blen, lmh_data_off + boff)) {
                    ggml_vk_destroy_buffer(wk_buf);
                    ggml_vk_destroy_buffer(k_buf);
                    ggml_vk_destroy_buffer(t_buf);
                    ggml_vk_destroy_buffer(w_buf);
                    ggml_vk_destroy_buffer(out_buf);
                    ::close(fd_emb);
                    return false;
                }
                for (uint32_t g = 0u; g < cnt; ++g) {
                    qwen_transpose_iq3_xxs_4rows(
                        sc_in.data() + size_t(g) * kRow4Bytes,
                        sc_out.data() + size_t(g) * kRow4Bytes,
                        kNblkRow);
                }
                std::memcpy(base_ptr + boff, sc_out.data(), blen);
            }
            _mm_sfence();
        }

        std::memset(t_buf->ptr, 0, kEagleTapBufBytes);
        std::memset(k_buf->ptr, 0, kEagleKvBufBytes);
        std::memset(wk_buf->ptr, 0, kEagleVaultWorkBufBytes);
        std::array<uint64_t, 790> base_bits{};
        uint16_t * grp_u16 = reinterpret_cast<uint16_t *>(
            static_cast<float *>(wk_buf->ptr) + kEagleWorkShortlistF32);
        for (uint32_t i = 0u; i < kGlimmerEagleStaticShortlistGroups; ++i) {
            const uint32_t g = kGlimmerEagleBaseRow4Groups[i];
            grp_u16[i] = static_cast<uint16_t>(g);
            base_bits[g >> 6u] |= (1ull << (g & 63u));
        }
        _mm_mfence();

        {
            std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
            g_glim_eagle.cmd_pool.init(dev, dev->compute_queue.get());
            g_glim_eagle.subctx = ggml_vk_create_temporary_context(g_glim_eagle.cmd_pool);
            ggml_vk_ctx_begin(dev, g_glim_eagle.subctx);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            g_glim_eagle.subctx->s->buffer->buf.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb }, {}, {});
            ggml_vk_ctx_end(g_glim_eagle.subctx);
            ggml_vk_submit(g_glim_eagle.subctx, dev->fence);
            VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_vault_eagle_upload", dev);
            dev->device.resetFences({ dev->fence });
            ggml_vk_command_pool_cleanup(dev, g_glim_eagle.cmd_pool);
        }

        // On BigApp Vault PS5 (~11.1 GiB Direct RAM), preload all 1.33 GiB (202,048 rows) of Q8_0 token_embd.weight
        // into 6 <= 230 MiB HostCached Direct-RAM buffers (0 B Flexible RAM stolen from 4.25 GiB KV Vault, 0 SSD preads!)
        std::array<vk_buffer, 6> emb_bufs{};
        uint64_t emb_direct_bytes = 0ull;
        try {
            constexpr size_t kRowQ8Bytes = 208ull * 34ull;
            constexpr uint32_t kRowsPerBuf = 34000u;
            bool emb_ok = true;
            for (uint32_t eb = 0u; eb < 6u; ++eb) {
                const uint32_t r0 = eb * kRowsPerBuf;
                const uint32_t rc = std::min<uint32_t>(kRowsPerBuf, 202048u - r0);
                const size_t bsz = size_t(rc) * kRowQ8Bytes;
                emb_bufs[eb] = ggml_vk_create_buffer_check(
                    dev, bsz,
                    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                        vk::MemoryPropertyFlagBits::eHostCached,
                    vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                        vk::MemoryPropertyFlagBits::eHostCoherent);
                if (!emb_bufs[eb] || !emb_bufs[eb]->ptr ||
                    !pread_full(fd_emb, static_cast<uint8_t *>(emb_bufs[eb]->ptr), bsz, emb_off + uint64_t(r0) * kRowQ8Bytes)) {
                    emb_ok = false;
                    break;
                }
                emb_direct_bytes += bsz;
            }
            if (!emb_ok) {
                for (auto & eb : emb_bufs) if (eb) { ggml_vk_destroy_buffer(eb); eb.reset(); }
                emb_direct_bytes = 0ull;
            }
        } catch (...) {
            for (auto & eb : emb_bufs) if (eb) { ggml_vk_destroy_buffer(eb); eb.reset(); }
            emb_direct_bytes = 0ull;
        }

        if (emb_direct_bytes > 0ull) {
            for (uint32_t eb = 0u; eb < 6u; ++eb) g_glim_eagle.vault_embd_bufs[eb] = std::move(emb_bufs[eb]);
            g_glim_eagle.vault_bigapp_embd_ram = true;
            g_glim_eagle.vault_embd_cache_ids.clear();
            g_glim_eagle.vault_embd_cache_f32.clear();
        } else {
            g_glim_eagle.vault_bigapp_embd_ram = false;
            g_glim_eagle.vault_embd_cache_ids.assign(8192u, -1);
            g_glim_eagle.vault_embd_cache_f32.assign(8192ull * 6656ull, 0.0f);
        }
        g_glim_eagle.vault_embd_fd = fd_emb;
        g_glim_eagle.vault_embd_offset = emb_off;
        g_glim_eagle.vault_out_w_buf = std::move(out_buf);
        g_glim_eagle.vault_full_vocab_mode = true;
        g_glim_eagle.vk_be = vk_be;
        g_glim_eagle.vk_ctx = ctx;
        g_glim_eagle.target_output = nullptr;
        g_glim_eagle.target_tok_embd = nullptr;
        g_glim_eagle.n_vocab = 202048u;
        g_glim_eagle.weights_buf = std::move(w_buf);
        g_glim_eagle.tap_buf = std::move(t_buf);
        g_glim_eagle.kv_buf = std::move(k_buf);
        g_glim_eagle.work_buf = std::move(wk_buf);
        g_glim_eagle.total_direct_bytes =
            kLmhBytes + hdr.payload_bytes + kEagleTapBufBytes + kEagleKvBufBytes + kEagleVaultWorkBufBytes + emb_direct_bytes;
        g_glim_eagle.slots = parsed_slots;
        g_glim_eagle.req_gen = 1u;
        g_glim_eagle.kv_min_pos = 1;
        g_glim_eagle.kv_max_pos = 0;
        g_glim_eagle.sl_base_bits = base_bits;
        g_glim_eagle.sl_live_bits = base_bits;
        g_glim_eagle.sl_active_groups = kGlimmerEagleStaticShortlistGroups;
        g_glim_eagle.loaded = true;
        std::fprintf(stderr, "[VAULT_DRAFTER] READY (direct_bytes=%llu, bigapp_embd_ram=%d)\n",
                     static_cast<unsigned long long>(g_glim_eagle.total_direct_bytes),
                     g_glim_eagle.vault_bigapp_embd_ram ? 1 : 0);
        std::fflush(stderr);
        return true;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[VAULT_DRAFTER] failed with exception: %s\n", ex.what());
        std::fflush(stderr);
        ::close(fd_emb);
        return false;
    } catch (...) {
        std::fprintf(stderr, "[VAULT_DRAFTER] failed with unknown exception\n");
        std::fflush(stderr);
        ::close(fd_emb);
        return false;
    }
}

// Wave 3 Plan E: Dual-PS5 Head Parallel 1-Layer GlimmerEagle1L + Full 202,048-Vocab IQ3_XXS LM Head (~628 MiB Direct RAM,
// 0 B extra token_embd RAM by sharing Head's resident 1.33 GiB Direct-RAM token_embd!).
// Runs 100% hidden inside Head's ~24.5 ms GPU idle window while Tail executes Layers 28..51 + LMH!
extern "C" __attribute__((visibility("default"))) bool qwen_glim_head_eagle1l_init(
    ggml_backend_t vk_be,
    const ggml_tensor * target_tok_embd,
    const char * runtime_dir,
    uint64_t available_direct_bytes) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
    if (g_glim_eagle.loaded) return g_glim_eagle.vault_full_vocab_mode;
    if (!vk_be || !target_tok_embd || !runtime_dir || !*runtime_dir) return false;
    auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
    if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u) return false;

    const std::string rt(runtime_dir);
    const std::string eagle_path  = rt + "/glimmer15-eagle1l.bin";
    const std::string lmhead_path = rt + "/glimmer15-lmhead-iq3xxs.bin";
    int fd_eag = ::open(eagle_path.c_str(), O_RDONLY);
    if (fd_eag < 0) return false;
    int fd_lmh = ::open(lmhead_path.c_str(), O_RDONLY);
    if (fd_lmh < 0) {
        ::close(fd_eag);
        return false;
    }
    struct ScopedFd {
        int fd;
        ~ScopedFd() { if (fd >= 0) ::close(fd); }
    } g_eag{fd_eag}, g_lmh{fd_lmh};

    constexpr uint64_t kLmhBytes = 514818304ull; // [6656, 202048] IQ3_XXS
    const off_t lmh_sz = ::lseek(fd_lmh, 0, SEEK_END);
    bool lmh_pre_soa4 = false;
    uint64_t lmh_data_off = 0ull;
    if (uint64_t(lmh_sz) == kLmhBytes) {
        lmh_pre_soa4 = false;
        lmh_data_off = 0ull;
    } else if (uint64_t(lmh_sz) == kLmhBytes + 16ull) {
        char m8[8]{};
        if (::pread(fd_lmh, m8, 8, 0) == 8 && std::memcmp(m8, "MGLMHS41", 8) == 0) {
            lmh_pre_soa4 = true;
            lmh_data_off = 16ull;
        } else {
            return false;
        }
    } else {
        return false;
    }

    uint8_t hdr_buf[4096];
    if (::pread(fd_eag, hdr_buf, sizeof(hdr_buf), 0) != ssize_t(sizeof(hdr_buf))) return false;
    GlimmerEagle1LBundleHeader hdr{};
    std::memcpy(&hdr, hdr_buf, sizeof(hdr));
    if (std::memcmp(hdr.magic, "MGEAG1L1", 8) != 0 ||
        hdr.version != 1u || hdr.d_model != 6656u || hdr.d_ff != 10240u ||
        hdr.n_q != 32u || hdr.n_kv != 2u || hdr.head_dim != 128u ||
        hdr.tap_rank != 1024u || hdr.swa_window != 1024u ||
        hdr.n_tensors != kEagleSlotCount || (hdr.flags & 1u) == 0u ||
        hdr.payload_bytes == 0u || hdr.payload_bytes > (240ull << 20)) {
        return false;
    }
    const off_t eag_sz = ::lseek(fd_eag, 0, SEEK_END);
    if (eag_sz < 0 || uint64_t(eag_sz) != 4096ull + hdr.payload_bytes) return false;

    std::array<GlimmerEagle1LTensorDesc, kEagleSlotCount> parsed_slots{};
    for (uint32_t i = 0u; i < kEagleSlotCount; ++i) {
        GlimmerEagle1LTensorDesc d{};
        std::memcpy(&d, hdr_buf + sizeof(hdr) + size_t(i) * sizeof(d), sizeof(d));
        if (d.slot_id != i || (d.offset & 255ull) != 0ull || d.nbytes == 0ull ||
            d.offset + d.nbytes > hdr.payload_bytes) {
            return false;
        }
        parsed_slots[i] = d;
    }

    const uint64_t total_needed =
        kLmhBytes + hdr.payload_bytes + kEagleTapBufBytes + kEagleKvBufBytes + kEagleVaultWorkBufBytes;
    if (available_direct_bytes < total_needed + (1280ull << 20)) {
        return false;
    }

    try {
        qwen_ensure_gdn_pipelines(ctx);
        vk_device & dev = ctx->device;
        const auto uma_flags =
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        const auto fb_flags =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

        vk_buffer out_buf = ggml_vk_create_buffer_check(dev, kLmhBytes, uma_flags, fb_flags);
        vk_buffer w_buf   = ggml_vk_create_buffer_check(dev, size_t(hdr.payload_bytes), uma_flags, fb_flags);
        vk_buffer t_buf   = ggml_vk_create_buffer_check(dev, kEagleTapBufBytes, uma_flags, fb_flags);
        vk_buffer k_buf   = ggml_vk_create_buffer_check(dev, kEagleKvBufBytes, uma_flags, fb_flags);
        vk_buffer wk_buf  = ggml_vk_create_buffer_check(dev, kEagleVaultWorkBufBytes, uma_flags, fb_flags);
        if (!out_buf || !out_buf->ptr || !w_buf || !w_buf->ptr || !t_buf || !t_buf->ptr ||
            !k_buf || !k_buf->ptr || !wk_buf || !wk_buf->ptr) {
            if (wk_buf)  ggml_vk_destroy_buffer(wk_buf);
            if (k_buf)   ggml_vk_destroy_buffer(k_buf);
            if (t_buf)   ggml_vk_destroy_buffer(t_buf);
            if (w_buf)   ggml_vk_destroy_buffer(w_buf);
            if (out_buf) ggml_vk_destroy_buffer(out_buf);
            return false;
        }

        auto pread_full = [](int fd, uint8_t * dst, uint64_t len, uint64_t foff) noexcept -> bool {
            uint64_t done = 0ull;
            while (done < len) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(2ull << 20, len - done));
                const ssize_t got = ::pread(fd, dst + done, chunk, off_t(foff + done));
                if (got <= 0) return false;
                done += uint64_t(got);
            }
            return true;
        };

        if (!pread_full(fd_eag, static_cast<uint8_t *>(w_buf->ptr), hdr.payload_bytes, 4096ull)) {
            ggml_vk_destroy_buffer(wk_buf);
            ggml_vk_destroy_buffer(k_buf);
            ggml_vk_destroy_buffer(t_buf);
            ggml_vk_destroy_buffer(w_buf);
            ggml_vk_destroy_buffer(out_buf);
            return false;
        }
        if (lmh_pre_soa4) {
            if (!pread_full(fd_lmh, static_cast<uint8_t *>(out_buf->ptr), kLmhBytes, lmh_data_off)) {
                ggml_vk_destroy_buffer(wk_buf);
                ggml_vk_destroy_buffer(k_buf);
                ggml_vk_destroy_buffer(t_buf);
                ggml_vk_destroy_buffer(w_buf);
                ggml_vk_destroy_buffer(out_buf);
                return false;
            }
        } else {
            constexpr uint32_t kNblkRow   = 6656u / 256u;
            constexpr size_t   kRow4Bytes = 4ull * size_t(kNblkRow) * 98ull;
            constexpr uint32_t kTotalR4   = 202048u / 4u;
            uint8_t * base_ptr = static_cast<uint8_t *>(out_buf->ptr);
            std::vector<uint8_t> sc_in(64u * kRow4Bytes);
            std::vector<uint8_t> sc_out(64u * kRow4Bytes);
            for (uint32_t r0 = 0u; r0 < kTotalR4; r0 += 64u) {
                const uint32_t cnt = std::min<uint32_t>(64u, kTotalR4 - r0);
                const size_t boff = size_t(r0) * kRow4Bytes;
                const size_t blen = size_t(cnt) * kRow4Bytes;
                if (!pread_full(fd_lmh, sc_in.data(), blen, lmh_data_off + boff)) {
                    ggml_vk_destroy_buffer(wk_buf);
                    ggml_vk_destroy_buffer(k_buf);
                    ggml_vk_destroy_buffer(t_buf);
                    ggml_vk_destroy_buffer(w_buf);
                    ggml_vk_destroy_buffer(out_buf);
                    return false;
                }
                for (uint32_t g = 0u; g < cnt; ++g) {
                    qwen_transpose_iq3_xxs_4rows(
                        sc_in.data() + size_t(g) * kRow4Bytes,
                        sc_out.data() + size_t(g) * kRow4Bytes,
                        kNblkRow);
                }
                std::memcpy(base_ptr + boff, sc_out.data(), blen);
            }
        }

        std::memset(t_buf->ptr, 0, kEagleTapBufBytes);
        std::memset(k_buf->ptr, 0, kEagleKvBufBytes);
        std::memset(wk_buf->ptr, 0, kEagleVaultWorkBufBytes);
        std::array<uint64_t, 790> base_bits{};
        uint16_t * grp_u16 = reinterpret_cast<uint16_t *>(
            static_cast<float *>(wk_buf->ptr) + kEagleWorkShortlistF32);
        for (uint32_t i = 0u; i < kGlimmerEagleStaticShortlistGroups; ++i) {
            const uint32_t g = kGlimmerEagleBaseRow4Groups[i];
            grp_u16[i] = static_cast<uint16_t>(g);
            base_bits[g >> 6u] |= (1ull << (g & 63u));
        }
        _mm_mfence();

        {
            std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
            g_glim_eagle.cmd_pool.init(dev, dev->compute_queue.get());
            g_glim_eagle.subctx = ggml_vk_create_temporary_context(g_glim_eagle.cmd_pool);
            ggml_vk_ctx_begin(dev, g_glim_eagle.subctx);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            g_glim_eagle.subctx->s->buffer->buf.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb }, {}, {});
            ggml_vk_ctx_end(g_glim_eagle.subctx);
            ggml_vk_submit(g_glim_eagle.subctx, dev->fence);
            VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_head_eagle_upload", dev);
            dev->device.resetFences({ dev->fence });
            ggml_vk_command_pool_cleanup(dev, g_glim_eagle.cmd_pool);
        }

        g_glim_eagle.vault_bigapp_embd_ram = false;
        g_glim_eagle.vault_embd_fd = -1;
        g_glim_eagle.vault_out_w_buf = std::move(out_buf);
        g_glim_eagle.vault_full_vocab_mode = true;
        g_glim_eagle.vk_be = vk_be;
        g_glim_eagle.vk_ctx = ctx;
        g_glim_eagle.target_output = nullptr;
        g_glim_eagle.target_tok_embd = target_tok_embd;
        g_glim_eagle.n_vocab = 202048u;
        g_glim_eagle.weights_buf = std::move(w_buf);
        g_glim_eagle.tap_buf = std::move(t_buf);
        g_glim_eagle.kv_buf = std::move(k_buf);
        g_glim_eagle.work_buf = std::move(wk_buf);
        g_glim_eagle.total_direct_bytes = total_needed;
        g_glim_eagle.slots = parsed_slots;
        g_glim_eagle.req_gen = 1u;
        g_glim_eagle.kv_min_pos = 1;
        g_glim_eagle.kv_max_pos = 0;
        g_glim_eagle.sl_base_bits = base_bits;
        g_glim_eagle.sl_live_bits = base_bits;
        g_glim_eagle.sl_active_groups = kGlimmerEagleStaticShortlistGroups;
        g_glim_eagle.loaded = true;
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_vault_drafter_reset(int32_t trim_len) noexcept {
    if (qwen_glim_vault_dflash2_is_ready()) {
        qwen_glim_vault_dflash2_reset(trim_len);
        return;
    }
    std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
    if (!g_glim_eagle.loaded || !g_glim_eagle.vault_full_vocab_mode) return;
    if (trim_len <= 0) {
        if (++g_glim_eagle.req_gen >= 4095u) {
            g_glim_eagle.req_gen = 1u;
            if (g_glim_eagle.kv_buf && g_glim_eagle.kv_buf->ptr) {
                std::memset(static_cast<uint32_t *>(g_glim_eagle.kv_buf->ptr) + 262400u, 0, 1024u * sizeof(uint32_t));
                _mm_sfence();
            }
        }
        g_glim_eagle.kv_min_pos = 1;
        g_glim_eagle.kv_max_pos = 0;
        g_glim_eagle.sl_live_bits = g_glim_eagle.sl_base_bits;
        g_glim_eagle.sl_active_groups = kGlimmerEagleStaticShortlistGroups;
    } else if (g_glim_eagle.kv_max_pos >= trim_len) {
        if (g_glim_eagle.kv_buf && g_glim_eagle.kv_buf->ptr) {
            uint32_t * tags = static_cast<uint32_t *>(g_glim_eagle.kv_buf->ptr) + 262400u;
            for (int32_t p = trim_len; p <= g_glim_eagle.kv_max_pos && (p - trim_len) < 1024; ++p) {
                tags[uint32_t(p) & 1023u] = 0u;
            }
            _mm_sfence();
        }
        g_glim_eagle.kv_max_pos = trim_len - 1;
        if (g_glim_eagle.kv_min_pos > g_glim_eagle.kv_max_pos) {
            g_glim_eagle.kv_min_pos = 1;
            g_glim_eagle.kv_max_pos = 0;
        }
    }
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_vault_drafter_lookahead(
    uint32_t flags,
    int32_t  commit_pos_base,
    uint32_t n_commit,
    const int32_t * commit_toks,
    const float *   commit_taps_3x6656,
    int32_t  cur_pos,
    int32_t  pending_tok,
    uint32_t cur_na,
    const int32_t * cur_a,
    uint32_t cur_split_b,
    uint32_t cur_nb,
    const int32_t * cur_b,
    int32_t * out_entries4x12) noexcept
{
    (void)cur_split_b;
    (void)cur_nb;
    (void)cur_b;
    if (!out_entries4x12) return 0u;
    std::memset(out_entries4x12, 0, 48u * sizeof(int32_t));
    std::lock_guard<std::mutex> lk(g_glim_eagle.mtx);
    auto & eg = g_glim_eagle;
    if (!eg.loaded || !eg.vault_full_vocab_mode || !eg.tap_buf || !eg.tap_buf->ptr ||
        !eg.kv_buf || !eg.kv_buf->ptr || !eg.work_buf || !eg.work_buf->ptr ||
        cur_pos < 1 || pending_tok < 0 || uint32_t(pending_tok) >= eg.n_vocab) {
        return 0u;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if ((flags & 1u) != 0u) {
        if (++eg.req_gen >= 4095u) {
            eg.req_gen = 1u;
            std::memset(static_cast<uint32_t *>(eg.kv_buf->ptr) + 262400u, 0, 1024u * sizeof(uint32_t));
            _mm_sfence();
        }
        eg.kv_min_pos = 1;
        eg.kv_max_pos = 0;
        eg.sl_live_bits = eg.sl_base_bits;
        eg.sl_active_groups = kGlimmerEagleStaticShortlistGroups;
    }

    if (n_commit == 0u || n_commit > 8u || !commit_toks || !commit_taps_3x6656 || commit_pos_base < 1) {
        return 0u;
    }
    qwen_glim_eagle_observe_tokens_unlocked(commit_toks, n_commit);
    if (cur_na > 0u && cur_a != nullptr) {
        qwen_glim_eagle_observe_tokens_unlocked(cur_a, std::min<uint32_t>(cur_na, 7u));
    }

    float * tap_f32  = static_cast<float *>(eg.tap_buf->ptr);
    float * work_f32 = static_cast<float *>(eg.work_buf->ptr);
    uint32_t * kv_tags = static_cast<uint32_t *>(eg.kv_buf->ptr) + 262400u;

    // 1. Commit `n_commit` exact teacher-conditioned tokens (ending at `cur_pos` = `pending_tok`!) in <= 5-col chunks.
    //    On BigApp Vault (`vault_bigapp_embd_ram`), evaluate Full 202,048-Vocab 491 MiB IQ3_XXS LM Head (`prefer_shortlist_lmh = false`)
    //    on key leaf & continuation endpoints so Japanese & C++20 tokens outside the 32K shortlist hit at full accuracy!
    const bool head_shared_gpu = (eg.target_tok_embd != nullptr);
    const bool use_full_lmh    = eg.vault_bigapp_embd_ram || head_shared_gpu;
    int32_t b_t1[7]{-1, -1, -1, -1, -1, -1, -1};
    int32_t b_t2[7]{-1, -1, -1, -1, -1, -1, -1};
    float   b_mg[7]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float   b_mg2[7]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t off = 0u; off < n_commit; off += 5u) {
        const uint32_t m = std::min<uint32_t>(5u, n_commit - off);
        const bool is_last_commit = (off + m == n_commit);
        int32_t pos_c[5]{};
        int32_t tok_c[5]{};
        uint32_t cmap = 0u;
        for (uint32_t j = 0u; j < m; ++j) {
            pos_c[j] = commit_pos_base + int32_t(off + j);
            tok_c[j] = commit_toks[off + j];
            cmap |= (j << (4u * j));
            const float * src3 = commit_taps_3x6656 + size_t(off + j) * 19968ull;
            std::memcpy(tap_f32 + 0u     + size_t(j) * 6656ull, src3 + 0u,     6656ull * sizeof(float));
            std::memcpy(tap_f32 + 33280u + size_t(j) * 6656ull, src3 + 6656u,  6656ull * sizeof(float));
            std::memcpy(tap_f32 + 66560u + size_t(j) * 6656ull, src3 + 13312u, 6656ull * sizeof(float));
        }
        _mm_sfence();
        const int32_t c_end = pos_c[m - 1u];
        const int32_t c_min = (eg.kv_min_pos <= eg.kv_max_pos)
            ? std::max<int32_t>(eg.kv_min_pos, c_end - 1023)
            : std::max<int32_t>(1, pos_c[0]);
        if (!qwen_glim_eagle_submit_step(
                /*is_step0=*/true, m, 1u, cmap, pos_c, tok_c,
                c_min, c_end, 0u,
                is_last_commit ? &b_t1[0] : nullptr,
                is_last_commit ? &b_t2[0] : nullptr,
                is_last_commit ? &b_mg[0] : nullptr,
                is_last_commit ? &b_mg2[0] : nullptr,
                false, 0u, nullptr, nullptr,
                /*compute_logits=*/is_last_commit,
                /*prefer_shortlist_lmh=*/(!use_full_lmh))) {
            return 0u;
        }
        eg.kv_min_pos = c_min;
        eg.kv_max_pos = c_end;
    }

    const int32_t committed_max = eg.kv_max_pos;
    int32_t max_temp_pos_written = committed_max;
    auto cleanup_temp_kv_after = [&](int32_t keep_pos) noexcept {
        if (max_temp_pos_written > keep_pos) {
            for (int32_t p = keep_pos + 1; p <= max_temp_pos_written; ++p) {
                kv_tags[uint32_t(p) & 1023u] = 0u;
            }
            _mm_sfence();
            max_temp_pos_written = keep_pos;
        }
    };
    auto cleanup_temp_kv = [&]() noexcept {
        cleanup_temp_kv_after(committed_max);
        eg.kv_max_pos = committed_max;
    };

    // 2. Walk up to 5 active primary draft tokens `cur_a[0..4]` (covering both B=4 `acc==3` and B=6 `acc==5` full-accept steps!),
    //    evaluating non-leaf steps without Full LMH (~0.42 ms/step) so total GPU time stays ~7-9 ms << 24.5 ms Tail verify window!
    const uint32_t walk_cap = head_shared_gpu ? 5u : 4u;
    const uint32_t walk_a = (cur_na > 0u && cur_a != nullptr) ? std::min<uint32_t>(cur_na, walk_cap) : 0u;
    std::vector<float> g_raw_all(7u * 6656u);
    auto capture_g_raw = [&](uint32_t slot_idx) noexcept {
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(g_raw_all.data() + size_t(slot_idx) * 6656ull),
            reinterpret_cast<const uint8_t *>(work_f32),
            size_t(kEagleWorkPnpfF32) * sizeof(float),
            6656ull * sizeof(float),
            eg.work_buf->size);
    };
    capture_g_raw(0u);

    uint32_t n_valid_pos = 1u;
    for (uint32_t j = 0u; j < walk_a; ++j) {
        const int32_t p_j  = cur_pos + 1 + int32_t(j);
        const int32_t m_kv = std::max<int32_t>(eg.kv_min_pos, p_j - 1023);
        const int32_t tk_j = cur_a[j];
        if (tk_j < 0 || uint32_t(tk_j) >= eg.n_vocab) break;
        const bool is_leaf = ((j + 1u) == walk_a);
        const bool eval_sl = head_shared_gpu ? (j == 0u || is_leaf) : (use_full_lmh ? true : (j == 0u || is_leaf));
        const uint32_t slot_k = 1u + j;
        if (!qwen_glim_eagle_submit_step(
                false, 1u, 1u, 0u, &p_j, &tk_j,
                m_kv, p_j, 0u,
                eval_sl ? &b_t1[slot_k] : nullptr,
                eval_sl ? &b_t2[slot_k] : nullptr,
                eval_sl ? &b_mg[slot_k] : nullptr,
                eval_sl ? &b_mg2[slot_k] : nullptr,
                /*write_ring_kv=*/true, 0u, nullptr, nullptr,
                /*compute_logits=*/eval_sl,
                /*prefer_shortlist_lmh=*/(is_leaf ? (!use_full_lmh) : true))) {
            break;
        }
        max_temp_pos_written = std::max<int32_t>(max_temp_pos_written, p_j);
        capture_g_raw(slot_k);
        n_valid_pos = 2u + j;
    }

    uint32_t n_entries = 0u;
    auto add_batched_continuations = [&](uint32_t match_path,
                                         uint32_t match_acc,
                                         int32_t  base_pos,
                                         const float * g_parent6656,
                                         const int32_t * seed_toks,
                                         uint32_t n_seeds,
                                         bool allow_depth2) noexcept {
        if (n_seeds == 0u || n_seeds > 2u || n_entries >= 4u) return;
        const uint32_t take_s = std::min<uint32_t>(n_seeds, 4u - n_entries);
        std::memcpy(work_f32 + kEagleWorkSavedGF32, g_parent6656, 6656ull * sizeof(float));
        _mm_sfence();

        int32_t pos_b[2]{ base_pos, base_pos };
        int32_t cur_t[2]{ seed_toks[0], (take_s > 1u) ? seed_toks[1] : seed_toks[0] };
        const int32_t min_kv0 = std::max<int32_t>(eg.kv_min_pos, base_pos - 1023);

        int32_t t1[2]{-1, -1}, t2[2]{-1, -1};
        float mg[2]{0.0f, 0.0f}, mg2[2]{0.0f, 0.0f};
        float pr1[2]{0.0f, 0.0f}, pr2[2]{0.0f, 0.0f};
        if (!qwen_glim_eagle_submit_step(
                /*is_step0=*/false, take_s, take_s, /*col_map=*/0x00u, pos_b, cur_t,
                min_kv0, base_pos - 1, /*swa_flags=*/1u,
                t1, t2, mg, mg2, /*write_ring_kv=*/false, kEagleWorkSavedGF32,
                use_full_lmh ? pr1 : nullptr,
                use_full_lmh ? pr2 : nullptr,
                /*compute_logits=*/true, /*prefer_shortlist_lmh=*/(!use_full_lmh))) {
            return;
        }

        // Emit calibrated Tier-2 linear fast-bypass entries:
        // - On Full 202,048-vocab (`use_full_lmh`), true Top-2 subword competitors are always present,
        //   so gate on calibrated Top-16 probability `pr1` + raw margin `mg` (~83-88% target acceptance!).
        for (uint32_t s = 0u; s < take_s && n_entries < 4u; ++s) {
            if (t1[s] < 0 || uint32_t(t1[s]) >= eg.n_vocab) continue;
            const float eff_conf = mg[s] + std::min(mg2[s], 3.5f) * 0.40f;
            int32_t nx1_chain = -1;
            int32_t nx2_chain = -1;

            const bool ok_d2 = use_full_lmh
                ? ((pr1[s] >= 0.62f && mg[s] >= 6.6f) || mg[s] >= 8.4f)
                : (s == 0u && mg[s] >= 12.0f && eff_conf >= 12.8f);
            if (allow_depth2 && ok_d2) {
                std::memcpy(work_f32 + kEagleWorkSavedGF32, g_parent6656, 6656ull * sizeof(float));
                _mm_sfence();
                int32_t p_w0 = base_pos;
                if (qwen_glim_eagle_submit_step(
                        false, 1u, 1u, 0u, &p_w0, &cur_t[s],
                        min_kv0, base_pos, 0u,
                        nullptr, nullptr, nullptr, nullptr,
                        /*write_ring_kv=*/true, kEagleWorkSavedGF32, nullptr, nullptr, /*compute_logits=*/false)) {
                    max_temp_pos_written = std::max<int32_t>(max_temp_pos_written, base_pos);
                    const int32_t p_cur = base_pos + 1;
                    const int32_t m_kv  = std::max<int32_t>(eg.kv_min_pos, p_cur - 1023);
                    int32_t nx1 = -1, nx2 = -1;
                    float nmg = 0.0f, nmg2 = 0.0f, npr1 = 0.0f, npr2 = 0.0f;
                    const bool try_depth3 = use_full_lmh && (s == 0u) && (pr1[s] >= 0.68f || mg[s] >= 9.2f);
                    if (qwen_glim_eagle_submit_step(
                            false, 1u, 1u, 0u, &p_cur, &t1[s],
                            m_kv, p_cur, 0u,
                            &nx1, &nx2, &nmg, &nmg2,
                            /*write_ring_kv=*/try_depth3, 0u,
                            use_full_lmh ? &npr1 : nullptr,
                            use_full_lmh ? &npr2 : nullptr,
                            /*compute_logits=*/true, /*prefer_shortlist_lmh=*/(!use_full_lmh))) {
                        if (try_depth3) {
                            max_temp_pos_written = std::max<int32_t>(max_temp_pos_written, p_cur);
                        }
                        const float n_eff = nmg + std::min(nmg2, 3.5f) * 0.40f;
                        const bool accept_d2 = use_full_lmh
                            ? ((npr1 >= 0.58f && nmg >= 5.8f) || nmg >= 7.6f)
                            : (nmg >= 9.2f && n_eff >= 10.0f);
                        if (nx1 >= 0 && uint32_t(nx1) < eg.n_vocab && accept_d2) {
                            nx1_chain = nx1;
                            if (try_depth3 && ((npr1 >= 0.66f && nmg >= 7.4f) || nmg >= 9.0f)) {
                                const int32_t p_cur2 = base_pos + 2;
                                const int32_t m_kv2  = std::max<int32_t>(eg.kv_min_pos, p_cur2 - 1023);
                                int32_t d3_1 = -1, d3_2 = -1;
                                float d3_mg = 0.0f, d3_mg2 = 0.0f, d3_pr1 = 0.0f, d3_pr2 = 0.0f;
                                if (qwen_glim_eagle_submit_step(
                                        false, 1u, 1u, 0u, &p_cur2, &nx1_chain,
                                        m_kv2, p_cur2, 0u,
                                        &d3_1, &d3_2, &d3_mg, &d3_mg2,
                                        /*write_ring_kv=*/false, 0u, &d3_pr1, &d3_pr2,
                                        /*compute_logits=*/true, /*prefer_shortlist_lmh=*/false)) {
                                    if (d3_1 >= 0 && uint32_t(d3_1) < eg.n_vocab &&
                                        ((d3_pr1 >= 0.60f && d3_mg >= 6.4f) || d3_mg >= 8.2f)) {
                                        nx2_chain = d3_1;
                                    }
                                }
                            }
                        }
                    }
                    cleanup_temp_kv_after(base_pos - 1);
                }
            }

            const bool single_tier2_ok = use_full_lmh
                ? ((pr1[s] >= 0.72f && mg[s] >= 8.6f) || mg[s] >= 10.4f)
                : (mg[s] >= 15.2f && eff_conf >= 16.0f);
            if (nx1_chain < 0 && !single_tier2_ok) {
                continue;
            }

            int32_t * ent = out_entries4x12 + n_entries * 12u;
            ent[0] = static_cast<int32_t>(match_path);
            ent[1] = static_cast<int32_t>(match_acc);
            ent[2] = cur_t[s]; // required next_pending
            ent[3] = (nx2_chain >= 0) ? 3 : ((nx1_chain >= 0) ? 2 : 1);
            ent[4] = t1[s];
            if (nx1_chain >= 0) {
                ent[5] = nx1_chain;
            }
            if (nx2_chain >= 0) {
                ent[6] = nx2_chain;
            }
            ent[7] = 2; // Tier-2 high-confidence linear bypass of 15 ms DFlash-2!
            ++n_entries;
        }
    };

    const float alt_seed_max_mg = use_full_lmh ? 10.5f : 6.5f;
    if (n_valid_pos == 1u) {
        int32_t seeds[2]{};
        uint32_t ns = 0u;
        if (b_t1[0] >= 0 && uint32_t(b_t1[0]) < eg.n_vocab) seeds[ns++] = b_t1[0];
        if (b_t2[0] >= 0 && uint32_t(b_t2[0]) < eg.n_vocab && b_t2[0] != b_t1[0] && b_mg[0] <= alt_seed_max_mg) seeds[ns++] = b_t2[0];
        add_batched_continuations(0u, 0u, cur_pos + 1, g_raw_all.data(), seeds, ns, /*allow_depth2=*/true);
    } else {
        const uint32_t leaf_k = n_valid_pos - 1u; // full-accept outcome (`match_acc == leaf_k`)
        int32_t l_seeds[2]{};
        uint32_t n_ls = 0u;
        if (b_t1[leaf_k] >= 0 && uint32_t(b_t1[leaf_k]) < eg.n_vocab) {
            l_seeds[n_ls++] = b_t1[leaf_k];
        }
        if (b_t2[leaf_k] >= 0 && uint32_t(b_t2[leaf_k]) < eg.n_vocab &&
            b_t2[leaf_k] != b_t1[leaf_k] && b_mg[leaf_k] <= alt_seed_max_mg) {
            l_seeds[n_ls++] = b_t2[leaf_k];
        }
        add_batched_continuations(
            0u, leaf_k, cur_pos + 1 + int32_t(leaf_k),
            g_raw_all.data() + size_t(leaf_k) * 6656ull,
            l_seeds, n_ls, /*allow_depth2=*/true);

        // Cover up to 2 highest-likelihood root/partial-accept divergences across `k in [0 .. leaf_k - 1]`!
        const int32_t max_div_k = (use_full_lmh && !head_shared_gpu)
            ? (int32_t(leaf_k) - 1)
            : std::min<int32_t>(1, int32_t(leaf_k) - 1);
        int32_t used_div_k = -1;
        const uint32_t max_divs = (use_full_lmh && !head_shared_gpu) ? 2u : 1u;
        for (uint32_t dv = 0u; dv < max_divs && n_entries < 4u; ++dv) {
            int32_t best_div_k = -1;
            int32_t best_div_tok = -1;
            float   best_div_score = -1.0e30f;
            for (int32_t k = max_div_k; k >= 0; --k) {
                if (k == used_div_k) continue;
                const int32_t draft_tk = cur_a[k];
                int32_t cand_tk = -1;
                float   cand_sc = -1.0e30f;
                if (b_t1[k] >= 0 && b_t1[k] != draft_tk) {
                    cand_tk = b_t1[k];
                    cand_sc = b_mg[k];
                } else if (b_t2[k] >= 0 && b_t2[k] != draft_tk && b_mg[k] <= alt_seed_max_mg) {
                    cand_tk = b_t2[k];
                    cand_sc = alt_seed_max_mg - b_mg[k];
                }
                if (cand_tk >= 0 && uint32_t(cand_tk) < eg.n_vocab && cand_sc > best_div_score) {
                    best_div_score = cand_sc;
                    best_div_k     = k;
                    best_div_tok   = cand_tk;
                }
            }
            if (best_div_k < 0) break;
            used_div_k = best_div_k;
            cleanup_temp_kv_after(cur_pos + best_div_k);
            add_batched_continuations(
                0u, uint32_t(best_div_k), cur_pos + 1 + best_div_k,
                g_raw_all.data() + size_t(best_div_k) * 6656ull,
                &best_div_tok, 1u, /*allow_depth2=*/(n_entries < 3u));
        }
    }

    cleanup_temp_kv();
    const uint64_t us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    eg.vault_lookahead_calls.fetch_add(1u, std::memory_order_relaxed);
    eg.vault_lookahead_entries.fetch_add(n_entries, std::memory_order_relaxed);
    eg.vault_lookahead_us.fetch_add(us, std::memory_order_relaxed);
    return n_entries;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_vault_drafter_stats(uint64_t * out4) noexcept {
    if (!out4) return;
    if (qwen_glim_vault_dflash2_is_ready()) {
        uint64_t df_st[5]{};
        qwen_glim_vault_dflash2_stats(df_st);
        out4[0] = 2ull; // 2 = BigApp 5-Layer DFlash-2 Multi-Outcome Lookahead active!
        out4[1] = df_st[1];
        out4[2] = df_st[2];
        out4[3] = df_st[3];
        return;
    }
    out4[0] = (g_glim_eagle.loaded && g_glim_eagle.vault_full_vocab_mode) ? 1ull : 0ull;
    out4[1] = g_glim_eagle.vault_lookahead_calls.load(std::memory_order_relaxed);
    out4[2] = g_glim_eagle.vault_lookahead_entries.load(std::memory_order_relaxed);
    out4[3] = g_glim_eagle.vault_lookahead_us.load(std::memory_order_relaxed);
}

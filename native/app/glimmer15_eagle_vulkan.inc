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
static constexpr uint32_t kEagleWorkAttnOutF32  = 412672u;  // [12288]   3 x 4096
static constexpr uint32_t kEagleWorkWogF32      = 424960u;  // [19968]   3 x 6656
static constexpr uint32_t kEagleWorkPnpaF32     = 444928u;  // [39936]   2 x 3 x 6656
static constexpr uint32_t kEagleWorkFguF32      = 484864u;  // [30720]   3 x 10240
static constexpr uint32_t kEagleWorkFfnDownF32  = 515584u;  // [19968]   3 x 6656
static constexpr uint32_t kEagleWorkPnpfF32      = 535552u;  // [39936]   2 x 3 x 6656
static constexpr uint32_t kEagleWorkShortlistF32 = 575488u;  // [6144]    12,288 uint16_t row4_group IDs (24 KiB)
static constexpr uint32_t kEagleShortlistMaxGrps = 12288u;

static constexpr size_t kEagleTapBufBytes  = 401408ull;     // >= 3 * 5 * 6656 * 4 (399,360 B)
static constexpr size_t kEagleKvBufBytes   = 1056768ull;    // 264,192 u32 (K_ring + V_ring + draft0 + 1024 slot tags)
static constexpr size_t kEagleWorkBufBytes = 4194304ull;    // 4.00 MiB

struct GlimmerEagle1LVkState {
    std::mutex mtx;
    bool loaded = false;
    ggml_backend_t vk_be = nullptr;
    ggml_backend_vk_context * vk_ctx = nullptr;
    const ggml_tensor * target_output = nullptr;
    const ggml_tensor * target_tok_embd = nullptr;
    uint32_t n_vocab = 202048u;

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
    if (!g_glim_eagle.loaded || ctx != g_glim_eagle.vk_ctx || !g_glim_eagle.tap_buf ||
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
    float * out_top2_margin = nullptr) noexcept
{
    auto & eg = g_glim_eagle;
    if (!eg.loaded || !eg.vk_ctx || !eg.vk_ctx->device || !eg.target_output || !eg.target_tok_embd ||
        M == 0u || M > 5u || n_q == 0u || n_q > 2u || (is_step0 && n_q != 1u) || (!is_step0 && n_q != M)) {
        return false;
    }

    float * work_f32 = static_cast<float *>(eg.work_buf->ptr);
    if (!work_f32) return false;

    // 1. Decode 1..5 token embeddings on CPU via ImmutableRowCache directly into coherent UMA work_buf
    if (!glimmer15_read_tok_embd_rows_f32(
            eg.target_tok_embd, tok_ids, M, work_f32 + kEagleWorkEmbdRawF32)) {
        return false;
    }
    qwen_glim_eagle_observe_tokens_unlocked(tok_ids, M);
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
    const vk_subbuffer b_out_w  =
        _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, eg.target_output, false);
    if (!b_out_w.buffer || get_misalign_bytes(ctx, eg.target_output) != 0u) {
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
            req_ds(g_qwen_gdn_pipes.glim_eagle_prep);
            QwenGlimEaglePrepPushConstants pc_ge{
                2u, M, col_map, is_step0 ? 1u : 0u,
                is_step0 ? 66560u : kEagleWorkPnpfF32,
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

        // On Step 0: commit all M verified K/V columns into generation-tagged immutable SWA-1024 KV ring
        const uint32_t req_gen_flag = (eg.req_gen & 0xFFFu) << 8u;
        if (is_step0) {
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
                                              : g_qwen_gdn_pipes.glim_wog_iq3_xxs_c3;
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
                1e-8f, 1e-5f
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_pnp,
                { b_work, b_wnorms, b_work, b_wnorms, b_work },
                pc_pnpa,
                { n_q, 1u, 1u });
            barrier_cs();
        }

        // Fused SwiGLU FFN Gate + Up (6656 -> 10240)
        {
            vk_pipeline & p_fgu = (n_q == 1u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c1
                                              : g_qwen_gdn_pipes.glim_fgu_iq2_xs_c3;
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
                1e-8f, 1e-5f
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_pnp,
                { b_work, b_wnorms, b_work, b_wnorms, b_work },
                pc_pnpf,
                { n_q, 1u, 1u });
            barrier_cs();
        }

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

    const uint32_t * am_u32 = reinterpret_cast<const uint32_t *>(work_f32 + kEagleWorkArgmaxF32);
    for (uint32_t q = 0u; q < n_q; ++q) {
        if (!qwen_glim_decode_q4am_top2(
                am_u32 + q * 1088u,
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
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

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

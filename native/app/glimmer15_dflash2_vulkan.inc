// SPDX-License-Identifier: MIT
// Direct-Vulkan Single-Submit 5-Layer Official DFlash-2 Block-Diffusion Speculative Drafter
// + Dual-PS5 (28L Head + 24L Tail) UMA Hidden-State & Multi-Depth Tap Capture Runtime
// for PS5-MuseGlimmer-1.5 (Title PPSA99195, :8088, 128K context).
// Included inside qwen_vk_fused_hooks.inc under #if defined(GLIMMER15_NATIVE_TITLE).

#include <immintrin.h>
#include <stdlib.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace {

#pragma pack(push, 1)
struct GlimmerDFlash2BundleHeader {
    char     magic[8];          // "MGDFL251"
    uint32_t version;           // 1
    uint32_t n_layers;          // 5
    uint32_t d_model;           // 6656
    uint32_t d_ff;              // 19968
    uint32_t n_q;               // 32
    uint32_t n_kv;              // 8
    uint32_t head_dim;          // 128
    uint32_t block_size;        // 16
    uint32_t mask_token_id;     // 201818
    uint32_t conv_kernel_size;  // 2
    uint32_t conv_group_size;   // 16
    uint32_t selector_rank;     // 256
    uint32_t selector_top_k;    // 16
    uint32_t n_slots;           // 82
    uint64_t header_bytes;      // 16384
    uint64_t gpu_file_offset;   // 16384
    uint64_t gpu_payload_bytes; // 1584136192
    uint64_t cpu_file_offset;   // 1584152576
    uint64_t cpu_payload_bytes; // 206925824
    uint32_t target_layer_ids[5]; // {1, 13, 25, 37, 49}
};
static_assert(sizeof(GlimmerDFlash2BundleHeader) == 124, "GlimmerDFlash2BundleHeader size");

struct GlimmerDFlash2SlotDesc {
    uint32_t slot_id;
    uint32_t flags_type; // (section_id << 16) | ggml_type_id
    uint32_t ncols;
    uint32_t nrows;
    uint64_t rel_offset;
    uint64_t nbytes;
};
static_assert(sizeof(GlimmerDFlash2SlotDesc) == 32, "GlimmerDFlash2SlotDesc size");
#pragma pack(pop)

static constexpr uint32_t kDf2GpuSlotCount   = 79u;
static constexpr uint32_t kDf2TotalSlotCount = 82u;
static constexpr uint32_t kDf2NumWeightBufs  = 7u;

// GPU slot indices in weights_buf:
//   0 = fc.weight [33280, 6656] IQ4_XS
//   1 = hidden_norm.weight [6656] F32
//   2 = norm.weight [6656] F32
//   3 = candidate_selector.hidden_projection.weight [6656, 256] F16
//   Per layer il = 0..4 (base = 4 + il * 15):
//     +0  input_layernorm [6656] F32
//     +1  attn_conv.base_kernel [6656, 4] F32
//     +2  attn_conv.kernel_proj [6656, 1664] F16
//     +3  q_proj [6656, 4096] IQ4_XS
//     +4  k_proj [6656, 1024] IQ4_XS
//     +5  v_proj [6656, 1024] IQ4_XS
//     +6  o_proj [4096, 6656] IQ4_XS
//     +7  q_norm [128] F32
//     +8  k_norm [128] F32
//     +9  post_attention_layernorm [6656] F32
//     +10 mlp_conv.base_kernel [6656, 4] F32
//     +11 mlp_conv.kernel_proj [6656, 1664] F16
//     +12 gate_proj [6656, 19968] IQ4_XS
//     +13 up_proj [6656, 19968] IQ4_XS
//     +14 down_proj [19968, 6656] IQ4_XS

// 256-byte (64-float) aligned offsets inside work_buf (5,836,544 floats = 22.265 MiB):
static constexpr uint32_t kDf2WorkTop16Stage1F32 = 0u;        // [32768]   16 * 64 * 16 * 2
static constexpr uint32_t kDf2WorkTop16OutF32    = 32768u;    // [512]     16 * 16 * 2
static constexpr uint32_t kDf2WorkGateOutF32     = 33280u;    // [4096]    16 * 256
static constexpr uint32_t kDf2WorkTapCatF32      = 37376u;    // [1064960] 32 * 33280
static constexpr uint32_t kDf2WorkInpLF32        = 1102336u;  // [212992]  32 * 6656
static constexpr uint32_t kDf2WorkNormedF32      = 1315328u;  // [212992]  32 * 6656
static constexpr uint32_t kDf2WorkFfnInpF32      = 1528320u;  // [106496]  16 * 6656
static constexpr uint32_t kDf2WorkConvDynF32     = 1634816u;  // [26624]   16 * 1664
static constexpr uint32_t kDf2WorkConvBufF32     = 1661440u;  // [106496]  16 * 6656
static constexpr uint32_t kDf2WorkQF32           = 1767936u;  // [65536]   16 * 4096
static constexpr uint32_t kDf2WorkQRopeF32       = 1833472u;  // [65536]   16 * 4096
static constexpr uint32_t kDf2WorkKF32           = 1899008u;  // [32768]   32 * 1024
static constexpr uint32_t kDf2WorkKRopeF32       = 1931776u;  // [16384]   16 * 1024
static constexpr uint32_t kDf2WorkVF32           = 1948160u;  // [32768]   32 * 1024
static constexpr uint32_t kDf2WorkAttnOutF32     = 1980928u;  // [65536]   16 * 4096
static constexpr uint32_t kDf2WorkGateTmpF32     = 2046464u;  // [319488]  16 * 19968
static constexpr uint32_t kDf2WorkUpTmpF32       = 2365952u;  // [319488]  16 * 19968
static constexpr uint32_t kDf2WorkFguF32         = 2685440u;  // [319488]  16 * 19968
static constexpr uint32_t kDf2WorkLogitsF32      = 3004928u;  // [3232768] 16 * 202048
static constexpr uint32_t kDf2WorkShortlistF32   = 6237696u;  // [6144]    12,288 uint16_t row4_group IDs (24 KiB)
static constexpr uint32_t kDf2ShortlistMaxGrps   = 12288u;
static constexpr size_t   kDf2WorkBufBytes       = 6243840ull * sizeof(float); // 24,975,360 B (23.82 MiB)

// 5-layer SWA-2560 KV Ring Buffer:
//   [0        .. 6553600) : K_ring [5][2560][8][64] packed FP16x2 u32
//   [6553600  .. 13107200): V_ring [5][2560][8][64] packed FP16x2 u32
//   [13107200 .. 13109760): slot_tag [2560] u32 = (req_gen << 20) | (pos & 0xFFFFF)
static constexpr size_t kDf2KvBufBytes = 13109760ull * sizeof(uint32_t); // 52,439,040 B (50.01 MiB)

// Dual-PS5 Head Capture Buffer (4 slots: pnpf_1, pnpf_13, pnpf_25, pnpf_27 x 1024 cols x 6656 F32):
static constexpr size_t kHeadTapMaxCols  = 1024ull;
static constexpr size_t kHeadTapColBytes = 6656ull * sizeof(float);
static constexpr size_t kHeadTapSlotBytes = kHeadTapMaxCols * kHeadTapColBytes; // 27,262,976 B (26.00 MiB)
static constexpr size_t kHeadTapBufBytes  = 4ull * kHeadTapSlotBytes;           // 109,051,904 B (104.00 MiB)

// Dual-PS5 Tail Tap Capture Buffer (26 MiB/slot for <=48L Dual Tail; 13 MiB/slot for 52L Standalone + 16-col decode h51):
static constexpr size_t kTailTapSlotBytes  = 512ull * kHeadTapColBytes;
static constexpr size_t kTailH51DecodeCols = 16ull;

struct GlimmerHeadTapState {
    std::mutex mtx;
    bool initialized = false;
    ggml_backend_vk_context * vk_ctx = nullptr;
    vk_buffer capture_buf;
    std::vector<float> cached_stage;
    uint32_t head_n_layer = 28u;
    std::atomic<bool> active{false};
    std::atomic<bool> want_dflash_taps{false};
    std::atomic<bool> want_wire_pack{false};
    bool wire_packed_decode = false;
    std::array<uint32_t, 4> captured_cols{0u, 0u, 0u, 0u};
    uint32_t captured_mask = 0u;
    uint32_t staged_mask = 0u;
};

static GlimmerHeadTapState g_glim_head_tap;

struct GlimmerDFlash2VkState {
    std::mutex mtx;
    bool loaded = false;
    ggml_backend_t vk_be = nullptr;
    ggml_backend_vk_context * vk_ctx = nullptr;
    const ggml_tensor * target_output = nullptr;
    const ggml_tensor * target_tok_embd = nullptr;
    uint32_t target_n_layer = 24u;
    uint32_t n_vocab = 202048u;

    bool vault_mode = false;
    vk_buffer vault_out_w_buf;
    std::array<vk_buffer, 6> vault_embd_bufs;
    int vault_embd_fd = -1;
    uint64_t vault_embd_offset = 0ull;
    std::atomic<uint64_t> vault_lookahead_calls{0};
    std::atomic<uint64_t> vault_lookahead_entries{0};
    std::atomic<uint64_t> vault_lookahead_us{0};

    std::array<vk_buffer, kDf2NumWeightBufs> weight_bufs;
    std::array<uint8_t, kDf2GpuSlotCount> slot_buf_idx{};
    std::array<size_t, kDf2GpuSlotCount> slot_local_off{};
    bool can_fuse_qkv = false;
    bool can_fuse_kv  = false;
    vk_buffer kv_buf;
    vk_buffer work_buf;
    vk_buffer tail_tap_buf;
    vk_buffer cpu_blob_vk_buf;
    vk_command_pool cmd_pool;
    vk_context subctx;
    uint64_t total_direct_bytes = 0ull;
    uint64_t total_flexible_bytes = 0ull;

    uint8_t * cpu_blob = nullptr;
    size_t    cpu_blob_map_bytes = 0u;
    bool      cpu_blob_is_mmap = false;
    const uint16_t * pred_codebook_bf16 = nullptr; // [202048 * 256]
    const uint16_t * succ_codebook_bf16 = nullptr; // [202048 * 256]
    const float *    mask_embd_f32      = nullptr; // [6656]
    alignas(32) std::array<float, 6656> cached_mask_embd{};

    std::array<GlimmerDFlash2SlotDesc, kDf2TotalSlotCount> slots{};

    std::atomic<bool> want_tail_taps{false};
    std::atomic<bool> want_tail_h51{true};
    uint32_t tail_first_tap_slot = 0u;
    uint32_t tail_max_tap_cols   = 512u;
    size_t   tail_tap_slot_bytes = kTailTapSlotBytes;
    std::array<uint32_t, 6> tail_captured_cols{0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t tail_captured_mask = 0u;

    size_t tail_slot_byte_offset(uint32_t tslot) const noexcept {
        const uint32_t phys_idx = (tslot == 5u)
            ? (5u - tail_first_tap_slot)
            : ((tslot >= tail_first_tap_slot) ? (tslot - tail_first_tap_slot) : 0u);
        return size_t(phys_idx) * tail_tap_slot_bytes;
    }

    uint32_t req_gen = 1u;
    int32_t  kv_min_pos = 1;
    int32_t  kv_max_pos = 0;
    bool     dual_half_ring_mode = false;
    uint32_t active_half_slot    = 0u; // 0 -> [0..1280), 1 -> [1280..2560)
    uint32_t saved_slot_req_gen[2]{ 1u, 2048u };
    int32_t  saved_slot_min_pos[2]{ 1, 1 };
    int32_t  saved_slot_max_pos[2]{ 0, 0 };

    uint32_t ops_half_ring_flags() const noexcept {
        return dual_half_ring_mode ? (0x08u | ((active_half_slot != 0u) ? 0x80u : 0u)) : 0u;
    }
    uint32_t attn_half_ring_flags() const noexcept {
        return dual_half_ring_mode ? (0x40u | ((active_half_slot != 0u) ? 0x80u : 0u)) : 0u;
    }

    static constexpr uint32_t kDf2TotalVocabGroups    = 50512u; // 202,048 / 4
    static constexpr uint32_t kDf2DynamicShortlistCap = kDf2ShortlistMaxGrps - kGlimmerEagleStaticShortlistGroups; // 4,096
    std::array<uint64_t, 790>   sl_base_bits{};
    std::array<uint64_t, 790>   sl_live_bits{};
    std::array<uint16_t, 50512> sl_grp_to_dslot{};
    std::array<uint16_t, 4096>  sl_dyn_freq{};
    std::array<uint32_t, 4096>  sl_dyn_last{};
    uint32_t sl_obs_tick      = 0u;
    uint32_t sl_age_ops       = 0u;
    uint32_t sl_evict_cursor  = 0u;
    uint32_t sl_active_groups = kGlimmerEagleStaticShortlistGroups;

    float    last_sync_full_mass    = 0.0f;
    int32_t  last_sync_root_alt_tok = -1;
    float    last_sync_root_alt_p   = 0.0f;
    uint32_t last_sync_alt_step     = 0u;
    int32_t  last_sync_alt_tok      = -1;
    float    last_sync_alt_reach    = 0.0f;

    struct Df2SavedLattice {
        bool     valid = false;
        uint32_t req_gen = 0u;
        int32_t  anchor_pos = -1;
        int32_t  root_tok = -1;
        int32_t  last_unmasked_tok = -1;
        uint32_t match_branch = 0u; // 0 = Branch A prefix, 1 = Branch B rescue prefix
        uint32_t prefix_na = 0u;
        int32_t  prefix_a[7]{};
        uint32_t n_cols = 0u;
        bool     has_gpu_pw = false;
        alignas(32) uint32_t top16[8u * 32u]{};
        alignas(32) float    pw[8u * 256u]{};
        alignas(32) float    gate[8u * 256u]{};
    };
    struct Df2IdleLookaheadCache {
        Df2SavedLattice pass_a;
        Df2SavedLattice pass_b;
        Df2SavedLattice pass_c;
        void clear() noexcept {
            pass_a.valid = false;
            pass_b.valid = false;
            pass_c.valid = false;
        }
    } idle_la;

    std::atomic<uint64_t> inject_calls{0};
    std::atomic<uint64_t> inject_tokens{0};
    std::atomic<uint64_t> draft_calls{0};
    std::atomic<uint64_t> drafted_tokens{0};
    std::atomic<uint64_t> inject_us{0};
    std::atomic<uint64_t> draft_us{0};
    std::atomic<uint64_t> idle_la_runs{0};
    std::atomic<uint64_t> idle_la_tries{0};
    std::atomic<uint64_t> idle_la_hits_a{0};
    std::atomic<uint64_t> idle_la_hits_b{0};
    std::atomic<uint64_t> idle_la_us{0};
};

static GlimmerDFlash2VkState g_glim_dflash2;

static inline void qwen_df2_detect_contiguous_qkv(GlimmerDFlash2VkState & st) noexcept {
    bool ok_qkv = true;
    bool ok_kv  = true;
    for (uint32_t il = 0u; il < 5u; ++il) {
        const uint32_t lb = 4u + il * 15u;
        const bool kv_c = (st.slot_buf_idx[lb + 4u] == st.slot_buf_idx[lb + 5u]) &&
                          (st.slot_local_off[lb + 5u] == st.slot_local_off[lb + 4u] + size_t(st.slots[lb + 4u].nbytes));
        const bool qk_c = (st.slot_buf_idx[lb + 3u] == st.slot_buf_idx[lb + 4u]) &&
                          (st.slot_local_off[lb + 4u] == st.slot_local_off[lb + 3u] + size_t(st.slots[lb + 3u].nbytes));
        if (!kv_c) ok_kv = false;
        if (!kv_c || !qk_c) ok_qkv = false;
    }
    st.can_fuse_kv  = ok_kv;
    st.can_fuse_qkv = ok_qkv;
}

static inline int qwen_parse_pnpf_layer_index(const char * node_name) noexcept {
    if (!node_name || node_name[13] != 'f' || node_name[14] != '_') return -1;
    const char c0 = node_name[15];
    if (c0 < '0' || c0 > '9') return -1;
    const char c1 = node_name[16];
    if (c1 == '\0') return int(c0 - '0');
    if (c1 >= '0' && c1 <= '9' && node_name[17] == '\0') {
        return int(c0 - '0') * 10 + int(c1 - '0');
    }
    return -1;
}

static inline void qwen_emit_tap_copy_cmd(
    vk_context & subctx,
    const vk_subbuffer & b_dst,
    uint32_t d_mis,
    const vk_buffer & dst_buf,
    size_t dst_off,
    size_t copy_sz) noexcept
{
    const size_t src_off = b_dst.offset + size_t(d_mis);
    if (!b_dst.buffer || !dst_buf || src_off + copy_sz > b_dst.buffer->size || dst_off + copy_sz > dst_buf->size) {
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
    cmd.copyBuffer(b_dst.buffer->buffer, dst_buf->buffer, { bc });

    vk::BufferMemoryBarrier b_post(
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eHostRead,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        dst_buf->buffer,
        dst_off,
        copy_sz);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eHost,
        {}, {}, { b_post }, {});
}

static inline void qwen_glim_prepare_pnpf_direct_tap(
    ggml_backend_vk_context * ctx,
    const char * node_name,
    const vk_subbuffer & b_dst,
    uint32_t n_cols,
    vk_subbuffer * out_tap_sb,
    uint32_t * out_tap_enable,
    uint32_t * out_tap_f32_off,
    uint32_t * out_flush_flags) noexcept
{
    *out_tap_sb      = b_dst;
    *out_tap_enable  = 0u;
    *out_tap_f32_off = 0u;
    *out_flush_flags = 0u;
    if (!ctx || n_cols == 0u || n_cols > kHeadTapMaxCols) {
        return;
    }
    const int il = qwen_parse_pnpf_layer_index(node_name);
    if (il < 0) return;

    // 1. Standalone (52L) or Dual-PS5 Tail DFlash-2 tap capture: write Slab 0 directly in ps5_glim_pnp.comp
    //    with ZERO mid-graph eComputeShader->eTransfer barriers and ZERO mid-graph eHostRead GL2 flushes!
    if (g_glim_dflash2.loaded && ctx == g_glim_dflash2.vk_ctx && g_glim_dflash2.tail_tap_buf &&
        g_glim_dflash2.want_tail_taps.load(std::memory_order_relaxed)) {
        const int global_base = (g_glim_dflash2.target_n_layer < 52u) ? (52 - int(g_glim_dflash2.target_n_layer)) : 0;
        const int global_il = global_base + il;
        int tslot = -1;
        if (global_il == 1)       tslot = 0;
        else if (global_il == 13) tslot = 1;
        else if (global_il == 25) tslot = 2;
        else if (global_il == 37) tslot = 3;
        else if (global_il == 49) tslot = 4;
        else if (global_il == 51 && n_cols <= kTailH51DecodeCols &&
                 g_glim_dflash2.want_tail_h51.load(std::memory_order_relaxed)) {
            tslot = 5;
        }
        if (tslot >= int(g_glim_dflash2.tail_first_tap_slot) &&
            (tslot == 5 || n_cols <= g_glim_dflash2.tail_max_tap_cols)) {
            const size_t copy_sz = size_t(n_cols) * kHeadTapColBytes;
            const size_t dst_off = g_glim_dflash2.tail_slot_byte_offset(uint32_t(tslot));
            if (dst_off + copy_sz <= g_glim_dflash2.tail_tap_buf->size) {
                *out_tap_sb      = { g_glim_dflash2.tail_tap_buf, 0u, g_glim_dflash2.tail_tap_buf->size };
                *out_tap_enable  = 1u;
                *out_tap_f32_off = static_cast<uint32_t>(dst_off / sizeof(float));
                g_glim_dflash2.tail_captured_mask |= (1u << uint32_t(tslot));
                g_glim_dflash2.tail_captured_cols[size_t(tslot)] = n_cols;
            }
        }
        if (il + 1 == int(g_glim_dflash2.target_n_layer) && g_glim_dflash2.tail_captured_mask != 0u) {
            *out_flush_flags |= 1u;
        }
    }

    // 2. Dual-PS5 Head (head_n_layer in [14..38]): direct TapBuf write when tail_tap_buf did not claim slot
    if (g_glim_head_tap.initialized && ctx == g_glim_head_tap.vk_ctx && g_glim_head_tap.capture_buf &&
        g_glim_head_tap.active.load(std::memory_order_relaxed)) {
        const int boundary_il = int(g_glim_head_tap.head_n_layer) - 1;
        int hslot = -1;
        if (il == boundary_il) {
            hslot = 3;
        } else if (g_glim_head_tap.want_dflash_taps.load(std::memory_order_relaxed)) {
            if (il == 1 && 1 < boundary_il)        hslot = 0;
            else if (il == 13 && 13 < boundary_il) hslot = 1;
            else if (il == 25 && 25 < boundary_il) hslot = 2;
        }
        if (hslot >= 0) {
            const bool use_gpu_wire_pack =
                (*out_tap_enable == 0u) &&
                (n_cols <= kHeadTapMaxCols) &&
                (g_glim_head_tap.head_n_layer >= 26u) &&
                g_glim_head_tap.want_wire_pack.load(std::memory_order_relaxed);
            if (use_gpu_wire_pack) {
                // Plan D: Pack boundary x27/x25 -> Q16_0 in slot 3 (14,144 B/col) and [tap1, tap13, tap25]
                // -> column-interleaved Q4_0 in slot 0 (11,232 B/col) directly inside ps5_glim_pnp.comp!
                // On 26L Head (`boundary_il == 25`), `tap_enable = 6` writes BOTH Q16_0 slot 3 AND Q4_0 tap25 in 1 pass!
                const bool dual_bndry_tap25 =
                    (hslot == 3) && (boundary_il == 25) &&
                    g_glim_head_tap.want_dflash_taps.load(std::memory_order_relaxed);
                const size_t dst_off = (hslot == 3) ? (3ull * kHeadTapSlotBytes) : 0ull;
                const size_t req_sz  = (hslot == 3) ? (size_t(n_cols) * 14144ull) : (size_t(n_cols) * 11232ull);
                if (dst_off + req_sz <= g_glim_head_tap.capture_buf->size) {
                    *out_tap_sb      = { g_glim_head_tap.capture_buf, 0u, g_glim_head_tap.capture_buf->size };
                    *out_tap_enable  = dual_bndry_tap25 ? 6u : ((hslot == 3) ? 2u : (3u + uint32_t(hslot)));
                    *out_tap_f32_off = static_cast<uint32_t>(dst_off / sizeof(float));
                    g_glim_head_tap.captured_cols[size_t(hslot)] = n_cols;
                    g_glim_head_tap.captured_mask |= (1u << uint32_t(hslot));
                    if (dual_bndry_tap25) {
                        g_glim_head_tap.captured_cols[2] = n_cols;
                        g_glim_head_tap.captured_mask |= (1u << 2u);
                    }
                    g_glim_head_tap.wire_packed_decode = true;
                }
            } else {
                const size_t copy_sz = size_t(n_cols) * kHeadTapColBytes;
                const size_t dst_off = size_t(hslot) * kHeadTapSlotBytes;
                if (*out_tap_enable == 0u && dst_off + copy_sz <= g_glim_head_tap.capture_buf->size) {
                    *out_tap_sb      = { g_glim_head_tap.capture_buf, 0u, g_glim_head_tap.capture_buf->size };
                    *out_tap_enable  = 1u;
                    *out_tap_f32_off = static_cast<uint32_t>(dst_off / sizeof(float));
                    g_glim_head_tap.captured_cols[size_t(hslot)] = n_cols;
                    g_glim_head_tap.captured_mask |= (1u << uint32_t(hslot));
                } else {
                    *out_flush_flags |= (4u | (uint32_t(hslot) << 8u));
                }
            }
        }
        if (il == boundary_il && g_glim_head_tap.captured_mask != 0u) {
            *out_flush_flags |= 2u;
        }
    }
}

static inline void qwen_glim_finish_pnpf_direct_tap(
    vk_context & subctx,
    const vk_subbuffer & b_dst,
    uint32_t d_mis,
    uint32_t n_cols,
    uint32_t flush_flags) noexcept
{
    if (flush_flags == 0u || !subctx || !subctx->s || !subctx->s->buffer) return;
    if ((flush_flags & 4u) != 0u && g_glim_head_tap.capture_buf) {
        const uint32_t hslot = (flush_flags >> 8u) & 3u;
        const size_t copy_sz = size_t(n_cols) * kHeadTapColBytes;
        qwen_emit_tap_copy_cmd(subctx, b_dst, d_mis, g_glim_head_tap.capture_buf, size_t(hslot) * kHeadTapSlotBytes, copy_sz);
        g_glim_head_tap.captured_cols[hslot] = n_cols;
        g_glim_head_tap.captured_mask |= (1u << hslot);
    }
    vk::CommandBuffer & cmd = subctx->s->buffer->buf;
    if ((flush_flags & 1u) != 0u && g_glim_dflash2.tail_tap_buf) {
        vk::BufferMemoryBarrier b_tap(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eTransferRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            g_glim_dflash2.tail_tap_buf->buffer,
            0u,
            VK_WHOLE_SIZE);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer,
            {}, {}, { b_tap }, {});
    }
    if ((flush_flags & 2u) != 0u && g_glim_head_tap.capture_buf) {
        vk::BufferMemoryBarrier b_htap(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eTransferRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            g_glim_head_tap.capture_buf->buffer,
            0u,
            VK_WHOLE_SIZE);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer,
            {}, {}, { b_htap }, {});
    }
}

// Fast AVX2 BF16 -> FP32 dot product against 256-dim FP32 `cond` vector
static inline float qwen_df2_dot256_bf16_f32(const uint16_t * bf16_row, const float * cond_f32) noexcept {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (uint32_t i = 0u; i < 256u; i += 16u) {
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bf16_row + i));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bf16_row + i + 8u));
        const __m256  v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16));
        const __m256  v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16));
        acc0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(cond_f32 + i), acc0);
        acc1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(cond_f32 + i + 8u), acc1);
    }
    const __m256 s256 = _mm256_add_ps(acc0, acc1);
    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
    const __m128 s64  = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    const __m128 s32  = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
    return _mm_cvtss_f32(s32);
#else
    float sum = 0.0f;
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t u = uint32_t(bf16_row[i]) << 16u;
        float v = 0.0f;
        std::memcpy(&v, &u, sizeof(float));
        sum += v * cond_f32[i];
    }
    return sum;
#endif
}

static inline void qwen_df2_build_cond256(const uint16_t * pred_bf16, const float * gate_f32, float * cond_out) noexcept {
#if defined(__AVX2__)
    for (uint32_t i = 0u; i < 256u; i += 8u) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pred_bf16 + i));
        const __m256  p = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        _mm256_storeu_ps(cond_out + i, _mm256_mul_ps(p, _mm256_loadu_ps(gate_f32 + i)));
    }
#else
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t u = uint32_t(pred_bf16[i]) << 16u;
        float p = 0.0f;
        std::memcpy(&p, &u, sizeof(float));
        cond_out[i] = p * gate_f32[i];
    }
#endif
}

static void qwen_df2_reset_dynamic_shortlist_meta_unlocked() noexcept {
    auto & df = g_glim_dflash2;
    df.sl_grp_to_dslot.fill(0xFFFFu);
    df.sl_dyn_freq.fill(0u);
    df.sl_dyn_last.fill(0u);
    df.sl_obs_tick      = 0u;
    df.sl_age_ops       = 0u;
    df.sl_evict_cursor  = 0u;
    df.sl_active_groups = kGlimmerEagleStaticShortlistGroups;
}

// ProjectMaya-style Aged-LFU dynamic vocabulary row4-group admission & replacement:
// Keeps the 8,192 static high-frequency groups pinned and dynamically maintains up to 4,096
// active session/prompt groups (49,152 total tokens) with O(1) 64-way clock tournament eviction.
static void qwen_df2_observe_tokens_unlocked(const int32_t * ids, uint32_t n_ids) noexcept {
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.work_buf || !df.work_buf->ptr || !ids) {
        return;
    }
    uint16_t * grp_u16 = reinterpret_cast<uint16_t *>(
        static_cast<float *>(df.work_buf->ptr) + kDf2WorkShortlistF32);
    const uint32_t n_vocab = df.n_vocab;
    bool modified_gpu_list = false;
    for (uint32_t i = 0u; i < n_ids; ++i) {
        const int32_t tid = ids[i];
        if (tid < 0 || uint32_t(tid) >= n_vocab) continue;
        const uint32_t g = uint32_t(tid) >> 2u;
        if (g >= GlimmerDFlash2VkState::kDf2TotalVocabGroups) continue;
        const uint32_t w = g >> 6u;
        const uint64_t bit = 1ull << (g & 63u);
        if ((df.sl_base_bits[w] & bit) != 0ull) {
            continue;
        }
        const uint32_t tick = ++df.sl_obs_tick;
        if (++df.sl_age_ops >= 4096u) {
            df.sl_age_ops = 0u;
            const uint32_t dyn_cnt = (df.sl_active_groups > kGlimmerEagleStaticShortlistGroups)
                ? (df.sl_active_groups - kGlimmerEagleStaticShortlistGroups)
                : 0u;
            for (uint32_t s = 0u; s < dyn_cnt; ++s) {
                df.sl_dyn_freq[s] = std::max<uint16_t>(1u, static_cast<uint16_t>(df.sl_dyn_freq[s] >> 1u));
            }
        }
        uint64_t & word = df.sl_live_bits[w];
        if ((word & bit) != 0ull) {
            const uint16_t dslot = df.sl_grp_to_dslot[g];
            if (dslot < GlimmerDFlash2VkState::kDf2DynamicShortlistCap) {
                if (df.sl_dyn_freq[dslot] < 0xFFFEu) ++df.sl_dyn_freq[dslot];
                df.sl_dyn_last[dslot] = tick;
            }
        } else if (df.sl_active_groups < kDf2ShortlistMaxGrps) {
            const uint32_t slot = df.sl_active_groups++;
            const uint16_t dslot = static_cast<uint16_t>(slot - kGlimmerEagleStaticShortlistGroups);
            word |= bit;
            grp_u16[slot] = static_cast<uint16_t>(g);
            df.sl_grp_to_dslot[g] = dslot;
            df.sl_dyn_freq[dslot] = 1u;
            df.sl_dyn_last[dslot] = tick;
            modified_gpu_list = true;
        } else {
            uint16_t best_dslot = static_cast<uint16_t>(df.sl_evict_cursor % GlimmerDFlash2VkState::kDf2DynamicShortlistCap);
            uint16_t best_freq  = df.sl_dyn_freq[best_dslot];
            uint32_t best_last  = df.sl_dyn_last[best_dslot];
            for (uint32_t pr = 1u; pr < 64u; ++pr) {
                const uint16_t cand = static_cast<uint16_t>(
                    (df.sl_evict_cursor + pr) % GlimmerDFlash2VkState::kDf2DynamicShortlistCap);
                const uint16_t cf = df.sl_dyn_freq[cand];
                const uint32_t cl = df.sl_dyn_last[cand];
                if (cf < best_freq || (cf == best_freq && cl < best_last)) {
                    best_dslot = cand;
                    best_freq  = cf;
                    best_last  = cl;
                    if (best_freq <= 1u) break;
                }
            }
            df.sl_evict_cursor = (uint32_t(best_dslot) + 1u) % GlimmerDFlash2VkState::kDf2DynamicShortlistCap;
            const uint32_t slot = kGlimmerEagleStaticShortlistGroups + uint32_t(best_dslot);
            const uint32_t old_g = grp_u16[slot];
            if (old_g < GlimmerDFlash2VkState::kDf2TotalVocabGroups) {
                df.sl_live_bits[old_g >> 6u] &= ~(1ull << (old_g & 63u));
                df.sl_grp_to_dslot[old_g] = 0xFFFFu;
            }
            word |= bit;
            grp_u16[slot] = static_cast<uint16_t>(g);
            df.sl_grp_to_dslot[g] = best_dslot;
            df.sl_dyn_freq[best_dslot] = 1u;
            df.sl_dyn_last[best_dslot] = tick;
            modified_gpu_list = true;
        }
    }
    if (modified_gpu_list) {
        _mm_sfence();
    }
}

static void qwen_df2_dispatch_iq4_matmul(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const vk_subbuffer & b_w,
    uint32_t ncols,
    uint32_t nrows,
    const vk_subbuffer & b_x,
    uint32_t x_f32_off,
    uint32_t x_f32_stride,
    const vk_subbuffer & b_dst,
    uint32_t d_f32_off,
    uint32_t d_f32_stride,
    uint32_t n_cols)
{
    // Single-pass Wave64 _c8 (N_CP=4 coop-LDS) for n_cols = 7..8 + 2D GEMM for n_cols >= 9:
    const bool use_gemm = (n_cols >= 9u);
    vk_pipeline * pipe_ptr = nullptr;
    if (use_gemm) {
        pipe_ptr = (n_cols <= 16u && g_qwen_gdn_pipes.glim_gemm_d_iq4_xs)
            ? &g_qwen_gdn_pipes.glim_gemm_d_iq4_xs
            : ((n_cols <= 64u) ? &g_qwen_gdn_pipes.glim_gemm_m_iq4_xs : &g_qwen_gdn_pipes.glim_gemm_iq4_xs);
    } else {
        pipe_ptr = (n_cols == 1u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c1
                                  : ((n_cols == 2u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c2
                                                    : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c3
                                                                      : ((n_cols == 4u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c4
                                                                                        : ((n_cols == 5u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c5
                                                                                                          : ((n_cols == 6u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c6
                                                                                                                            : &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c8)))));
    }
    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
        ctx, *pipe_ptr, 1u);
    QwenGlimMatVecPushConstants pc{
        ncols,
        nrows,
        n_cols,
        x_f32_off / 4u,
        x_f32_stride / 4u,
        d_f32_off,
        d_f32_stride
    };
    ggml_vk_dispatch_pipeline(
        ctx, subctx, *pipe_ptr, { b_w, b_x, b_dst }, pc,
        { nrows, use_gemm ? n_cols : 1u, 1u });
}

} // namespace

// =============================================================================
// Dual-PS5 Head Tap Capture C ABI
// =============================================================================
extern "C" __attribute__((visibility("default"))) bool qwen_glim_head_tap_init(
    ggml_backend_t vk_be, uint64_t available_direct_bytes, uint32_t head_n_layer) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_head_tap.mtx);
    if (g_glim_head_tap.initialized) return true;
    if (!vk_be) return false;
    auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
    if (!ctx || !ctx->device) return false;
    if (available_direct_bytes < kHeadTapBufBytes + (24ull << 20)) return false;
    try {
        vk_buffer cbuf = ggml_vk_create_buffer_check(
            ctx->device,
            kHeadTapBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent);
        if (!cbuf || !cbuf->ptr) {
            if (cbuf) ggml_vk_destroy_buffer(cbuf);
            return false;
        }
        std::memset(cbuf->ptr, 0, kHeadTapBufBytes);
        g_glim_head_tap.cached_stage.clear();
        g_glim_head_tap.vk_ctx = ctx;
        g_glim_head_tap.capture_buf = std::move(cbuf);
        g_glim_head_tap.head_n_layer = (head_n_layer >= 4u && head_n_layer <= 48u) ? head_n_layer : 28u;
        g_glim_head_tap.staged_mask = 0u;
        g_glim_head_tap.initialized = true;
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_head_tap_arm(
    bool active, bool want_dflash_taps) noexcept
{
    if (active) {
        g_glim_head_tap.captured_mask = 0u;
        g_glim_head_tap.staged_mask = 0u;
        g_glim_head_tap.captured_cols = {0u, 0u, 0u, 0u};
        g_glim_head_tap.wire_packed_decode = false;
    }
    g_glim_head_tap.want_wire_pack.store(false, std::memory_order_release);
    g_glim_head_tap.want_dflash_taps.store(want_dflash_taps, std::memory_order_release);
    g_glim_head_tap.active.store(active, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_head_tap_arm_decode_wire(
    bool active, bool want_dflash_taps) noexcept
{
    if (active) {
        g_glim_head_tap.captured_mask = 0u;
        g_glim_head_tap.staged_mask = 0u;
        g_glim_head_tap.captured_cols = {0u, 0u, 0u, 0u};
        g_glim_head_tap.wire_packed_decode = false;
    }
    g_glim_head_tap.want_wire_pack.store(active, std::memory_order_release);
    g_glim_head_tap.want_dflash_taps.store(want_dflash_taps, std::memory_order_release);
    g_glim_head_tap.active.store(active, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_head_tap_is_wire_packed() noexcept {
    return g_glim_head_tap.initialized && g_glim_head_tap.wire_packed_decode;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_head_tap_copy_prefill_wire_packets(
    uint32_t expected_cols,
    uint32_t tap_col_offset,
    uint32_t tap_count,
    uint8_t * dst_x27_q16,
    uint8_t * dst_taps_q4) noexcept
{
    if (!g_glim_head_tap.initialized || !g_glim_head_tap.wire_packed_decode ||
        expected_cols == 0u || expected_cols > kHeadTapMaxCols ||
        tap_col_offset + tap_count > expected_cols || !dst_x27_q16 ||
        !g_glim_head_tap.capture_buf || !g_glim_head_tap.capture_buf->ptr) {
        return false;
    }
    if ((g_glim_head_tap.captured_mask & (1u << 3u)) == 0u ||
        g_glim_head_tap.captured_cols[3] != expected_cols) {
        return false;
    }
    if (tap_count > 0u) {
        if (!dst_taps_q4 || (g_glim_head_tap.captured_mask & 7u) != 7u ||
            g_glim_head_tap.captured_cols[0] != expected_cols ||
            g_glim_head_tap.captured_cols[1] != expected_cols ||
            g_glim_head_tap.captured_cols[2] != expected_cols) {
            return false;
        }
    }
    _mm_mfence();
    const uint8_t * base = static_cast<const uint8_t *>(g_glim_head_tap.capture_buf->ptr);
    qwen_wc_stream_copy_span(
        dst_x27_q16,
        base,
        3ull * kHeadTapSlotBytes,
        size_t(expected_cols) * 14144ull,
        kHeadTapBufBytes);
    if (tap_count > 0u && dst_taps_q4) {
        qwen_wc_stream_copy_span(
            dst_taps_q4,
            base,
            size_t(tap_col_offset) * 11232ull,
            size_t(tap_count) * 11232ull,
            kHeadTapBufBytes);
    }
    return true;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_head_tap_copy_wire_packets(
    uint32_t expected_cols,
    bool want_taps,
    uint8_t * dst_x27_q16,
    uint8_t * dst_taps_q4) noexcept
{
    return qwen_glim_head_tap_copy_prefill_wire_packets(
        expected_cols, 0u, want_taps ? expected_cols : 0u, dst_x27_q16, dst_taps_q4);
}

extern "C" __attribute__((visibility("default"))) const float * qwen_glim_head_tap_slot_ptr(
    uint32_t slot, uint32_t expected_cols) noexcept
{
    if (!g_glim_head_tap.initialized || slot >= 4u || expected_cols > kHeadTapMaxCols ||
        !g_glim_head_tap.capture_buf || !g_glim_head_tap.capture_buf->ptr) {
        return nullptr;
    }
    if (g_glim_head_tap.cached_stage.size() < (kHeadTapBufBytes / sizeof(float))) {
        try {
            g_glim_head_tap.cached_stage.assign(kHeadTapBufBytes / sizeof(float), 0.0f);
        } catch (...) {
            return nullptr;
        }
    }
    if (slot == 2u && g_glim_head_tap.head_n_layer == 26u) {
        slot = 3u; // On 26L Head (layers 0..25), pnpf_25 is captured in boundary slot 3!
    }
    const size_t slot_float_off = size_t(slot) * (kHeadTapSlotBytes / sizeof(float));
    if ((g_glim_head_tap.captured_mask & (1u << slot)) == 0u ||
        g_glim_head_tap.captured_cols[slot] != expected_cols) {
        // When Head has <= 13 or <= 25 layers (e.g. 4L or 22L Head), global taps >= head_n_layer are
        // captured locally on Tail, so return the pre-zeroed L1/L2 cached CPU stage slot.
        if (slot == 1u && g_glim_head_tap.head_n_layer <= 13u &&
            (g_glim_head_tap.captured_mask & 1u) == 1u &&
            g_glim_head_tap.captured_cols[0] == expected_cols) {
            return g_glim_head_tap.cached_stage.data() + slot_float_off;
        }
        const uint32_t req_m2 = (g_glim_head_tap.head_n_layer <= 13u) ? 1u : 3u;
        if (slot == 2u && g_glim_head_tap.head_n_layer <= 25u &&
            (g_glim_head_tap.captured_mask & req_m2) == req_m2 &&
            g_glim_head_tap.captured_cols[0] == expected_cols) {
            return g_glim_head_tap.cached_stage.data() + slot_float_off;
        }
        return nullptr;
    }
    float * stage_dst = g_glim_head_tap.cached_stage.data() + slot_float_off;
    if ((g_glim_head_tap.staged_mask & (1u << slot)) == 0u) {
        _mm_mfence();
        const size_t copy_bytes = size_t(expected_cols) * kHeadTapColBytes;
        if (copy_bytes > 0u) {
            qwen_wc_stream_copy_span(
                reinterpret_cast<uint8_t *>(stage_dst),
                static_cast<const uint8_t *>(g_glim_head_tap.capture_buf->ptr),
                size_t(slot) * kHeadTapSlotBytes,
                copy_bytes,
                kHeadTapBufBytes);
        }
        g_glim_head_tap.staged_mask |= (1u << slot);
    }
    return stage_dst;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_tail_tap_arm(bool want_taps) noexcept {
    if (want_taps) {
        g_glim_dflash2.tail_captured_mask = 0u;
        g_glim_dflash2.tail_captured_cols = {0u, 0u, 0u, 0u, 0u, 0u};
    }
    g_glim_dflash2.want_tail_taps.store(want_taps, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_tail_tap_set_want_h51(bool want_h51) noexcept {
    g_glim_dflash2.want_tail_h51.store(want_h51, std::memory_order_relaxed);
}

// =============================================================================
// 5-Layer DFlash-2 Block-Diffusion C ABI
// =============================================================================
extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_init(
    ggml_backend_t vk_be,
    const ggml_tensor * target_output,
    const ggml_tensor * target_tok_embd,
    uint32_t target_n_layer,
    const char * bundle_path,
    uint64_t available_direct_bytes) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    if (g_glim_dflash2.loaded) return true;
    if (!vk_be || !target_output || !target_tok_embd || !bundle_path || !*bundle_path) return false;
    if ((target_n_layer < 4u || target_n_layer > 48u) && target_n_layer != 52u) return false;

    auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
    if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u) return false;
    if ((target_output->type != GGML_TYPE_IQ4_XS && target_output->type != GGML_TYPE_IQ3_XXS) ||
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

    uint8_t hdr_raw[16384];
    if (::pread(fd, hdr_raw, sizeof(hdr_raw), 0) != ssize_t(sizeof(hdr_raw))) {
        return false;
    }

    GlimmerDFlash2BundleHeader hdr{};
    std::memcpy(&hdr, hdr_raw, sizeof(hdr));
    if (std::memcmp(hdr.magic, "MGDFL251", 8) != 0 ||
        hdr.version != 1u || hdr.n_layers != 5u || hdr.d_model != 6656u || hdr.d_ff != 19968u ||
        hdr.n_q != 32u || hdr.n_kv != 8u || hdr.head_dim != 128u || hdr.block_size != 16u ||
        hdr.mask_token_id != 201818u || hdr.conv_kernel_size != 2u || hdr.conv_group_size != 16u ||
        hdr.selector_rank != 256u || hdr.selector_top_k != 16u ||
        hdr.n_slots != kDf2TotalSlotCount || hdr.header_bytes != 16384ull ||
        hdr.gpu_file_offset != 16384ull || hdr.gpu_payload_bytes == 0ull || hdr.gpu_payload_bytes > (2048ull << 20) ||
        hdr.cpu_file_offset != hdr.header_bytes + hdr.gpu_payload_bytes ||
        hdr.cpu_payload_bytes < 206897152ull || hdr.cpu_payload_bytes > (256ull << 20)) {
        return false;
    }

    const off_t file_sz = ::lseek(fd, 0, SEEK_END);
    if (file_sz < 0 || uint64_t(file_sz) != hdr.header_bytes + hdr.gpu_payload_bytes + hdr.cpu_payload_bytes) {
        return false;
    }

    std::array<GlimmerDFlash2SlotDesc, kDf2TotalSlotCount> parsed_slots{};
    for (uint32_t i = 0u; i < kDf2TotalSlotCount; ++i) {
        GlimmerDFlash2SlotDesc d{};
        std::memcpy(&d, hdr_raw + 256u + size_t(i) * sizeof(d), sizeof(d));
        const uint32_t sec_id = d.flags_type >> 16u;
        const uint64_t sec_cap = (sec_id == 0u) ? hdr.gpu_payload_bytes : hdr.cpu_payload_bytes;
        if (d.slot_id != i || ((i < kDf2GpuSlotCount) ? (sec_id != 0u) : (sec_id != 1u)) ||
            (d.rel_offset & 255ull) != 0ull || d.nbytes == 0ull || d.rel_offset + d.nbytes > sec_cap) {
            return false;
        }
        parsed_slots[i] = d;
    }

    // Partition 79 GPU slots across 7 <= 258 MiB buffers so physical Direct fragmentation never blocks allocation:
    //   buf 0 (b_all_w): all non-IQ4_XS F32/F16 tensors (norms, conv kernels, hidden_projection)
    //   buf 1: slot 0 (fc.weight [33280, 6656] IQ4_XS)
    //   buf 2..6: per-layer il=0..4 IQ4_XS weight matrices
    std::array<uint8_t, kDf2GpuSlotCount> slot_bidx{};
    std::array<size_t, kDf2GpuSlotCount> slot_loff{};
    std::array<size_t, kDf2NumWeightBufs> wbuf_bytes{};
    wbuf_bytes.fill(0u);
    for (uint32_t i = 0u; i < kDf2GpuSlotCount; ++i) {
        const auto & s = parsed_slots[i];
        const uint32_t gtype = s.flags_type & 0xFFFFu;
        uint8_t bidx = 0u;
        if (gtype == uint32_t(GGML_TYPE_IQ4_XS)) {
            bidx = (i == 0u) ? 1u : static_cast<uint8_t>(2u + ((i - 4u) / 15u));
            if (bidx >= kDf2NumWeightBufs) return false;
        }
        const size_t aligned_off = (wbuf_bytes[bidx] + 255ull) & ~size_t(255ull);
        slot_bidx[i] = bidx;
        slot_loff[i] = aligned_off;
        wbuf_bytes[bidx] = aligned_off + size_t(s.nbytes);
    }
    uint64_t total_wbuf_bytes = 0ull;
    for (uint32_t b = 0u; b < kDf2NumWeightBufs; ++b) {
        if (wbuf_bytes[b] == 0u) wbuf_bytes[b] = 256u;
        total_wbuf_bytes += wbuf_bytes[b];
    }

    static constexpr int kInitGlobalTaps[5] = {1, 13, 25, 37, 49};
    const int init_global_base = (target_n_layer < 52u) ? (52 - int(target_n_layer)) : 0;
    uint32_t first_tail_slot = 5u;
    for (uint32_t s = 0u; s < 5u; ++s) {
        if (kInitGlobalTaps[s] >= init_global_base) {
            first_tail_slot = s;
            break;
        }
    }
    const uint32_t active_tail_tap_slots   = 5u - first_tail_slot;
    const uint32_t runtime_tail_max_cols   = (target_n_layer == 52u) ? 512u : static_cast<uint32_t>(kHeadTapMaxCols);
    const size_t   runtime_tail_slot_bytes = size_t(runtime_tail_max_cols) * kHeadTapColBytes;
    const size_t   tail_tap_bytes          = size_t(active_tail_tap_slots) * runtime_tail_slot_bytes + kTailH51DecodeCols * kHeadTapColBytes;
    const uint64_t total_direct_needed =
        total_wbuf_bytes + kDf2KvBufBytes + kDf2WorkBufBytes + tail_tap_bytes;
    if (available_direct_bytes < total_direct_needed + (48ull << 20)) {
        return false;
    }

    // Balance the 197.34 MiB BF16 selector codebooks across L1/L2 HostCached Direct-RAM UMA and Flexible RAM
    // so BOTH PS5 system reserves remain strictly satisfied simultaneously on Dual-PS5 Tail and 52L Standalone:
    //   - Direct RAM reserve >= 1,760 MiB on 24L Tail when slot 79 (98.66 MiB) is in Direct UMA & slots 80..81 (98.68 MiB) in Flexible RAM
    //   - Flexible RAM reserve >= 264 MiB (~292..323 MiB free when slots 80..81 = 98.68 MiB are placed in Flexible RAM)
    const uint64_t split_off =
        (parsed_slots[79].rel_offset == 0ull &&
         parsed_slots[79].nbytes <= parsed_slots[80].rel_offset &&
         parsed_slots[80].rel_offset < hdr.cpu_payload_bytes)
            ? parsed_slots[80].rel_offset
            : 0ull;
    uint64_t direct_cpu_bytes = 0ull;
    if (target_n_layer == 52u && available_direct_bytes >= total_direct_needed + hdr.cpu_payload_bytes + (1760ull << 20)) {
        direct_cpu_bytes = hdr.cpu_payload_bytes;
    } else if (split_off > 0ull && available_direct_bytes >= total_direct_needed + split_off + (64ull << 20)) {
        // Balanced 50/50 Direct-UMA + Flexible-RAM codebook split (slot 79 = 98.66 MiB Direct, slots 80..81 = 98.68 MiB Flex)
        // preserves >= 145..480 MiB Direct RAM AND >= 289..295 MiB Flexible RAM on both 48L Tail and 52L 128K Standalone!
        direct_cpu_bytes = split_off;
    }
    const uint64_t flex_cpu_bytes = hdr.cpu_payload_bytes - direct_cpu_bytes;

    void * cpu_mem = nullptr;
    const size_t cpu_map_bytes = (size_t(flex_cpu_bytes) + 16383ull) & ~size_t(16383ull);
    bool cpu_is_mmap = false;
    if (flex_cpu_bytes > 0ull) {
#if !defined(_WIN32)
        void * mm = ::mmap(nullptr, cpu_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mm != MAP_FAILED && mm != nullptr) {
            cpu_mem = mm;
            cpu_is_mmap = true;
        }
#endif
        if (!cpu_mem) {
            if (::posix_memalign(&cpu_mem, 64u, size_t(flex_cpu_bytes)) != 0 || !cpu_mem) {
                return false;
            }
        }
    }
    auto free_cpu_mem = [&]() noexcept {
        if (!cpu_mem) return;
#if !defined(_WIN32)
        if (cpu_is_mmap) {
            (void)::munmap(cpu_mem, cpu_map_bytes);
            cpu_mem = nullptr;
            return;
        }
#endif
        ::free(cpu_mem);
        cpu_mem = nullptr;
    };

    std::array<vk_buffer, kDf2NumWeightBufs> w_bufs;
    vk_buffer k_buf, wk_buf, tp_buf, cb_buf;
    auto destroy_all_vk = [&]() noexcept {
        if (cb_buf) ggml_vk_destroy_buffer(cb_buf);
        if (tp_buf) ggml_vk_destroy_buffer(tp_buf);
        if (wk_buf) ggml_vk_destroy_buffer(wk_buf);
        if (k_buf)  ggml_vk_destroy_buffer(k_buf);
        for (auto & wb : w_bufs) {
            if (wb) ggml_vk_destroy_buffer(wb);
        }
    };

    try {
        qwen_ensure_gdn_pipelines(ctx);
        vk_device & dev = ctx->device;

        for (uint32_t b = 0u; b < kDf2NumWeightBufs; ++b) {
            w_bufs[b] = ggml_vk_create_buffer_check(
                dev,
                wbuf_bytes[b],
                vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                    vk::MemoryPropertyFlagBits::eHostCoherent,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            if (!w_bufs[b] || !w_bufs[b]->ptr) {
                destroy_all_vk();
                free_cpu_mem();
                return false;
            }
        }
        k_buf = ggml_vk_create_buffer_check(
            dev,
            kDf2KvBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        wk_buf = ggml_vk_create_buffer_check(
            dev,
            kDf2WorkBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        tp_buf = ggml_vk_create_buffer_check(
            dev,
            tail_tap_bytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent);
        if (direct_cpu_bytes > 0ull) {
            cb_buf = ggml_vk_create_buffer_check(
                dev,
                size_t(direct_cpu_bytes),
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                    vk::MemoryPropertyFlagBits::eHostCached,
                vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                    vk::MemoryPropertyFlagBits::eHostCoherent);
        }

        if (!k_buf || !wk_buf || !wk_buf->ptr || !tp_buf || !tp_buf->ptr ||
            (direct_cpu_bytes > 0ull && (!cb_buf || !cb_buf->ptr))) {
            destroy_all_vk();
            free_cpu_mem();
            return false;
        }

        // 1. Stream each of the 79 GPU slots directly into its assigned Direct-RAM UMA weight buffer in 2 MiB chunks
        for (uint32_t i = 0u; i < kDf2GpuSlotCount; ++i) {
            const auto & s = parsed_slots[i];
            uint8_t * slot_dst = static_cast<uint8_t *>(w_bufs[slot_bidx[i]]->ptr) + slot_loff[i];
            uint64_t done_s = 0ull;
            while (done_s < s.nbytes) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(2ull << 20, s.nbytes - done_s));
                const ssize_t got = ::pread(fd, slot_dst + done_s, chunk, off_t(hdr.gpu_file_offset + s.rel_offset + done_s));
                if (got <= 0) {
                    destroy_all_vk();
                    free_cpu_mem();
                    return false;
                }
                done_s += uint64_t(got);
            }
        }

        // 2. Stream 197.34 MiB CPU codebook section across Direct HostCached UMA [0..direct_cpu_bytes)
        //    and Flexible RAM [direct_cpu_bytes..cpu_payload_bytes)
        uint8_t * direct_cpu_dst = (direct_cpu_bytes > 0ull) ? static_cast<uint8_t *>(cb_buf->ptr) : nullptr;
        uint8_t * flex_cpu_dst   = (flex_cpu_bytes > 0ull)   ? static_cast<uint8_t *>(cpu_mem)     : nullptr;
        {
            uint64_t done = 0ull;
            while (done < direct_cpu_bytes) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(2ull << 20, direct_cpu_bytes - done));
                const ssize_t got = ::pread(fd, direct_cpu_dst + done, chunk, off_t(hdr.cpu_file_offset + done));
                if (got <= 0) {
                    destroy_all_vk();
                    free_cpu_mem();
                    return false;
                }
                done += uint64_t(got);
            }
            done = 0ull;
            while (done < flex_cpu_bytes) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(2ull << 20, flex_cpu_bytes - done));
                const ssize_t got = ::pread(fd, flex_cpu_dst + done, chunk, off_t(hdr.cpu_file_offset + direct_cpu_bytes + done));
                if (got <= 0) {
                    destroy_all_vk();
                    free_cpu_mem();
                    return false;
                }
                done += uint64_t(got);
            }
        }

        // 3. Multi-threaded 4-worker in-place SOA4 transpose across all 36 IQ4_XS slots in w_bufs[1..6]!
        struct Df2Soa4Job {
            uint8_t * buf_base;
            size_t    buf_cap;
            uint64_t  rel_off;
            uint32_t  r4_begin;
            uint32_t  r4_count;
            uint32_t  nblk_row;
            size_t    row4_bytes;
        };
        std::vector<Df2Soa4Job> jobs;
        jobs.reserve(256);
        for (uint32_t i = 0u; i < kDf2GpuSlotCount; ++i) {
            const auto & s = parsed_slots[i];
            const uint32_t gtype = s.flags_type & 0xFFFFu;
            if (gtype != uint32_t(GGML_TYPE_IQ4_XS)) continue;
            if ((s.ncols & 511u) != 0u || (s.nrows & 3u) != 0u) {
                destroy_all_vk();
                free_cpu_mem();
                return false;
            }
            const uint32_t nblk_row = s.ncols / 256u;
            const size_t   r4_bytes = size_t(nblk_row) * 136ull * 4ull;
            const uint32_t total_r4 = s.nrows / 4u;
            constexpr uint32_t kJobR4 = 256u;
            uint8_t * bbase = static_cast<uint8_t *>(w_bufs[slot_bidx[i]]->ptr);
            const size_t bcap = wbuf_bytes[slot_bidx[i]];
            for (uint32_t r0 = 0u; r0 < total_r4; r0 += kJobR4) {
                jobs.push_back(Df2Soa4Job{
                    bbase,
                    bcap,
                    slot_loff[i],
                    r0,
                    std::min<uint32_t>(kJobR4, total_r4 - r0),
                    nblk_row,
                    r4_bytes
                });
            }
        }

        std::atomic<size_t> next_job{0};
        auto worker_fn = [&]() {
            std::vector<uint8_t> sc_in(16u * (33280u / 256u) * 136u * 4u);
            std::vector<uint8_t> sc_out(sc_in.size());
            while (true) {
                const size_t j = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (j >= jobs.size()) break;
                const Df2Soa4Job & jb = jobs[j];
                constexpr uint32_t kSubR4 = 16u;
                for (uint32_t sub = 0u; sub < jb.r4_count; sub += kSubR4) {
                    const uint32_t n_r4 = std::min<uint32_t>(kSubR4, jb.r4_count - sub);
                    const size_t boff = size_t(jb.rel_off) + size_t(jb.r4_begin + sub) * jb.row4_bytes;
                    const size_t slen = size_t(n_r4) * jb.row4_bytes;
                    qwen_wc_stream_copy_span(sc_in.data(), jb.buf_base, boff, slen, jb.buf_cap);
                    for (uint32_t g = 0u; g < n_r4; ++g) {
                        qwen_transpose_iq4_xs_4rows(
                            sc_in.data() + size_t(g) * jb.row4_bytes,
                            sc_out.data() + size_t(g) * jb.row4_bytes,
                            jb.nblk_row);
                    }
                    std::memcpy(jb.buf_base + boff, sc_out.data(), slen);
                }
            }
            _mm_sfence();
        };
        std::array<std::thread, 3> ths;
        for (auto & t : ths) t = std::thread(worker_fn);
        worker_fn();
        for (auto & t : ths) if (t.joinable()) t.join();

        std::memset(wk_buf->ptr, 0, kDf2WorkBufBytes);
        g_glim_dflash2.sl_base_bits.fill(0ull);
        uint16_t * init_grp_u16 = reinterpret_cast<uint16_t *>(
            static_cast<float *>(wk_buf->ptr) + kDf2WorkShortlistF32);
        for (uint32_t i = 0u; i < kGlimmerEagleStaticShortlistGroups; ++i) {
            const uint16_t g = kGlimmerEagleBaseRow4Groups[i];
            init_grp_u16[i] = g;
            g_glim_dflash2.sl_base_bits[g >> 6u] |= (1ull << (g & 63u));
        }
        g_glim_dflash2.sl_live_bits = g_glim_dflash2.sl_base_bits;
        qwen_df2_reset_dynamic_shortlist_meta_unlocked();
        std::memset(tp_buf->ptr, 0, tail_tap_bytes);
        if (k_buf->ptr) {
            std::memset(k_buf->ptr, 0, kDf2KvBufBytes);
        }
        _mm_mfence();

        {
            std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
            g_glim_dflash2.cmd_pool.init(dev, dev->compute_queue.get());
            g_glim_dflash2.subctx = ggml_vk_create_temporary_context(g_glim_dflash2.cmd_pool);
            ggml_vk_ctx_begin(dev, g_glim_dflash2.subctx);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            g_glim_dflash2.subctx->s->buffer->buf.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb }, {}, {});
            ggml_vk_ctx_end(g_glim_dflash2.subctx);
            ggml_vk_submit(g_glim_dflash2.subctx, dev->fence);
            VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_dflash2_upload", dev);
            dev->device.resetFences({ dev->fence });
            ggml_vk_command_pool_cleanup(dev, g_glim_dflash2.cmd_pool);
        }

        g_glim_dflash2.vk_be = vk_be;
        g_glim_dflash2.vk_ctx = ctx;
        g_glim_dflash2.target_output = target_output;
        g_glim_dflash2.target_tok_embd = target_tok_embd;
        g_glim_dflash2.target_n_layer = target_n_layer;
        g_glim_dflash2.tail_first_tap_slot = first_tail_slot;
        g_glim_dflash2.tail_max_tap_cols = runtime_tail_max_cols;
        g_glim_dflash2.tail_tap_slot_bytes = runtime_tail_slot_bytes;
        g_glim_dflash2.n_vocab = static_cast<uint32_t>(target_output->ne[1]);
        for (uint32_t b = 0u; b < kDf2NumWeightBufs; ++b) {
            g_glim_dflash2.weight_bufs[b] = std::move(w_bufs[b]);
        }
        g_glim_dflash2.slot_buf_idx = slot_bidx;
        g_glim_dflash2.slot_local_off = slot_loff;
        g_glim_dflash2.kv_buf = std::move(k_buf);
        g_glim_dflash2.work_buf = std::move(wk_buf);
        g_glim_dflash2.tail_tap_buf = std::move(tp_buf);
        g_glim_dflash2.cpu_blob_vk_buf = std::move(cb_buf);
        g_glim_dflash2.total_direct_bytes = total_direct_needed + direct_cpu_bytes;
        g_glim_dflash2.total_flexible_bytes = flex_cpu_bytes;
        g_glim_dflash2.cpu_blob = flex_cpu_dst;
        g_glim_dflash2.cpu_blob_map_bytes = (flex_cpu_bytes > 0ull) ? cpu_map_bytes : 0u;
        g_glim_dflash2.cpu_blob_is_mmap = (flex_cpu_bytes > 0ull) && cpu_is_mmap;
        auto cpu_slot_ptr = [&](uint32_t s_idx) -> const uint8_t * {
            const uint64_t roff = parsed_slots[s_idx].rel_offset;
            if (roff < direct_cpu_bytes) {
                return direct_cpu_dst + roff;
            }
            return flex_cpu_dst + (roff - direct_cpu_bytes);
        };
        g_glim_dflash2.pred_codebook_bf16 = reinterpret_cast<const uint16_t *>(cpu_slot_ptr(79));
        g_glim_dflash2.succ_codebook_bf16 = reinterpret_cast<const uint16_t *>(cpu_slot_ptr(80));
        g_glim_dflash2.mask_embd_f32      = reinterpret_cast<const float *>(cpu_slot_ptr(81));
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(g_glim_dflash2.cached_mask_embd.data()),
            reinterpret_cast<const uint8_t *>(g_glim_dflash2.mask_embd_f32),
            0u,
            6656ull * sizeof(float),
            6656ull * sizeof(float));
        g_glim_dflash2.slots = parsed_slots;
        qwen_df2_detect_contiguous_qkv(g_glim_dflash2);
        g_glim_dflash2.req_gen = 1u;
        g_glim_dflash2.kv_min_pos = 1;
        g_glim_dflash2.kv_max_pos = 0;
        g_glim_dflash2.loaded = true;
        return true;
    } catch (...) {
        destroy_all_vk();
        free_cpu_mem();
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_is_ready() noexcept {
    return g_glim_dflash2.loaded;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_reset_kv() noexcept {
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    if (!g_glim_dflash2.loaded) return;
    g_glim_dflash2.dual_half_ring_mode = false;
    g_glim_dflash2.active_half_slot    = 0u;
    if (++g_glim_dflash2.saved_slot_req_gen[0] >= 2047u) {
        g_glim_dflash2.saved_slot_req_gen[0] = 1u;
        if (g_glim_dflash2.kv_buf && g_glim_dflash2.kv_buf->ptr) {
            std::memset(
                static_cast<uint32_t *>(g_glim_dflash2.kv_buf->ptr) + 13107200u,
                0,
                2560u * sizeof(uint32_t));
            _mm_sfence();
        }
    }
    if (++g_glim_dflash2.saved_slot_req_gen[1] >= 4094u || g_glim_dflash2.saved_slot_req_gen[1] < 2048u) {
        g_glim_dflash2.saved_slot_req_gen[1] = 2048u;
        if (g_glim_dflash2.kv_buf && g_glim_dflash2.kv_buf->ptr) {
            std::memset(
                static_cast<uint32_t *>(g_glim_dflash2.kv_buf->ptr) + 13107200u + 1280u,
                0,
                1280u * sizeof(uint32_t));
            _mm_sfence();
        }
    }
    g_glim_dflash2.req_gen = g_glim_dflash2.saved_slot_req_gen[0];
    g_glim_dflash2.kv_min_pos = 1;
    g_glim_dflash2.kv_max_pos = 0;
    g_glim_dflash2.saved_slot_min_pos[0] = 1;
    g_glim_dflash2.saved_slot_max_pos[0] = 0;
    g_glim_dflash2.saved_slot_min_pos[1] = 1;
    g_glim_dflash2.saved_slot_max_pos[1] = 0;
    g_glim_dflash2.sl_live_bits = g_glim_dflash2.sl_base_bits;
    qwen_df2_reset_dynamic_shortlist_meta_unlocked();
    g_glim_dflash2.idle_la.clear();
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_set_slot_mode(
    uint32_t slot_idx,
    bool dual_half_ring,
    bool reset_slot) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded) return;
    df.saved_slot_req_gen[df.active_half_slot] = df.req_gen;
    df.saved_slot_min_pos[df.active_half_slot] = df.kv_min_pos;
    df.saved_slot_max_pos[df.active_half_slot] = df.kv_max_pos;

    const uint32_t dst_slot = dual_half_ring ? (slot_idx & 1u) : 0u;
    const bool mode_changed = (df.dual_half_ring_mode != dual_half_ring) || (df.active_half_slot != dst_slot);
    df.dual_half_ring_mode = dual_half_ring;
    df.active_half_slot    = dst_slot;
    if (mode_changed) {
        df.idle_la.clear();
    }
    if (reset_slot) {
        const uint32_t gen_lo = (dst_slot == 0u) ? 1u    : 2048u;
        const uint32_t gen_hi = (dst_slot == 0u) ? 2047u : 4094u;
        uint32_t g = df.saved_slot_req_gen[dst_slot] + 1u;
        if (g < gen_lo || g >= gen_hi) {
            g = gen_lo;
            if (df.kv_buf && df.kv_buf->ptr) {
                uint32_t * tag_u32 = static_cast<uint32_t *>(df.kv_buf->ptr) + 13107200u;
                if (dual_half_ring) {
                    std::memset(tag_u32 + dst_slot * 1280u, 0, 1280u * sizeof(uint32_t));
                } else {
                    std::memset(tag_u32, 0, 2560u * sizeof(uint32_t));
                }
                _mm_sfence();
            }
        }
        df.saved_slot_req_gen[dst_slot] = g;
        df.saved_slot_min_pos[dst_slot] = 1;
        df.saved_slot_max_pos[dst_slot] = 0;
    }
    df.req_gen    = df.saved_slot_req_gen[dst_slot];
    df.kv_min_pos = df.saved_slot_min_pos[dst_slot];
    df.kv_max_pos = df.saved_slot_max_pos[dst_slot];
}

// Migrate live full-ring [0..2560) KV entries of the active single-request stream (Slot 0)
// in-place into half-ring 0 [0..1280) with a fresh generation tag, enabling 0ms dynamic
// in-flight join of a 2nd concurrent request into half-ring 1 [1280..2560)!
extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_migrate_to_half_ring0() noexcept {
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.kv_buf || !df.kv_buf->ptr) return;
    if (df.dual_half_ring_mode && df.active_half_slot == 0u) return;

    const uint32_t old_gen = df.req_gen;
    uint32_t new_gen = df.saved_slot_req_gen[0] + 1u;
    if (new_gen < 1u || new_gen >= 2047u) new_gen = 1u;
    uint32_t * kv_u32  = static_cast<uint32_t *>(df.kv_buf->ptr);
    uint32_t * tag_u32 = kv_u32 + 13107200u;

    int32_t new_min = 1;
    int32_t new_max = 0;
    if (df.kv_max_pos >= df.kv_min_pos && df.kv_max_pos >= 0) {
        const int32_t start_p = std::max<int32_t>(std::max<int32_t>(0, df.kv_min_pos), df.kv_max_pos - 1214);
        const uint32_t old_tag_hi = old_gen << 20u;
        const uint32_t new_tag_hi = new_gen << 20u;
        constexpr uint32_t kSlotU32 = 8u * 64u; // 512 u32 = 2,048 B per (layer, slot)
        // Clear target half-ring 0 tags after recording valid slots so stale slots are never visible
        std::array<uint8_t, 1280u> valid_dst{};
        for (int32_t p = start_p; p <= df.kv_max_pos; ++p) {
            const uint32_t src_slot = static_cast<uint32_t>(p) % 2560u;
            const uint32_t expect   = old_tag_hi | (static_cast<uint32_t>(p) & 0xFFFFFu);
            if (tag_u32[src_slot] != expect) continue;
            const uint32_t dst_slot = static_cast<uint32_t>(p) % 1280u;
            if (src_slot != dst_slot) {
                for (uint32_t il = 0u; il < 5u; ++il) {
                    const size_t base_k = (size_t(il) * 2560ull) * kSlotU32;
                    std::memcpy(kv_u32 + base_k + size_t(dst_slot) * kSlotU32,
                                kv_u32 + base_k + size_t(src_slot) * kSlotU32,
                                kSlotU32 * sizeof(uint32_t));
                    const size_t base_v = 6553600ull + base_k;
                    std::memcpy(kv_u32 + base_v + size_t(dst_slot) * kSlotU32,
                                kv_u32 + base_v + size_t(src_slot) * kSlotU32,
                                kSlotU32 * sizeof(uint32_t));
                }
            }
            tag_u32[dst_slot] = new_tag_hi | (static_cast<uint32_t>(p) & 0xFFFFFu);
            valid_dst[dst_slot] = 1u;
            if (new_max < new_min) { new_min = p; new_max = p; }
            else { if (p < new_min) new_min = p; if (p > new_max) new_max = p; }
        }
        for (uint32_t s = 0u; s < 1280u; ++s) {
            if (!valid_dst[s]) tag_u32[s] = 0u;
        }
        _mm_sfence();
    } else {
        std::memset(tag_u32, 0, 1280u * sizeof(uint32_t));
        _mm_sfence();
    }
    df.dual_half_ring_mode   = true;
    df.active_half_slot      = 0u;
    df.req_gen               = new_gen;
    df.kv_min_pos            = new_min;
    df.kv_max_pos            = new_max;
    df.saved_slot_req_gen[0] = new_gen;
    df.saved_slot_min_pos[0] = new_min;
    df.saved_slot_max_pos[0] = new_max;
    df.idle_la.clear();
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_observe_tokens(
    const int32_t * ids, uint32_t n_ids) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    qwen_df2_observe_tokens_unlocked(ids, n_ids);
}

// Observe `ids[0..n_ids-1]` into `sl_live_bits` and return how many were ALREADY covered by `sl_live_bits`
// BEFORE insertion — enabling zero-overhead online Shortlist-vs-Full LM Head auto-calibration on Tail!
extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_dflash2_observe_and_count_hits(
    const int32_t * ids, uint32_t n_ids) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !ids || n_ids == 0u) return 0u;
    uint32_t hits = 0u;
    for (uint32_t i = 0u; i < n_ids; ++i) {
        const int32_t tid = ids[i];
        if (tid < 0 || uint32_t(tid) >= df.n_vocab) continue;
        const uint32_t g = uint32_t(tid) >> 2u;
        if ((df.sl_live_bits[g >> 6u] & (1ull << (g & 63u))) != 0ull) {
            ++hits;
        }
    }
    qwen_df2_observe_tokens_unlocked(ids, n_ids);
    return hits;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_trim_kv(int32_t new_len) noexcept {
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded) return;
    if (new_len <= 0) {
        df.idle_la.clear();
    } else {
        if (df.idle_la.pass_a.anchor_pos > new_len) df.idle_la.pass_a.valid = false;
        if (df.idle_la.pass_b.anchor_pos > new_len) df.idle_la.pass_b.valid = false;
        if (df.idle_la.pass_c.anchor_pos > new_len) df.idle_la.pass_c.valid = false;
    }
    const uint32_t ring_mod  = df.dual_half_ring_mode ? 1280u : 2560u;
    const uint32_t ring_base = df.dual_half_ring_mode ? (df.active_half_slot * 1280u) : 0u;
    if (new_len <= 0) {
        if (df.kv_max_pos >= df.kv_min_pos && df.kv_buf && df.kv_buf->ptr) {
            uint32_t * tag_u32 = static_cast<uint32_t *>(df.kv_buf->ptr) + 13107200u + ring_base;
            std::memset(tag_u32, 0, ring_mod * sizeof(uint32_t));
            _mm_sfence();
        }
        df.kv_min_pos = 1;
        df.kv_max_pos = 0;
        df.saved_slot_min_pos[df.active_half_slot] = 1;
        df.saved_slot_max_pos[df.active_half_slot] = 0;
        return;
    }
    if (df.kv_max_pos >= new_len) {
        if (df.kv_buf && df.kv_buf->ptr) {
            uint32_t * tag_u32 = static_cast<uint32_t *>(df.kv_buf->ptr) + 13107200u;
            const int32_t clr_beg = std::max<int32_t>(new_len, std::max<int32_t>(0, df.kv_max_pos - int32_t(ring_mod - 1u)));
            for (int32_t p = clr_beg; p <= df.kv_max_pos; ++p) {
                tag_u32[ring_base + (static_cast<uint32_t>(p) % ring_mod)] = 0u;
            }
            _mm_sfence();
        }
        df.kv_max_pos = new_len - 1;
        if (df.kv_min_pos > df.kv_max_pos) {
            df.kv_min_pos = 1;
            df.kv_max_pos = 0;
        }
        df.saved_slot_min_pos[df.active_half_slot] = df.kv_min_pos;
        df.saved_slot_max_pos[df.active_half_slot] = df.kv_max_pos;
    }
}

namespace {

#pragma pack(push, 1)
struct GlimmerDf2KvSnapHeader {
    char     magic[8];          // "MGDF2KV1"
    uint32_t version;           // 1
    int32_t  kv_min_pos;
    int32_t  kv_max_pos;
    uint32_t n_records;         // 0 .. 2048
    uint32_t sl_words;          // 790
    uint64_t sl_bits[790];      // sl_live_bits
};
static_assert(sizeof(GlimmerDf2KvSnapHeader) == 6348, "GlimmerDf2KvSnapHeader size");
#pragma pack(pop)

// Per valid token record across 5 DFlash-2 layers:
//   int32_t pos (4 B)
//   K: 5 layers * 32 blocks * 34 B (Q8_0) = 5,440 B
//   V: 5 layers * 32 blocks * 18 B (Q4_0) = 2,880 B
//   Total = 8,324 B / token (<= 16.26 MiB for full 2,048-token SWA window).
static constexpr size_t kDf2SnapLayerKBytes = 32ull * 34ull; // 1,088 B
static constexpr size_t kDf2SnapLayerVBytes = 32ull * 18ull; //   576 B
static constexpr size_t kDf2SnapRecordBytes = sizeof(int32_t) + 5ull * (kDf2SnapLayerKBytes + kDf2SnapLayerVBytes); // 8,324 B

static inline uint16_t qwen_df2_f32_to_f16(float f) noexcept {
#if defined(__F16C__)
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
#else
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = int32_t((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x00800000u) >> uint32_t(1 - exp);
        return uint16_t(sign | ((mant + 0x00001000u) >> 13u));
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    mant += 0x00001000u;
    if (mant & 0x00800000u) {
        mant = 0u;
        if (++exp >= 31) return uint16_t(sign | 0x7C00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10u) | (mant >> 13u));
#endif
}

static inline float qwen_df2_f16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
#else
    const uint32_t sign = uint32_t(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03FFu;
            out = sign | (uint32_t(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

static inline void qwen_df2_unpack_fp16x2_1024(const uint32_t * src_u32, float * dst_f32) noexcept {
#if defined(__AVX2__) && defined(__F16C__)
    for (uint32_t i = 0u; i < 512u; i += 4u) {
        const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_u32 + i));
        _mm256_storeu_ps(dst_f32 + 2u * i, _mm256_cvtph_ps(h8));
    }
#else
    for (uint32_t i = 0u; i < 512u; ++i) {
        const uint32_t w = src_u32[i];
        dst_f32[2u * i + 0u] = qwen_df2_f16_to_f32(uint16_t(w & 0xFFFFu));
        dst_f32[2u * i + 1u] = qwen_df2_f16_to_f32(uint16_t(w >> 16u));
    }
#endif
}

static inline void qwen_df2_pack_fp16x2_1024(const float * src_f32, uint32_t * dst_u32) noexcept {
#if defined(__AVX2__) && defined(__F16C__)
    for (uint32_t i = 0u; i < 512u; i += 4u) {
        const __m256 v = _mm256_loadu_ps(src_f32 + 2u * i);
        const __m128i h8 = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_u32 + i), h8);
    }
#else
    for (uint32_t i = 0u; i < 512u; ++i) {
        const uint32_t lo = qwen_df2_f32_to_f16(src_f32[2u * i + 0u]);
        const uint32_t hi = qwen_df2_f32_to_f16(src_f32[2u * i + 1u]);
        dst_u32[i] = lo | (hi << 16u);
    }
#endif
}

static inline void qwen_df2_quant_q8_1024(const float * src, uint8_t * dst) noexcept {
    for (uint32_t b = 0u; b < 32u; ++b) {
        const float * sb = src + b * 32u;
        uint8_t * db = dst + b * 34u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float a = std::fabs(sb[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const uint16_t dh = qwen_df2_f32_to_f16(d);
        const float d_rt = qwen_df2_f16_to_f32(dh);
        const float id = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
        std::memcpy(db, &dh, sizeof(uint16_t));
        int8_t * qs = reinterpret_cast<int8_t *>(db + 2u);
        for (uint32_t j = 0u; j < 32u; ++j) {
            int v = static_cast<int>(std::nearbyintf(sb[j] * id));
            if (v < -127) v = -127;
            if (v >  127) v =  127;
            qs[j] = static_cast<int8_t>(v);
        }
    }
}

static inline void qwen_df2_dequant_q8_1024(const uint8_t * src, float * dst) noexcept {
    for (uint32_t b = 0u; b < 32u; ++b) {
        const uint8_t * sb = src + b * 34u;
        float * db = dst + b * 32u;
        uint16_t dh = 0u;
        std::memcpy(&dh, sb, sizeof(uint16_t));
        const float d = qwen_df2_f16_to_f32(dh);
        const int8_t * qs = reinterpret_cast<const int8_t *>(sb + 2u);
        for (uint32_t j = 0u; j < 32u; ++j) {
            db[j] = static_cast<float>(qs[j]) * d;
        }
    }
}

static inline void qwen_df2_quant_q4_1024(const float * src, uint8_t * dst) noexcept {
    for (uint32_t b = 0u; b < 32u; ++b) {
        const float * sb = src + b * 32u;
        uint8_t * db = dst + b * 18u;
        float max_abs = 0.0f;
        float max_val = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float v = sb[j];
            const float av = std::fabs(v);
            if (av > max_abs) {
                max_abs = av;
                max_val = v;
            }
        }
        const float d = max_val / -8.0f;
        const uint16_t dh = qwen_df2_f32_to_f16(d);
        const float d_rt = qwen_df2_f16_to_f32(dh);
        const float id = (d_rt != 0.0f) ? (1.0f / d_rt) : 0.0f;
        std::memcpy(db, &dh, sizeof(uint16_t));
        uint8_t * qs = db + 2u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            int q0 = static_cast<int>(sb[j] * id + 8.5f);
            int q1 = static_cast<int>(sb[j + 16u] * id + 8.5f);
            q0 = (q0 < 0) ? 0 : ((q0 > 15) ? 15 : q0);
            q1 = (q1 < 0) ? 0 : ((q1 > 15) ? 15 : q1);
            qs[j] = static_cast<uint8_t>(q0 | (q1 << 4u));
        }
    }
}

static inline void qwen_df2_dequant_q4_1024(const uint8_t * src, float * dst) noexcept {
    for (uint32_t b = 0u; b < 32u; ++b) {
        const uint8_t * sb = src + b * 18u;
        float * db = dst + b * 32u;
        uint16_t dh = 0u;
        std::memcpy(&dh, sb, sizeof(uint16_t));
        const float d = qwen_df2_f16_to_f32(dh);
        const uint8_t * qs = sb + 2u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t qp = qs[j];
            db[j]       = (static_cast<int>(qp & 0x0Fu) - 8) * d;
            db[j + 16u] = (static_cast<int>(qp >> 4u)   - 8) * d;
        }
    }
}

} // namespace

// Stage 3B (Plan 10) + Wave 2 Plan 8: Export / Import full 5-layer DFlash-2 SWA-2560 KV ring (trailing <= 2048 tokens,
// Q8_0 K + Q4_0 V = 8,324 B/tok, <= 16.26 MiB/slot) + full dynamic vocabulary shortlist bitset (`sl_live_bits`).
// Pass `dst == nullptr` to query an upper-bound byte capacity before writing.
static constexpr int32_t kDf2SnapWindowTokens = 2048;

extern "C" __attribute__((visibility("default"))) size_t qwen_glim_dflash2_export_kv_snapshot(
    uint8_t * dst, size_t cap) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.kv_buf || !df.kv_buf->ptr) return 0u;

    const int32_t eff_min = (df.kv_min_pos <= df.kv_max_pos)
        ? std::max<int32_t>(df.kv_min_pos, std::max<int32_t>(0, df.kv_max_pos - (kDf2SnapWindowTokens - 1)))
        : 1;
    const uint32_t max_cands = (eff_min <= df.kv_max_pos)
        ? static_cast<uint32_t>(df.kv_max_pos - eff_min + 1)
        : 0u;
    if (!dst) {
        return sizeof(GlimmerDf2KvSnapHeader) + size_t(max_cands) * kDf2SnapRecordBytes;
    }
    if (cap < sizeof(GlimmerDf2KvSnapHeader)) return 0u;

    _mm_mfence();
    const uint8_t * kv_bytes = static_cast<const uint8_t *>(df.kv_buf->ptr);
    alignas(64) uint32_t tag_stage[2560];
    qwen_wc_stream_copy_span(
        reinterpret_cast<uint8_t *>(tag_stage),
        kv_bytes,
        13107200ull * sizeof(uint32_t),
        2560ull * sizeof(uint32_t),
        kDf2KvBufBytes);

    GlimmerDf2KvSnapHeader hdr{};
    std::memcpy(hdr.magic, "MGDF2KV1", 8u);
    hdr.version    = 1u;
    hdr.kv_min_pos = df.kv_min_pos;
    hdr.kv_max_pos = df.kv_max_pos;
    hdr.n_records  = 0u;
    hdr.sl_words   = 790u;
    std::memcpy(hdr.sl_bits, df.sl_live_bits.data(), sizeof(hdr.sl_bits));

    int32_t valid_pos[kDf2SnapWindowTokens];
    uint32_t n_valid = 0u;
    if (eff_min <= df.kv_max_pos) {
        for (int32_t p = eff_min; p <= df.kv_max_pos && n_valid < uint32_t(kDf2SnapWindowTokens); ++p) {
            const uint32_t slot = static_cast<uint32_t>(p) % 2560u;
            const uint32_t want_tag = (df.req_gen << 20u) | (static_cast<uint32_t>(p) & 0xFFFFFu);
            if (tag_stage[slot] == want_tag) {
                valid_pos[n_valid++] = p;
            }
        }
    }
    const size_t total_out = sizeof(GlimmerDf2KvSnapHeader) + size_t(n_valid) * kDf2SnapRecordBytes;
    if (total_out > cap) return 0u;

    if (n_valid > 0u) {
        hdr.n_records  = n_valid;
        hdr.kv_min_pos = valid_pos[0];
        hdr.kv_max_pos = valid_pos[n_valid - 1u];

        // Write per-record position headers first
        for (uint32_t r = 0u; r < n_valid; ++r) {
            uint8_t * rec_base = dst + sizeof(GlimmerDf2KvSnapHeader) + size_t(r) * kDf2SnapRecordBytes;
            std::memcpy(rec_base, &valid_pos[r], sizeof(int32_t));
        }

        // Bulk burst-copy [eff_min .. df.kv_max_pos] ring span once per layer (1..2 WC streaming spans instead of 10*N!)
        const uint32_t span_len = static_cast<uint32_t>(df.kv_max_pos - eff_min + 1); // <= 512
        const uint32_t start_slot = static_cast<uint32_t>(eff_min) % 2560u;
        const uint32_t first_seg  = std::min<uint32_t>(span_len, 2560u - start_slot);
        const uint32_t second_seg = span_len - first_seg;
        std::vector<uint32_t> layer_k_stage(size_t(span_len) * 512ull);
        std::vector<uint32_t> layer_v_stage(size_t(span_len) * 512ull);
        alignas(32) float tmp_f32[1024];

        for (uint32_t il = 0u; il < 5u; ++il) {
            const size_t layer_base_b = size_t(il) * 2560ull * 512ull * sizeof(uint32_t);
            const size_t v_base_b     = 6553600ull * sizeof(uint32_t) + layer_base_b;
            qwen_wc_stream_copy_span(
                reinterpret_cast<uint8_t *>(layer_k_stage.data()),
                kv_bytes,
                layer_base_b + size_t(start_slot) * 512ull * sizeof(uint32_t),
                size_t(first_seg) * 512ull * sizeof(uint32_t),
                kDf2KvBufBytes);
            qwen_wc_stream_copy_span(
                reinterpret_cast<uint8_t *>(layer_v_stage.data()),
                kv_bytes,
                v_base_b + size_t(start_slot) * 512ull * sizeof(uint32_t),
                size_t(first_seg) * 512ull * sizeof(uint32_t),
                kDf2KvBufBytes);
            if (second_seg > 0u) {
                qwen_wc_stream_copy_span(
                    reinterpret_cast<uint8_t *>(layer_k_stage.data() + size_t(first_seg) * 512ull),
                    kv_bytes,
                    layer_base_b,
                    size_t(second_seg) * 512ull * sizeof(uint32_t),
                    kDf2KvBufBytes);
                qwen_wc_stream_copy_span(
                    reinterpret_cast<uint8_t *>(layer_v_stage.data() + size_t(first_seg) * 512ull),
                    kv_bytes,
                    v_base_b,
                    size_t(second_seg) * 512ull * sizeof(uint32_t),
                    kDf2KvBufBytes);
            }

            const size_t il_off = sizeof(int32_t) + size_t(il) * (kDf2SnapLayerKBytes + kDf2SnapLayerVBytes);
            for (uint32_t r = 0u; r < n_valid; ++r) {
                const uint32_t rel = static_cast<uint32_t>(valid_pos[r] - eff_min);
                uint8_t * rec_il = dst + sizeof(GlimmerDf2KvSnapHeader) + size_t(r) * kDf2SnapRecordBytes + il_off;
                qwen_df2_unpack_fp16x2_1024(layer_k_stage.data() + size_t(rel) * 512ull, tmp_f32);
                qwen_df2_quant_q8_1024(tmp_f32, rec_il);
                qwen_df2_unpack_fp16x2_1024(layer_v_stage.data() + size_t(rel) * 512ull, tmp_f32);
                qwen_df2_quant_q4_1024(tmp_f32, rec_il + kDf2SnapLayerKBytes);
            }
        }
    } else {
        hdr.kv_min_pos = 1;
        hdr.kv_max_pos = 0;
    }
    std::memcpy(dst, &hdr, sizeof(hdr));
    return total_out;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_import_kv_snapshot(
    const uint8_t * src, size_t len) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.kv_buf || !df.kv_buf->ptr || !df.work_buf || !df.work_buf->ptr ||
        !src || len < sizeof(GlimmerDf2KvSnapHeader)) {
        return false;
    }
    GlimmerDf2KvSnapHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (std::memcmp(hdr.magic, "MGDF2KV1", 8u) != 0 ||
        hdr.version != 1u || hdr.sl_words != 790u || hdr.n_records > 2048u ||
        len != sizeof(GlimmerDf2KvSnapHeader) + size_t(hdr.n_records) * kDf2SnapRecordBytes) {
        return false;
    }

    uint32_t * kv_u32  = static_cast<uint32_t *>(df.kv_buf->ptr);
    uint32_t * tag_u32 = kv_u32 + 13107200u;
    if (++df.req_gen >= 4095u) {
        df.req_gen = 1u;
        std::memset(tag_u32, 0, 2560u * sizeof(uint32_t));
    }
    df.idle_la.clear();

    // Restore base + dynamic shortlist bitset & GPU row4_group table
    df.sl_live_bits = df.sl_base_bits;
    qwen_df2_reset_dynamic_shortlist_meta_unlocked();
    uint16_t * grp_u16 = reinterpret_cast<uint16_t *>(
        static_cast<float *>(df.work_buf->ptr) + kDf2WorkShortlistF32);
    for (uint32_t w = 0u; w < 790u; ++w) {
        uint64_t dyn = hdr.sl_bits[w] & ~df.sl_base_bits[w];
        while (dyn != 0ull && df.sl_active_groups < kDf2ShortlistMaxGrps) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(dyn));
            const uint32_t g = w * 64u + b;
            if ((g << 2u) < df.n_vocab && g < GlimmerDFlash2VkState::kDf2TotalVocabGroups) {
                const uint32_t slot = df.sl_active_groups++;
                const uint16_t dslot = static_cast<uint16_t>(slot - kGlimmerEagleStaticShortlistGroups);
                df.sl_live_bits[w] |= (1ull << b);
                grp_u16[slot] = static_cast<uint16_t>(g);
                df.sl_grp_to_dslot[g] = dslot;
                df.sl_dyn_freq[dslot] = 1u;
                df.sl_dyn_last[dslot] = ++df.sl_obs_tick;
            }
            dyn &= (dyn - 1ull);
        }
    }

    size_t off = sizeof(GlimmerDf2KvSnapHeader);
    alignas(32) float tmp_f32[1024];
    alignas(32) uint32_t stage_u32[512];
    int32_t min_p = 1;
    int32_t max_p = 0;

    for (uint32_t r = 0u; r < hdr.n_records; ++r) {
        int32_t p = 0;
        std::memcpy(&p, src + off, sizeof(int32_t));
        off += sizeof(int32_t);
        if (p < 0) return false;
        const uint32_t slot = static_cast<uint32_t>(p) % 2560u;
        for (uint32_t il = 0u; il < 5u; ++il) {
            const size_t k_u32_off = (size_t(il) * 2560ull + slot) * 512ull;
            qwen_df2_dequant_q8_1024(src + off, tmp_f32);
            off += kDf2SnapLayerKBytes;
            qwen_df2_pack_fp16x2_1024(tmp_f32, stage_u32);
            std::memcpy(kv_u32 + k_u32_off, stage_u32, 512ull * sizeof(uint32_t));

            const size_t v_u32_off = 6553600ull + k_u32_off;
            qwen_df2_dequant_q4_1024(src + off, tmp_f32);
            off += kDf2SnapLayerVBytes;
            qwen_df2_pack_fp16x2_1024(tmp_f32, stage_u32);
            std::memcpy(kv_u32 + v_u32_off, stage_u32, 512ull * sizeof(uint32_t));
        }
        tag_u32[slot] = (df.req_gen << 20u) | (static_cast<uint32_t>(p) & 0xFFFFFu);
        if (r == 0u || p < min_p) min_p = p;
        if (r == 0u || p > max_p) max_p = p;
    }

    if (hdr.n_records > 0u) {
        df.kv_min_pos = min_p;
        df.kv_max_pos = max_p;
    } else {
        df.kv_min_pos = 1;
        df.kv_max_pos = 0;
    }
    _mm_mfence();

    if (df.vk_ctx && df.vk_ctx->device) {
        vk_device & dev = df.vk_ctx->device;
        std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
        try {
            if (!df.subctx) {
                df.subctx = ggml_vk_create_temporary_context(
                    df.cmd_pool.pool ? df.cmd_pool : dev->compute_queue->cmd_pool);
            }
            ggml_vk_ctx_begin(dev, df.subctx);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            df.subctx->s->buffer->buf.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb }, {}, {});
            ggml_vk_ctx_end(df.subctx);
            ggml_vk_submit(df.subctx, dev->fence);
            VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_df2_kv_import", dev);
            dev->device.resetFences({ dev->fence });
            if (df.cmd_pool.pool) {
                ggml_vk_command_pool_cleanup(dev, df.cmd_pool);
            }
        } catch (...) {
            df.subctx.reset();
        }
    }
    return true;
}

// Inject `n_tok` committed target tokens into DFlash-2's 5-layer SWA-2560 KV ring.
// - On Dual-PS5 Tail (target_n_layer == 24): `head_taps_3x6656` holds [x_1, x_13, x_25] ([3*6656, n_tok] F32),
//   while [x_37, x_49] are read directly from `tail_tap_buf` at column offset `tail_col_offset`!
// - On Standalone (target_n_layer == 52): `head_taps_3x6656` may be nullptr and all 5 taps come from `tail_tap_buf`.
static bool qwen_glim_dflash2_inject_kv_impl(
    int32_t pos_base,
    uint32_t n_tok,
    const float * head_taps_3x6656,
    uint32_t tail_col_offset,
    const uint32_t * col_indices,
    const float * host_taps_5x6656 = nullptr) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.vk_ctx || !df.vk_ctx->device || pos_base < 0 || n_tok == 0u) {
        return false;
    }
    static constexpr int kGlobalTaps[5] = {1, 13, 25, 37, 49};
    const int global_base = (df.target_n_layer < 52u) ? (52 - int(df.target_n_layer)) : 0;
    if (!host_taps_5x6656) {
        uint32_t max_req_col = 0u;
        if (col_indices) {
            for (uint32_t i = 0u; i < n_tok; ++i) {
                if (col_indices[i] >= df.tail_max_tap_cols) return false;
                max_req_col = std::max<uint32_t>(max_req_col, col_indices[i] + 1u);
            }
        } else {
            if (tail_col_offset + n_tok > df.tail_max_tap_cols) return false;
            max_req_col = tail_col_offset + n_tok;
        }
        uint32_t req_tail_mask = 0u;
        for (uint32_t s = 0u; s < 5u; ++s) {
            if (kGlobalTaps[s] >= global_base) {
                req_tail_mask |= (1u << s);
                if (df.tail_captured_cols[s] < max_req_col) return false;
            }
        }
        if ((df.tail_captured_mask & req_tail_mask) != req_tail_mask) {
            return false;
        }
        if (df.target_n_layer < 52u && !head_taps_3x6656) {
            return false;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    _mm_mfence();
    float * work_f32 = static_cast<float *>(df.work_buf->ptr);
    const float * tail_f32 = (!host_taps_5x6656 && df.tail_tap_buf)
        ? static_cast<const float *>(df.tail_tap_buf->ptr)
        : nullptr;
    if (!work_f32 || (!host_taps_5x6656 && !tail_f32)) return false;

    ggml_backend_vk_context * ctx = df.vk_ctx;
    vk_device & dev = ctx->device;
    qwen_ensure_gdn_pipelines(ctx);

    auto w_sub = [&](uint32_t slot) -> vk_subbuffer {
        return { df.weight_bufs[df.slot_buf_idx[slot]], df.slot_local_off[slot], size_t(df.slots[slot].nbytes) };
    };
    auto w_u32_off = [&](uint32_t slot) -> uint32_t {
        return static_cast<uint32_t>(df.slot_local_off[slot] / sizeof(uint32_t));
    };
    const vk_subbuffer b_all_w = { df.weight_bufs[0], 0u, df.weight_bufs[0]->size };
    const vk_subbuffer b_work  = { df.work_buf, 0u, df.work_buf->size };
    const vk_subbuffer b_kv    = { df.kv_buf, 0u, df.kv_buf->size };

    constexpr uint32_t kSubMax = 32u;
    const bool gpu_direct_tail_slots = (!host_taps_5x6656 && bool(df.tail_tap_buf));
    for (uint32_t off = 0u; off < n_tok; off += kSubMax) {
        const uint32_t m = std::min<uint32_t>(kSubMax, n_tok - off);
        if (host_taps_5x6656) {
            float * cat_dst = work_f32 + kDf2WorkTapCatF32;
            std::memcpy(
                cat_dst,
                host_taps_5x6656 + size_t(off) * 33280ull,
                size_t(m) * 33280ull * sizeof(float));
            _mm_sfence();
        } else if (global_base > 0) {
            // Plan B: Stage only Head taps (s < global_base) from L1/L2-cached CPU RAM;
            // Tail taps [x_37, x_49] stay in GDDR6 and are copied via GPU cmd.copyBuffer (0 CPU WC reads!).
            float * cat_dst = work_f32 + kDf2WorkTapCatF32;
            for (uint32_t c = 0u; c < m; ++c) {
                float * col_dst = cat_dst + size_t(c) * 33280ull;
                for (uint32_t s = 0u; s < 5u; ++s) {
                    if (kGlobalTaps[s] < global_base) {
                        const float * src_s = head_taps_3x6656 + size_t(off + c) * 19968ull + size_t(s) * 6656ull;
                        std::memcpy(col_dst + size_t(s) * 6656ull, src_s, 6656ull * sizeof(float));
                    }
                }
            }
            _mm_sfence();
        }

        std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
        const uint32_t saved_ds_idx = ctx->descriptor_set_idx;
        const uint32_t saved_ds_req = ctx->pipeline_descriptor_set_requirements;
        if (ctx->descriptor_sets.size() >= 4000u) {
            ctx->descriptor_set_idx = 3600u;
            ctx->pipeline_descriptor_set_requirements = 3600u;
        } else {
            ctx->descriptor_set_idx = 0u;
            ctx->pipeline_descriptor_set_requirements = 0u;
        }

        try {
            if (!df.subctx) {
                df.subctx = ggml_vk_create_temporary_context(df.cmd_pool.pool ? df.cmd_pool : dev->compute_queue->cmd_pool);
            }
            vk_context & subctx = df.subctx;
            ggml_vk_ctx_begin(dev, subctx);
            vk::CommandBuffer & cmd = subctx->s->buffer->buf;

            if (gpu_direct_tail_slots) {
                vk::MemoryBarrier mb_tr_pre(
                    vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
                    vk::AccessFlagBits::eTransferRead);
                cmd.pipelineBarrier(
                    vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
                    vk::PipelineStageFlagBits::eTransfer,
                    {}, { mb_tr_pre }, {}, {});
                vk::BufferCopy copy_regs[5u * kSubMax];
                uint32_t n_reg = 0u;
                const size_t dst_cat_base = size_t(kDf2WorkTapCatF32) * sizeof(float);
                for (uint32_t c = 0u; c < m; ++c) {
                    const uint32_t src_col = col_indices ? col_indices[off + c] : (tail_col_offset + off + c);
                    const size_t dst_col_off = dst_cat_base + size_t(c) * 33280ull * sizeof(float);
                    for (uint32_t s = 0u; s < 5u; ++s) {
                        if (kGlobalTaps[s] >= global_base) {
                            const size_t src_off =
                                df.tail_slot_byte_offset(s) + size_t(src_col) * kHeadTapColBytes;
                            copy_regs[n_reg++] = vk::BufferCopy(
                                src_off,
                                dst_col_off + size_t(s) * kHeadTapColBytes,
                                kHeadTapColBytes);
                        }
                    }
                }
                if (n_reg > 0u) {
                    cmd.copyBuffer(df.tail_tap_buf->buffer, df.work_buf->buffer, n_reg, copy_regs);
                }
                const vk::AccessFlags src_acc = (global_base > 0)
                    ? (vk::AccessFlagBits::eHostWrite | vk::AccessFlagBits::eTransferWrite)
                    : vk::AccessFlagBits::eTransferWrite;
                const vk::PipelineStageFlags src_stg = (global_base > 0)
                    ? (vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer)
                    : vk::PipelineStageFlagBits::eTransfer;
                vk::MemoryBarrier mb_dma(src_acc, vk::AccessFlagBits::eShaderRead);
                cmd.pipelineBarrier(
                    src_stg,
                    vk::PipelineStageFlagBits::eComputeShader,
                    {}, { mb_dma }, {}, {});
            } else {
                vk::MemoryBarrier mb_h(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
                cmd.pipelineBarrier(
                    vk::PipelineStageFlagBits::eHost,
                    vk::PipelineStageFlagBits::eComputeShader,
                    {}, { mb_h }, {}, {});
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
            auto req_ds_n = [&](vk_pipeline & p, uint32_t cnt) {
                _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
                    ctx, p, cnt);
            };
            req_ds_n(g_qwen_gdn_pipes.glim_dflash2_ops, 6u);

            // 1. fc.weight [33280 -> 6656] @ tap_cat
            qwen_df2_dispatch_iq4_matmul(
                ctx, subctx, w_sub(0u), 33280u, 6656u,
                b_work, kDf2WorkTapCatF32, 33280u,
                b_work, kDf2WorkInpLF32, 6656u, m);
            barrier_cs();

            // 2. inp_g = hidden_norm(fc_out)
            {
                QwenGlimDflash2OpsPushConstants pc_hn{
                    0u, m, 6656u, 0u,
                    kDf2WorkInpLF32, w_u32_off(1u), 0u,
                    kDf2WorkNormedF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_hn, { m, 1u, 1u });
                barrier_cs();
            }

            // 3. Concurrently project K & V across all 5 layers (single barrier across 5 fused K+V matmuls!),
            //    then concurrently write all 5 layers into generation-tagged SWA-2560 KV ring!
            const uint32_t req_gen_bits = (df.req_gen & 0xFFFu) << 8u;
            for (uint32_t il = 0u; il < 5u; ++il) {
                const uint32_t lbase   = 4u + il * 15u;
                const uint32_t k_off_l = kDf2WorkLogitsF32 + il * 65536u;
                if (df.can_fuse_kv) {
                    const vk_subbuffer w_kv{
                        df.weight_bufs[df.slot_buf_idx[lbase + 4u]],
                        df.slot_local_off[lbase + 4u],
                        size_t(df.slots[lbase + 4u].nbytes + df.slots[lbase + 5u].nbytes)
                    };
                    qwen_df2_dispatch_iq4_matmul(
                        ctx, subctx, w_kv, 6656u, 2048u,
                        b_work, kDf2WorkNormedF32, 6656u,
                        b_work, k_off_l, 2048u, m);
                } else {
                    const uint32_t v_off_l = k_off_l + 32768u;
                    qwen_df2_dispatch_iq4_matmul(
                        ctx, subctx, w_sub(lbase + 4u), 6656u, 1024u,
                        b_work, kDf2WorkNormedF32, 6656u,
                        b_work, k_off_l, 1024u, m);
                    qwen_df2_dispatch_iq4_matmul(
                        ctx, subctx, w_sub(lbase + 5u), 6656u, 1024u,
                        b_work, kDf2WorkNormedF32, 6656u,
                        b_work, v_off_l, 1024u, m);
                }
            }
            barrier_cs();
            for (uint32_t il = 0u; il < 5u; ++il) {
                const uint32_t lbase   = 4u + il * 15u;
                const uint32_t k_off_l = kDf2WorkLogitsF32 + il * 65536u;
                const uint32_t v_off_l = kDf2WorkLogitsF32 + il * 65536u + 32768u;
                QwenGlimDflash2OpsPushConstants pc_kv{
                    3u, m, 0u,
                    (df.can_fuse_kv ? 3u : 1u) | df.ops_half_ring_flags() | (il << 4u) | req_gen_bits,
                    k_off_l, w_u32_off(lbase + 8u), v_off_l,
                    0u, 0u,
                    pos_base + int32_t(off)
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_kv }, pc_kv, { 2u, m, 1u });
            }

            ggml_vk_ctx_end(subctx);
            ggml_vk_submit(subctx, dev->fence);
            VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_dflash2_inject", dev);
            dev->device.resetFences({ dev->fence });
            if (df.cmd_pool.pool) {
                ggml_vk_command_pool_cleanup(dev, df.cmd_pool);
            } else {
                ggml_vk_queue_command_pools_cleanup(dev);
            }
        } catch (...) {
            df.subctx.reset();
            if (df.cmd_pool.pool) {
                try { ggml_vk_command_pool_cleanup(dev, df.cmd_pool); } catch (...) {}
            }
            ctx->descriptor_set_idx = saved_ds_idx;
            ctx->pipeline_descriptor_set_requirements = saved_ds_req;
            return false;
        }
        ctx->descriptor_set_idx = saved_ds_idx;
        ctx->pipeline_descriptor_set_requirements = saved_ds_req;
    }

    const int32_t end_pos = pos_base + int32_t(n_tok) - 1;
    if (df.kv_max_pos < df.kv_min_pos) {
        df.kv_min_pos = pos_base;
        df.kv_max_pos = end_pos;
    } else {
        if (pos_base < df.kv_min_pos) df.kv_min_pos = pos_base;
        if (end_pos > df.kv_max_pos)  df.kv_max_pos = end_pos;
    }
    const int32_t max_ring_win = df.dual_half_ring_mode ? 1215 : 2499;
    if (df.kv_max_pos - df.kv_min_pos > max_ring_win) {
        df.kv_min_pos = df.kv_max_pos - max_ring_win;
    }
    df.saved_slot_min_pos[df.active_half_slot] = df.kv_min_pos;
    df.saved_slot_max_pos[df.active_half_slot] = df.kv_max_pos;

    const uint64_t us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    df.inject_calls.fetch_add(1u, std::memory_order_relaxed);
    df.inject_tokens.fetch_add(n_tok, std::memory_order_relaxed);
    df.inject_us.fetch_add(us, std::memory_order_relaxed);
    return true;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_inject_kv(
    int32_t pos_base,
    uint32_t n_tok,
    const float * head_taps_3x6656,
    uint32_t tail_col_offset) noexcept
{
    return qwen_glim_dflash2_inject_kv_impl(pos_base, n_tok, head_taps_3x6656, tail_col_offset, nullptr);
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_inject_kv_cols(
    int32_t pos_base,
    uint32_t n_tok,
    const uint32_t * col_indices) noexcept
{
    return qwen_glim_dflash2_inject_kv_impl(pos_base, n_tok, nullptr, 0u, col_indices, nullptr);
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_inject_kv_tail_cols(
    int32_t pos_base,
    uint32_t n_tok,
    const float * head_taps_3x6656,
    const uint32_t * col_indices) noexcept
{
    return qwen_glim_dflash2_inject_kv_impl(pos_base, n_tok, head_taps_3x6656, 0u, col_indices, nullptr);
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_inject_kv_host5(
    int32_t pos_base,
    uint32_t n_tok,
    const float * host_taps_5x6656) noexcept
{
    if (!host_taps_5x6656) return false;
    return qwen_glim_dflash2_inject_kv_impl(pos_base, n_tok, nullptr, 0u, nullptr, host_taps_5x6656);
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_read_committed_taps5_f32(
    const uint32_t * col_indices,
    uint32_t n_tok,
    float * dst_5x6656) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.tail_tap_buf || !df.tail_tap_buf->ptr || !col_indices || n_tok == 0u ||
        n_tok > df.tail_max_tap_cols || !dst_5x6656) {
        return false;
    }
    constexpr uint32_t kNeedMask = 0x1Fu; // slots 0..4 = [x_1, x_13, x_25, x_37, x_49]
    if ((df.tail_captured_mask & kNeedMask) != kNeedMask) {
        return false;
    }
    const uint8_t * base = static_cast<const uint8_t *>(df.tail_tap_buf->ptr);
    const size_t cap = df.tail_tap_buf->size;
    _mm_mfence();
    for (uint32_t i = 0u; i < n_tok; ++i) {
        const uint32_t c = col_indices[i];
        for (uint32_t s = 0u; s < 5u; ++s) {
            if (c >= df.tail_captured_cols[s]) {
                return false;
            }
            qwen_wc_stream_copy_span(
                reinterpret_cast<uint8_t *>(dst_5x6656 + size_t(i) * 33280ull + size_t(s) * 6656ull),
                base,
                df.tail_slot_byte_offset(s) + size_t(c) * kHeadTapColBytes,
                kHeadTapColBytes,
                cap);
        }
    }
    return true;
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__)
__attribute__((target("avx2,f16c")))
static inline void qwen_df2_dequant_q8_0_row6656(const uint8_t * src, float * dst) noexcept {
    for (uint32_t b = 0u; b < 208u; ++b) {
        const uint8_t * in = src + size_t(b) * 34ull;
        uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, in, sizeof(d_f16));
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(d_f16))));
        const __m256 vd = _mm256_set1_ps(d);
        float * out = dst + (size_t(b) << 5u);
        const __m128i bytes_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 2u));
        const __m128i bytes_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 18u));
        _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes_lo)), vd));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes_lo, 8))), vd));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes_hi)), vd));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes_hi, 8))), vd));
    }
}
#else
static inline void qwen_df2_dequant_q8_0_row6656(const uint8_t * src, float * dst) noexcept {
    for (uint32_t b = 0u; b < 208u; ++b) {
        const uint8_t * in = src + size_t(b) * 34ull;
        uint16_t h = 0u;
        std::memcpy(&h, in, sizeof(h));
        const uint32_t sign = uint32_t(h & 0x8000u) << 16u;
        const uint32_t exp  = (h >> 10u) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t u = (exp == 0u) ? sign : ((exp == 31u) ? (sign | 0x7F800000u) : (sign | ((exp + 112u) << 23u) | (mant << 13u)));
        float d = 0.0f;
        std::memcpy(&d, &u, sizeof(float));
        const auto * qs = reinterpret_cast<const int8_t *>(in + 2u);
        for (uint32_t j = 0u; j < 32u; ++j) {
            dst[(b << 5u) + j] = float(qs[j]) * d;
        }
    }
}
#endif

static bool qwen_df2_read_anchor_embd_f32_unlocked(int32_t tok_id, float * dst6656) noexcept {
    auto & df = g_glim_dflash2;
    if (tok_id < 0 || uint32_t(tok_id) >= df.n_vocab || !dst6656) return false;
    if (!df.vault_mode) {
        return df.target_tok_embd != nullptr &&
               glimmer15_read_tok_embd_rows_f32(df.target_tok_embd, &tok_id, 1u, dst6656);
    }
    constexpr size_t kRowQ8Bytes = 208ull * 34ull; // 7,072 B
    constexpr uint32_t kRowsPerBuf = 34000u;
    const uint32_t bidx = uint32_t(tok_id) / kRowsPerBuf;
    const uint32_t lrow = uint32_t(tok_id) % kRowsPerBuf;
    if (bidx < df.vault_embd_bufs.size() && df.vault_embd_bufs[bidx] && df.vault_embd_bufs[bidx]->ptr) {
        alignas(32) uint8_t row_q8[kRowQ8Bytes];
        qwen_wc_stream_copy_span(
            row_q8,
            static_cast<const uint8_t *>(df.vault_embd_bufs[bidx]->ptr),
            size_t(lrow) * kRowQ8Bytes,
            kRowQ8Bytes,
            df.vault_embd_bufs[bidx]->size);
        qwen_df2_dequant_q8_0_row6656(row_q8, dst6656);
        return true;
    }
    if (df.vault_embd_fd >= 0) {
        alignas(32) uint8_t row_q8[kRowQ8Bytes];
        const off_t foff = off_t(df.vault_embd_offset + uint64_t(uint32_t(tok_id)) * kRowQ8Bytes);
        if (::pread(df.vault_embd_fd, row_q8, kRowQ8Bytes, foff) == ssize_t(kRowQ8Bytes)) {
            qwen_df2_dequant_q8_0_row6656(row_q8, dst6656);
            return true;
        }
    }
    return false;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_read_committed_eagle_taps_f32(
    const uint32_t * col_indices,
    uint32_t n_tok,
    float * dst_h1,
    float * dst_h25,
    float * dst_h51) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.tail_tap_buf || !df.tail_tap_buf->ptr || !col_indices || n_tok == 0u ||
        n_tok > kTailH51DecodeCols || !dst_h1 || !dst_h25 || !dst_h51) {
        return false;
    }
    constexpr uint32_t kNeedMask = (1u << 0u) | (1u << 2u) | (1u << 5u);
    if ((df.tail_captured_mask & kNeedMask) != kNeedMask) {
        return false;
    }
    const uint8_t * base = static_cast<const uint8_t *>(df.tail_tap_buf->ptr);
    const size_t cap = df.tail_tap_buf->size;
    _mm_mfence();
    for (uint32_t i = 0u; i < n_tok; ++i) {
        const uint32_t c = col_indices[i];
        if (c >= df.tail_captured_cols[0] || c >= df.tail_captured_cols[2] || c >= df.tail_captured_cols[5]) {
            return false;
        }
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(dst_h1 + size_t(i) * 6656ull),
            base,
            df.tail_slot_byte_offset(0u) + size_t(c) * kHeadTapColBytes,
            kHeadTapColBytes,
            cap);
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(dst_h25 + size_t(i) * 6656ull),
            base,
            df.tail_slot_byte_offset(2u) + size_t(c) * kHeadTapColBytes,
            kHeadTapColBytes,
            cap);
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(dst_h51 + size_t(i) * 6656ull),
            base,
            df.tail_slot_byte_offset(5u) + size_t(c) * kHeadTapColBytes,
            kHeadTapColBytes,
            cap);
    }
    return true;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_read_committed_h51_f32(
    const uint32_t * col_indices,
    uint32_t n_tok,
    float * dst_h51) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !df.tail_tap_buf || !df.tail_tap_buf->ptr || !col_indices || n_tok == 0u ||
        n_tok > kTailH51DecodeCols || !dst_h51) {
        return false;
    }
    if ((df.tail_captured_mask & (1u << 5u)) == 0u) {
        return false;
    }
    const uint8_t * base = static_cast<const uint8_t *>(df.tail_tap_buf->ptr);
    const size_t cap = df.tail_tap_buf->size;
    _mm_mfence();
    for (uint32_t i = 0u; i < n_tok; ++i) {
        const uint32_t c = col_indices[i];
        if (c >= df.tail_captured_cols[5]) {
            return false;
        }
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(dst_h51 + size_t(i) * 6656ull),
            base,
            df.tail_slot_byte_offset(5u) + size_t(c) * kHeadTapColBytes,
            kHeadTapColBytes,
            cap);
    }
    return true;
}

static constexpr uint32_t kDf2FlagStochWideTree  = (1u << 19u);
static constexpr uint32_t kDf2FlagShortlistLmh   = (1u << 20u);
static constexpr uint32_t kDf2FlagCapturePassA   = (1u << 21u);
static constexpr uint32_t kDf2FlagCapturePassB   = (1u << 22u);
static constexpr uint32_t kDf2FlagCapturePassC   = (1u << 23u);
static constexpr uint32_t kDf2FlagEmitPrefetch24 = (1u << 24u);

struct DFlash2FusedInjectArgs {
    int32_t          pos_base;
    uint32_t         n_tok;
    const float *    head_taps_3x6656;
    uint32_t         tail_col_offset;
    const uint32_t * col_indices;
    bool *           out_inject_ok;
};

struct DFlash2PassBPrefixArgs {
    uint32_t        prefix_na;
    const int32_t * prefix_a;
    uint32_t        match_branch = 0u;
};

// Run 5-Layer DFlash-2 Block-Diffusion from `anchor_tok_id` at `anchor_pos` (`B = clamp(block_len, 2, 16)`),
// returning 0..(B - 1) greedy candidate-selector-walked draft token IDs in `out_draft_ids`.
// When `fused_inj` is provided (`1 <= n_tok <= 16`), fuses `inject_kv` + `draft_block` into ONE single Vulkan
// CommandBuffer submission + ONE `waitForFences` roundtrip!
static uint32_t qwen_glim_dflash2_draft_block_impl(
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t block_len,
    float p_min,
    int32_t * out_draft_ids,
    int32_t * out_cands9,
    const int32_t * lattice_query9 = nullptr,
    int32_t * out_lattice4x21 = nullptr,
    uint32_t * inout_n_emit = nullptr,
    const DFlash2FusedInjectArgs * fused_inj = nullptr,
    const DFlash2PassBPrefixArgs * pass_b_args = nullptr) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (fused_inj && fused_inj->out_inject_ok) {
        *fused_inj->out_inject_ok = false;
    }
    if (out_cands9) {
        for (uint32_t i = 0u; i < 9u; ++i) out_cands9[i] = -1;
    }
    const bool exact_kv_lattice_mode = (lattice_query9 != nullptr && out_lattice4x21 != nullptr);
    const bool unmasked_prefix_pass  = exact_kv_lattice_mode && ((block_len & (1u << 19u)) != 0u);
    const bool capture_pass_a_mode   = !exact_kv_lattice_mode && ((block_len & kDf2FlagCapturePassA) != 0u);
    const bool capture_pass_c_slot   = !exact_kv_lattice_mode && !capture_pass_a_mode &&
                                       ((block_len & kDf2FlagCapturePassC) != 0u);
    const bool capture_pass_b_mode   = !exact_kv_lattice_mode && !capture_pass_a_mode &&
                                       (((block_len & kDf2FlagCapturePassB) != 0u) || capture_pass_c_slot) &&
                                       (pass_b_args != nullptr) && (pass_b_args->prefix_na >= 1u) &&
                                       (pass_b_args->prefix_na <= 7u) && (pass_b_args->prefix_a != nullptr);
    const bool req_shortlist_lmh     = ((block_len & kDf2FlagShortlistLmh) != 0u);
    const bool has_out_emb = df.vault_mode
        ? (bool(df.vault_out_w_buf) && ((df.vault_embd_bufs[0] && df.vault_embd_bufs[0]->ptr) || df.vault_embd_fd >= 0))
        : (df.target_output != nullptr && df.target_tok_embd != nullptr);
    if (!df.loaded || !df.vk_ctx || !df.vk_ctx->device || !has_out_emb ||
        !df.pred_codebook_bf16 || !df.succ_codebook_bf16 || !df.mask_embd_f32 ||
        anchor_tok_id < 0 || uint32_t(anchor_tok_id) >= df.n_vocab || anchor_pos < 1 ||
        (block_len & 0xFFu) < 2u || (!out_draft_ids && !exact_kv_lattice_mode && !capture_pass_b_mode)) {
        return 0u;
    }
    static constexpr int kGlobalTapsFused[5] = {1, 13, 25, 37, 49};
    const int global_base_inj = (df.target_n_layer < 52u) ? (52 - int(df.target_n_layer)) : 0;
    const bool do_fused_inj = (fused_inj != nullptr);
    if (do_fused_inj) {
        if (exact_kv_lattice_mode || fused_inj->pos_base < 0 ||
            fused_inj->n_tok == 0u || fused_inj->n_tok > 16u || !df.tail_tap_buf) {
            return 0u;
        }
        uint32_t max_req_col = 0u;
        if (fused_inj->col_indices) {
            for (uint32_t i = 0u; i < fused_inj->n_tok; ++i) {
                if (fused_inj->col_indices[i] >= df.tail_max_tap_cols) return 0u;
                max_req_col = std::max<uint32_t>(max_req_col, fused_inj->col_indices[i] + 1u);
            }
        } else {
            if (fused_inj->tail_col_offset + fused_inj->n_tok > df.tail_max_tap_cols) return 0u;
            max_req_col = fused_inj->tail_col_offset + fused_inj->n_tok;
        }
        uint32_t req_tail_mask = 0u;
        for (uint32_t s = 0u; s < 5u; ++s) {
            if (kGlobalTapsFused[s] >= global_base_inj) {
                req_tail_mask |= (1u << s);
                if (df.tail_captured_cols[s] < max_req_col) return 0u;
            }
        }
        if ((df.tail_captured_mask & req_tail_mask) != req_tail_mask) return 0u;
        if (df.target_n_layer < 52u && !fused_inj->head_taps_3x6656) return 0u;
    } else if (df.kv_max_pos < df.kv_min_pos) {
        return 0u;
    }
    const uint32_t raw_b           = block_len & 0xFFu;
    const uint32_t cap_draft       = (block_len >> 8u) & 0x7Fu;
    const bool force_linear_mode   = ((block_len & (1u << 18u)) != 0u);
    const bool tree16_mode         = ((block_len & (1u << 25u)) != 0u) && !force_linear_mode;
    const bool tree8_mode          = (((block_len & (1u << 16u)) != 0u) || tree16_mode) && !force_linear_mode;
    const bool remote_la_mode      = ((block_len & (1u << 17u)) != 0u);
    const bool emit_prefetch24     = !exact_kv_lattice_mode && !capture_pass_b_mode &&
                                     tree8_mode && !tree16_mode && ((block_len & kDf2FlagEmitPrefetch24) != 0u);
    if (raw_b < 2u) {
        return 0u;
    }
    const uint32_t lq_na = exact_kv_lattice_mode
        ? static_cast<uint32_t>(std::max<int32_t>(0, std::min<int32_t>(4, lattice_query9[1])))
        : 0u;
    if (unmasked_prefix_pass && lq_na == 0u) {
        return 0u;
    }
    const uint32_t n_unmasked = unmasked_prefix_pass
        ? (1u + lq_na)
        : (capture_pass_b_mode ? (1u + pass_b_args->prefix_na) : 1u);
    const uint32_t req_draft_cap = exact_kv_lattice_mode
        ? ((cap_draft >= 1u && cap_draft <= 4u) ? cap_draft : 4u)
        : 0u;
    // - Local primary console: exact `B = raw_b`.
    // - Tail Idle-Window Pass A (`capture_pass_a_mode`): `B = clamp(max(raw_b, 5), 2, 6)` (`N_CP <= 3` coop-LDS, 0 _c8 cliff!).
    // - Tail Idle-Window Pass B (`capture_pass_b_mode`): `[embd(root), embd(a_0..a_{na-1}), MASK x 4]` (`K_b = 4` `N_CP = 2` LM Head!).
    const uint32_t K_lat = unmasked_prefix_pass
        ? ((lq_na == 1u && lattice_query9[8] == -777) ? req_draft_cap : (1u + req_draft_cap))
        : std::max<uint32_t>(4u, lq_na + 1u);
    const uint32_t K_pass_b = capture_pass_b_mode
        ? std::min<uint32_t>(16u - n_unmasked, 4u)
        : 0u;
    const uint32_t B = exact_kv_lattice_mode
        ? (n_unmasked + K_lat)
        : (capture_pass_b_mode
            ? (n_unmasked + K_pass_b)
            : std::min<uint32_t>(16u, capture_pass_a_mode ? std::min<uint32_t>(6u, std::max<uint32_t>(raw_b, 5u)) : raw_b));
    const uint32_t eff_draft_cap = exact_kv_lattice_mode
        ? req_draft_cap
        : (capture_pass_b_mode
            ? K_pass_b
            : ((cap_draft >= 1u && cap_draft < (B - 1u)) ? cap_draft : (B - 1u)));
    const uint32_t K = exact_kv_lattice_mode
        ? K_lat
        : (capture_pass_b_mode ? K_pass_b : ((capture_pass_a_mode || emit_prefetch24 || tree16_mode) ? (B - 1u) : eff_draft_cap));
    const auto t0 = std::chrono::steady_clock::now();

    float * work_f32 = static_cast<float *>(df.work_buf->ptr);
    if (!work_f32) return 0u;

    // 1. Stage optional fused inject_kv Head taps into `kDf2WorkTapCatF32` AND draft block input embeddings
    //    `[unmasked_prefix_embds..., MASK_embd x K]` into `kDf2WorkInpLF32` (or second half `+16*6656` when fused!).
    if (do_fused_inj && global_base_inj > 0) {
        float * cat_dst = work_f32 + kDf2WorkTapCatF32;
        for (uint32_t c = 0u; c < fused_inj->n_tok; ++c) {
            float * col_dst = cat_dst + size_t(c) * 33280ull;
            for (uint32_t s = 0u; s < 5u; ++s) {
                if (kGlobalTapsFused[s] < global_base_inj) {
                    const float * src_s = fused_inj->head_taps_3x6656 + size_t(c) * 19968ull + size_t(s) * 6656ull;
                    std::memcpy(col_dst + size_t(s) * 6656ull, src_s, 6656ull * sizeof(float));
                }
            }
        }
    }
    const uint32_t inpl_stage_f32_off = do_fused_inj ? (kDf2WorkInpLF32 + 16u * 6656u) : kDf2WorkInpLF32;
    float * inpl_dst = work_f32 + inpl_stage_f32_off;
    if (!qwen_df2_read_anchor_embd_f32_unlocked(anchor_tok_id, inpl_dst)) {
        return 0u;
    }
    qwen_df2_observe_tokens_unlocked(&anchor_tok_id, 1u);
    int32_t last_unmasked_tok = anchor_tok_id;
    for (uint32_t u = 1u; u < n_unmasked; ++u) {
        const int32_t utok = capture_pass_b_mode ? pass_b_args->prefix_a[u - 1u] : lattice_query9[1u + u];
        if (utok < 0 || uint32_t(utok) >= df.n_vocab ||
            !qwen_df2_read_anchor_embd_f32_unlocked(utok, inpl_dst + size_t(u) * 6656ull)) {
            return 0u;
        }
        qwen_df2_observe_tokens_unlocked(&utok, 1u);
        last_unmasked_tok = utok;
    }
    for (uint32_t c = n_unmasked; c < B; ++c) {
        std::memcpy(inpl_dst + size_t(c) * 6656ull, df.cached_mask_embd.data(), 6656ull * sizeof(float));
    }
    _mm_sfence();

    ggml_backend_vk_context * ctx = df.vk_ctx;
    vk_device & dev = ctx->device;
    qwen_ensure_gdn_pipelines(ctx);

    auto w_sub = [&](uint32_t slot) -> vk_subbuffer {
        return { df.weight_bufs[df.slot_buf_idx[slot]], df.slot_local_off[slot], size_t(df.slots[slot].nbytes) };
    };
    auto w_u32_off = [&](uint32_t slot) -> uint32_t {
        return static_cast<uint32_t>(df.slot_local_off[slot] / sizeof(uint32_t));
    };
    const vk_subbuffer b_all_w = { df.weight_bufs[0], 0u, df.weight_bufs[0]->size };
    const vk_subbuffer b_work  = { df.work_buf, 0u, df.work_buf->size };
    const vk_subbuffer b_kv    = { df.kv_buf, 0u, df.kv_buf->size };
    const vk_subbuffer b_out_w = df.vault_mode
        ? vk_subbuffer{ df.vault_out_w_buf, 0u, df.vault_out_w_buf->size }
        : _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, df.target_output, false);
    if (!b_out_w.buffer || (!df.vault_mode && get_misalign_bytes(ctx, df.target_output) != 0u)) {
        return 0u;
    }

    int32_t next_kv_min = df.kv_min_pos;
    int32_t next_kv_max = df.kv_max_pos;
    if (do_fused_inj) {
        const int32_t end_pos = fused_inj->pos_base + int32_t(fused_inj->n_tok) - 1;
        if (next_kv_max < next_kv_min) {
            next_kv_min = fused_inj->pos_base;
            next_kv_max = end_pos;
        } else {
            if (fused_inj->pos_base < next_kv_min) next_kv_min = fused_inj->pos_base;
            if (end_pos > next_kv_max)             next_kv_max = end_pos;
        }
        if (next_kv_max - next_kv_min >= 2500) {
            next_kv_min = next_kv_max - 2499;
        }
    }
    const int32_t eff_max_kv = std::min<int32_t>(next_kv_max, anchor_pos - 1);
    const int32_t eff_min_kv = std::max<int32_t>(next_kv_min, anchor_pos - 2047);
    const uint32_t req_tag   = (df.req_gen & 0xFFFu) << 20u;
    const bool use_gpu_pairwise =
        !exact_kv_lattice_mode &&
        bool(df.cpu_blob_vk_buf) &&
        (df.total_flexible_bytes == 0ull) &&
        (K >= 1u && K <= 16u) &&
        ((df.slots[79].rel_offset & 7ull) == 0ull) &&
        ((df.slots[80].rel_offset & 7ull) == 0ull);
    const uint32_t pw_out_f32_off = use_gpu_pairwise ? (kDf2WorkTop16OutF32 - K * 256u) : 0u;

    std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
    const uint32_t saved_ds_idx = ctx->descriptor_set_idx;
    const uint32_t saved_ds_req = ctx->pipeline_descriptor_set_requirements;
    if (ctx->descriptor_sets.size() >= 4000u) {
        ctx->descriptor_set_idx = 3600u;
        ctx->pipeline_descriptor_set_requirements = 3600u;
    } else {
        ctx->descriptor_set_idx = 0u;
        ctx->pipeline_descriptor_set_requirements = 0u;
    }

    try {
        if (!df.subctx) {
            df.subctx = ggml_vk_create_temporary_context(df.cmd_pool.pool ? df.cmd_pool : dev->compute_queue->cmd_pool);
        }
        vk_context & subctx = df.subctx;
        ggml_vk_ctx_begin(dev, subctx);
        vk::CommandBuffer & cmd = subctx->s->buffer->buf;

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
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
            ctx, g_qwen_gdn_pipes.glim_dflash2_ops, do_fused_inj ? 58u : 50u);
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
            ctx, g_qwen_gdn_pipes.glim_dflash2_attn, 5u);

        if (do_fused_inj) {
            const uint32_t m_inj = fused_inj->n_tok;
            vk::MemoryBarrier mb_tr_pre(
                vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eTransferRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eTransfer,
                {}, { mb_tr_pre }, {}, {});
            vk::BufferCopy copy_regs[5u * 16u];
            uint32_t n_reg = 0u;
            const size_t dst_cat_base = size_t(kDf2WorkTapCatF32) * sizeof(float);
            for (uint32_t c = 0u; c < m_inj; ++c) {
                const uint32_t src_col = fused_inj->col_indices ? fused_inj->col_indices[c] : (fused_inj->tail_col_offset + c);
                const size_t dst_col_off = dst_cat_base + size_t(c) * 33280ull * sizeof(float);
                for (uint32_t s = 0u; s < 5u; ++s) {
                    if (kGlobalTapsFused[s] >= global_base_inj) {
                        const size_t src_off = df.tail_slot_byte_offset(s) + size_t(src_col) * kHeadTapColBytes;
                        copy_regs[n_reg++] = vk::BufferCopy(
                            src_off,
                            dst_col_off + size_t(s) * kHeadTapColBytes,
                            kHeadTapColBytes);
                    }
                }
            }
            if (n_reg > 0u) {
                cmd.copyBuffer(df.tail_tap_buf->buffer, df.work_buf->buffer, n_reg, copy_regs);
            }
            vk::MemoryBarrier mb_ht(
                vk::AccessFlagBits::eHostWrite | vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eShaderRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb_ht }, {}, {});

            qwen_df2_dispatch_iq4_matmul(
                ctx, subctx, w_sub(0u), 33280u, 6656u,
                b_work, kDf2WorkTapCatF32, 33280u,
                b_work, kDf2WorkInpLF32, 6656u, m_inj);
            barrier_cs();

            {
                QwenGlimDflash2OpsPushConstants pc_hn{
                    0u, m_inj, 6656u, 0u,
                    kDf2WorkInpLF32, w_u32_off(1u), 0u,
                    kDf2WorkNormedF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_hn, { m_inj, 1u, 1u });
                barrier_cs();
            }

            const uint32_t req_gen_bits = (df.req_gen & 0xFFFu) << 8u;
            for (uint32_t il = 0u; il < 5u; ++il) {
                const uint32_t lbase   = 4u + il * 15u;
                const uint32_t k_off_l = kDf2WorkLogitsF32 + il * 65536u;
                if (df.can_fuse_kv) {
                    const vk_subbuffer w_kv{
                        df.weight_bufs[df.slot_buf_idx[lbase + 4u]],
                        df.slot_local_off[lbase + 4u],
                        size_t(df.slots[lbase + 4u].nbytes + df.slots[lbase + 5u].nbytes)
                    };
                    qwen_df2_dispatch_iq4_matmul(
                        ctx, subctx, w_kv, 6656u, 2048u,
                        b_work, kDf2WorkNormedF32, 6656u,
                        b_work, k_off_l, 2048u, m_inj);
                } else {
                    const uint32_t v_off_l = k_off_l + 32768u;
                    qwen_df2_dispatch_iq4_matmul(
                        ctx, subctx, w_sub(lbase + 4u), 6656u, 1024u,
                        b_work, kDf2WorkNormedF32, 6656u,
                        b_work, k_off_l, 1024u, m_inj);
                    qwen_df2_dispatch_iq4_matmul(
                        ctx, subctx, w_sub(lbase + 5u), 6656u, 1024u,
                        b_work, kDf2WorkNormedF32, 6656u,
                        b_work, v_off_l, 1024u, m_inj);
                }
            }
            barrier_cs();
            for (uint32_t il = 0u; il < 5u; ++il) {
                const uint32_t lbase   = 4u + il * 15u;
                const uint32_t k_off_l = kDf2WorkLogitsF32 + il * 65536u;
                const uint32_t v_off_l = kDf2WorkLogitsF32 + il * 65536u + 32768u;
                QwenGlimDflash2OpsPushConstants pc_kv{
                    3u, m_inj, 0u,
                    (df.can_fuse_kv ? 3u : 1u) | df.ops_half_ring_flags() | (il << 4u) | req_gen_bits,
                    k_off_l, w_u32_off(lbase + 8u), v_off_l,
                    0u, 0u,
                    fused_inj->pos_base
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_kv }, pc_kv, { 2u, m_inj, 1u });
            }
        } else {
            vk::MemoryBarrier mb_h(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb_h }, {}, {});
        }

        // Initial Layer 0 input_layernorm(inpl_stage) -> kDf2WorkNormedF32
        // Overlaps directly with `pc_kv` 5-layer KV ring writes when `do_fused_inj` is active (0 copyBuffer / 0 eTransfer barriers)!
        {
            QwenGlimDflash2OpsPushConstants pc_n0{
                0u, B, 6656u, 0u,
                inpl_stage_f32_off, w_u32_off(4u), 0u,
                kDf2WorkNormedF32, 0u, 0
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                { b_work, b_all_w, b_work, b_work }, pc_n0, { B, 1u, 1u });
            barrier_cs();
        }

        const uint32_t b_col4_groups = (B + 5u) / 6u;
        for (uint32_t il = 0u; il < 5u; ++il) {
            const uint32_t lbase = 4u + il * 15u;

            // a) attn_dynamic = attn_conv.kernel_proj [6656 -> 1664] @ noise_norm
            {
                QwenGlimDflash2OpsPushConstants pc_ad{
                    1u, B, 1664u, 0u,
                    kDf2WorkNormedF32, w_u32_off(lbase + 2u), 0u,
                    kDf2WorkConvDynF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_ad, { 416u, b_col4_groups, 1u });
                barrier_cs();
            }

            // b) attn_conv_in = dflash2_conv(noise_norm, attn_dynamic, attn_conv.base_kernel, side=0)
            {
                QwenGlimDflash2OpsPushConstants pc_ac0{
                    2u, B, 6656u, 0u,
                    kDf2WorkNormedF32, w_u32_off(lbase + 1u), kDf2WorkConvDynF32,
                    kDf2WorkConvBufF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_ac0, { 26u, B, 1u });
                barrier_cs();
            }

            // c) Fused single-dispatch Q+K+V [6656->6144] (when contiguous in weight_bufs; 1x X read, -10 dispatches/call!)
            if (df.can_fuse_qkv) {
                const vk_subbuffer w_qkv{
                    df.weight_bufs[df.slot_buf_idx[lbase + 3u]],
                    df.slot_local_off[lbase + 3u],
                    size_t(df.slots[lbase + 3u].nbytes + df.slots[lbase + 4u].nbytes + df.slots[lbase + 5u].nbytes)
                };
                qwen_df2_dispatch_iq4_matmul(
                    ctx, subctx, w_qkv, 6656u, 6144u,
                    b_work, kDf2WorkConvBufF32, 6656u,
                    b_work, kDf2WorkGateTmpF32, 6144u, B);
            } else {
                qwen_df2_dispatch_iq4_matmul(
                    ctx, subctx, w_sub(lbase + 3u), 6656u, 4096u,
                    b_work, kDf2WorkConvBufF32, 6656u,
                    b_work, kDf2WorkQF32, 4096u, B);
                qwen_df2_dispatch_iq4_matmul(
                    ctx, subctx, w_sub(lbase + 4u), 6656u, 1024u,
                    b_work, kDf2WorkConvBufF32, 6656u,
                    b_work, kDf2WorkKF32, 1024u, B);
                qwen_df2_dispatch_iq4_matmul(
                    ctx, subctx, w_sub(lbase + 5u), 6656u, 1024u,
                    b_work, kDf2WorkConvBufF32, 6656u,
                    b_work, kDf2WorkVF32, 1024u, B);
            }
            barrier_cs();

            // d) 32 Q + 8 K 128-dim RMSNorm + NEOX rotate_half RoPE (theta = 500000.0)
            {
                QwenGlimDflash2OpsPushConstants pc_qkr{
                    3u, B, w_u32_off(lbase + 8u), df.can_fuse_qkv ? 2u : 0u,
                    df.can_fuse_qkv ? kDf2WorkGateTmpF32 : kDf2WorkQF32, w_u32_off(lbase + 7u), kDf2WorkKF32,
                    kDf2WorkQRopeF32, kDf2WorkKRopeF32,
                    anchor_pos
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_qkr, { 10u, B, 1u });
                barrier_cs();
            }

            // e) Non-causal SWA-2048 context ring + bidirectional block GQA-4 attention (4 GQA heads/WG -> -75% KV ring reads!)
            {
                QwenGlimDflash2AttnPushConstants pc_at{
                    (df.can_fuse_qkv ? (il | (6144u << 8u)) : il) | df.attn_half_ring_flags(),
                    B, anchor_pos, eff_min_kv, eff_max_kv, req_tag,
                    kDf2WorkQRopeF32, kDf2WorkKRopeF32,
                    df.can_fuse_qkv ? (kDf2WorkGateTmpF32 + 5120u) : kDf2WorkVF32,
                    kDf2WorkAttnOutF32
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_attn,
                    { b_work, b_work, b_kv, b_work }, pc_at, { 32u, B, 1u });
                barrier_cs();
            }

            // f) o_proj [4096 -> 6656] @ attn_out
            qwen_df2_dispatch_iq4_matmul(
                ctx, subctx, w_sub(lbase + 6u), 4096u, 6656u,
                b_work, kDf2WorkAttnOutF32, 4096u,
                b_work, kDf2WorkConvBufF32, 6656u, B);
            barrier_cs();

            // g) attn_conv_out = dflash2_conv(o_out, attn_dynamic, attn_conv.base_kernel, side=1)
            {
                QwenGlimDflash2OpsPushConstants pc_ac1{
                    2u, B, 6656u, 1u,
                    kDf2WorkConvBufF32, w_u32_off(lbase + 1u), kDf2WorkConvDynF32,
                    kDf2WorkNormedF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_ac1, { 26u, B, 1u });
                barrier_cs();
            }

            // h) Fused ffn_inp = attn_conv_out + inpL (-> kDf2WorkFfnInpF32) AND post_attention_layernorm(ffn_inp) (-> kDf2WorkNormedF32)
            {
                QwenGlimDflash2OpsPushConstants pc_pan{
                    0u, B, 6656u, 3u,
                    kDf2WorkNormedF32, w_u32_off(lbase + 9u), (il == 0u) ? inpl_stage_f32_off : kDf2WorkInpLF32,
                    kDf2WorkNormedF32, kDf2WorkFfnInpF32, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_pan, { B, 1u, 1u });
                barrier_cs();
            }

            // i) ffn_dynamic = mlp_conv.kernel_proj [6656 -> 1664] @ ffn_norm
            {
                QwenGlimDflash2OpsPushConstants pc_md{
                    1u, B, 1664u, 0u,
                    kDf2WorkNormedF32, w_u32_off(lbase + 11u), 0u,
                    kDf2WorkConvDynF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_md, { 416u, b_col4_groups, 1u });
                barrier_cs();
            }

            // j) ffn_conv_in = dflash2_conv(ffn_norm, ffn_dynamic, mlp_conv.base_kernel, side=0)
            {
                QwenGlimDflash2OpsPushConstants pc_mc0{
                    2u, B, 6656u, 0u,
                    kDf2WorkNormedF32, w_u32_off(lbase + 10u), kDf2WorkConvDynF32,
                    kDf2WorkConvBufF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_mc0, { 26u, B, 1u });
                barrier_cs();
            }

            // k) SwiGLU MLP Gate + Up [6656 -> 19968] (single-pass 4-Wave64 SOA4 coop-LDS for B<=6; swizzled _c4 coop-LDS for B=7..16!)
            {
                const bool fgu_multi_c4 = (B >= 7u);
                const uint32_t fgu_blks = fgu_multi_c4 ? ((B + 3u) >> 2u) : 1u;
                vk_pipeline & p_fgu = (B == 1u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c1
                                                : ((B == 2u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c2
                                                             : ((B == 3u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c3
                                                                          : ((B == 4u || fgu_multi_c4) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c4
                                                                                                       : ((B == 5u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c5
                                                                                                                    : g_qwen_gdn_pipes.glim_fgu_iq4_xs_c6))));
                req_ds(p_fgu);
                QwenGlimMatVecPushConstants pc_fgu{
                    6656u, 19968u, B,
                    kDf2WorkConvBufF32 / 4u, 6656u / 4u,
                    kDf2WorkFguF32, 19968u
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, p_fgu,
                    { b_work, w_sub(lbase + 12u), w_sub(lbase + 13u), b_work },
                    pc_fgu, { 19968u * fgu_blks, 1u, 1u });
                barrier_cs();
            }

            // l) down_proj [19968 -> 6656] @ fgu
            qwen_df2_dispatch_iq4_matmul(
                ctx, subctx, w_sub(lbase + 14u), 19968u, 6656u,
                b_work, kDf2WorkFguF32, 19968u,
                b_work, kDf2WorkConvBufF32, 6656u, B);
            barrier_cs();

            // m) mlp_conv_out = dflash2_conv(down_out, ffn_dynamic, mlp_conv.base_kernel, side=1)
            {
                QwenGlimDflash2OpsPushConstants pc_mc1{
                    2u, B, 6656u, 1u,
                    kDf2WorkConvBufF32, w_u32_off(lbase + 10u), kDf2WorkConvDynF32,
                    kDf2WorkNormedF32, 0u, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_mc1, { 26u, B, 1u });
                barrier_cs();
            }

            // n) Fused inpL_next = mlp_conv_out + ffn_inp (-> kDf2WorkInpLF32) AND
            //    next input_layernorm (or final norm.weight on il == 4) (-> kDf2WorkNormedF32)
            {
                const uint32_t next_w_slot = (il + 1u < 5u) ? (4u + (il + 1u) * 15u) : 2u;
                QwenGlimDflash2OpsPushConstants pc_out{
                    0u, B, 6656u, 3u,
                    kDf2WorkNormedF32, w_u32_off(next_w_slot), kDf2WorkFfnInpF32,
                    kDf2WorkNormedF32, kDf2WorkInpLF32, 0
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_all_w, b_work, b_work }, pc_out, { B, 1u, 1u });
                barrier_cs();
            }
        }

        // Target LM Head [6656 -> 202048] (or [6656 -> 4 * sl_active_groups] when kDf2FlagShortlistLmh is set for A/B)
        // plus selector_hidden [6656 -> 256] on the K draft columns!
        const uint32_t h_draft_off = kDf2WorkNormedF32 + n_unmasked * 6656u;
        const bool out_is_q3       = df.vault_mode ? true : (df.target_output->type == GGML_TYPE_IQ3_XXS);
        const bool use_sl_lmh      = req_shortlist_lmh && !out_is_q3 &&
                                     (df.sl_active_groups >= 1024u && df.sl_active_groups <= kDf2ShortlistMaxGrps);
        const uint32_t sl_groups   = use_sl_lmh ? df.sl_active_groups : 0u;
        const uint32_t sl_nrows    = sl_groups * 4u;
        if (use_sl_lmh) {
            req_ds(g_qwen_gdn_pipes.glim_dflash2_lmh_sl_iq4_xs);
            const uint32_t sl_col_blks = (K + 3u) >> 2u;
            const uint32_t sl_row_wgs  = (sl_groups + 3u) >> 2u;
            QwenGlimDf2LmhSlPushConstants pc_sl{
                6656u,
                sl_groups,
                K,
                h_draft_off / 4u,
                6656u / 4u,
                kDf2WorkShortlistF32,
                kDf2WorkLogitsF32
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_lmh_sl_iq4_xs,
                { b_out_w, b_work, b_work, b_work },
                pc_sl, { sl_row_wgs * 16u * sl_col_blks, 1u, 1u });
        } else if (!out_is_q3) {
            qwen_df2_dispatch_iq4_matmul(
                ctx, subctx, b_out_w, 6656u, df.n_vocab,
                b_work, h_draft_off, 6656u,
                b_work, kDf2WorkLogitsF32, df.n_vocab, K);
        } else {
            const bool lmh_c8        = (K >= 6u && K <= 8u);
            const bool lmh_multi_c4  = (!lmh_c8 && K >= 9u);
            const uint32_t lmh_blks  = lmh_multi_c4 ? ((K + 3u) >> 2u) : 1u;
            vk_pipeline * p_lmh = (K == 1u) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c1
                                            : ((K == 2u) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c2
                                                         : ((K == 3u) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c3
                                                                      : ((K == 4u || lmh_multi_c4) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c4
                                                                                                   : (lmh_c8 ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c8
                                                                                                             : &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c5))));
            req_ds(*p_lmh);
            QwenGlimMatVecPushConstants pc_lmh{
                6656u,
                df.n_vocab,
                K,
                h_draft_off / 4u,
                6656u / 4u,
                kDf2WorkLogitsF32,
                df.n_vocab
            };
            const vk_subbuffer b_lut_q3 = qwen_glim_lut_subbuffer(GGML_TYPE_IQ3_XXS);
            ggml_vk_dispatch_pipeline(
                ctx, subctx, *p_lmh,
                { b_out_w, b_work, b_work, b_lut_q3 },
                pc_lmh, { df.n_vocab * lmh_blks, 1u, 1u });
        }
        {
            QwenGlimDflash2OpsPushConstants pc_sel{
                1u, K, 256u, 0u,
                h_draft_off, w_u32_off(3u), 0u,
                kDf2WorkGateOutF32, 0u, 0
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                { b_work, b_all_w, b_work, b_work }, pc_sel, { 64u, (K + 5u) / 6u, 1u });
        }
        barrier_cs();

        // 2-Stage exact Top-16 reduction -> 2 KiB real vocab IDs
        {
            QwenGlimDflash2OpsPushConstants pc_t1{
                4u, K, use_sl_lmh ? sl_nrows : df.n_vocab, use_sl_lmh ? 1u : 0u,
                kDf2WorkLogitsF32, use_sl_lmh ? kDf2WorkShortlistF32 : 0u, 0u,
                kDf2WorkTop16Stage1F32, 0u, 0
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                { b_work, b_work, b_work, b_work }, pc_t1, { 64u, K, 1u });
            barrier_cs();

            QwenGlimDflash2OpsPushConstants pc_t2{
                5u, K, 16u, 0u,
                kDf2WorkTop16Stage1F32, 0u, 0u,
                kDf2WorkTop16OutF32, 0u, 0
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                { b_work, b_all_w, b_work, b_work }, pc_t2, { 1u, K, 1u });

            if (use_gpu_pairwise) {
                barrier_cs();
                const vk_subbuffer b_cb{ df.cpu_blob_vk_buf, 0u, df.cpu_blob_vk_buf->size };
                QwenGlimDflash2OpsPushConstants pc_pw{
                    6u, K, df.n_vocab, 0u,
                    kDf2WorkTop16OutF32,
                    static_cast<uint32_t>(df.slots[79].rel_offset / sizeof(uint32_t)),
                    kDf2WorkGateOutF32,
                    pw_out_f32_off,
                    static_cast<uint32_t>(df.slots[80].rel_offset / sizeof(uint32_t)),
                    last_unmasked_tok
                };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, g_qwen_gdn_pipes.glim_dflash2_ops,
                    { b_work, b_cb, b_work, b_work }, pc_pw, { K, 1u, 1u });
            }
        }

        {
            vk::MemoryBarrier mb_out(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eHost,
                {}, { mb_out }, {}, {});
        }

        ggml_vk_ctx_end(subctx);
        ggml_vk_submit(subctx, dev->fence);
        VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_dflash2_draft", dev);
        dev->device.resetFences({ dev->fence });
        if (df.cmd_pool.pool) {
            ggml_vk_command_pool_cleanup(dev, df.cmd_pool);
        } else {
            ggml_vk_queue_command_pools_cleanup(dev);
        }
    } catch (...) {
        df.subctx.reset();
        if (df.cmd_pool.pool) {
            try { ggml_vk_command_pool_cleanup(dev, df.cmd_pool); } catch (...) {}
        }
        ctx->descriptor_set_idx = saved_ds_idx;
        ctx->pipeline_descriptor_set_requirements = saved_ds_req;
        return 0u;
    }

    ctx->descriptor_set_idx = saved_ds_idx;
    ctx->pipeline_descriptor_set_requirements = saved_ds_req;
    if (do_fused_inj) {
        const int32_t max_ring_win2 = df.dual_half_ring_mode ? 1215 : 2499;
        if (next_kv_max - next_kv_min > max_ring_win2) {
            next_kv_min = next_kv_max - max_ring_win2;
        }
        df.kv_min_pos = next_kv_min;
        df.kv_max_pos = next_kv_max;
        df.saved_slot_min_pos[df.active_half_slot] = df.kv_min_pos;
        df.saved_slot_max_pos[df.active_half_slot] = df.kv_max_pos;
        df.inject_calls.fetch_add(1u, std::memory_order_relaxed);
        df.inject_tokens.fetch_add(fused_inj->n_tok, std::memory_order_relaxed);
        if (fused_inj->out_inject_ok) {
            *fused_inj->out_inject_ok = true;
        }
    }
    _mm_mfence();

    // 2. Pairwise Candidate-Selector Lattice Walk -> Linear OR Dynamic CTree-5 / Tree-8
    alignas(32) float    pw_and_top16_stage[16u * 256u + 16u * 32u];
    alignas(32) uint32_t top16_stage[16u * 32u];
    alignas(32) float    gate_stage[16u * 256u];
    bool gate_staged = false;
    const float * gpu_pw_scores = nullptr;
    if (use_gpu_pairwise) {
        const size_t pw_floats  = size_t(K) * 256ull;
        const size_t top_floats = size_t(K) * 32ull;
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(pw_and_top16_stage),
            reinterpret_cast<const uint8_t *>(work_f32),
            size_t(pw_out_f32_off) * sizeof(float),
            (pw_floats + top_floats) * sizeof(float),
            df.work_buf->size);
        gpu_pw_scores = pw_and_top16_stage;
        std::memcpy(top16_stage, pw_and_top16_stage + pw_floats, top_floats * sizeof(uint32_t));
    } else {
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(top16_stage),
            reinterpret_cast<const uint8_t *>(work_f32),
            size_t(kDf2WorkTop16OutF32) * sizeof(float),
            size_t(K) * 32ull * sizeof(uint32_t),
            df.work_buf->size);
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(gate_stage),
            reinterpret_cast<const uint8_t *>(work_f32),
            size_t(kDf2WorkGateOutF32) * sizeof(float),
            size_t(K) * 256ull * sizeof(float),
            df.work_buf->size);
        gate_staged = true;
    }

    if ((capture_pass_a_mode || capture_pass_b_mode) && K <= 8u) {
        if (!gate_staged) {
            qwen_wc_stream_copy_span(
                reinterpret_cast<uint8_t *>(gate_stage),
                reinterpret_cast<const uint8_t *>(work_f32),
                size_t(kDf2WorkGateOutF32) * sizeof(float),
                size_t(K) * 256ull * sizeof(float),
                df.work_buf->size);
            gate_staged = true;
        }
        auto & dst_lat = capture_pass_a_mode
            ? df.idle_la.pass_a
            : (capture_pass_c_slot ? df.idle_la.pass_c : df.idle_la.pass_b);
        if (capture_pass_a_mode) {
            df.idle_la.pass_b.valid = false;
            df.idle_la.pass_c.valid = false;
        }
        dst_lat.valid             = true;
        dst_lat.req_gen           = df.req_gen;
        dst_lat.anchor_pos        = anchor_pos;
        dst_lat.root_tok          = anchor_tok_id;
        dst_lat.last_unmasked_tok = last_unmasked_tok;
        dst_lat.match_branch      = capture_pass_b_mode ? pass_b_args->match_branch : 0u;
        dst_lat.prefix_na         = capture_pass_b_mode ? pass_b_args->prefix_na : 0u;
        for (uint32_t j = 0u; j < 7u; ++j) {
            dst_lat.prefix_a[j] = (capture_pass_b_mode && j < pass_b_args->prefix_na) ? pass_b_args->prefix_a[j] : -1;
        }
        dst_lat.n_cols     = K;
        dst_lat.has_gpu_pw = (gpu_pw_scores != nullptr);
        std::memcpy(dst_lat.top16, top16_stage, size_t(K) * 32ull * sizeof(uint32_t));
        if (gpu_pw_scores) {
            std::memcpy(dst_lat.pw, gpu_pw_scores, size_t(K) * 256ull * sizeof(float));
        }
        std::memcpy(dst_lat.gate, gate_stage, size_t(K) * 256ull * sizeof(float));

        if (capture_pass_b_mode && !out_draft_ids) {
            const uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
            df.idle_la_runs.fetch_add(1u, std::memory_order_relaxed);
            df.idle_la_us.fetch_add(us, std::memory_order_relaxed);
            return K;
        }
    }

    const size_t cb_total_bytes = size_t(df.n_vocab) * 256ull * sizeof(uint16_t);
    alignas(32) uint16_t cb_row_stage[256];
    alignas(32) float cond[256];

    auto eval_step_top3 = [&](uint32_t step, int32_t prev,
                              int32_t & id1, float & p1,
                              int32_t & id2, float & p2,
                              int32_t & id3, float & p3) noexcept -> bool {
        id1 = -1; id2 = -1; id3 = -1;
        p1 = 0.0f; p2 = 0.0f; p3 = 0.0f;
        if (step >= K || prev < 0 || uint32_t(prev) >= df.n_vocab) return false;
        const uint32_t * col_top = top16_stage + step * 32u;

        const float * precomp_row = nullptr;
        if (gpu_pw_scores) {
            if (step == 0u) {
                if (prev == last_unmasked_tok) {
                    precomp_row = gpu_pw_scores;
                }
            } else {
                const uint32_t * prev_top = top16_stage + (step - 1u) * 32u;
                for (uint32_t ps = 0u; ps < 16u; ++ps) {
                    if (prev_top[2u * ps + 1u] == uint32_t(prev)) {
                        precomp_row = gpu_pw_scores + step * 256u + ps * 16u;
                        break;
                    }
                }
            }
        }
        if (!precomp_row) {
            if (!gate_staged) {
                qwen_wc_stream_copy_span(
                    reinterpret_cast<uint8_t *>(gate_stage),
                    reinterpret_cast<const uint8_t *>(work_f32),
                    size_t(kDf2WorkGateOutF32) * sizeof(float),
                    size_t(K) * 256ull * sizeof(float),
                    df.work_buf->size);
                gate_staged = true;
            }
            const float * gate = gate_stage + step * 256u;
            qwen_wc_stream_copy_span(
                reinterpret_cast<uint8_t *>(cb_row_stage),
                reinterpret_cast<const uint8_t *>(df.pred_codebook_bf16),
                size_t(prev) * 256ull * sizeof(uint16_t),
                256ull * sizeof(uint16_t),
                cb_total_bytes);
            qwen_df2_build_cond256(cb_row_stage, gate, cond);
        }

        float scores[16];
        int32_t cids[16];
        uint32_t valid_mask = 0u;
        int b1 = -1, b2 = -1, b3 = -1;
        float s1 = -1.0e30f, s2 = -1.0e30f, s3 = -1.0e30f;

        for (uint32_t k = 0u; k < 16u; ++k) {
            float unary = 0.0f;
            std::memcpy(&unary, &col_top[2u * k + 0u], sizeof(float));
            const uint32_t cid = col_top[2u * k + 1u];
            if (cid >= df.n_vocab || !std::isfinite(unary)) {
                scores[k] = -1.0e30f;
                cids[k]   = -1;
                continue;
            }
            float sc = -1.0e30f;
            if (precomp_row) {
                sc = precomp_row[k];
                if (!std::isfinite(sc)) {
                    scores[k] = -1.0e30f;
                    cids[k]   = -1;
                    continue;
                }
            } else {
                qwen_wc_stream_copy_span(
                    reinterpret_cast<uint8_t *>(cb_row_stage),
                    reinterpret_cast<const uint8_t *>(df.succ_codebook_bf16),
                    size_t(cid) * 256ull * sizeof(uint16_t),
                    256ull * sizeof(uint16_t),
                    cb_total_bytes);
                sc = unary + qwen_df2_dot256_bf16_f32(cb_row_stage, cond);
            }
            valid_mask |= (1u << k);
            cids[k] = static_cast<int32_t>(cid);
            scores[k] = sc;
            if (sc > s1) {
                s3 = s2; b3 = b2;
                s2 = s1; b2 = b1;
                s1 = sc; b1 = int(k);
            } else if (sc > s2 && int32_t(cid) != (b1 >= 0 ? cids[b1] : -1)) {
                s3 = s2; b3 = b2;
                s2 = sc; b2 = int(k);
            } else if (sc > s3 && int32_t(cid) != (b1 >= 0 ? cids[b1] : -1) && int32_t(cid) != (b2 >= 0 ? cids[b2] : -1)) {
                s3 = sc; b3 = int(k);
            }
        }
        if (b1 < 0 || (valid_mask & (1u << uint32_t(b1))) == 0u) return false;
        float sum_exp = 0.0f;
        for (uint32_t k = 0u; k < 16u; ++k) {
            if ((valid_mask & (1u << k)) != 0u) {
                sum_exp += std::exp(scores[k] - s1);
            }
        }
        if (!(sum_exp > 0.0f)) return false;
        const float inv_z = 1.0f / sum_exp;
        id1 = cids[b1]; p1 = inv_z;
        if (b2 >= 0) { id2 = cids[b2]; p2 = std::exp(s2 - s1) * inv_z; }
        if (b3 >= 0) { id3 = cids[b3]; p3 = std::exp(s3 - s1) * inv_z; }
        return true;
    };

    if (exact_kv_lattice_mode) {
        const int32_t * cur_a      = lattice_query9 + 2;
        const uint32_t cur_split_b = static_cast<uint32_t>(std::max<int32_t>(0, lattice_query9[6]));
        const uint32_t cur_nb      = static_cast<uint32_t>(std::max<int32_t>(0, std::min<int32_t>(1, lattice_query9[7])));
        const int32_t  cur_b0      = lattice_query9[8];
        const uint32_t out_cap     = std::min<uint32_t>(4u, eff_draft_cap);
        const float    r0_pmin     = std::max<float>(0.61f, p_min + 0.03f);

        uint32_t n_emit = inout_n_emit ? *inout_n_emit : 0u;
        uint32_t total_drafted = 0u;
        auto emit_outcome = [&](uint32_t m_path, uint32_t m_acc, int32_t next_pend, uint32_t start_col) noexcept -> bool {
            if (n_emit >= 4u || next_pend < 0 || uint32_t(next_pend) >= df.n_vocab || start_col >= K || out_cap == 0u) {
                return false;
            }
            for (uint32_t e = 0u; e < n_emit; ++e) {
                const int32_t * prev_e = out_lattice4x21 + e * 21u;
                if (uint32_t(prev_e[0]) == m_path && uint32_t(prev_e[1]) == m_acc && prev_e[2] == next_pend) {
                    return false;
                }
            }
            const uint32_t end_col = std::min<uint32_t>(K, start_col + out_cap);
            int32_t  d_a[4]{};
            uint32_t d_na = 0u;
            bool     used_rr = false;
            int32_t  rr_tok  = -1;
            int32_t  cur_prev = next_pend;
            for (uint32_t col = start_col; col < end_col; ++col) {
                const uint32_t rel = col - start_col;
                int32_t id1 = -1, id2 = -1, id3 = -1;
                float p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (!eval_step_top3(col, cur_prev, id1, p1, id2, p2, id3, p3)) {
                    break;
                }
                const float thr = (rel == 0u)
                    ? r0_pmin
                    : ((rel == 1u) ? (r0_pmin * 0.93f) : (r0_pmin * 0.89f));
                if (p1 < thr) {
                    break;
                }
                d_a[d_na++] = id1;
                cur_prev    = id1;
            }
            if (d_na == 0u) {
                return false;
            }
            int32_t * dst = out_lattice4x21 + n_emit * 21u;
            std::memset(dst, 0, 21u * sizeof(int32_t));
            dst[0] = static_cast<int32_t>(m_path);
            dst[1] = static_cast<int32_t>(m_acc);
            dst[2] = next_pend;
            dst[3] = static_cast<int32_t>(d_na);
            for (uint32_t i = 0u; i < d_na; ++i) {
                dst[4u + i] = d_a[i];
            }
            uint32_t d_nb = 0u;
            if (used_rr && rr_tok >= 0 && d_na < out_cap) {
                dst[3u + 8u]  = 0;
                dst[3u + 9u]  = 1;
                dst[3u + 10u] = rr_tok;
                d_nb = 1u;
            }
            total_drafted += (d_na + d_nb);
            ++n_emit;
            return true;
        };

        if (unmasked_prefix_pass) {
            if (lq_na == 1u && cur_b0 == -777) {
                // Direct unmasked `[embd(pending), embd(r1), MASK x 4]` continuation for `lq_na == 0` Top-1 token `r1 = cur_a[0]`!
                if (cur_a[0] >= 0 && uint32_t(cur_a[0]) < df.n_vocab) {
                    (void)emit_outcome(0u, 0u, cur_a[0], 0u);
                }
            } else {
                int32_t b1 = -1, b2 = -1, b3 = -1;
                float bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;
                const int32_t last_a = cur_a[lq_na - 1u];
                if (last_a >= 0 && uint32_t(last_a) < df.n_vocab &&
                    eval_step_top3(0u, last_a, b1, bp1, b2, bp2, b3, bp3)) {
                    if (b1 >= 0) (void)emit_outcome(0u, lq_na, b1, 1u);
                    if (b2 >= 0 && bp2 >= 0.08f) (void)emit_outcome(0u, lq_na, b2, 1u);
                    if (n_emit < 2u && b3 >= 0 && bp3 >= 0.08f) (void)emit_outcome(0u, lq_na, b3, 1u);
                }
            }
        } else {
            // Pass 0 (~10.8 ms): 100% In-Distribution `[embd(pending_tok), MASK x (4..5)]` (`B = 5` or `6`, 0 missing KV tokens!).
            // Extracts exact full-accept bonus tokens `(b1, b2)` at `col = lq_na` for Stage-2 `B = 5` candidate-anchored rollouts
            // (~86% acceptance!) AND emits exact-KV rejection continuations `(1, 1, rb1)`, `(0, 0, r_alt)`, `(0, k, mid_alt)`!
            const int32_t full_prev = (lq_na > 0u) ? cur_a[lq_na - 1u] : anchor_tok_id;
            int32_t b1 = -1, b2 = -1, b3 = -1;
            float bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;
            if (full_prev >= 0 && uint32_t(full_prev) < df.n_vocab &&
                lq_na < K &&
                eval_step_top3(lq_na, full_prev, b1, bp1, b2, bp2, b3, bp3)) {
                if (out_cands9) {
                    out_cands9[0] = b1;
                    out_cands9[1] = (lq_na >= 2u && b2 >= 0 && b2 != b1 && bp2 >= 0.16f) ? b2 : -1;
                } else if (b1 >= 0 && (lq_na + 1u) < K) {
                    (void)emit_outcome(0u, lq_na, b1, lq_na + 1u);
                }
                // When `lq_na <= 2`, `col = lq_na + 1 .. K - 1` already has 2-3 in-distribution columns for `b2` at 0 extra GPU cost!
                if (b2 >= 0 && b2 != b1 && bp2 >= 0.09f && (lq_na + 1u) < K && (!out_cands9 || out_cands9[1] < 0)) {
                    (void)emit_outcome(0u, lq_na, b2, lq_na + 1u);
                }
                if (lq_na == 0u && b3 >= 0 && bp3 >= 0.07f && 1u < K) {
                    (void)emit_outcome(0u, 0u, b3, 1u);
                }
            }
            if (lq_na >= 1u) {
                if (cur_nb > 0u && cur_split_b == 0u && cur_b0 >= 0 && uint32_t(cur_b0) < df.n_vocab) {
                    int32_t rb1 = -1, rb2 = -1, rb3 = -1;
                    float rbp1 = 0.0f, rbp2 = 0.0f, rbp3 = 0.0f;
                    if (eval_step_top3(1u, cur_b0, rb1, rbp1, rb2, rbp2, rb3, rbp3) && rb1 >= 0) {
                        (void)emit_outcome(1u, 1u, rb1, 2u);
                    }
                }
                int32_t ralt2 = -1;
                {
                    int32_t r1 = -1, r2 = -1, r3 = -1;
                    float rp1 = 0.0f, rp2 = 0.0f, rp3 = 0.0f;
                    if (eval_step_top3(0u, anchor_tok_id, r1, rp1, r2, rp2, r3, rp3)) {
                        const int32_t rc[3] = { r1, r2, r3 };
                        const float   rp[3] = { rp1, rp2, rp3 };
                        bool got_r1 = false;
                        for (uint32_t ri = 0u; ri < 3u; ++ri) {
                            if (rc[ri] < 0 || rc[ri] == cur_a[0]) continue;
                            if (cur_nb > 0u && cur_split_b == 0u && rc[ri] == cur_b0) continue;
                            if (!got_r1 && rp[ri] >= 0.06f) {
                                (void)emit_outcome(0u, 0u, rc[ri], 1u);
                                got_r1 = true;
                            } else if (ralt2 < 0 && rp[ri] >= 0.08f) {
                                ralt2 = rc[ri];
                            }
                        }
                    }
                }
                if (n_emit < 4u && lq_na >= 2u) {
                    uint32_t best_k = 0u;
                    int32_t  best_mt = -1;
                    float    best_mp = 0.0f;
                    const uint32_t k_lim = std::min<uint32_t>(lq_na, K - 1u);
                    for (uint32_t k = 1u; k < k_lim; ++k) {
                        if (cur_a[k - 1u] < 0 || uint32_t(cur_a[k - 1u]) >= df.n_vocab) continue;
                        int32_t m1 = -1, m2 = -1, m3 = -1;
                        float mp1 = 0.0f, mp2 = 0.0f, mp3 = 0.0f;
                        if (!eval_step_top3(k, cur_a[k - 1u], m1, mp1, m2, mp2, m3, mp3)) continue;
                        const int32_t cand_m = (m1 != cur_a[k]) ? m1 : m2;
                        const float   cand_p = (m1 != cur_a[k]) ? mp1 : mp2;
                        if (cand_m >= 0 && cand_m != cur_a[k] && cand_p > best_mp) {
                            best_mp = cand_p;
                            best_mt = cand_m;
                            best_k  = k;
                        }
                    }
                    if (best_mt >= 0 && best_mp >= 0.07f) {
                        (void)emit_outcome(0u, best_k, best_mt, best_k + 1u);
                    }
                }
                if (n_emit < 4u && ralt2 >= 0) {
                    (void)emit_outcome(0u, 0u, ralt2, 1u);
                }
            }
        }

        if (inout_n_emit) *inout_n_emit = n_emit;

        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        df.draft_calls.fetch_add(1u, std::memory_order_relaxed);
        df.drafted_tokens.fetch_add(total_drafted, std::memory_order_relaxed);
        df.draft_us.fetch_add(us, std::memory_order_relaxed);
        return n_emit;
    }

    // Wave 3 Plan B (Hardware-Calibrated Linear-First + Multi-Seq-Cost-Gated Sequoia Tree Builder):
    // - Live Dual-PS5 measurement proved single-sequence linear verify (`seq 0` only, 56.5 ms/step) is ~6.0 ms/step faster
    //   than multi-sequence tree verify (`seq 0, 1, 2`, ~62.5 ms/step).
    // - Therefore we keep full Path-A linear chains (`[a0..a2]` in `_c4` or `[a0..a3]` in `_c5`, `n_ttiles = 1`) untouched by default,
    //   and ONLY activate multi-sequence side branches (`Branch B / C`) when their net expected token gain >= 0.22f!
    const bool no_side_tree    = ((block_len & (1u << 15u)) != 0u);
    const bool stoch_wide_tree = ((block_len & kDf2FlagStochWideTree) != 0u);

    if (tree16_mode) {
        // Plan 1 (Single-seq0 Zero-seq_cp Sequoia Dynamic Tree-16 Builder):
        // - Expands up to 15 draft tokens (`N = 2..16` verify columns) from the single-pass DFlash-2 block-diffusion lattice
        // - Optimizes exact Dual-PS5 throughput `E(1 + m) / T_hw(1 + m)` across `_c2.._c6` and single-pass `128x16` `GLIM_GEMM_DEC`
        // - Emits Path-A-first topological order into `out_draft_ids[0..31]`:
        //     [0] = n_draft (0..15), [1] = n_a (0..15), [2..16] = draft_ids[0..14], [17..31] = parent_col[1..15]
        std::memset(out_draft_ids, 0, (emit_prefetch24 ? 37u : 32u) * sizeof(int32_t));
        const uint32_t max_t16_draft = std::min<uint32_t>(15u, (cap_draft >= 1u) ? cap_draft : 7u);
        if (max_t16_draft == 0u || K == 0u) {
            return 0u;
        }

        struct T16CandNode {
            int32_t  tok;
            int32_t  parent_pool_idx; // 0 = root, 1.. = earlier pool entry
            uint32_t depth;           // 1..K
            float    reach_p;
            bool     on_init_spine;
        };
        T16CandNode pool[48]{};
        uint32_t n_pool = 1u; // pool[0] is Root
        pool[0] = T16CandNode{ anchor_tok_id, -1, 0u, 1.0f, true };

        uint32_t spine_idx[16]{};
        spine_idx[0] = 0u;
        uint32_t init_na = 0u;
        int32_t  step_id2[16]{}, step_id3[16]{};
        float    step_p2[16]{},  step_p3[16]{}, spine_reach[16]{};
        for (uint32_t s = 0u; s < 16u; ++s) { step_id2[s] = -1; step_id3[s] = -1; }
        spine_reach[0] = 1.0f;

        const uint32_t max_spine = std::min<uint32_t>(K, max_t16_draft);
        int32_t cur_prev = anchor_tok_id;
        float   cur_r    = 1.0f;
        for (uint32_t step = 0u; step < max_spine && n_pool < 48u; ++step) {
            int32_t id1 = -1, id2 = -1, id3 = -1;
            float p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            if (!eval_step_top3(step, cur_prev, id1, p1, id2, p2, id3, p3) || id1 < 0) {
                break;
            }
            const float alt_mass = ((id2 >= 0 && id2 != id1) ? p2 : 0.0f) +
                                   ((id3 >= 0 && id3 != id1 && id3 != id2) ? p3 : 0.0f);
            bool ok_step = false;
            const float next_r_cand = cur_r * p1;
            if (step == 0u) {
                const float r_min = std::min<float>(p_min, stoch_wide_tree ? 0.35f : 0.36f);
                ok_step = (p1 >= r_min) || (!no_side_tree && p1 >= (stoch_wide_tree ? 0.18f : 0.20f) && (p1 + alt_mass) >= (stoch_wide_tree ? 0.42f : 0.46f));
            } else if (step == 1u) {
                ok_step = (p1 >= (stoch_wide_tree ? 0.28f : (p_min * 0.88f)) && next_r_cand >= (stoch_wide_tree ? 0.115f : 0.155f)) ||
                          (p1 >= (stoch_wide_tree ? 0.56f : 0.58f) && next_r_cand >= (stoch_wide_tree ? 0.115f : 0.120f));
            } else if (step == 2u) {
                ok_step = (p1 >= (stoch_wide_tree ? 0.26f : 0.28f) && next_r_cand >= (stoch_wide_tree ? 0.078f : 0.100f));
            } else if (step == 3u) {
                ok_step = (p1 >= 0.46f && next_r_cand >= (stoch_wide_tree ? 0.190f : 0.220f));
            } else {
                ok_step = (p1 >= 0.50f && next_r_cand >= (stoch_wide_tree ? 0.210f : 0.240f));
            }
            if (!ok_step) break;

            const float next_r = cur_r * p1;
            const uint32_t my_idx = n_pool++;
            pool[my_idx] = T16CandNode{ id1, static_cast<int32_t>(spine_idx[step]), step + 1u, next_r, true };
            spine_idx[step + 1u]   = my_idx;
            spine_reach[step + 1u] = next_r;
            step_id2[step] = (id2 >= 0 && id2 != id1) ? id2 : -1;
            step_p2[step]  = (id2 >= 0 && id2 != id1) ? p2  : 0.0f;
            step_id3[step] = (id3 >= 0 && id3 != id1 && id3 != id2) ? id3 : -1;
            step_p3[step]  = (id3 >= 0 && id3 != id1 && id3 != id2) ? p3  : 0.0f;
            ++init_na;
            cur_prev = id1;
            cur_r    = next_r;
        }
        if (init_na == 0u) {
            return 0u;
        }

        const float min_fork_rp = 0.085f;
        if (!no_side_tree) {
            auto expand_branch = [&](uint32_t parent_pi, uint32_t step_idx, int32_t btok, float brp, uint32_t max_sub_depth) noexcept {
                if (btok < 0 || brp < min_fork_rp || n_pool >= 48u) return;
                const uint32_t b_pi = n_pool++;
                pool[b_pi] = T16CandNode{ btok, static_cast<int32_t>(parent_pi), step_idx + 1u, brp, false };
                if (max_sub_depth >= 1u && (step_idx + 1u) < K && brp >= (stoch_wide_tree ? 0.065f : 0.075f) && n_pool < 48u) {
                    int32_t c1 = -1, c2 = -1, c3 = -1;
                    float cp1 = 0.0f, cp2 = 0.0f, cp3 = 0.0f;
                    if (eval_step_top3(step_idx + 1u, btok, c1, cp1, c2, cp2, c3, cp3) && c1 >= 0) {
                        const float crp1 = brp * cp1;
                        if (crp1 >= min_fork_rp && cp1 >= 0.28f && n_pool < 48u) {
                            const uint32_t c1_pi = n_pool++;
                            pool[c1_pi] = T16CandNode{ c1, static_cast<int32_t>(b_pi), step_idx + 2u, crp1, false };
                            if (max_sub_depth >= 2u && (step_idx + 2u) < K && crp1 >= 0.085f && n_pool < 48u) {
                                int32_t g1 = -1, g2 = -1, g3 = -1;
                                float gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
                                if (eval_step_top3(step_idx + 2u, c1, g1, gp1, g2, gp2, g3, gp3) &&
                                    g1 >= 0 && gp1 >= 0.36f && (crp1 * gp1) >= min_fork_rp) {
                                    pool[n_pool++] = T16CandNode{ g1, static_cast<int32_t>(c1_pi), step_idx + 3u, crp1 * gp1, false };
                                }
                            }
                        }
                        if (step_idx == 0u && c2 >= 0 && c2 != c1 && cp2 >= 0.16f && (brp * cp2) >= (min_fork_rp + 0.01f) && n_pool < 48u) {
                            pool[n_pool++] = T16CandNode{ c2, static_cast<int32_t>(b_pi), step_idx + 2u, brp * cp2, false };
                        }
                    }
                }
            };

            const uint32_t fork_steps = std::min<uint32_t>(init_na, 4u);
            for (uint32_t s = 0u; s < fork_steps; ++s) {
                const float base_rp = spine_reach[s];
                if (step_id2[s] >= 0 && step_p2[s] >= 0.065f) {
                    expand_branch(spine_idx[s], s, step_id2[s], base_rp * step_p2[s], (s <= 1u) ? 2u : 1u);
                }
                if (s <= 2u && step_id3[s] >= 0 && step_p3[s] >= 0.060f) {
                    expand_branch(spine_idx[s], s, step_id3[s], base_rp * step_p3[s], (s == 0u) ? 1u : 0u);
                }
            }
        }

        // Greedy best-first selection order: maintain an active frontier so a parent is ALWAYS selected before its children!
        uint32_t ord_pi[15]{};
        float    ord_rp[15]{};
        bool     in_sel[48]{};
        in_sel[0] = true;
        const uint32_t lim_sel = std::min<uint32_t>(max_t16_draft, n_pool - 1u);
        uint32_t n_ord = 0u;
        for (uint32_t pick = 0u; pick < lim_sel; ++pick) {
            int   best_pi = -1;
            float best_rp = -1.0f;
            for (uint32_t pi = 1u; pi < n_pool; ++pi) {
                if (in_sel[pi]) continue;
                const int32_t ppi = pool[pi].parent_pool_idx;
                if (ppi < 0 || !in_sel[ppi]) continue;
                const float eff_rp = pool[pi].reach_p + (pool[pi].on_init_spine ? 1e-4f : 0.0f);
                if (eff_rp > best_rp) {
                    best_rp = eff_rp;
                    best_pi = static_cast<int>(pi);
                }
            }
            if (best_pi < 0 || (!pool[best_pi].on_init_spine && pool[best_pi].reach_p < min_fork_rp)) break;
            in_sel[best_pi] = true;
            ord_pi[n_ord]   = static_cast<uint32_t>(best_pi);
            ord_rp[n_ord]   = pool[best_pi].reach_p;
            ++n_ord;
        }
        if (n_ord == 0u) {
            return 0u;
        }

        // Hardware-calibrated Dual-PS5 step time model `T_hw(N)` (ms) across Wave64 `_c2.._c8` (N_CP=1..4)
        // + GQA16_FA 5-token KV-scan tiles (`n_ttiles = ceil(N/5)`) + 128x16 `GLIM_GEMM_DEC` (`N=9..16`):
        // - At `temp = 0`, Tail runs fused `0 B` `glim_lmh_top2_iq4_xs_c2.._c8`.
        // - At `temp > 0` (`stoch_wide_tree`), `dec_compact_sample` runs unfused 202K `LMH` + CPU `Q4SK` GDDR6 readback.
        auto dual_ps5_step_ms = [&](uint32_t ncols) noexcept -> float {
            const float sk_ms = stoch_wide_tree ? 0.35f : 0.0f;
            if (ncols <= 1u) return 46.0f + sk_ms;
            if (ncols == 2u) return 48.0f + sk_ms;
            if (ncols == 3u) return 50.1f + sk_ms;
            if (ncols == 4u) return 51.0f + sk_ms;
            if (ncols == 5u) return 55.2f + sk_ms;
            if (ncols == 6u) return 57.5f + sk_ms;
            if (ncols == 7u) return 60.5f + sk_ms;
            if (ncols == 8u) return 62.0f + sk_ms;
            return 71.0f + sk_ms + 1.85f * float(ncols - 9u);
        };

        uint32_t best_m   = 1u;
        float    cum_e    = 1.0f + ord_rp[0];
        float    best_tps = cum_e / dual_ps5_step_ms(2u);
        for (uint32_t m = 2u; m <= n_ord; ++m) {
            const uint32_t cand_pi = ord_pi[m - 1u];
            const uint32_t nc = 1u + m;
            if (nc >= 5u && !pool[cand_pi].on_init_spine && ord_rp[m - 1u] < (stoch_wide_tree ? 0.175f : 0.195f)) {
                break;
            }
            cum_e += ord_rp[m - 1u];
            const float cand_tps = cum_e / dual_ps5_step_ms(nc);
            const float req_gain = (nc == 5u || nc == 6u || nc == 9u || nc == 11u) ? 1.005f : 1.0f;
            if (cand_tps >= best_tps * req_gain) {
                best_tps = cand_tps;
                best_m   = m;
            }
        }

        bool keep_pi[48]{};
        keep_pi[0] = true;
        for (uint32_t i = 0u; i < best_m; ++i) {
            keep_pi[ord_pi[i]] = true;
        }

        // Choose Path A spine = deepest kept node (tie-broken by init_spine & reach_p) so `cols 1..n_a` is maximal!
        uint32_t leaf_pi = ord_pi[0];
        for (uint32_t i = 1u; i < best_m; ++i) {
            const uint32_t pi = ord_pi[i];
            if (pool[pi].depth > pool[leaf_pi].depth ||
                (pool[pi].depth == pool[leaf_pi].depth &&
                 (pool[pi].reach_p + (pool[pi].on_init_spine ? 1e-3f : 0.0f)) >
                 (pool[leaf_pi].reach_p + (pool[leaf_pi].on_init_spine ? 1e-3f : 0.0f)))) {
                leaf_pi = pi;
            }
        }

        uint32_t spine_chain[16]{};
        uint32_t n_a_out = pool[leaf_pi].depth;
        {
            uint32_t cur = leaf_pi;
            for (uint32_t d = n_a_out; d >= 1u; --d) {
                spine_chain[d] = cur;
                cur = static_cast<uint32_t>(pool[cur].parent_pool_idx);
            }
            spine_chain[0] = 0u;
        }

        int32_t assigned_col[48];
        for (uint32_t i = 0u; i < 48u; ++i) assigned_col[i] = -1;
        assigned_col[0] = 0;

        uint32_t emit_d = 0u;
        for (uint32_t d = 1u; d <= n_a_out; ++d) {
            const uint32_t pi = spine_chain[d];
            assigned_col[pi] = static_cast<int32_t>(d);
            out_draft_ids[2u + emit_d]  = pool[pi].tok;
            out_draft_ids[17u + emit_d] = static_cast<int32_t>(d - 1u);
            ++emit_d;
        }
        // Emit remaining kept side-branch nodes in selection (`ord_pi`) order (parent is guaranteed already assigned!)
        for (uint32_t i = 0u; i < best_m; ++i) {
            const uint32_t pi = ord_pi[i];
            if (!keep_pi[pi] || assigned_col[pi] >= 0) continue;
            const int32_t pcol = assigned_col[pool[pi].parent_pool_idx];
            if (pcol < 0) continue;
            assigned_col[pi] = static_cast<int32_t>(1u + emit_d);
            out_draft_ids[2u + emit_d]  = pool[pi].tok;
            out_draft_ids[17u + emit_d] = pcol;
            ++emit_d;
        }

        out_draft_ids[0] = static_cast<int32_t>(emit_d);
        out_draft_ids[1] = static_cast<int32_t>(n_a_out);

        df.last_sync_full_mass    = pool[leaf_pi].reach_p;
        df.last_sync_root_alt_tok = -1;
        df.last_sync_root_alt_p   = 0.0f;
        df.last_sync_alt_step     = 0u;
        df.last_sync_alt_tok      = -1;
        df.last_sync_alt_reach    = 0.0f;

        auto is_child_already_emitted = [&](uint32_t parent_col_idx, int32_t cand_tok) noexcept -> bool {
            if (cand_tok < 0) return true;
            for (uint32_t d = 0u; d < emit_d; ++d) {
                if (uint32_t(out_draft_ids[17u + d]) == parent_col_idx && out_draft_ids[2u + d] == cand_tok) {
                    return true;
                }
            }
            return false;
        };

        // Extract top unselected divergence per Path-A step (`0 .. n_a_out - 1`), covering BOTH init_spine `step_id2`
        // (even if pruned from `pool` by `min_fork_rp`) AND unselected `pool` children!
        int32_t sp_alt_tok[16];
        float   sp_alt_p[16]{};
        for (uint32_t s = 0u; s < 16u; ++s) sp_alt_tok[s] = -1;
        const bool spine_matches_init = (spine_chain[n_a_out] == spine_idx[n_a_out]);
        if (spine_matches_init) {
            for (uint32_t k = 0u; k < n_a_out; ++k) {
                if (step_id2[k] >= 0 && !is_child_already_emitted(k, step_id2[k])) {
                    sp_alt_tok[k] = step_id2[k];
                    sp_alt_p[k]   = step_p2[k];
                } else if (step_id3[k] >= 0 && !is_child_already_emitted(k, step_id3[k])) {
                    sp_alt_tok[k] = step_id3[k];
                    sp_alt_p[k]   = step_p3[k];
                }
            }
        }
        for (uint32_t pi = 1u; pi < n_pool; ++pi) {
            if (keep_pi[pi]) continue;
            const int32_t pcol = assigned_col[pool[pi].parent_pool_idx];
            if (pcol >= 0 && uint32_t(pcol) < n_a_out && !is_child_already_emitted(uint32_t(pcol), pool[pi].tok)) {
                const float cond_p = pool[pi].reach_p / std::max<float>(1e-5f, pool[pool[pi].parent_pool_idx].reach_p);
                if (cond_p > sp_alt_p[pcol]) {
                    sp_alt_tok[pcol] = pool[pi].tok;
                    sp_alt_p[pcol]   = cond_p;
                }
            }
        }
        if (n_a_out > 0u && sp_alt_tok[0] >= 0) {
            df.last_sync_root_alt_tok = sp_alt_tok[0];
            df.last_sync_root_alt_p   = sp_alt_p[0];
        }
        for (uint32_t k = 0u; k < n_a_out && k < 6u; ++k) {
            if (sp_alt_tok[k] < 0 || sp_alt_p[k] < 0.20f) continue;
            const float pref_r = (k == 0u) ? 1.0f : std::pow(std::max<float>(1e-4f, pool[spine_chain[k]].reach_p), 0.72f);
            const float div_r  = pref_r * sp_alt_p[k];
            if (div_r > df.last_sync_alt_reach) {
                df.last_sync_alt_step  = k;
                df.last_sync_alt_tok   = sp_alt_tok[k];
                df.last_sync_alt_reach = div_r;
            }
        }

        // Inline 0.00 ms `pf24` Head 28L Speculative Pipeline Prefetch hint (`out_draft_ids[32..36]`) during `head_pf_just_hit` chains!
        if (emit_prefetch24 && emit_d <= 8u && n_a_out >= 1u && K >= 3u) {
            auto eval_pf_rollout16 = [&](uint32_t bonus_step, int32_t bonus_t, float prior_reach,
                                         int32_t out_toks[4], uint32_t & out_cols, float & out_score) noexcept -> bool {
                out_cols  = 0u;
                out_score = 0.0f;
                if (bonus_t < 0 || uint32_t(bonus_t) >= df.n_vocab || (bonus_step + 1u) >= K) return false;
                out_toks[0] = bonus_t;
                out_cols    = 1u;
                float exp_d = 0.0f;
                float cur_rp = 1.0f;
                for (uint32_t col = bonus_step + 1u; col < K && out_cols < 4u; ++col) {
                    int32_t d1 = -1, d2 = -1, d3 = -1;
                    float dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
                    if (!eval_step_top3(col, out_toks[out_cols - 1u], d1, dp1, d2, dp2, d3, dp3)) break;
                    const uint32_t rel = out_cols - 1u;
                    const float min_dp = (rel == 0u) ? 0.20f : ((rel == 1u) ? 0.24f : 0.28f);
                    if (d1 < 0 || dp1 < min_dp) break;
                    out_toks[out_cols++] = d1;
                    cur_rp *= dp1;
                    exp_d  += cur_rp;
                }
                if (out_cols < 2u) return false;
                if (out_cols == 2u && prior_reach < (stoch_wide_tree ? 0.33f : 0.30f)) return false;
                out_score = prior_reach * (1.0f + 0.45f * exp_d);
                return true;
            };
            uint32_t best_acc = 0u, best_cols = 0u;
            bool     best_2x2 = false;
            float    best_sc  = 0.0f, best_rch = 0.0f;
            int32_t  best_tk[4]{};
            if ((n_a_out + 1u) < K) {
                const int32_t last_sp_tok = pool[spine_chain[n_a_out]].tok;
                int32_t b1 = -1, b2 = -1, b3 = -1;
                float bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;
                if (eval_step_top3(n_a_out, last_sp_tok, b1, bp1, b2, bp2, b3, bp3) && b1 >= 0 && bp1 >= 0.22f) {
                    const float base_r = std::pow(std::max<float>(1e-4f, pool[leaf_pi].reach_p), 0.72f);
                    const float full_rch = base_r * bp1;
                    int32_t c_tk[4]{};
                    uint32_t c_cols = 0u;
                    float c_sc = 0.0f;
                    if (bp1 >= 0.26f && eval_pf_rollout16(n_a_out, b1, full_rch, c_tk, c_cols, c_sc)) {
                        best_acc = n_a_out; best_cols = c_cols; best_2x2 = false;
                        best_sc = c_sc + ((c_cols >= 3u && !stoch_wide_tree) ? 0.06f : 0.03f);
                        best_rch = full_rch;
                        for (uint32_t j = 0u; j < c_cols; ++j) best_tk[j] = c_tk[j];
                    }
                    if (b2 >= 0 && b2 != b1 && uint32_t(b2) < df.n_vocab && bp2 >= 0.12f) {
                        int32_t ad1 = -1, ad2 = -1, ad3 = -1, bd1 = -1, bd2 = -1, bd3 = -1;
                        float adp1 = 0.0f, adp2 = 0.0f, adp3 = 0.0f, bdp1 = 0.0f, bdp2 = 0.0f, bdp3 = 0.0f;
                        if (eval_step_top3(n_a_out + 1u, b1, ad1, adp1, ad2, adp2, ad3, adp3) && ad1 >= 0 && adp1 >= 0.22f &&
                            eval_step_top3(n_a_out + 1u, b2, bd1, bdp1, bd2, bdp2, bd3, bdp3) && bd1 >= 0 && bdp1 >= 0.22f) {
                            const float comb_r = base_r * (bp1 + bp2);
                            const float d_sc   = base_r * (bp1 * (1.0f + 0.45f * adp1) + bp2 * (1.0f + 0.45f * bdp1)) + 0.02f;
                            if (comb_r >= (stoch_wide_tree ? 0.28f : 0.23f) && d_sc > best_sc + 0.015f) {
                                best_acc = n_a_out; best_cols = 4u; best_2x2 = true;
                                best_sc = d_sc; best_rch = comb_r;
                                best_tk[0] = b1; best_tk[1] = ad1; best_tk[2] = b2; best_tk[3] = bd1;
                            }
                        }
                    }
                }
            }
            for (uint32_t k = 0u; k < n_a_out && (k + 1u) < K; ++k) {
                const int32_t alt_t = sp_alt_tok[k];
                const float   alt_p = sp_alt_p[k];
                if (alt_t < 0 || alt_p < 0.21f) continue;
                const float pref_r = (k == 0u) ? 1.0f : std::pow(std::max<float>(1e-4f, pool[spine_chain[k]].reach_p), 0.72f);
                const float div_rch = pref_r * alt_p;
                if (div_rch < (stoch_wide_tree ? 0.23f : 0.20f)) continue;
                int32_t c_tk[4]{};
                uint32_t c_cols = 0u;
                float c_sc = 0.0f;
                if (eval_pf_rollout16(k, alt_t, div_rch, c_tk, c_cols, c_sc) && c_sc > best_sc) {
                    best_acc = k; best_cols = c_cols; best_2x2 = false;
                    best_sc = c_sc; best_rch = div_rch;
                    for (uint32_t j = 0u; j < c_cols; ++j) best_tk[j] = c_tk[j];
                }
            }
            const float min_pf_rch = (best_cols == 2u)
                ? (stoch_wide_tree ? 0.32f : 0.30f)
                : (stoch_wide_tree ? 0.23f : 0.19f);
            if (best_cols >= 2u && best_cols <= 4u && best_rch >= min_pf_rch) {
                out_draft_ids[32] = static_cast<int32_t>(
                    0x50460000u | (best_2x2 ? 0x00001000u : 0u) | ((best_acc & 0x0Fu) << 8u) | (best_cols & 0xFFu));
                for (uint32_t j = 0u; j < best_cols; ++j) {
                    out_draft_ids[33u + j] = best_tk[j];
                }
            }
        }

        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        df.draft_calls.fetch_add(1u, std::memory_order_relaxed);
        df.drafted_tokens.fetch_add(emit_d, std::memory_order_relaxed);
        df.draft_us.fetch_add(us, std::memory_order_relaxed);
        return emit_d;
    }

    const uint32_t max_tot_draft = tree8_mode
        ? std::min<uint32_t>(7u, (B <= 4u) ? std::min<uint32_t>(3u, (cap_draft >= 1u) ? cap_draft : 3u)
                                           : ((cap_draft >= 1u) ? cap_draft : std::min<uint32_t>(5u, B - 1u)))
        : eff_draft_cap;

    struct ForkCand {
        uint32_t step;
        int32_t  tok;
        float    q;
        float    raw_mass;
    };
    ForkCand forks[14]{};
    uint32_t n_forks = 0u;

    struct DivCand {
        uint32_t path;
        uint32_t acc;
        int32_t  tok;
        float    mass;
    };
    DivCand divs[8]{};
    uint32_t n_divs = 0u;

    int32_t prev_tok = anchor_tok_id;
    uint32_t n_a = 0u;
    int32_t a_buf[16]{};
    float   a_mass[16]{};
    float reach_p = 1.0f;
    const uint32_t max_a = std::min<uint32_t>(K, max_tot_draft);

    float root_p2_saved = 0.0f;
    int32_t step_alt_tok[16]{};
    float   step_alt_p[16]{};
    for (uint32_t si = 0u; si < 16u; ++si) step_alt_tok[si] = -1;
    for (uint32_t step = 0u; step < max_a; ++step) {
        int32_t id1 = -1, id2 = -1, id3 = -1;
        float p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (!eval_step_top3(step, prev_tok, id1, p1, id2, p2, id3, p3)) {
            break;
        }
        const float cand_mass = reach_p * p1;
        bool accept_a = false;
        if (remote_la_mode || !tree8_mode) {
            const float eff_root_pmin = remote_la_mode ? std::max<float>(0.61f, p_min + 0.03f) : p_min;
            const float step_p_min = (step == 0u) ? eff_root_pmin : ((step == 1u) ? (eff_root_pmin * 0.94f) : (eff_root_pmin * 0.90f));
            accept_a = (p1 >= step_p_min) && (step < 3u || cand_mass >= 0.36f);
        } else {
            const float root_lin_min = std::min<float>(p_min, 0.36f);
            const float alt_root_mass = ((id2 >= 0 && id2 != id1) ? p2 : 0.0f) +
                                        ((id3 >= 0 && id3 != id1 && id3 != id2) ? p3 : 0.0f);
            if (step == 0u) {
                const bool root_tree_rescue =
                    (!no_side_tree && id1 >= 0 && p1 >= 0.22f && alt_root_mass >= 0.22f && (p1 + alt_root_mass) >= 0.48f);
                accept_a = (id1 >= 0 && p1 >= root_lin_min) || root_tree_rescue;
            } else if (step == 1u) {
                accept_a = (id1 >= 0) &&
                           ((p1 >= p_min * 0.90f && cand_mass >= 0.175f) ||
                            (p1 >= 0.60f && cand_mass >= 0.145f));
            } else if (step == 2u) {
                accept_a = (id1 >= 0 && p1 >= 0.28f && cand_mass >= 0.105f);
            } else {
                accept_a = (id1 >= 0 && p1 >= 0.54f && cand_mass >= 0.380f);
            }
        }
        if (!accept_a) {
            if (out_cands9 && step == 0u && id1 >= 0 && n_divs < 8u) {
                divs[n_divs++] = DivCand{ 0u, 0u, id1, p1 };
                if (id2 >= 0 && id2 != id1 && n_divs < 8u) {
                    divs[n_divs++] = DivCand{ 0u, 0u, id2, p2 };
                }
            }
            break;
        }
        if (!remote_la_mode && tree8_mode && !no_side_tree) {
            if (step <= 2u && id2 >= 0 && id2 != id1 && p2 >= 0.09f && (reach_p * p2) >= 0.080f && n_forks < 14u) {
                const float f_mass = reach_p * p2;
                if (step == 0u) root_p2_saved = p2;
                forks[n_forks++] = ForkCand{ step, id2, f_mass, f_mass };
            }
            if (step == 0u && id3 >= 0 && id3 != id1 && id3 != id2 && p3 >= 0.080f && n_forks < 14u) {
                forks[n_forks++] = ForkCand{ 0u, id3, p3, p3 };
            }
            if (out_cands9 && step <= 1u && id2 >= 0 && id2 != id1 && n_divs < 8u) {
                divs[n_divs++] = DivCand{ 0u, step, id2, reach_p * p2 };
            }
        }
        if (id2 >= 0 && id2 != id1) {
            step_alt_tok[n_a] = id2;
            step_alt_p[n_a]   = p2;
        }
        a_mass[n_a] = cand_mass;
        a_buf[n_a++] = id1;
        prev_tok = id1;
        reach_p = cand_mass;
    }

    auto populate_next_cands = [&](int32_t rescue_b0_tok) noexcept {
        if (!out_cands9) return;
        DivCand pool[10]{};
        uint32_t np = 0u;
        if (n_a < K) {
            int32_t bid1 = -1, bid2 = -1, bid3 = -1;
            float bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;
            const int32_t bprev = (n_a > 0u) ? a_buf[n_a - 1u] : anchor_tok_id;
            if (eval_step_top3(n_a, bprev, bid1, bp1, bid2, bp2, bid3, bp3)) {
                if (bid1 >= 0 && np < 10u) {
                    pool[np++] = DivCand{ 0u, n_a, bid1, reach_p * bp1 + 0.05f }; // slight priority to full-accept primary
                }
                if (bid2 >= 0 && bid2 != bid1 && bp2 >= 0.10f && np < 10u) {
                    pool[np++] = DivCand{ 0u, n_a, bid2, reach_p * bp2 };
                }
            }
        }
        if (rescue_b0_tok >= 0 && 1u < K && np < 10u) {
            int32_t r1 = -1, r2 = -1, r3 = -1;
            float rp1 = 0.0f, rp2 = 0.0f, rp3 = 0.0f;
            if (eval_step_top3(1u, rescue_b0_tok, r1, rp1, r2, rp2, r3, rp3) && r1 >= 0) {
                pool[np++] = DivCand{ 1u, 1u, r1, root_p2_saved * rp1 };
            }
        }
        for (uint32_t i = 0u; i < n_divs && np < 10u; ++i) {
            if (divs[i].tok >= 0 && divs[i].mass >= 0.08f) {
                pool[np++] = divs[i];
            }
        }
        for (uint32_t i = 0u; i < np; ++i) {
            for (uint32_t j = i + 1u; j < np; ++j) {
                if (pool[j].mass > pool[i].mass) {
                    const DivCand t = pool[i];
                    pool[i] = pool[j];
                    pool[j] = t;
                }
            }
        }
        uint32_t emit_c = 0u;
        for (uint32_t i = 0u; i < np && emit_c < 2u; ++i) {
            bool dup = false;
            for (uint32_t e = 0u; e < emit_c; ++e) {
                if (uint32_t(out_cands9[e * 3u + 0u]) == pool[i].path &&
                    uint32_t(out_cands9[e * 3u + 1u]) == pool[i].acc &&
                    out_cands9[e * 3u + 2u] == pool[i].tok) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                out_cands9[emit_c * 3u + 0u] = static_cast<int32_t>(pool[i].path);
                out_cands9[emit_c * 3u + 1u] = static_cast<int32_t>(pool[i].acc);
                out_cands9[emit_c * 3u + 2u] = pool[i].tok;
                ++emit_c;
            }
        }
    };

    if (!tree8_mode) {
        populate_next_cands(-1);
        if ((block_len & (1u << 16u)) != 0u) {
            std::memset(out_draft_ids, 0, 18u * sizeof(int32_t));
            out_draft_ids[0] = static_cast<int32_t>(n_a);
            for (uint32_t i = 0u; i < n_a && i < 7u; ++i) {
                out_draft_ids[1u + i] = a_buf[i];
            }
        } else {
            for (uint32_t i = 0u; i < n_a; ++i) out_draft_ids[i] = a_buf[i];
        }

        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        df.draft_calls.fetch_add(1u, std::memory_order_relaxed);
        df.drafted_tokens.fetch_add(n_a, std::memory_order_relaxed);
        df.draft_us.fetch_add(us, std::memory_order_relaxed);
        return n_a;
    }

    // Populate 18-int32 (or 24-int32 when `kDf2FlagEmitPrefetch24` is set) Tree-8 packet:
    // [0]=n_a, [1..7]=a[0..6], [8]=split_b, [9]=n_b, [10..13]=b[0..3], [14]=split_c, [15]=n_c, [16..17]=c[0..1],
    // [18]=pf_hdr (0x50460000 | (target_acc << 8) | pf_cols), [19..22]=[pf_bonus, pf_d0, pf_d1, pf_d2]
    std::memset(out_draft_ids, 0, (emit_prefetch24 ? 24u : 18u) * sizeof(int32_t));
    out_draft_ids[0] = static_cast<int32_t>(n_a);
    for (uint32_t i = 0u; i < n_a && i < 7u; ++i) {
        out_draft_ids[1u + i] = a_buf[i];
    }

    uint32_t n_b = 0u, split_b = 0u;
    uint32_t n_c = 0u, split_c = 0u;
    int32_t rescue_b0 = -1;
    if (!no_side_tree && n_a > 0u && n_forks > 0u) {
        for (uint32_t i = 0u; i < n_forks; ++i) {
            for (uint32_t j = i + 1u; j < n_forks; ++j) {
                if (forks[j].q > forks[i].q) {
                    const ForkCand tmp = forks[i];
                    forks[i] = forks[j];
                    forks[j] = tmp;
                }
            }
        }
        // Keep multi-seq tree verification strictly inside N_CP=2 `_c4` (`<= 3` total drafts = 4 verify cols)!
        const uint32_t side_branch_cap = std::min<uint32_t>(3u, max_tot_draft);
        uint32_t sim_na = n_a;
        float lost_a_mass = 0.0f;
        if ((sim_na == side_branch_cap || sim_na == max_tot_draft) && sim_na >= 2u &&
            forks[0].step + 1u < sim_na && forks[0].tok >= 0 && forks[0].tok != a_buf[forks[0].step] &&
            forks[0].raw_mass > a_mass[sim_na - 1u] + 0.04f) {
            lost_a_mass = a_mass[sim_na - 1u];
            --sim_na;
        }
        if (sim_na < side_branch_cap && forks[0].step < sim_na && forks[0].tok >= 0 &&
            forks[0].tok != a_buf[forks[0].step]) {
            const uint32_t cand_sb = forks[0].step;
            const int32_t  cand_b0 = forks[0].tok;
            const float    b0_mass = forks[0].raw_mass;

            int best_c_idx = -1;
            for (uint32_t fi = 1u; fi < n_forks; ++fi) {
                if (forks[fi].step < sim_na && forks[fi].tok >= 0 &&
                    forks[fi].raw_mass >= 0.080f &&
                    forks[fi].tok != a_buf[forks[fi].step] &&
                    !(forks[fi].step == cand_sb && forks[fi].tok == cand_b0)) {
                    best_c_idx = static_cast<int>(fi);
                    break;
                }
            }
            const float c0_mass_avail = (best_c_idx >= 0) ? forks[best_c_idx].raw_mass : 0.0f;

            int32_t cand_b1 = -1;
            float   b1_mass = 0.0f;
            if ((sim_na + 2u <= side_branch_cap) && (cand_sb + 1u < K)) {
                int32_t b1_1 = -1, b1_2 = -1, b1_3 = -1;
                float   bp1_1 = 0.0f, bp1_2 = 0.0f, bp1_3 = 0.0f;
                if (eval_step_top3(cand_sb + 1u, cand_b0, b1_1, bp1_1, b1_2, bp1_2, b1_3, bp1_3) &&
                    b1_1 >= 0 && bp1_1 >= 0.45f && (b0_mass * bp1_1) >= 0.080f) {
                    cand_b1 = b1_1;
                    b1_mass = b0_mass * bp1_1;
                }
            }

            const uint32_t rem_slots = side_branch_cap - sim_na;
            bool take_b1 = false;
            bool take_c0 = false;
            float extra_side_mass = b0_mass;
            if (rem_slots >= 3u) {
                if (cand_b1 >= 0) { take_b1 = true; extra_side_mass += b1_mass; }
                if (best_c_idx >= 0) { take_c0 = true; extra_side_mass += c0_mass_avail; }
            } else if (rem_slots == 2u) {
                if (cand_b1 >= 0 && b1_mass >= c0_mass_avail) {
                    take_b1 = true;
                    extra_side_mass += b1_mass;
                } else if (best_c_idx >= 0) {
                    take_c0 = true;
                    extra_side_mass += c0_mass_avail;
                }
            }

            // Multi-sequence tree cost gate:
            // - Greedy (`temp = 0`): only activate `seq 1 / seq 2` (+6.0 ms/step) when side branches yield >= +0.24 net tokens.
            // - Stochastic (`temp > 0`, `stoch_wide_tree`): activate wide sibling proposals down to +0.085 net mass!
            const float min_tree_gain = stoch_wide_tree ? 0.085f : 0.240f;
            const float net_tree_gain = extra_side_mass - lost_a_mass;
            if (net_tree_gain >= min_tree_gain) {
                if (sim_na < n_a) {
                    n_a = sim_na;
                    out_draft_ids[0] = static_cast<int32_t>(n_a);
                    if (n_a < 7u) out_draft_ids[1u + n_a] = 0;
                }
                split_b = cand_sb;
                out_draft_ids[8]  = static_cast<int32_t>(split_b);
                out_draft_ids[10] = cand_b0;
                n_b = 1u;
                if (take_b1 && cand_b1 >= 0) {
                    out_draft_ids[11] = cand_b1;
                    n_b = 2u;
                }
                out_draft_ids[9] = static_cast<int32_t>(n_b);
                if (split_b == 0u) {
                    rescue_b0 = cand_b0;
                    if (root_p2_saved <= 0.0f) root_p2_saved = b0_mass;
                }
                if (take_c0 && best_c_idx >= 0 && (n_a + n_b) < side_branch_cap) {
                    split_c = forks[best_c_idx].step;
                    n_c = 1u;
                    out_draft_ids[14] = static_cast<int32_t>(split_c);
                    out_draft_ids[15] = 1;
                    out_draft_ids[16] = forks[best_c_idx].tok;
                }
            }
        }
    }
    populate_next_cands(rescue_b0);
    df.last_sync_full_mass = (n_a > 0u) ? a_mass[n_a - 1u] : 0.0f;
    if (n_a > 0u && step_alt_tok[0] >= 0 &&
        !(n_b > 0u && split_b == 0u && step_alt_tok[0] == out_draft_ids[10]) &&
        !(n_c > 0u && split_c == 0u && step_alt_tok[0] == out_draft_ids[16])) {
        df.last_sync_root_alt_tok = step_alt_tok[0];
        df.last_sync_root_alt_p   = step_alt_p[0];
    } else {
        df.last_sync_root_alt_tok = -1;
        df.last_sync_root_alt_p   = 0.0f;
    }
    df.last_sync_alt_step  = 0u;
    df.last_sync_alt_tok   = -1;
    df.last_sync_alt_reach = 0.0f;
    for (uint32_t k = 0u; k < n_a && k < 6u; ++k) {
        const int32_t alt_t = step_alt_tok[k];
        const float   alt_p = step_alt_p[k];
        if (alt_t < 0 || alt_p < 0.20f) continue;
        if (n_b > 0u && split_b == k && alt_t == out_draft_ids[10]) continue;
        if (n_c > 0u && split_c == k && alt_t == out_draft_ids[16]) continue;
        const float pref_r = (k == 0u) ? 1.0f : std::pow(std::max<float>(1e-4f, a_mass[k - 1u]), 0.72f);
        const float div_reach = pref_r * alt_p;
        if (div_reach > df.last_sync_alt_reach) {
            df.last_sync_alt_step  = k;
            df.last_sync_alt_tok   = alt_t;
            df.last_sync_alt_reach = div_reach;
        }
    }

    if (emit_prefetch24 && n_a >= 1u && K >= 3u) {
        auto eval_pf_rollout = [&](uint32_t bonus_step, int32_t bonus_tok, float prior_reach,
                                   int32_t out_toks[4], uint32_t & out_cols, float & out_score) noexcept -> bool {
            out_cols  = 0u;
            out_score = 0.0f;
            if (bonus_tok < 0 || uint32_t(bonus_tok) >= df.n_vocab || (bonus_step + 1u) >= K) {
                return false;
            }
            out_toks[0] = bonus_tok;
            out_cols    = 1u;
            float exp_d = 0.0f;
            float cur_r = 1.0f;
            for (uint32_t col = bonus_step + 1u; col < K && out_cols < 4u; ++col) {
                int32_t d1 = -1, d2 = -1, d3 = -1;
                float dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
                if (!eval_step_top3(col, out_toks[out_cols - 1u], d1, dp1, d2, dp2, d3, dp3)) {
                    break;
                }
                const uint32_t rel = out_cols - 1u;
                const float min_dp = (rel == 0u) ? 0.20f : ((rel == 1u) ? 0.24f : 0.28f);
                if (d1 < 0 || dp1 < min_dp) {
                    break;
                }
                out_toks[out_cols++] = d1;
                cur_r *= dp1;
                exp_d += cur_r;
            }
            const uint32_t min_roll_cols = 2u;
            if (out_cols < min_roll_cols) {
                return false;
            }
            if (out_cols == 2u && prior_reach < (stoch_wide_tree ? 0.33f : 0.30f)) {
                return false;
            }
            out_score = prior_reach * (1.0f + 0.45f * exp_d);
            return true;
        };

        uint32_t best_acc     = 0u;
        uint32_t best_cols    = 0u;
        bool     best_dual2x2 = false;
        float    best_score   = 0.0f;
        float    best_reach   = 0.0f;
        int32_t  best_toks[4]{};

        // 1. Full Branch-A accept continuation (`target_acc = n_a`) + Greedy & Stochastic Dual-Root 2x2 [b1, a_d0, b2, b2_d0]
        if ((n_a + 1u) < K) {
            int32_t b1 = -1, b2 = -1, b3 = -1;
            float bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;
            if (eval_step_top3(n_a, a_buf[n_a - 1u], b1, bp1, b2, bp2, b3, bp3) && b1 >= 0 && bp1 >= 0.22f) {
                const float base_r = std::pow(std::max<float>(1e-4f, a_mass[n_a - 1u]), 0.72f);
                const float full_reach = base_r * bp1;
                int32_t c_toks[4]{};
                uint32_t c_cols = 0u;
                float c_score = 0.0f;
                const float min_bp1 = stoch_wide_tree ? 0.26f : 0.26f;
                if (bp1 >= min_bp1 && eval_pf_rollout(n_a, b1, full_reach, c_toks, c_cols, c_score)) {
                    best_acc     = n_a;
                    best_cols    = c_cols;
                    best_dual2x2 = false;
                    // Prefer >= 3-col zero-seq_cp linear chains when already confident; let Dual-Root 2x2 beat 2-col or ambiguous roots!
                    best_score   = c_score + ((c_cols >= 3u && !stoch_wide_tree) ? 0.06f : 0.03f);
                    best_reach   = full_reach;
                    for (uint32_t j = 0u; j < c_cols; ++j) best_toks[j] = c_toks[j];
                }
                if (b2 >= 0 && b2 != b1 && uint32_t(b2) < df.n_vocab && bp2 >= 0.12f) {
                    int32_t a_d1 = -1, a_d2 = -1, a_d3 = -1;
                    float a_dp1 = 0.0f, a_dp2 = 0.0f, a_dp3 = 0.0f;
                    int32_t b2_d1 = -1, b2_d2 = -1, b2_d3 = -1;
                    float b2_dp1 = 0.0f, b2_dp2 = 0.0f, b2_dp3 = 0.0f;
                    if (eval_step_top3(n_a + 1u, b1, a_d1, a_dp1, a_d2, a_dp2, a_d3, a_dp3) &&
                        a_d1 >= 0 && a_dp1 >= 0.22f &&
                        eval_step_top3(n_a + 1u, b2, b2_d1, b2_dp1, b2_d2, b2_dp2, b2_d3, b2_dp3) &&
                        b2_d1 >= 0 && b2_dp1 >= 0.22f) {
                        const float comb_reach = base_r * (bp1 + bp2);
                        const float dual_score = base_r * (
                            bp1 * (1.0f + 0.45f * a_dp1) +
                            bp2 * (1.0f + 0.45f * b2_dp1)) + 0.02f;
                        if (comb_reach >= (stoch_wide_tree ? 0.28f : 0.23f) &&
                            dual_score > best_score + 0.015f) {
                            best_acc     = n_a;
                            best_cols    = 4u;
                            best_dual2x2 = true;
                            best_score   = dual_score;
                            best_reach   = comb_reach;
                            best_toks[0] = b1;
                            best_toks[1] = a_d1;
                            best_toks[2] = b2;
                            best_toks[3] = b2_d1;
                        }
                    }
                }
            }
        }

        // 2. Highest-probability unverified divergence (`target_acc = k < n_a`)
        for (uint32_t k = 0u; k < n_a && (k + 1u) < K; ++k) {
            const int32_t alt_t = step_alt_tok[k];
            const float   alt_p = step_alt_p[k];
            if (alt_t < 0 || alt_p < 0.21f) continue;
            if (n_b > 0u && split_b == k && alt_t == out_draft_ids[10]) continue;
            if (n_c > 0u && split_c == k && alt_t == out_draft_ids[16]) continue;
            const float pref_r = (k == 0u) ? 1.0f : std::pow(std::max<float>(1e-4f, a_mass[k - 1u]), 0.72f);
            const float div_reach = pref_r * alt_p;
            if (div_reach < (stoch_wide_tree ? 0.23f : 0.20f)) continue;
            int32_t c_toks[4]{};
            uint32_t c_cols = 0u;
            float c_score = 0.0f;
            if (eval_pf_rollout(k, alt_t, div_reach, c_toks, c_cols, c_score) && c_score > best_score) {
                best_acc     = k;
                best_cols    = c_cols;
                best_dual2x2 = false;
                best_score   = c_score;
                best_reach   = div_reach;
                for (uint32_t j = 0u; j < c_cols; ++j) best_toks[j] = c_toks[j];
            }
        }

        const float min_pf_reach = (best_cols == 2u)
            ? (stoch_wide_tree ? 0.32f : 0.30f)
            : (stoch_wide_tree ? 0.23f : 0.19f);
        if (best_cols >= 2u && best_cols <= 4u && best_reach >= min_pf_reach) {
            out_draft_ids[18] = static_cast<int32_t>(
                0x50460000u |
                (best_dual2x2 ? 0x00001000u : 0u) |
                ((best_acc & 0x0Fu) << 8u) |
                (best_cols & 0xFFu));
            for (uint32_t j = 0u; j < best_cols; ++j) {
                out_draft_ids[19u + j] = best_toks[j];
            }
        }
    }

    const uint32_t n_drafted = n_a + n_b + n_c;
    const uint64_t us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    df.draft_calls.fetch_add(1u, std::memory_order_relaxed);
    df.drafted_tokens.fetch_add(n_drafted, std::memory_order_relaxed);
    df.draft_us.fetch_add(us, std::memory_order_relaxed);
    return n_drafted;
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_dflash2_draft_block(
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t block_len,
    float p_min,
    int32_t * out_draft_ids) noexcept
{
    return qwen_glim_dflash2_draft_block_impl(anchor_tok_id, anchor_pos, block_len, p_min, out_draft_ids, nullptr);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_dflash2_draft_tree8(
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t block_len_and_cap,
    float p_min,
    int32_t * out_tree18) noexcept
{
    return qwen_glim_dflash2_draft_block_impl(
        anchor_tok_id,
        anchor_pos,
        block_len_and_cap | (1u << 16u),
        p_min,
        out_tree18,
        nullptr);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_dflash2_inject_and_draft_tree8(
    int32_t inject_pos_base,
    uint32_t n_inject,
    const float * head_taps_3x6656,
    uint32_t tail_col_offset,
    const uint32_t * col_indices,
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t block_len_and_cap,
    float p_min,
    int32_t * out_tree18) noexcept
{
    if (n_inject >= 1u && n_inject <= 16u && inject_pos_base >= 0) {
        bool inj_ok = false;
        const DFlash2FusedInjectArgs fargs{
            inject_pos_base,
            n_inject,
            head_taps_3x6656,
            tail_col_offset,
            col_indices,
            &inj_ok
        };
        const uint32_t nd = qwen_glim_dflash2_draft_block_impl(
            anchor_tok_id,
            anchor_pos,
            block_len_and_cap | (1u << 16u),
            p_min,
            out_tree18,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &fargs);
        if (inj_ok) {
            return nd;
        }
    }
    if (n_inject > 0u) {
        (void)qwen_glim_dflash2_inject_kv_impl(
            inject_pos_base, n_inject, head_taps_3x6656, tail_col_offset, col_indices, nullptr);
    }
    return qwen_glim_dflash2_draft_block_impl(
        anchor_tok_id,
        anchor_pos,
        block_len_and_cap | (1u << 16u),
        p_min,
        out_tree18,
        nullptr);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_dflash2_draft_tree8_with_cands(
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t block_len_and_cap,
    float p_min,
    int32_t * out_tree18,
    int32_t * out_cands9) noexcept
{
    return qwen_glim_dflash2_draft_block_impl(
        anchor_tok_id,
        anchor_pos,
        block_len_and_cap | (1u << 16u),
        p_min,
        out_tree18,
        out_cands9);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_dflash2_draft_tree16(
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t block_len_and_cap,
    float p_min,
    int32_t * out_tree32) noexcept
{
    return qwen_glim_dflash2_draft_block_impl(
        anchor_tok_id,
        anchor_pos,
        block_len_and_cap | (1u << 25u),
        p_min,
        out_tree32,
        nullptr);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_dflash2_inject_and_draft_tree16(
    int32_t inject_pos_base,
    uint32_t n_inject,
    const float * head_taps_3x6656,
    uint32_t tail_col_offset,
    const uint32_t * col_indices,
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t block_len_and_cap,
    float p_min,
    int32_t * out_tree32) noexcept
{
    if (n_inject >= 1u && n_inject <= 16u && inject_pos_base >= 0) {
        bool inj_ok = false;
        const DFlash2FusedInjectArgs fargs{
            inject_pos_base,
            n_inject,
            head_taps_3x6656,
            tail_col_offset,
            col_indices,
            &inj_ok
        };
        const uint32_t nd = qwen_glim_dflash2_draft_block_impl(
            anchor_tok_id,
            anchor_pos,
            block_len_and_cap | (1u << 25u),
            p_min,
            out_tree32,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &fargs);
        if (inj_ok) {
            return nd;
        }
    }
    if (n_inject > 0u) {
        (void)qwen_glim_dflash2_inject_kv_impl(
            inject_pos_base, n_inject, head_taps_3x6656, tail_col_offset, col_indices, nullptr);
    }
    return qwen_glim_dflash2_draft_block_impl(
        anchor_tok_id,
        anchor_pos,
        block_len_and_cap | (1u << 25u),
        p_min,
        out_tree32,
        nullptr);
}

// =============================================================================
// Standalone BigApp Vault 5-Layer DFlash-2 Multi-Outcome Lookahead Engine (Secondary Console)
// (~3.65 GiB Direct-RAM GDDR6: 1.80 GiB DFlash-2 + 491 MiB Full-Vocab LM Head +
//  1.33 GiB L1/L2-Cached Direct-RAM token_embd Q8_0, leaving 100% of Flexible RAM
//  for the 4.25-5.5 GiB Remote 128K Prefix KV Cache Vault!)
// =============================================================================
extern "C" __attribute__((visibility("default"))) bool qwen_glim_vault_dflash2_is_ready() noexcept {
    return g_glim_dflash2.loaded && g_glim_dflash2.vault_mode;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_vault_dflash2_init(
    const char * runtime_dir) noexcept
{
    if (!runtime_dir || !*runtime_dir) return false;
    {
        std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
        if (g_glim_dflash2.loaded) return g_glim_dflash2.vault_mode;
    }
    const std::string rt(runtime_dir);
    const std::string df_path     = rt + "/glimmer15-dflash2-5l.bin";
    const std::string lmhead_path = rt + "/glimmer15-lmhead-iq3xxs.bin";
    const std::string embd_cands[3] = {
        rt + "/model/muse-glimmer-1.5-30b-dual-head-00002-of-00002.gguf",
        rt + "/model/muse-glimmer-1.5-30b-profile-b-00004-of-00004.gguf",
        rt + "/glimmer15-tok-embd-q8.bin",
    };

    int fd_df = ::open(df_path.c_str(), O_RDONLY);
    if (fd_df < 0) return false;
    int fd_lmh = ::open(lmhead_path.c_str(), O_RDONLY);
    if (fd_lmh < 0) {
        ::close(fd_df);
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
        ::close(fd_df);
        return false;
    }
    struct ScopedFd {
        int fd;
        ~ScopedFd() { if (fd >= 0) ::close(fd); }
    } g_df{fd_df}, g_lmh{fd_lmh};

    constexpr uint64_t kLmhBytes = 514818304ull;
    const off_t lmh_sz = ::lseek(fd_lmh, 0, SEEK_END);
    bool lmh_pre_soa4 = false;
    uint64_t lmh_data_off = 0ull;
    if (uint64_t(lmh_sz) == kLmhBytes) {
        lmh_pre_soa4 = false;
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

    uint8_t hdr_raw[16384];
    if (::pread(fd_df, hdr_raw, sizeof(hdr_raw), 0) != ssize_t(sizeof(hdr_raw))) {
        ::close(fd_emb);
        return false;
    }
    GlimmerDFlash2BundleHeader hdr{};
    std::memcpy(&hdr, hdr_raw, sizeof(hdr));
    if (std::memcmp(hdr.magic, "MGDFL251", 8) != 0 ||
        hdr.version != 1u || hdr.n_layers != 5u || hdr.d_model != 6656u || hdr.d_ff != 19968u ||
        hdr.n_slots != kDf2TotalSlotCount || hdr.header_bytes != 16384ull ||
        hdr.gpu_file_offset != 16384ull || hdr.gpu_payload_bytes == 0ull || hdr.gpu_payload_bytes > (2048ull << 20) ||
        hdr.cpu_file_offset != hdr.header_bytes + hdr.gpu_payload_bytes ||
        hdr.cpu_payload_bytes < 206897152ull || hdr.cpu_payload_bytes > (256ull << 20)) {
        ::close(fd_emb);
        return false;
    }
    const off_t file_sz = ::lseek(fd_df, 0, SEEK_END);
    if (file_sz < 0 || uint64_t(file_sz) != hdr.header_bytes + hdr.gpu_payload_bytes + hdr.cpu_payload_bytes) {
        ::close(fd_emb);
        return false;
    }

    std::array<GlimmerDFlash2SlotDesc, kDf2TotalSlotCount> parsed_slots{};
    for (uint32_t i = 0u; i < kDf2TotalSlotCount; ++i) {
        GlimmerDFlash2SlotDesc d{};
        std::memcpy(&d, hdr_raw + 256u + size_t(i) * sizeof(d), sizeof(d));
        const uint32_t sec_id = d.flags_type >> 16u;
        const uint64_t sec_cap = (sec_id == 0u) ? hdr.gpu_payload_bytes : hdr.cpu_payload_bytes;
        if (d.slot_id != i || ((i < kDf2GpuSlotCount) ? (sec_id != 0u) : (sec_id != 1u)) ||
            (d.rel_offset & 255ull) != 0ull || d.nbytes == 0ull || d.rel_offset + d.nbytes > sec_cap) {
            ::close(fd_emb);
            return false;
        }
        parsed_slots[i] = d;
    }

    std::array<uint8_t, kDf2GpuSlotCount> slot_bidx{};
    std::array<size_t, kDf2GpuSlotCount> slot_loff{};
    std::array<size_t, kDf2NumWeightBufs> wbuf_bytes{};
    wbuf_bytes.fill(0u);
    for (uint32_t i = 0u; i < kDf2GpuSlotCount; ++i) {
        const auto & s = parsed_slots[i];
        const uint32_t gtype = s.flags_type & 0xFFFFu;
        uint8_t bidx = 0u;
        if (gtype == uint32_t(GGML_TYPE_IQ4_XS)) {
            bidx = (i == 0u) ? 1u : static_cast<uint8_t>(2u + ((i - 4u) / 15u));
            if (bidx >= kDf2NumWeightBufs) {
                ::close(fd_emb);
                return false;
            }
        }
        const size_t aligned_off = (wbuf_bytes[bidx] + 255ull) & ~size_t(255ull);
        slot_bidx[i] = bidx;
        slot_loff[i] = aligned_off;
        wbuf_bytes[bidx] = aligned_off + size_t(s.nbytes);
    }
    uint64_t total_wbuf_bytes = 0ull;
    for (uint32_t b = 0u; b < kDf2NumWeightBufs; ++b) {
        if (wbuf_bytes[b] == 0u) wbuf_bytes[b] = 256u;
        total_wbuf_bytes += wbuf_bytes[b];
    }

    std::array<vk_buffer, kDf2NumWeightBufs> w_bufs;
    std::array<vk_buffer, 6> emb_bufs;
    vk_buffer out_buf, k_buf, wk_buf, cb_buf;
    auto destroy_all = [&]() noexcept {
        for (auto & eb : emb_bufs) if (eb) ggml_vk_destroy_buffer(eb);
        if (cb_buf)  ggml_vk_destroy_buffer(cb_buf);
        if (wk_buf)  ggml_vk_destroy_buffer(wk_buf);
        if (k_buf)   ggml_vk_destroy_buffer(k_buf);
        if (out_buf) ggml_vk_destroy_buffer(out_buf);
        for (auto & wb : w_bufs) if (wb) ggml_vk_destroy_buffer(wb);
    };

    try {
        std::fprintf(stderr, "[VAULT_DFLASH2] Initializing BigApp Vulkan device 0 ...\n");
        std::fflush(stderr);
        ggml_backend_t vk_be = ggml_backend_vk_init(0);
        if (!vk_be) {
            ::close(fd_emb);
            return false;
        }
        auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
        if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u) {
            ::close(fd_emb);
            return false;
        }
        qwen_ensure_gdn_pipelines(ctx);
        ctx->pipeline_descriptor_set_requirements = 4096u;
        _Z38ggml_pipeline_allocate_descriptor_setsP23ggml_backend_vk_context(ctx);
        ctx->pipeline_descriptor_set_requirements = 0u;
        ctx->descriptor_set_idx = 0u;
        vk_device & dev = ctx->device;

        for (uint32_t b = 0u; b < kDf2NumWeightBufs; ++b) {
            w_bufs[b] = ggml_vk_create_buffer_check(
                dev, wbuf_bytes[b],
                vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            if (!w_bufs[b] || !w_bufs[b]->ptr) {
                destroy_all();
                ::close(fd_emb);
                return false;
            }
        }
        out_buf = ggml_vk_create_buffer_check(
            dev, kLmhBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        k_buf = ggml_vk_create_buffer_check(
            dev, kDf2KvBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        wk_buf = ggml_vk_create_buffer_check(
            dev, kDf2WorkBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        cb_buf = ggml_vk_create_buffer_check(
            dev, size_t(hdr.cpu_payload_bytes),
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                vk::MemoryPropertyFlagBits::eHostCached,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent);
        if (!out_buf || !out_buf->ptr || !k_buf || !wk_buf || !wk_buf->ptr || !cb_buf || !cb_buf->ptr) {
            destroy_all();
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

        // Optional Direct-RAM HostCached preload of all 1.33 GiB Q8_0 token_embd.weight (0 B Flexible RAM!)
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

        std::fprintf(stderr, "[VAULT_DFLASH2] Loading 1.80 GiB 5-Layer DFlash-2 + 491 MiB Full LM Head ...\n");
        std::fflush(stderr);
        for (uint32_t i = 0u; i < kDf2GpuSlotCount; ++i) {
            const auto & s = parsed_slots[i];
            uint8_t * slot_dst = static_cast<uint8_t *>(w_bufs[slot_bidx[i]]->ptr) + slot_loff[i];
            if (!pread_full(fd_df, slot_dst, s.nbytes, hdr.gpu_file_offset + s.rel_offset)) {
                destroy_all();
                ::close(fd_emb);
                return false;
            }
        }
        if (!pread_full(fd_df, static_cast<uint8_t *>(cb_buf->ptr), hdr.cpu_payload_bytes, hdr.cpu_file_offset)) {
            destroy_all();
            ::close(fd_emb);
            return false;
        }

        if (lmh_pre_soa4) {
            if (!pread_full(fd_lmh, static_cast<uint8_t *>(out_buf->ptr), kLmhBytes, lmh_data_off)) {
                destroy_all();
                ::close(fd_emb);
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
                    destroy_all();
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
        }

        // 4-worker parallel SOA4 transpose of all 36 IQ4_XS DFlash-2 weight matrices
        struct Df2VaultJob {
            uint8_t * buf_base;
            size_t    buf_cap;
            uint64_t  rel_off;
            uint32_t  r4_begin;
            uint32_t  r4_count;
            uint32_t  nblk_row;
            size_t    row4_bytes;
        };
        std::vector<Df2VaultJob> jobs;
        jobs.reserve(256);
        for (uint32_t i = 0u; i < kDf2GpuSlotCount; ++i) {
            const auto & s = parsed_slots[i];
            if ((s.flags_type & 0xFFFFu) != uint32_t(GGML_TYPE_IQ4_XS)) continue;
            const uint32_t nblk_row = s.ncols / 256u;
            const size_t   r4_bytes = size_t(nblk_row) * 136ull * 4ull;
            const uint32_t total_r4 = s.nrows / 4u;
            uint8_t * bbase = static_cast<uint8_t *>(w_bufs[slot_bidx[i]]->ptr);
            const size_t bcap = wbuf_bytes[slot_bidx[i]];
            for (uint32_t r0 = 0u; r0 < total_r4; r0 += 256u) {
                jobs.push_back(Df2VaultJob{
                    bbase, bcap, slot_loff[i], r0,
                    std::min<uint32_t>(256u, total_r4 - r0), nblk_row, r4_bytes
                });
            }
        }
        std::atomic<size_t> next_job{0};
        auto worker_fn = [&]() {
            std::vector<uint8_t> sc_in(16u * (33280u / 256u) * 136u * 4u);
            std::vector<uint8_t> sc_out(sc_in.size());
            while (true) {
                const size_t j = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (j >= jobs.size()) break;
                const auto & jb = jobs[j];
                for (uint32_t sub = 0u; sub < jb.r4_count; sub += 16u) {
                    const uint32_t n_r4 = std::min<uint32_t>(16u, jb.r4_count - sub);
                    const size_t boff = size_t(jb.rel_off) + size_t(jb.r4_begin + sub) * jb.row4_bytes;
                    const size_t slen = size_t(n_r4) * jb.row4_bytes;
                    qwen_wc_stream_copy_span(sc_in.data(), jb.buf_base, boff, slen, jb.buf_cap);
                    for (uint32_t g = 0u; g < n_r4; ++g) {
                        qwen_transpose_iq4_xs_4rows(
                            sc_in.data() + size_t(g) * jb.row4_bytes,
                            sc_out.data() + size_t(g) * jb.row4_bytes,
                            jb.nblk_row);
                    }
                    std::memcpy(jb.buf_base + boff, sc_out.data(), slen);
                }
            }
            _mm_sfence();
        };
        std::array<std::thread, 3> ths;
        for (auto & t : ths) t = std::thread(worker_fn);
        worker_fn();
        for (auto & t : ths) if (t.joinable()) t.join();

        std::memset(wk_buf->ptr, 0, kDf2WorkBufBytes);
        if (k_buf->ptr) std::memset(k_buf->ptr, 0, kDf2KvBufBytes);
        _mm_mfence();

        std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
        g_glim_dflash2.sl_base_bits.fill(0ull);
        uint16_t * init_grp_u16 = reinterpret_cast<uint16_t *>(
            static_cast<float *>(wk_buf->ptr) + kDf2WorkShortlistF32);
        for (uint32_t i = 0u; i < kGlimmerEagleStaticShortlistGroups; ++i) {
            const uint16_t g = kGlimmerEagleBaseRow4Groups[i];
            init_grp_u16[i] = g;
            g_glim_dflash2.sl_base_bits[g >> 6u] |= (1ull << (g & 63u));
        }
        g_glim_dflash2.sl_live_bits = g_glim_dflash2.sl_base_bits;
        qwen_df2_reset_dynamic_shortlist_meta_unlocked();

        {
            std::lock_guard<std::recursive_mutex> dev_lk(dev->mutex);
            g_glim_dflash2.cmd_pool.init(dev, dev->compute_queue.get());
            g_glim_dflash2.subctx = ggml_vk_create_temporary_context(g_glim_dflash2.cmd_pool);
            ggml_vk_ctx_begin(dev, g_glim_dflash2.subctx);
            vk::MemoryBarrier mb(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
            g_glim_dflash2.subctx->s->buffer->buf.pipelineBarrier(
                vk::PipelineStageFlagBits::eHost,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb }, {}, {});
            ggml_vk_ctx_end(g_glim_dflash2.subctx);
            ggml_vk_submit(g_glim_dflash2.subctx, dev->fence);
            VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_vault_dflash2_upload", dev);
            dev->device.resetFences({ dev->fence });
            ggml_vk_command_pool_cleanup(dev, g_glim_dflash2.cmd_pool);
        }

        const uint8_t * cb_ptr = static_cast<const uint8_t *>(cb_buf->ptr);
        g_glim_dflash2.vk_be = vk_be;
        g_glim_dflash2.vk_ctx = ctx;
        g_glim_dflash2.target_output = nullptr;
        g_glim_dflash2.target_tok_embd = nullptr;
        g_glim_dflash2.target_n_layer = 52u;
        g_glim_dflash2.n_vocab = 202048u;
        g_glim_dflash2.vault_mode = true;
        g_glim_dflash2.vault_out_w_buf = std::move(out_buf);
        for (uint32_t eb = 0u; eb < 6u; ++eb) g_glim_dflash2.vault_embd_bufs[eb] = std::move(emb_bufs[eb]);
        g_glim_dflash2.vault_embd_fd = fd_emb;
        g_glim_dflash2.vault_embd_offset = emb_off;
        for (uint32_t b = 0u; b < kDf2NumWeightBufs; ++b) g_glim_dflash2.weight_bufs[b] = std::move(w_bufs[b]);
        g_glim_dflash2.slot_buf_idx = slot_bidx;
        g_glim_dflash2.slot_local_off = slot_loff;
        g_glim_dflash2.kv_buf = std::move(k_buf);
        g_glim_dflash2.work_buf = std::move(wk_buf);
        g_glim_dflash2.cpu_blob_vk_buf = std::move(cb_buf);
        g_glim_dflash2.total_direct_bytes =
            total_wbuf_bytes + kLmhBytes + kDf2KvBufBytes + kDf2WorkBufBytes + hdr.cpu_payload_bytes + emb_direct_bytes;
        g_glim_dflash2.total_flexible_bytes = 0ull;
        g_glim_dflash2.pred_codebook_bf16 = reinterpret_cast<const uint16_t *>(cb_ptr + parsed_slots[79].rel_offset);
        g_glim_dflash2.succ_codebook_bf16 = reinterpret_cast<const uint16_t *>(cb_ptr + parsed_slots[80].rel_offset);
        g_glim_dflash2.mask_embd_f32      = reinterpret_cast<const float *>(cb_ptr + parsed_slots[81].rel_offset);
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(g_glim_dflash2.cached_mask_embd.data()),
            reinterpret_cast<const uint8_t *>(g_glim_dflash2.mask_embd_f32),
            0u,
            6656ull * sizeof(float),
            6656ull * sizeof(float));
        g_glim_dflash2.slots = parsed_slots;
        qwen_df2_detect_contiguous_qkv(g_glim_dflash2);
        g_glim_dflash2.req_gen = 1u;
        g_glim_dflash2.kv_min_pos = 1;
        g_glim_dflash2.kv_max_pos = 0;
        g_glim_dflash2.loaded = true;
        std::fprintf(stderr, "[VAULT_DFLASH2] READY (direct_bytes=%llu, embd_ram=%d)\n",
                     static_cast<unsigned long long>(g_glim_dflash2.total_direct_bytes),
                     (emb_direct_bytes > 0ull) ? 1 : 0);
        std::fflush(stderr);
        return true;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[VAULT_DFLASH2] init exception: %s\n", ex.what());
        std::fflush(stderr);
        destroy_all();
        ::close(fd_emb);
        return false;
    } catch (...) {
        destroy_all();
        ::close(fd_emb);
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_vault_dflash2_reset(int32_t trim_len) noexcept {
    if (!qwen_glim_vault_dflash2_is_ready()) return;
    if (trim_len <= 0) {
        qwen_glim_dflash2_reset_kv();
    } else {
        qwen_glim_dflash2_trim_kv(trim_len);
    }
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_vault_dflash2_inject(
    uint32_t flags,
    int32_t  pos_base,
    uint32_t n_tok,
    const float * taps_5x6656) noexcept
{
    if (!qwen_glim_vault_dflash2_is_ready()) return false;
    if ((flags & 1u) != 0u) {
        qwen_glim_dflash2_reset_kv();
    }
    if (n_tok == 0u) return true;
    return qwen_glim_dflash2_inject_kv_host5(pos_base, n_tok, taps_5x6656);
}

// Multi-outcome 5-Layer DFlash-2 BigApp lookahead RPC entry:
//   - Injects `n_commit` exact committed 5-tap target vectors (`[commit_pos_base .. commit_pos_base + n_commit - 1]`).
//   - Evaluates up to `n_cands` (`<= 2`, finishing in ~31 ms << 50 ms primary 52L verify -> 0.000 ms wait!)
//     candidate next-step outcomes `(cands[c*3+0]=path, cands[c*3+1]=acc, cands[c*3+2]=next_pending_tok)`,
//     writing `30` int32s per emitted entry:
//       `[0]=match_path, [1]=match_acc, [2]=match_next_pending, [3..20]=tree18[0..17], [21..29]=next_cands9[0..8]`.
extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_vault_dflash2_lookahead(
    uint32_t flags,
    int32_t  commit_pos_base,
    uint32_t n_commit,
    const float * commit_taps_5x6656,
    int32_t  step_base_pos,
    uint32_t block_len_and_cap,
    float    p_min,
    uint32_t n_cands,
    const int32_t * cands3x3,
    int32_t * out_entries3x30) noexcept
{
    if (!out_entries3x30 || !qwen_glim_vault_dflash2_is_ready()) return 0u;
    std::memset(out_entries3x30, 0, 90u * sizeof(int32_t));
    const auto t0 = std::chrono::steady_clock::now();
    if ((flags & 1u) != 0u) {
        qwen_glim_dflash2_reset_kv();
    }
    if (n_commit > 0u) {
        if (!commit_taps_5x6656 || commit_pos_base < 0) return 0u;
        if (!qwen_glim_dflash2_inject_kv_host5(commit_pos_base, n_commit, commit_taps_5x6656)) {
            return 0u;
        }
    }
    if (!cands3x3 || n_cands == 0u || step_base_pos < 0) return 0u;

    // Fast 2-Stage In-Distribution 5-Layer DFlash-2 Lookahead (`flags & 2u`, ~32 ms << 50 ms primary verify!):
    //   Stage 1 (Pass 0, ~10.8 ms): Exact-KV `B = clamp(lq_na + 2, 5, 6)` `[embd(pending), MASK x (4..5)]` at `step_base_pos`
    //     -> predicts full-accept bonus tokens `(b1, b2)` even when `lq_na == 4` (~40% match rate!) AND builds exact-KV rejection branches!
    //   Stage 2 (Pass 1, ~10.8 ms): 100% In-Distribution `B = 5, K = 4` `[embd(b1), MASK x 4]` at `step_base_pos + 1 + lq_na`
    //     -> full 4-token high-accuracy (~86% acceptance!) continuation for `(0, lq_na, b1)` (plus optional `b2` on 2-way ties)!
    if ((flags & 2u) != 0u) {
        if (step_base_pos < 1 || cands3x3[0] < 0 || uint32_t(cands3x3[0]) >= 202048u) {
            return 0u;
        }
        const uint32_t lq_na = static_cast<uint32_t>(std::max<int32_t>(0, std::min<int32_t>(4, cands3x3[1])));
        int32_t  b_hints[9]{ -1, -1, -1, -1, -1, -1, -1, -1, -1 };
        uint32_t n_rej = 0u;
        int32_t  rej_entries[90]{};

        // Stage 1: Exact-KV Pass 0 at `step_base_pos` (`0` missing KV tokens)
        (void)qwen_glim_dflash2_draft_block_impl(
            cands3x3[0],
            step_base_pos,
            block_len_and_cap | (1u << 16u),
            p_min,
            nullptr,
            b_hints,
            cands3x3,
            rej_entries,
            &n_rej);

        uint32_t n_emitted = 0u;
        const uint32_t cap_d = ((block_len_and_cap >> 8u) & 0xFFu);
        const uint32_t eff_cap = (cap_d >= 1u && cap_d <= 4u) ? cap_d : 4u;
        // Enable `remote_la_mode` (`1u << 17u`: `p0 >= 0.64`, NO weak `p1=0.42` root-rescue!) and evaluate b1 (+ optional b2 tie, <= 32 ms << 50 ms!)
        const uint32_t b5_flags = 5u | (eff_cap << 8u) | (1u << 16u) | (1u << 17u) | (block_len_and_cap & (1u << 18u));
        const int32_t  full_anchor_pos = step_base_pos + 1 + static_cast<int32_t>(lq_na);

        for (uint32_t bi = 0u; bi < 2u && n_emitted < 4u; ++bi) {
            const int32_t btok = b_hints[bi];
            if (btok < 0 || uint32_t(btok) >= 202048u) continue;
            int32_t t18[18]{};
            const uint32_t got = qwen_glim_dflash2_draft_block_impl(
                btok,
                full_anchor_pos,
                b5_flags,
                p_min,
                t18,
                nullptr);
            if (got > 0u && t18[0] >= 1) {
                int32_t * dst = out_entries3x30 + n_emitted * 21u;
                std::memset(dst, 0, 21u * sizeof(int32_t));
                dst[0] = 0;
                dst[1] = static_cast<int32_t>(lq_na);
                dst[2] = btok;
                std::memcpy(dst + 3u, t18, 18u * sizeof(int32_t));
                ++n_emitted;
            }
        }

        for (uint32_t e = 0u; e < n_rej && n_emitted < 4u; ++e) {
            const int32_t * src_e = rej_entries + e * 21u;
            bool dup = false;
            for (uint32_t d = 0u; d < n_emitted; ++d) {
                const int32_t * prev_d = out_entries3x30 + d * 21u;
                if (prev_d[0] == src_e[0] && prev_d[1] == src_e[1] && prev_d[2] == src_e[2]) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                std::memcpy(out_entries3x30 + n_emitted * 21u, src_e, 21u * sizeof(int32_t));
                ++n_emitted;
            }
        }

        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        g_glim_dflash2.vault_lookahead_calls.fetch_add(1u, std::memory_order_relaxed);
        g_glim_dflash2.vault_lookahead_entries.fetch_add(n_emitted, std::memory_order_relaxed);
        g_glim_dflash2.vault_lookahead_us.fetch_add(us, std::memory_order_relaxed);
        return n_emitted;
    }

    const uint32_t max_eval = std::min<uint32_t>(n_cands, 2u);
    uint32_t n_emitted = 0u;
    for (uint32_t c = 0u; c < max_eval && n_emitted < 3u; ++c) {
        const int32_t c_path = cands3x3[c * 3u + 0u];
        const int32_t c_acc  = cands3x3[c * 3u + 1u];
        const int32_t c_tok  = cands3x3[c * 3u + 2u];
        if (c_path < 0 || c_acc < 0 || c_acc > 15 || c_tok < 0 || uint32_t(c_tok) >= 202048u) {
            continue;
        }
        const int32_t anchor_pos = step_base_pos + 1 + c_acc;
        if (anchor_pos < 1) continue;

        int32_t t18[18]{};
        int32_t nc9[9];
        for (uint32_t i = 0u; i < 9u; ++i) nc9[i] = -1;
        const uint32_t got = qwen_glim_dflash2_draft_block_impl(
            c_tok,
            anchor_pos,
            block_len_and_cap | (1u << 16u) | (1u << 17u),
            p_min,
            t18,
            nc9);
        if (got == 0u || t18[0] <= 0) {
            continue;
        }
        int32_t * dst = out_entries3x30 + n_emitted * 30u;
        dst[0] = c_path;
        dst[1] = c_acc;
        dst[2] = c_tok;
        std::memcpy(dst + 3u,  t18, 18u * sizeof(int32_t));
        std::memcpy(dst + 21u, nc9, 9u * sizeof(int32_t));
        ++n_emitted;
    }

    const uint64_t us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    g_glim_dflash2.vault_lookahead_calls.fetch_add(1u, std::memory_order_relaxed);
    g_glim_dflash2.vault_lookahead_entries.fetch_add(n_emitted, std::memory_order_relaxed);
    g_glim_dflash2.vault_lookahead_us.fetch_add(us, std::memory_order_relaxed);
    return n_emitted;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_vault_dflash2_stats(uint64_t * out5) noexcept {
    if (!out5) return;
    out5[0] = qwen_glim_vault_dflash2_is_ready() ? 1ull : 0ull;
    out5[1] = g_glim_dflash2.vault_lookahead_calls.load(std::memory_order_relaxed);
    out5[2] = g_glim_dflash2.vault_lookahead_entries.load(std::memory_order_relaxed);
    out5[3] = g_glim_dflash2.vault_lookahead_us.load(std::memory_order_relaxed);
    out5[4] = g_glim_dflash2.total_direct_bytes;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_stats(uint64_t * out9) noexcept {
    if (!out9) return;
    out9[0] = g_glim_dflash2.loaded ? 1ull : 0ull;
    out9[1] = g_glim_dflash2.total_direct_bytes;
    out9[2] = g_glim_dflash2.total_flexible_bytes;
    out9[3] = g_glim_dflash2.inject_calls.load(std::memory_order_relaxed);
    out9[4] = g_glim_dflash2.inject_tokens.load(std::memory_order_relaxed);
    out9[5] = g_glim_dflash2.inject_us.load(std::memory_order_relaxed);
    out9[6] = g_glim_dflash2.draft_calls.load(std::memory_order_relaxed);
    out9[7] = g_glim_dflash2.drafted_tokens.load(std::memory_order_relaxed);
    out9[8] = g_glim_dflash2.draft_us.load(std::memory_order_relaxed);
}

static bool qwen_df2_eval_saved_lattice_top3_unlocked(
    const GlimmerDFlash2VkState::Df2SavedLattice & lat,
    uint32_t step,
    int32_t prev,
    int32_t & id1, float & p1,
    int32_t & id2, float & p2,
    int32_t & id3, float & p3) noexcept
{
    auto & df = g_glim_dflash2;
    id1 = -1; id2 = -1; id3 = -1;
    p1 = 0.0f; p2 = 0.0f; p3 = 0.0f;
    if (!lat.valid || step >= lat.n_cols || prev < 0 || uint32_t(prev) >= df.n_vocab) return false;
    const size_t cb_total_bytes = size_t(df.n_vocab) * 256ull * sizeof(uint16_t);
    alignas(32) uint16_t cb_row_stage[256];
    alignas(32) float cond[256];
    const uint32_t * col_top = lat.top16 + step * 32u;

    const float * precomp_row = nullptr;
    if (lat.has_gpu_pw) {
        if (step == 0u) {
            if (prev == lat.last_unmasked_tok) {
                precomp_row = lat.pw;
            }
        } else {
            const uint32_t * prev_top = lat.top16 + (step - 1u) * 32u;
            for (uint32_t ps = 0u; ps < 16u; ++ps) {
                if (prev_top[2u * ps + 1u] == uint32_t(prev)) {
                    precomp_row = lat.pw + step * 256u + ps * 16u;
                    break;
                }
            }
        }
    }
    if (!precomp_row) {
        const float * gate = lat.gate + step * 256u;
        qwen_wc_stream_copy_span(
            reinterpret_cast<uint8_t *>(cb_row_stage),
            reinterpret_cast<const uint8_t *>(df.pred_codebook_bf16),
            size_t(prev) * 256ull * sizeof(uint16_t),
            256ull * sizeof(uint16_t),
            cb_total_bytes);
        qwen_df2_build_cond256(cb_row_stage, gate, cond);
    }

    float scores[16];
    int32_t cids[16];
    uint32_t valid_mask = 0u;
    int b1 = -1, b2 = -1, b3 = -1;
    float s1 = -1.0e30f, s2 = -1.0e30f, s3 = -1.0e30f;
    for (uint32_t k = 0u; k < 16u; ++k) {
        float unary = 0.0f;
        std::memcpy(&unary, &col_top[2u * k + 0u], sizeof(float));
        const uint32_t cid = col_top[2u * k + 1u];
        if (cid >= df.n_vocab || !std::isfinite(unary)) {
            scores[k] = -1.0e30f;
            cids[k]   = -1;
            continue;
        }
        float sc = -1.0e30f;
        if (precomp_row) {
            sc = precomp_row[k];
            if (!std::isfinite(sc)) {
                scores[k] = -1.0e30f;
                cids[k]   = -1;
                continue;
            }
        } else {
            qwen_wc_stream_copy_span(
                reinterpret_cast<uint8_t *>(cb_row_stage),
                reinterpret_cast<const uint8_t *>(df.succ_codebook_bf16),
                size_t(cid) * 256ull * sizeof(uint16_t),
                256ull * sizeof(uint16_t),
                cb_total_bytes);
            sc = unary + qwen_df2_dot256_bf16_f32(cb_row_stage, cond);
        }
        valid_mask |= (1u << k);
        cids[k]   = static_cast<int32_t>(cid);
        scores[k] = sc;
        if (sc > s1) {
            s3 = s2; b3 = b2;
            s2 = s1; b2 = b1;
            s1 = sc; b1 = int(k);
        } else if (sc > s2 && int32_t(cid) != (b1 >= 0 ? cids[b1] : -1)) {
            s3 = s2; b3 = b2;
            s2 = sc; b2 = int(k);
        } else if (sc > s3 && int32_t(cid) != (b1 >= 0 ? cids[b1] : -1) && int32_t(cid) != (b2 >= 0 ? cids[b2] : -1)) {
            s3 = sc; b3 = int(k);
        }
    }
    if (b1 < 0 || (valid_mask & (1u << uint32_t(b1))) == 0u) return false;
    float sum_exp = 0.0f;
    for (uint32_t k = 0u; k < 16u; ++k) {
        if ((valid_mask & (1u << k)) != 0u) {
            sum_exp += std::exp(scores[k] - s1);
        }
    }
    if (!(sum_exp > 0.0f)) return false;
    const float inv_z = 1.0f / sum_exp;
    id1 = cids[b1]; p1 = inv_z;
    if (b2 >= 0) { id2 = cids[b2]; p2 = std::exp(s2 - s1) * inv_z; }
    if (b3 >= 0) { id3 = cids[b3]; p3 = std::exp(s3 - s1) * inv_z; }
    return true;
}

static uint32_t qwen_df2_walk_saved_lattice_unlocked(
    const GlimmerDFlash2VkState::Df2SavedLattice & lat,
    uint32_t start_step,
    int32_t bonus_tok,
    uint32_t max_tot_draft,
    float root_p_min,
    bool allow_tree,
    int32_t * out_tree18,
    float * out_root_p1,
    float * out_full_mass = nullptr) noexcept
{
    auto & df = g_glim_dflash2;
    if (out_root_p1) *out_root_p1 = 0.0f;
    if (out_full_mass) *out_full_mass = 0.0f;
    if (!out_tree18 || !lat.valid || start_step >= lat.n_cols || max_tot_draft == 0u ||
        bonus_tok < 0 || uint32_t(bonus_tok) >= df.n_vocab) {
        return 0u;
    }
    std::memset(out_tree18, 0, 18u * sizeof(int32_t));

    auto eval_lat_top3 = [&](uint32_t step, int32_t prev,
                             int32_t & id1, float & p1,
                             int32_t & id2, float & p2,
                             int32_t & id3, float & p3) noexcept -> bool {
        return qwen_df2_eval_saved_lattice_top3_unlocked(lat, step, prev, id1, p1, id2, p2, id3, p3);
    };

    struct ForkCand {
        uint32_t rel_step;
        int32_t  tok;
        float    q;
        float    raw_mass;
    };
    ForkCand forks[12]{};
    uint32_t n_forks = 0u;

    const uint32_t avail_cols = lat.n_cols - start_step;
    const uint32_t max_tot    = std::min<uint32_t>(7u, max_tot_draft);
    const uint32_t max_a      = std::min<uint32_t>(avail_cols, max_tot);
    int32_t  a_buf[8]{};
    float    a_mass[8]{};
    uint32_t n_a = 0u;
    int32_t  prev_tok = bonus_tok;
    float    reach_p  = 1.0f;
    bool     used_split = false;
    bool     root_wide  = false;

    for (uint32_t rel = 0u; rel < max_a; ++rel) {
        int32_t id1 = -1, id2 = -1, id3 = -1;
        float p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (!eval_lat_top3(start_step + rel, prev_tok, id1, p1, id2, p2, id3, p3)) {
            break;
        }
        if (rel == 0u && out_root_p1) {
            *out_root_p1 = p1;
        }
        const float step_p_min = (rel == 0u)
            ? root_p_min
            : (used_split
                ? ((rel == 1u) ? std::max<float>(0.56f, root_p_min + 0.04f) : 1.01f)
                : ((rel == 1u) ? (root_p_min * 0.94f) : (root_p_min * 0.90f)));
        const bool frontier_split =
            (allow_tree && !used_split && rel <= 2u && p1 < step_p_min &&
             (n_a + 2u <= max_tot) && id2 >= 0 && id2 != id1 &&
             p1 >= 0.27f && p2 >= 0.14f &&
             (reach_p * p1) >= 0.21f && (reach_p * p2) >= 0.12f &&
             (p1 + p2) >= 0.50f);
        const bool root_rescue =
            (allow_tree && rel == 0u && p1 < step_p_min && !frontier_split &&
             id1 >= 0 && id2 >= 0 && id2 != id1 && p1 >= 0.24f && p2 >= 0.12f && (p1 + p2) >= 0.42f);
        if ((step_p_min > 0.0f && p1 < step_p_min && !frontier_split && !root_rescue) ||
            (rel >= 3u && (reach_p * p1) < 0.42f)) {
            break;
        }
        if (root_rescue) {
            root_wide = true;
            if (n_forks < 12u) forks[n_forks++] = ForkCand{ 0u, id2, p2 + 1.0f, p2 };
            if (id3 >= 0 && id3 != id1 && id3 != id2 && p3 >= 0.10f && n_forks < 12u) {
                forks[n_forks++] = ForkCand{ 0u, id3, p3, p3 };
            }
        } else if (frontier_split) {
            used_split = true;
            const float fm = reach_p * p2;
            if (n_forks < 12u) forks[n_forks++] = ForkCand{ rel, id2, fm + 1.0f, fm };
            if (rel == 0u && id3 >= 0 && id3 != id1 && id3 != id2 && p3 >= 0.11f && n_forks < 12u) {
                forks[n_forks++] = ForkCand{ 0u, id3, p3, p3 };
            }
        } else {
            if (allow_tree && rel <= 2u && id2 >= 0 && id2 != id1 &&
                p2 >= 0.11f && (reach_p * p2) >= 0.09f && n_forks < 12u) {
                const float fm = reach_p * p2;
                forks[n_forks++] = ForkCand{ rel, id2, fm, fm };
            }
            if (allow_tree && rel == 0u && id3 >= 0 && id3 != id1 && id3 != id2 && p3 >= 0.10f && n_forks < 12u) {
                forks[n_forks++] = ForkCand{ 0u, id3, p3, p3 };
            }
        }
        a_mass[n_a]  = reach_p * p1;
        a_buf[n_a++] = id1;
        prev_tok     = id1;
        reach_p     *= p1;
        if (root_wide) {
            break;
        }
        if (used_split && (n_a + 1u >= max_tot)) {
            break;
        }
    }
    if (n_a == 0u) return 0u;

    out_tree18[0] = static_cast<int32_t>(n_a);
    for (uint32_t i = 0u; i < n_a && i < 7u; ++i) {
        out_tree18[1u + i] = a_buf[i];
    }
    uint32_t n_b = 0u, split_b = 0u;
    uint32_t n_c = 0u;
    if (allow_tree && n_forks > 0u) {
        for (uint32_t i = 0u; i < n_forks; ++i) {
            for (uint32_t j = i + 1u; j < n_forks; ++j) {
                if (forks[j].q > forks[i].q) {
                    const ForkCand tmp = forks[i];
                    forks[i] = forks[j];
                    forks[j] = tmp;
                }
            }
        }
        auto min_mass_slot = [](uint32_t cur_d) noexcept -> float {
            if (cur_d == 1u) return 0.125f;
            if (cur_d == 2u) return 0.085f;
            if (cur_d == 3u) return 0.340f;
            return 0.110f;
        };
        const uint32_t side_cap = (n_a >= 4u || forks[0].raw_mass >= 0.36f) ? max_tot : std::min<uint32_t>(3u, max_tot);
        if ((n_a == side_cap || n_a == max_tot) && n_a >= 2u && forks[0].rel_step + 1u < n_a &&
            forks[0].tok >= 0 && forks[0].tok != a_buf[forks[0].rel_step] &&
            forks[0].raw_mass > a_mass[n_a - 1u] + 0.02f) {
            --n_a;
            out_tree18[0] = static_cast<int32_t>(n_a);
            out_tree18[1u + n_a] = 0;
        }
        int32_t b0_placed = -1;
        if (n_a < side_cap && forks[0].rel_step < n_a &&
            forks[0].tok >= 0 && forks[0].tok != a_buf[forks[0].rel_step] &&
            forks[0].raw_mass >= min_mass_slot(n_a)) {
            split_b   = forks[0].rel_step;
            b0_placed = forks[0].tok;
            out_tree18[8]  = static_cast<int32_t>(split_b);
            out_tree18[10] = b0_placed;
            n_b = 1u;
            if ((n_a + 2u <= side_cap) && (start_step + split_b + 1u < lat.n_cols)) {
                int32_t b1_1 = -1, b1_2 = -1, b1_3 = -1;
                float bp1_1 = 0.0f, bp1_2 = 0.0f, bp1_3 = 0.0f;
                if (eval_lat_top3(start_step + split_b + 1u, b0_placed, b1_1, bp1_1, b1_2, bp1_2, b1_3, bp1_3) &&
                    b1_1 >= 0 && bp1_1 >= 0.46f && (forks[0].raw_mass * bp1_1) >= min_mass_slot(n_a + 1u)) {
                    out_tree18[11] = b1_1;
                    n_b = 2u;
                }
            }
            out_tree18[9] = static_cast<int32_t>(n_b);
        }
        if (b0_placed >= 0 && (n_a + n_b) < side_cap) {
            const float c_min = min_mass_slot(n_a + n_b);
            for (uint32_t fi = 1u; fi < n_forks; ++fi) {
                if (forks[fi].rel_step < n_a && forks[fi].tok >= 0 &&
                    forks[fi].raw_mass >= c_min &&
                    forks[fi].tok != a_buf[forks[fi].rel_step] &&
                    !(forks[fi].rel_step == split_b && forks[fi].tok == b0_placed)) {
                    out_tree18[14] = static_cast<int32_t>(forks[fi].rel_step);
                    out_tree18[15] = 1;
                    out_tree18[16] = forks[fi].tok;
                    n_c = 1u;
                    break;
                }
            }
        }
    }
    if (out_full_mass && n_a > 0u) {
        *out_full_mass = a_mass[n_a - 1u];
    }
    return n_a + n_b + n_c;
}

extern "C" __attribute__((visibility("default"))) bool qwen_glim_dflash2_try_resolve_idle_lookahead(
    int32_t cur_pos,
    int32_t tail_n_acc,
    bool tail_rescued_b,
    bool tail_rescued_c,
    const int32_t * sent_draft_ids,
    int32_t bonus_tok,
    uint32_t max_tot_draft,
    float p_min,
    bool allow_tree,
    int32_t * out_tree18) noexcept
{
    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    auto & df = g_glim_dflash2;
    if (!df.loaded || !out_tree18 || cur_pos < 1 || tail_n_acc < 0 ||
        bonus_tok < 0 || uint32_t(bonus_tok) >= df.n_vocab || max_tot_draft == 0u) {
        return false;
    }
    df.idle_la_tries.fetch_add(1u, std::memory_order_relaxed);
    qwen_df2_observe_tokens_unlocked(&bonus_tok, 1u);

    const uint32_t actual_branch = tail_rescued_b ? 1u : (tail_rescued_c ? 2u : 0u);
    auto try_unmasked_slot = [&](const GlimmerDFlash2VkState::Df2SavedLattice & sl) noexcept -> bool {
        if (!sl.valid || sl.req_gen != df.req_gen || sl.anchor_pos != cur_pos ||
            sl.match_branch != actual_branch || uint32_t(tail_n_acc) != sl.prefix_na ||
            sl.n_cols < 2u || sent_draft_ids == nullptr) {
            return false;
        }
        if (sl.match_branch == 0u) {
            for (uint32_t j = 0u; j < sl.prefix_na; ++j) {
                if (sent_draft_ids[j] != sl.prefix_a[j]) return false;
            }
        } else if (sl.match_branch == 1u) {
            for (uint32_t j = 0u; j + 1u < sl.prefix_na; ++j) {
                if (sent_draft_ids[j] != sl.prefix_a[j]) return false;
            }
        } else {
            return false;
        }
        int bonus_rank = -1;
        for (uint32_t k = 0u; k < 6u; ++k) {
            if (sl.top16[2u * k + 1u] == uint32_t(bonus_tok)) {
                bonus_rank = static_cast<int>(k);
                break;
            }
        }
        if (bonus_rank < 0) return false;

        float root_p1 = 0.0f;
        float full_m  = 0.0f;
        const float la_pm = std::max<float>(0.42f, p_min + (bonus_rank <= 1 ? 0.0f : (bonus_rank <= 3 ? 0.02f : 0.05f)));
        const uint32_t tot = qwen_df2_walk_saved_lattice_unlocked(
            sl, /*start_step=*/1u, bonus_tok, max_tot_draft, la_pm, allow_tree, out_tree18, &root_p1, &full_m);
        const uint32_t na = (out_tree18[0] > 0) ? static_cast<uint32_t>(out_tree18[0]) : 0u;
        const float min_r_na2  = std::max<float>(0.40f, p_min + (bonus_rank == 0 ? -0.02f : (bonus_rank <= 2 ? 0.01f : 0.04f)));
        const float min_r_tot3 = std::max<float>(0.36f, p_min - 0.06f + (bonus_rank <= 1 ? 0.0f : 0.04f));
        if (tot >= 2u && na >= 1u &&
            ((na >= 2u && root_p1 >= min_r_na2) ||
             (tot >= 3u && root_p1 >= min_r_tot3) ||
             (na == 1u && bonus_rank <= 1 && root_p1 >= 0.56f))) {
            df.last_sync_full_mass    = (full_m > 0.0f) ? full_m : root_p1;
            df.last_sync_root_alt_tok = -1;
            df.last_sync_root_alt_p   = 0.0f;
            df.last_sync_alt_step     = 0u;
            df.last_sync_alt_tok      = -1;
            df.last_sync_alt_reach    = 0.0f;
            df.idle_la_hits_b.fetch_add(1u, std::memory_order_relaxed);
            df.drafted_tokens.fetch_add(tot, std::memory_order_relaxed);
            return true;
        }
        return false;
    };

    if (try_unmasked_slot(df.idle_la.pass_b) || try_unmasked_slot(df.idle_la.pass_c)) {
        return true;
    }

    const auto & pa = df.idle_la.pass_a;
    const uint32_t acc_u = static_cast<uint32_t>(tail_n_acc);
    if (pa.valid && pa.req_gen == df.req_gen && pa.anchor_pos == cur_pos &&
        actual_branch == 0u && acc_u <= 1u && (acc_u + 2u) <= pa.n_cols) {
        const uint32_t * bonus_col_top = pa.top16 + acc_u * 32u;
        bool bonus_in_top4 = false;
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (bonus_col_top[2u * k + 1u] == uint32_t(bonus_tok)) {
                bonus_in_top4 = true;
                break;
            }
        }
        if (bonus_in_top4) {
            float root_p1 = 0.0f;
            const float la_pm_a = std::max<float>(0.52f, p_min + 0.05f);
            const uint32_t tot = qwen_df2_walk_saved_lattice_unlocked(
                pa, /*start_step=*/acc_u + 1u, bonus_tok, max_tot_draft, la_pm_a, allow_tree, out_tree18, &root_p1);
            const uint32_t na = (out_tree18[0] > 0) ? static_cast<uint32_t>(out_tree18[0]) : 0u;
            if (tot >= 2u && ((na >= 2u && root_p1 >= 0.54f) || (tot >= 3u && root_p1 >= 0.42f))) {
                df.idle_la_hits_a.fetch_add(1u, std::memory_order_relaxed);
                df.drafted_tokens.fetch_add(tot, std::memory_order_relaxed);
                return true;
            }
        }
    }
    return false;
}

static inline uint32_t qwen_df2_extract_packed_spine_na(uint32_t packed_n_draft, const int32_t * sent_draft_ids) noexcept {
    if ((packed_n_draft & 0x80000000u) == 0u) {
        return packed_n_draft & 0xFFu;
    }
    const uint32_t nd = packed_n_draft & 0x0Fu;
    if (nd == 0u) return 0u;
    const uint32_t plo = sent_draft_ids ? static_cast<uint32_t>(sent_draft_ids[15]) : 0u;
    uint32_t na = 1u;
    for (uint32_t c = 2u; c <= nd; ++c) {
        const uint32_t p = (c <= 9u)
            ? ((plo >> (4u * (c - 2u))) & 0x0Fu)
            : ((packed_n_draft >> (4u + 4u * (c - 10u))) & 0x0Fu);
        if (p != c - 1u) break;
        ++na;
    }
    return na;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_run_idle_lookahead(
    bool need_inject_and_pass_a,
    int32_t inject_pos_base,
    uint32_t n_inject,
    const float * head_taps_3x6656,
    const uint32_t * col_indices,
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t sent_na,
    const int32_t * sent_a,
    bool allow_pass_b,
    uint32_t block_len_flags,
    float p_min) noexcept
{
    // Wave 3 Plan A: Execute up to TWO fast (~6.5 ms each = ~13.0 ms << 28.5 ms Head 28-layer compute!)
    // unmasked contingency lookahead passes (`pass_b` = full Branch-A accept, `pass_c` = partial `acc==1` OR Branch-B rescue)
    // inside Tail's 100% idle window while Head computes Layers 0..27!
    const uint32_t sl_flag = block_len_flags & kDf2FlagShortlistLmh;
    const uint32_t unp_na  = qwen_df2_extract_packed_spine_na(sent_na, sent_a);
    const uint32_t raw_bt  = std::clamp<uint32_t>(std::max<uint32_t>(block_len_flags & 0xFFu, unp_na + 2u), 5u, 8u);
    const uint32_t unp_sb  = ((sent_na & 0x80000000u) != 0u) ? 0u : ((sent_na >> 8u) & 0xFFu);
    const uint32_t unp_nb  = ((sent_na & 0x80000000u) != 0u) ? 0u : ((sent_na >> 16u) & 0xFFu);

    auto maybe_run_pass_c = [&]() noexcept {
        if (!allow_pass_b || sent_a == nullptr) return;
        int32_t pc_prefix[7]{};
        uint32_t pc_len = 0u;
        uint32_t pc_branch = 0u;
        if (unp_na >= 2u && unp_na <= 6u && sent_a[0] >= 0) {
            pc_prefix[0] = sent_a[0];
            pc_len       = 1u;
            pc_branch    = 0u;
        } else if (unp_na == 1u && unp_nb >= 1u && unp_sb == 0u && sent_a[1] >= 0) {
            pc_prefix[0] = sent_a[1];
            pc_len       = 1u;
            pc_branch    = 1u;
        }
        if (pc_len > 0u) {
            const DFlash2PassBPrefixArgs cargs{ pc_len, pc_prefix, pc_branch };
            (void)qwen_glim_dflash2_draft_block_impl(
                anchor_tok_id,
                anchor_pos,
                raw_bt | kDf2FlagCapturePassC | sl_flag,
                p_min,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &cargs);
        }
    };

    if (need_inject_and_pass_a) {
        g_glim_dflash2.idle_la.clear();
        if (allow_pass_b && unp_na >= 1u && unp_na <= 6u && sent_a != nullptr &&
            n_inject >= 1u && n_inject <= 16u && inject_pos_base >= 0) {
            bool inj_ok = false;
            const DFlash2FusedInjectArgs fargs{
                inject_pos_base,
                n_inject,
                head_taps_3x6656,
                0u,
                col_indices,
                &inj_ok
            };
            const DFlash2PassBPrefixArgs bargs{ unp_na, sent_a, 0u };
            (void)qwen_glim_dflash2_draft_block_impl(
                anchor_tok_id,
                anchor_pos,
                raw_bt | kDf2FlagCapturePassB | sl_flag,
                p_min,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &fargs,
                &bargs);
            if (inj_ok) {
                maybe_run_pass_c();
                return;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        int32_t dummy18[18]{};
        bool inj_ok = false;
        if (n_inject >= 1u && n_inject <= 16u && inject_pos_base >= 0) {
            const DFlash2FusedInjectArgs fargs{
                inject_pos_base,
                n_inject,
                head_taps_3x6656,
                0u,
                col_indices,
                &inj_ok
            };
            (void)qwen_glim_dflash2_draft_block_impl(
                anchor_tok_id,
                anchor_pos,
                6u | (5u << 8u) | (1u << 16u) | kDf2FlagCapturePassA | sl_flag,
                p_min,
                dummy18,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                &fargs,
                nullptr);
        }
        if (!inj_ok) {
            if (n_inject > 0u) {
                (void)qwen_glim_dflash2_inject_kv_impl(
                    inject_pos_base, n_inject, head_taps_3x6656, 0u, col_indices, nullptr);
            }
            (void)qwen_glim_dflash2_draft_block_impl(
                anchor_tok_id,
                anchor_pos,
                6u | (5u << 8u) | (1u << 16u) | kDf2FlagCapturePassA | sl_flag,
                p_min,
                dummy18,
                nullptr);
        }

        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        g_glim_dflash2.idle_la_runs.fetch_add(1u, std::memory_order_relaxed);
        g_glim_dflash2.idle_la_us.fetch_add(us, std::memory_order_relaxed);
        return;
    }

    if (allow_pass_b && unp_na >= 1u && unp_na <= 6u && sent_a != nullptr) {
        const DFlash2PassBPrefixArgs bargs{ unp_na, sent_a, 0u };
        (void)qwen_glim_dflash2_draft_block_impl(
            anchor_tok_id,
            anchor_pos,
            raw_bt | kDf2FlagCapturePassB | sl_flag,
            p_min,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &bargs);
        maybe_run_pass_c();
    }
}

static void qwen_glim_dflash2_run_idle_head_prefetch_core(
    bool do_inject,
    int32_t inject_pos_base,
    uint32_t n_inject,
    const float * head_taps_3x6656,
    const uint32_t * col_indices,
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t packed_n_draft,
    const int32_t * sent_draft_ids,
    uint32_t block_len_flags,
    float p_min,
    int32_t * out_pf6) noexcept
{
    if (!out_pf6) return;
    std::memset(out_pf6, 0, 6u * sizeof(int32_t));
    const uint32_t unp_na = qwen_df2_extract_packed_spine_na(packed_n_draft, sent_draft_ids);
    if (unp_na == 0u || unp_na > 6u || !sent_draft_ids || anchor_tok_id < 0 || anchor_pos < 1) {
        if (do_inject && n_inject > 0u) {
            (void)qwen_glim_dflash2_inject_kv_impl(
                inject_pos_base, n_inject, head_taps_3x6656, 0u, col_indices, nullptr);
        }
        return;
    }
    const uint32_t sl_flag  = block_len_flags & kDf2FlagShortlistLmh;
    const bool     is_stoch = ((block_len_flags & kDf2FlagStochWideTree) != 0u);

    float    full_prior = 0.0f;
    uint32_t alt_step   = 0u;
    int32_t  alt_tok    = -1;
    float    alt_reach  = 0.0f;
    {
        std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
        g_glim_dflash2.idle_la.clear();
        full_prior = std::pow(std::max<float>(1e-4f, g_glim_dflash2.last_sync_full_mass), 0.72f);
        alt_step   = g_glim_dflash2.last_sync_alt_step;
        alt_tok    = g_glim_dflash2.last_sync_alt_tok;
        alt_reach  = g_glim_dflash2.last_sync_alt_reach;
    }

    const bool use_alt = (alt_tok >= 0 && alt_step < unp_na && (alt_step + 1u) <= 6u &&
                          alt_reach >= (is_stoch ? 0.28f : 0.25f) &&
                          alt_reach > full_prior + 0.03f);
    int32_t alt_prefix[7]{};
    if (use_alt) {
        for (uint32_t j = 0u; j < alt_step; ++j) {
            alt_prefix[j] = sent_draft_ids[j];
        }
        alt_prefix[alt_step] = alt_tok;
    }
    const DFlash2PassBPrefixArgs bargs{
        use_alt ? (alt_step + 1u) : unp_na,
        use_alt ? alt_prefix : sent_draft_ids,
        0u
    };
    const uint32_t cap_slot_flag = use_alt ? kDf2FlagCapturePassC : kDf2FlagCapturePassB;
    const uint32_t pass_b_bt     = std::clamp<uint32_t>((use_alt ? (alt_step + 1u) : unp_na) + 2u, 6u, 8u);

    uint32_t got_k = 0u;
    if (do_inject && n_inject >= 1u && n_inject <= 16u && inject_pos_base >= 0) {
        bool inj_ok = false;
        const DFlash2FusedInjectArgs fargs{
            inject_pos_base,
            n_inject,
            head_taps_3x6656,
            0u,
            col_indices,
            &inj_ok
        };
        got_k = qwen_glim_dflash2_draft_block_impl(
            anchor_tok_id,
            anchor_pos,
            pass_b_bt | cap_slot_flag | sl_flag,
            p_min,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &fargs,
            &bargs);
        if (!inj_ok) {
            (void)qwen_glim_dflash2_inject_kv_impl(
                inject_pos_base, n_inject, head_taps_3x6656, 0u, col_indices, nullptr);
            if (got_k == 0u) {
                got_k = qwen_glim_dflash2_draft_block_impl(
                    anchor_tok_id,
                    anchor_pos,
                    pass_b_bt | cap_slot_flag | sl_flag,
                    p_min,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    &bargs);
            }
        }
    } else {
        if (do_inject && n_inject > 0u) {
            (void)qwen_glim_dflash2_inject_kv_impl(
                inject_pos_base, n_inject, head_taps_3x6656, 0u, col_indices, nullptr);
        }
        got_k = qwen_glim_dflash2_draft_block_impl(
            anchor_tok_id,
            anchor_pos,
            pass_b_bt | cap_slot_flag | sl_flag,
            p_min,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &bargs);
    }
    if (got_k == 0u) return;

    std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
    const auto & pb = use_alt ? g_glim_dflash2.idle_la.pass_c : g_glim_dflash2.idle_la.pass_b;
    if (!pb.valid || pb.n_cols == 0u) return;

    int32_t tmp18[18]{};
    float root_p1 = 0.0f;
    if (use_alt) {
        const uint32_t d_tot = qwen_df2_walk_saved_lattice_unlocked(
            pb, /*start_step=*/0u, alt_tok, /*max_tot_draft=*/3u,
            /*root_p_min=*/0.24f, /*allow_tree=*/false, tmp18, &root_p1);
        const uint32_t d_na = (tmp18[0] > 0) ? static_cast<uint32_t>(tmp18[0]) : 0u;
        if (d_tot >= 2u && d_na >= 2u && (alt_reach * root_p1) >= 0.18f) {
            const uint32_t pf_cols = std::min<uint32_t>(4u, 1u + d_na);
            out_pf6[0] = static_cast<int32_t>(0x50460000u | ((alt_step & 0x0Fu) << 8u) | (pf_cols & 0xFFu));
            out_pf6[1] = alt_tok;
            for (uint32_t j = 0u; j < pf_cols - 1u; ++j) {
                out_pf6[2u + j] = tmp18[1u + j];
            }
        }
        // Preserve `pass_c.valid = true` so `idle_la` can ALSO hit this exact alt/partial lattice while `run_idle_pass_c` populates `pass_b`!
    } else {
        const int32_t last_a = sent_draft_ids[unp_na - 1u];
        const uint32_t d_tot = qwen_df2_walk_saved_lattice_unlocked(
            pb, /*start_step=*/0u, last_a, /*max_tot_draft=*/4u,
            /*root_p_min=*/0.25f, /*allow_tree=*/false, tmp18, &root_p1);
        const uint32_t pf_cols = (d_tot > 0u && tmp18[0] > 0)
            ? std::min<uint32_t>(4u, static_cast<uint32_t>(tmp18[0]))
            : 0u;

        bool    dual2x2_ok = false;
        int32_t d2_toks[4]{};
        float   dual_score = 0.0f;
        if (pb.n_cols >= 2u) {
            int32_t b1 = -1, b2 = -1, b3 = -1;
            float bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;
            if (qwen_df2_eval_saved_lattice_top3_unlocked(pb, 0u, last_a, b1, bp1, b2, bp2, b3, bp3) &&
                b1 >= 0 && b2 >= 0 && b2 != b1 && bp1 >= 0.22f && bp2 >= 0.12f) {
                int32_t a_d1 = -1, a_d2 = -1, a_d3 = -1;
                float a_dp1 = 0.0f, a_dp2 = 0.0f, a_dp3 = 0.0f;
                int32_t b2_d1 = -1, b2_d2 = -1, b2_d3 = -1;
                float b2_dp1 = 0.0f, b2_dp2 = 0.0f, b2_d3_unused = 0.0f;
                (void)b2_d3_unused;
                if (qwen_df2_eval_saved_lattice_top3_unlocked(pb, 1u, b1, a_d1, a_dp1, a_d2, a_dp2, a_d3, a_dp3) &&
                    a_d1 >= 0 && a_dp1 >= 0.22f &&
                    qwen_df2_eval_saved_lattice_top3_unlocked(pb, 1u, b2, b2_d1, b2_dp1, b2_d2, b2_dp2, b2_d3, b2_d3_unused) &&
                    b2_d1 >= 0 && b2_dp1 >= 0.22f) {
                    const float comb_reach = full_prior * (bp1 + bp2);
                    if (comb_reach >= (is_stoch ? 0.27f : 0.22f)) {
                        dual2x2_ok = true;
                        d2_toks[0] = b1;
                        d2_toks[1] = a_d1;
                        d2_toks[2] = b2;
                        d2_toks[3] = b2_d1;
                        dual_score = full_prior * (
                            bp1 * (1.0f + 0.45f * a_dp1) +
                            bp2 * (1.0f + 0.45f * b2_dp1));
                    }
                }
            }
        }

        const float joint_lin = full_prior * root_p1;
        const float lin3_score = joint_lin * (1.0f + 0.36f * float(pf_cols > 1u ? (pf_cols - 1u) : 0u));
        if (pf_cols >= 3u && joint_lin >= (is_stoch ? 0.24f : 0.20f) &&
            (!dual2x2_ok || (lin3_score + (is_stoch ? 0.01f : 0.05f)) >= dual_score)) {
            out_pf6[0] = static_cast<int32_t>(0x50462000u | ((unp_na & 0x0Fu) << 8u) | (pf_cols & 0xFFu));
            for (uint32_t j = 0u; j < pf_cols; ++j) {
                out_pf6[1u + j] = tmp18[1u + j];
            }
        } else if (dual2x2_ok) {
            out_pf6[0] = static_cast<int32_t>(0x50461000u | 0x00002000u | ((unp_na & 0x0Fu) << 8u) | 4u);
            out_pf6[1] = d2_toks[0];
            out_pf6[2] = d2_toks[1];
            out_pf6[3] = d2_toks[2];
            out_pf6[4] = d2_toks[3];
        } else if (pf_cols >= 2u && joint_lin >= (is_stoch ? 0.33f : 0.30f)) {
            out_pf6[0] = static_cast<int32_t>(0x50462000u | ((unp_na & 0x0Fu) << 8u) | 2u);
            out_pf6[1] = tmp18[1];
            out_pf6[2] = tmp18[2];
        }
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_run_idle_head_prefetch(
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t packed_n_draft,
    const int32_t * sent_draft_ids,
    uint32_t block_len_flags,
    float p_min,
    int32_t * out_pf6) noexcept
{
    qwen_glim_dflash2_run_idle_head_prefetch_core(
        /*do_inject=*/false, 0, 0u, nullptr, nullptr,
        anchor_tok_id, anchor_pos, packed_n_draft, sent_draft_ids,
        block_len_flags, p_min, out_pf6);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_inject_and_run_idle_head_prefetch(
    int32_t inject_pos_base,
    uint32_t n_inject,
    const float * head_taps_3x6656,
    const uint32_t * col_indices,
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t packed_n_draft,
    const int32_t * sent_draft_ids,
    uint32_t block_len_flags,
    float p_min,
    int32_t * out_pf6) noexcept
{
    qwen_glim_dflash2_run_idle_head_prefetch_core(
        /*do_inject=*/true, inject_pos_base, n_inject, head_taps_3x6656, col_indices,
        anchor_tok_id, anchor_pos, packed_n_draft, sent_draft_ids,
        block_len_flags, p_min, out_pf6);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_run_idle_pass_c(
    int32_t anchor_tok_id,
    int32_t anchor_pos,
    uint32_t packed_n_draft,
    const int32_t * sent_draft_ids,
    uint32_t block_len_flags,
    float p_min) noexcept
{
    const uint32_t unp_na = qwen_df2_extract_packed_spine_na(packed_n_draft, sent_draft_ids);
    const uint32_t unp_sb = ((packed_n_draft & 0x80000000u) != 0u) ? 0u : ((packed_n_draft >> 8u) & 0xFFu);
    const uint32_t unp_nb = ((packed_n_draft & 0x80000000u) != 0u) ? 0u : ((packed_n_draft >> 16u) & 0xFFu);
    if (unp_na == 0u || unp_na > 6u || !sent_draft_ids || anchor_tok_id < 0 || anchor_pos < 1) {
        return;
    }
    const uint32_t sl_flag = block_len_flags & kDf2FlagShortlistLmh;
    bool has_pass_b = false;
    uint32_t weak_step = 0u;
    {
        std::lock_guard<std::mutex> lk(g_glim_dflash2.mtx);
        has_pass_b = g_glim_dflash2.idle_la.pass_b.valid;
        weak_step  = g_glim_dflash2.last_sync_alt_step;
    }
    if (!has_pass_b) {
        // `use_alt` occupied the first idle pass for `pf_pkt`; populate full-accept `pass_b` now!
        const DFlash2PassBPrefixArgs bargs{ unp_na, sent_draft_ids, 0u };
        (void)qwen_glim_dflash2_draft_block_impl(
            anchor_tok_id, anchor_pos, 6u | kDf2FlagCapturePassB | sl_flag,
            p_min, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &bargs);
        return;
    }
    int32_t pc_prefix[7]{};
    uint32_t pc_len = 0u;
    uint32_t pc_branch = 0u;
    if (unp_na >= 3u && weak_step == 2u && sent_draft_ids[0] >= 0 && sent_draft_ids[1] >= 0) {
        pc_prefix[0] = sent_draft_ids[0];
        pc_prefix[1] = sent_draft_ids[1];
        pc_len       = 2u;
        pc_branch    = 0u;
    } else if (unp_na >= 2u && sent_draft_ids[0] >= 0) {
        pc_prefix[0] = sent_draft_ids[0];
        pc_len       = 1u;
        pc_branch    = 0u;
    } else if (unp_na == 1u &&
               ((packed_n_draft & 0x80000000u) != 0u
                    ? (((packed_n_draft & 0x0Fu) >= 2u) && ((static_cast<uint32_t>(sent_draft_ids[15]) & 0x0Fu) == 0u))
                    : (unp_nb >= 1u && unp_sb == 0u)) &&
               sent_draft_ids[1] >= 0) {
        pc_prefix[0] = sent_draft_ids[1];
        pc_len       = 1u;
        pc_branch    = 1u;
    }
    if (pc_len > 0u) {
        const DFlash2PassBPrefixArgs cargs{ pc_len, pc_prefix, pc_branch };
        (void)qwen_glim_dflash2_draft_block_impl(
            anchor_tok_id, anchor_pos, 6u | kDf2FlagCapturePassC | sl_flag,
            p_min, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &cargs);
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_dflash2_idle_la_stats(uint64_t * out5) noexcept {
    if (!out5) return;
    out5[0] = g_glim_dflash2.idle_la_runs.load(std::memory_order_relaxed);
    out5[1] = g_glim_dflash2.idle_la_tries.load(std::memory_order_relaxed);
    out5[2] = g_glim_dflash2.idle_la_hits_a.load(std::memory_order_relaxed);
    out5[3] = g_glim_dflash2.idle_la_hits_b.load(std::memory_order_relaxed);
    out5[4] = g_glim_dflash2.idle_la_us.load(std::memory_order_relaxed);
}

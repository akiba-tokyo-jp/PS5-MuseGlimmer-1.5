// SPDX-License-Identifier: MIT
// Hierarchical 1M-Token (1,048,576) Full-Retention KV Tier (GDDR6 RAM Ring + NVMe SSD Page Store)
// with Exact Sub-Grouped Multi-Span Quest (min_K, max_K) FP16 Page-Landmark Top-K GPU Pager
// for Muse-Glimmer-1.5-30B Dual-PS5 (13 NoPE Global Attention Layers + 39 SWA-2048 Layers).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace glimmer15 {

struct Glimmer1mKvBackendOps {
    bool (*read_frame)(void * ctx, std::uint32_t frame_idx, void * dst, std::size_t nbytes) = nullptr;
    bool (*write_frame)(
        void * ctx,
        std::uint32_t frame_idx,
        std::int32_t logical_pos0,
        std::uint32_t n_valid,
        const void * src,
        std::size_t nbytes) = nullptr;
    bool (*evict_frame)(void * ctx, std::uint32_t frame_idx, bool set_head_to_frame) = nullptr;
    std::int32_t (*scan_frames)(void * ctx, std::int32_t * out_pos0, std::uint8_t * out_valid_cnt) = nullptr;
    bool (*compact_frontier_tail)(
        void * ctx,
        std::uint32_t src_frame,
        std::uint32_t n_partial,
        std::int32_t logical_pos0) = nullptr;
};

struct Glimmer1mTieredKvStats {
    bool          enabled               = false;
    bool          paging_active         = false;
    std::uint32_t logical_n_ctx         = 0u;
    std::uint32_t physical_gpu_cells    = 0u;
    std::uint32_t global_layers         = 0u;
    std::uint32_t page_tokens           = 64u;
    std::uint32_t hot_ram_ring_pages    = 0u;
    std::uint32_t active_archived_pages = 0u;
    std::uint32_t active_ssd_pages      = 0u;
    std::int32_t  max_logical_pos_seen  = -1;
    std::uint64_t pages_archived_total  = 0u;
    std::uint64_t pages_evicted_total   = 0u;
    std::uint64_t pages_swapped_in      = 0u;
    std::uint64_t ram_tier_hits         = 0u;
    std::uint64_t ssd_tier_writes       = 0u;
    std::uint64_t ssd_tier_reads        = 0u;
    std::uint64_t quest_queries         = 0u;
    std::uint64_t quest_total_us        = 0u;
};

namespace detail_kv1m {

#pragma pack(push, 1)
struct BlockQ8_0 {
    std::uint16_t d;
    std::int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34u, "BlockQ8_0 must be 34 bytes");
#pragma pack(pop)

inline float fp16_to_fp32_scalar(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    std::uint32_t exp        = (h >> 10u) & 0x1Fu;
    std::uint32_t mant       = h & 0x03FFu;
    std::uint32_t bits       = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline std::uint16_t fp32_to_fp16_scalar(float f, int round_dir) noexcept {
    // round_dir: -1 = toward -inf (outer min bound), +1 = toward +inf (outer max bound), 0 = nearest
    std::uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16u) & 0x8000u);
    const std::uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        return (absx > 0x7F800000u) ? 0x7E00u : static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (absx > 0x477FE000u) {
        if ((round_dir < 0 && sign == 0u) || (round_dir > 0 && sign != 0u)) {
            return static_cast<std::uint16_t>(sign | 0x7BFFu);
        }
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (absx < 0x33000000u) {
        if (absx == 0u) return sign;
        if ((round_dir > 0 && sign == 0u) || (round_dir < 0 && sign != 0u)) {
            return static_cast<std::uint16_t>(sign | 0x0001u);
        }
        return sign;
    }
    std::int32_t exp32 = static_cast<std::int32_t>((absx >> 23u) & 0xFFu) - 127 + 15;
    std::uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
    std::uint32_t shift = 13u;
    if (exp32 <= 0) {
        shift = static_cast<std::uint32_t>(14 - exp32);
        exp32 = 0;
    }
    const std::uint32_t mask = (1u << shift) - 1u;
    const std::uint32_t rem  = mant & mask;
    std::uint32_t h_mant     = mant >> shift;
    bool round_up_mag = false;
    if (round_dir == 0) {
        const std::uint32_t half = 1u << (shift - 1u);
        round_up_mag = (rem > half) || (rem == half && (h_mant & 1u) != 0u);
    } else if (round_dir > 0) {
        round_up_mag = (sign == 0u) && (rem != 0u);
    } else {
        round_up_mag = (sign != 0u) && (rem != 0u);
    }
    if (round_up_mag) {
        ++h_mant;
        if (exp32 == 0 && (h_mant & 0x0400u) != 0u) {
            exp32 = 1;
            h_mant &= 0x03FFu;
        } else if (exp32 > 0 && (h_mant & 0x0800u) != 0u) {
            h_mant >>= 1u;
            ++exp32;
            if (exp32 >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp32) << 10u) | (h_mant & 0x03FFu));
}

} // namespace detail_kv1m

class Glimmer1mTieredKvPager {
public:
    static constexpr std::uint32_t kLogicalMaxTokens    = 1048576u; // 1M tokens
    static constexpr std::uint32_t kPageTokens          = 64u;
    static constexpr std::uint32_t kMaxLogicalPages     = kLogicalMaxTokens / kPageTokens; // 16,384 pages
    static constexpr std::uint32_t kPhysicalFrames      = 256u;     // 16,384 GPU cells
    static constexpr std::uint32_t kResidentPoolFrames  = 240u;     // frames 0..239 (15,360 cells, always 64/64 full when paging)
    static constexpr std::uint32_t kFrontierBaseFrame   = 240u;     // frames 240..255 (1,024 cells active write / CTree-6 / Prefetch)
    static constexpr std::uint32_t kFrontierFrames      = 16u;
    static constexpr std::uint32_t kSinkPinnedPages     = 4u;       // 256 tokens [0..255]
    static constexpr std::uint32_t kRecentPinnedPages   = 64u;      // 4,096 tokens recent Global KV
    static constexpr std::uint32_t kQuestRetrievedPages =
        kResidentPoolFrames - kSinkPinnedPages - kRecentPinnedPages; // 172 pages = 11,008 retrieved historical tokens

    static constexpr std::uint32_t kKvHeads             = 2u;
    static constexpr std::uint32_t kQHeads              = 32u;
    static constexpr std::uint32_t kGqaRatio            = 16u;
    static constexpr std::uint32_t kHeadDim             = 128u;
    static constexpr std::uint32_t kKvDim               = kKvHeads * kHeadDim; // 256
    static constexpr std::uint32_t kQDim                = kQHeads * kHeadDim;  // 4,096 floats/tok
    static constexpr std::uint32_t kIndexBytesPerLayer  = 2u * kKvDim * sizeof(std::uint16_t); // 1,024 B/layer/page
    static constexpr std::uint32_t kIndexSlabPages      = 1024u;    // 64K tokens per lazy slab
    static constexpr std::uint32_t kMaxIndexSlabs       = kMaxLogicalPages / kIndexSlabPages; // 16 slabs
    static constexpr std::uint32_t kMaxQuerySpans       = 32u;      // up to 32 fine-grained 1..2-token spans across 64 query tokens
    static constexpr std::uint32_t kSubGroupsPerKvHead  = 2u;       // 2 x 8-head subgroups per KV head = 4 subgroups across 32 Q-heads
    static constexpr std::uint32_t kTotalHeadSubGroups  = kKvHeads * kSubGroupsPerKvHead; // 4 x 128-dim subgroups
    static constexpr std::uint32_t kMaxSubQueries       = kMaxQuerySpans * kTotalHeadSubGroups; // 128 Z-scored sub-queries
    static constexpr std::uint32_t kDefaultHotRamPages  = 256u;     // 16,384 tokens in GDDR6 Hot RAM Ring (~45.5 MiB Head / 39 MiB Tail)

    Glimmer1mTieredKvPager() {
        reset_tables_unlocked();
    }

    ~Glimmer1mTieredKvPager() {
        close_ssd_unlocked();
    }

    Glimmer1mTieredKvPager(const Glimmer1mTieredKvPager &) = delete;
    Glimmer1mTieredKvPager & operator=(const Glimmer1mTieredKvPager &) = delete;

    void configure(
        std::uint32_t logical_n_ctx,
        std::uint32_t physical_gpu_cells,
        std::uint32_t n_global_layers,
        std::uint32_t k_row_bytes,
        std::uint32_t v_row_bytes,
        const std::string & ssd_dir,
        const std::string & role_tag,
        const Glimmer1mKvBackendOps & ops,
        std::uint32_t hot_ram_ring_pages = kDefaultHotRamPages)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        close_ssd_unlocked();
        logical_n_ctx_      = logical_n_ctx;
        physical_gpu_cells_ = physical_gpu_cells;
        n_layers_           = n_global_layers;
        k_row_bytes_        = k_row_bytes;
        v_row_bytes_        = v_row_bytes;
        ops_                = ops;
        hot_ram_cap_pages_  = std::max<std::uint32_t>(16u, std::min<std::uint32_t>(hot_ram_ring_pages, kMaxLogicalPages));

        enabled_ =
            (logical_n_ctx_ > physical_gpu_cells_) &&
            (physical_gpu_cells_ == kPhysicalFrames * kPageTokens) &&
            (n_layers_ >= 1u && n_layers_ <= 16u) &&
            (k_row_bytes_ == (kKvDim / 32u) * sizeof(detail_kv1m::BlockQ8_0)) &&
            (v_row_bytes_ > 0u) &&
            (ops_.read_frame != nullptr) &&
            (ops_.write_frame != nullptr) &&
            (ops_.evict_frame != nullptr) &&
            (ops_.scan_frames != nullptr);

        k_layer_page_bytes_ = std::size_t(kPageTokens) * k_row_bytes_;
        v_layer_page_bytes_ = std::size_t(kPageTokens) * v_row_bytes_;
        layer_page_bytes_   = k_layer_page_bytes_ + v_layer_page_bytes_;
        page_bytes_         = std::size_t(n_layers_) * layer_page_bytes_;

        ssd_dir_ = ssd_dir;
        if (!ssd_dir_.empty()) {
            ssd_path_ = ssd_dir_ + "/" + (role_tag.empty() ? std::string("kv") : role_tag) + "_kv_1m.bin";
        } else {
            ssd_path_.clear();
        }

        hot_ram_storage_.clear();
        hot_ram_storage_.shrink_to_fit();
        for (auto & sl : index_slabs_) sl.reset();
        scratch_page_.clear();
        max_logical_pos_seen_ = -1;
        reset_tables_unlocked();
    }

    bool is_enabled() const noexcept {
        return enabled_;
    }

    bool is_paging_active() const noexcept {
        return enabled_ && paging_active_.load(std::memory_order_relaxed);
    }

    std::size_t page_bytes() const noexcept {
        return page_bytes_;
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        reset_tables_unlocked();
#if !defined(_WIN32)
        if (ssd_fd_ >= 0) {
            (void)::ftruncate(ssd_fd_, 0);
        }
#endif
    }

    Glimmer1mTieredKvStats get_stats() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        Glimmer1mTieredKvStats st{};
        st.enabled               = enabled_;
        st.paging_active         = paging_active_.load(std::memory_order_relaxed);
        st.logical_n_ctx         = logical_n_ctx_;
        st.physical_gpu_cells    = physical_gpu_cells_;
        st.global_layers         = n_layers_;
        st.page_tokens           = kPageTokens;
        st.hot_ram_ring_pages    = enabled_ ? hot_ram_cap_pages_ : 0u;
        st.active_archived_pages = active_archived_pages_;
        st.active_ssd_pages      = active_ssd_pages_;
        st.max_logical_pos_seen  = max_logical_pos_seen_;
        st.pages_archived_total  = pages_archived_total_;
        st.pages_evicted_total   = pages_evicted_total_;
        st.pages_swapped_in      = pages_swapped_in_;
        st.ram_tier_hits         = ram_tier_hits_;
        st.ssd_tier_writes       = ssd_tier_writes_;
        st.ssd_tier_reads        = ssd_tier_reads_;
        st.quest_queries         = quest_queries_;
        st.quest_total_us        = quest_total_us_;
        return st;
    }

    // Fast pre-batch hook:
    // - Returns in ~2 ns with 0 scans / 0 copies when `batch_pos0 + batch_count <= 15,360` and `!paging_active_`.
    // - When crossing 15,360 or already paging, lazily archives all newly completed 64-token frames into
    //   the Hot RAM Ring (+ NVMe SSD on spill) + Quest FP16 (min_K, max_K) index, and promotes completed
    //   Frontier frames (240..255) into victim slots in [4..239] so `batch_count` always lands cleanly in 240..255.
    bool before_batch(void * backend_ctx, std::int32_t batch_pos0, std::uint32_t batch_count) {
        if (!enabled_ || !backend_ctx || batch_pos0 < 0 || batch_count == 0u) {
            return true;
        }
        const std::int64_t end_pos64 = std::int64_t(batch_pos0) + std::int64_t(batch_count);
        if (end_pos64 > std::int64_t(kLogicalMaxTokens)) {
            return false;
        }
        const std::int32_t end_pos = static_cast<std::int32_t>(end_pos64);
        if (!paging_active_.load(std::memory_order_relaxed) &&
            end_pos <= static_cast<std::int32_t>(kResidentPoolFrames * kPageTokens)) {
            if (end_pos - 1 > max_logical_pos_seen_) {
                max_logical_pos_seen_ = end_pos - 1;
            }
            return true;
        }

        std::lock_guard<std::mutex> lk(mtx_);
        if (end_pos - 1 > max_logical_pos_seen_) {
            max_logical_pos_seen_ = end_pos - 1;
        }
        return sync_and_make_frontier_room_unlocked(backend_ctx, batch_pos0, batch_count);
    }

    // Synchronize pager metadata after `llama_memory_seq_rm(mem, 0, new_len, -1)`:
    // invalidates archived pages `>= floor(new_len / 64)` (if incomplete) and heals any freed/partial slots in 0..239.
    bool trim_from_pos(void * backend_ctx, std::int32_t new_len) {
        if (!enabled_ || !backend_ctx) return true;
        if (new_len <= 0) {
            reset();
            return true;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        const std::uint32_t keep_full_pages =
            std::min<std::uint32_t>(static_cast<std::uint32_t>(new_len) / kPageTokens, kMaxLogicalPages);
        for (std::uint32_t g = keep_full_pages; g < kMaxLogicalPages; ++g) {
            if (page_archived_[g]) {
                invalidate_archived_page_unlocked(g);
            }
        }
        if (!paging_active_.load(std::memory_order_relaxed)) {
            return true;
        }

        std::array<std::int32_t, kPhysicalFrames> pos0{};
        std::array<std::uint8_t, kPhysicalFrames> cnt{};
        if (ops_.scan_frames(backend_ctx, pos0.data(), cnt.data()) < 0) {
            return false;
        }

        // If trimming left a partial (<64-cell) frame inside Resident Pool [0..239], relocate it to Frontier frame 240.
        for (std::uint32_t f = 0u; f < kResidentPoolFrames; ++f) {
            if (cnt[f] > 0u && cnt[f] < kPageTokens && pos0[f] >= 0) {
                if (ops_.compact_frontier_tail != nullptr) {
                    if (!ops_.compact_frontier_tail(backend_ctx, f, cnt[f], pos0[f])) {
                        return false;
                    }
                    (void)ops_.evict_frame(backend_ctx, f, false);
                    cnt[f]  = 0u;
                    pos0[f] = -1;
                }
            }
        }

        rebuild_resident_mapping_from_scan_unlocked(pos0, cnt);

        if (keep_full_pages < kResidentPoolFrames) {
            // Fewer than 240 full pages remain in the entire sequence: restore linear 1:1 layout for any missing pages!
            for (std::uint32_t g = 0u; g < keep_full_pages; ++g) {
                if (page_to_frame_[g] < 0 && page_archived_[g]) {
                    std::int32_t dst_f = (cnt[g] == 0u) ? static_cast<std::int32_t>(g) : -1;
                    if (dst_f < 0) {
                        for (std::uint32_t f = 0u; f < kResidentPoolFrames; ++f) {
                            if (cnt[f] == 0u) { dst_f = static_cast<std::int32_t>(f); break; }
                        }
                    }
                    if (dst_f >= 0 && swap_archived_page_into_frame_unlocked(backend_ctx, g, static_cast<std::uint32_t>(dst_f))) {
                        cnt[static_cast<std::uint32_t>(dst_f)]  = static_cast<std::uint8_t>(kPageTokens);
                        pos0[static_cast<std::uint32_t>(dst_f)] = static_cast<std::int32_t>(g * kPageTokens);
                    }
                }
            }
            paging_active_.store(false, std::memory_order_relaxed);
            return true;
        }

        // Otherwise `keep_full_pages >= 240`: refill any empty slot in [0..239] from recent/archived non-resident pages
        // so [0..239] remains 100% hole-free!
        for (std::uint32_t f = 0u; f < kResidentPoolFrames; ++f) {
            if (cnt[f] == kPageTokens) continue;
            if (cnt[f] > 0u) {
                (void)ops_.evict_frame(backend_ctx, f, false);
                cnt[f] = 0u;
            }
            std::int32_t fill_g = -1;
            for (std::int32_t g = static_cast<std::int32_t>(keep_full_pages) - 1; g >= 0; --g) {
                const auto ug = static_cast<std::uint32_t>(g);
                if (page_archived_[ug] && page_to_frame_[ug] < 0) {
                    fill_g = g;
                    break;
                }
            }
            if (fill_g >= 0) {
                if (!swap_archived_page_into_frame_unlocked(backend_ctx, static_cast<std::uint32_t>(fill_g), f)) {
                    return false;
                }
                cnt[f]  = static_cast<std::uint8_t>(kPageTokens);
                pos0[f] = fill_g * static_cast<std::int32_t>(kPageTokens);
            }
        }
        return true;
    }

    // Score all archived historical pages `< query_pos_limit` using exact post-Hadamard Q vectors `[n_layers][n_q_toks][32][128]`
    // with per-(fine-span, 8-Q-head subgroup) Z-score normalization BEFORE max-aggregation (preventing high-L1 template tokens
    // from masking sharp entity spikes!) + Causal Neighbor Halo `[g-1, g, g+1, g+2]`, and swap missing Top-K pages into `[4..239]`.
    // When `preserve_existing_epoch == true` (e.g. Tail 2nd-stage multi-hop union or mid-decode refresh), pages already protected
    // in the current `quest_epoch_` are NEVER evicted!
    std::uint32_t retrieve_and_swap_topk(
        void * backend_ctx,
        std::int32_t query_pos_limit,
        const float * q_captured,
        std::uint32_t n_layers_q,
        std::uint32_t n_q_toks,
        std::uint32_t max_swaps = kQuestRetrievedPages,
        float hysteresis_z = 0.0f,
        bool preserve_existing_epoch = false)
    {
        if (!enabled_ || !backend_ctx || !q_captured || n_layers_q == 0u || n_q_toks == 0u || max_swaps == 0u) {
            return 0u;
        }
        if (!paging_active_.load(std::memory_order_relaxed) &&
            query_pos_limit <= static_cast<std::int32_t>(kResidentPoolFrames * kPageTokens)) {
            return 0u;
        }

        std::lock_guard<std::mutex> lk(mtx_);
        if (paging_active_.load(std::memory_order_relaxed) ||
            query_pos_limit >= static_cast<std::int32_t>(kResidentPoolFrames * kPageTokens)) {
            if (!sync_and_make_frontier_room_unlocked(backend_ctx, query_pos_limit, kPageTokens)) {
                return 0u;
            }
        }
        std::array<std::int32_t, kPhysicalFrames> pos0{};
        std::array<std::uint8_t, kPhysicalFrames> cnt{};
        if (ops_.scan_frames(backend_ctx, pos0.data(), cnt.data()) < 0) {
            return 0u;
        }
        if (!archive_completed_from_scan_unlocked(backend_ctx, pos0, cnt)) {
            return 0u;
        }
        rebuild_resident_mapping_from_scan_unlocked(pos0, cnt);

        const std::uint32_t limit_page = std::min<std::uint32_t>(
            (query_pos_limit > 0) ? (static_cast<std::uint32_t>(query_pos_limit) / kPageTokens) : 0u,
            kMaxLogicalPages);
        if (limit_page <= kSinkPinnedPages + kRecentPinnedPages) {
            return 0u;
        }
        const std::uint32_t unpinned_end = limit_page - kRecentPinnedPages;

        // Collect all archived candidate pages in `[kSinkPinnedPages .. unpinned_end)`.
        std::vector<std::uint32_t> cand_pages;
        cand_pages.reserve(unpinned_end - kSinkPinnedPages);
        std::uint32_t non_resident_cands = 0u;
        for (std::uint32_t g = kSinkPinnedPages; g < unpinned_end; ++g) {
            if (page_archived_[g]) {
                cand_pages.push_back(g);
                if (page_to_frame_[g] < 0) {
                    ++non_resident_cands;
                }
            }
        }
        if (non_resident_cands == 0u || cand_pages.empty()) {
            return 0u;
        }

        const auto t_q0 = clock_us();
        ++quest_queries_;
        const std::uint32_t use_layers = std::min<std::uint32_t>(n_layers_, n_layers_q);
        const std::uint32_t use_q_toks = std::min<std::uint32_t>(n_q_toks, 64u);

        // Fine-grained 1..2-token spans across `use_q_toks` (`<= 32` spans) x `4` 8-head subgroups (`<= 128` sub-queries):
        // every entity token pair gets its own independent Z-score across candidate pages!
        const std::uint32_t span_len = (use_q_toks <= kMaxQuerySpans) ? 1u : 2u;
        const std::uint32_t n_spans  = std::min<std::uint32_t>(
            kMaxQuerySpans,
            std::max<std::uint32_t>(1u, (use_q_toks + span_len - 1u) / span_len));
        const std::uint32_t n_subq   = n_spans * kTotalHeadSubGroups; // <= 128
        constexpr std::uint32_t kHeadsPerSubGroup = kGqaRatio / kSubGroupsPerKvHead; // 8 Q-heads per 128-dim subgroup

        const std::size_t n_cands = cand_pages.size();
        std::vector<float> z_combined(n_cands, -1e9f);
        std::vector<float> z_sum(n_cands, 0.0f);
        std::vector<float> raw_mat(std::size_t(n_subq) * n_cands, 0.0f);
        std::vector<float> layer_best_z(n_cands, -1e9f);

        alignas(32) float q_pos[kMaxSubQueries][kHeadDim];
        alignas(32) float q_neg[kMaxSubQueries][kHeadDim];

        for (std::uint32_t l = 0u; l < use_layers; ++l) {
            std::memset(q_pos, 0, sizeof(float) * n_subq * kHeadDim);
            std::memset(q_neg, 0, sizeof(float) * n_subq * kHeadDim);
            std::array<bool, kMaxSubQueries> subq_active{};

            const float * ql_base = q_captured + std::size_t(l) * std::size_t(n_q_toks) * kQDim;
            for (std::uint32_t t = 0u; t < use_q_toks; ++t) {
                const std::uint32_t s = std::min<std::uint32_t>(t / span_len, n_spans - 1u);
                const float * qt = ql_base + std::size_t(t) * kQDim;
                for (std::uint32_t sg = 0u; sg < kTotalHeadSubGroups; ++sg) {
                    const std::uint32_t m = s * kTotalHeadSubGroups + sg;
                    float * dst_p = q_pos[m];
                    float * dst_n = q_neg[m];
                    for (std::uint32_t gh = 0u; gh < kHeadsPerSubGroup; ++gh) {
                        const std::uint32_t qh_idx = sg * kHeadsPerSubGroup + gh;
                        const float * qh = qt + qh_idx * kHeadDim;
                        float norm_sq = 0.0f;
                        for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                            norm_sq += qh[d] * qh[d];
                        }
                        if (norm_sq <= 1e-12f) continue;
                        subq_active[m] = true;
                        const float inv_norm = 1.0f / std::sqrt(norm_sq);
                        for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                            const float v = qh[d] * inv_norm;
                            if (v > 0.0f) {
                                dst_p[d] += v;
                            } else {
                                dst_n[d] += v;
                            }
                        }
                    }
                }
            }

            std::array<double, kMaxSubQueries> sum1{};
            std::array<double, kMaxSubQueries> sum2{};
            for (std::size_t ci = 0u; ci < n_cands; ++ci) {
                const std::uint32_t g = cand_pages[ci];
                const std::uint16_t * box = get_index_box_ptr_unlocked(g, l);
                if (!box) continue;
                eval_page_subqueries_128(
                    q_pos, q_neg, subq_active.data(), n_spans, box, box + kKvDim,
                    raw_mat.data() + ci, n_cands, sum1.data(), sum2.data());
            }

            std::fill(layer_best_z.begin(), layer_best_z.end(), -1e9f);
            bool any_valid_m = false;
            for (std::uint32_t m = 0u; m < n_subq; ++m) {
                if (!subq_active[m]) continue;
                const double mean = sum1[m] / static_cast<double>(n_cands);
                const double var  = (sum2[m] / static_cast<double>(n_cands)) - mean * mean;
                if (var <= 1e-8) continue;
                any_valid_m = true;
                const float inv_std = static_cast<float>(1.0 / std::sqrt(var));
                const float mean_f  = static_cast<float>(mean);
                const float * rm    = raw_mat.data() + std::size_t(m) * n_cands;
                for (std::size_t ci = 0u; ci < n_cands; ++ci) {
                    const float zm = (rm[ci] - mean_f) * inv_std;
                    if (zm > layer_best_z[ci]) {
                        layer_best_z[ci] = zm;
                    }
                }
            }
            if (!any_valid_m) continue;
            for (std::size_t ci = 0u; ci < n_cands; ++ci) {
                const float zl = layer_best_z[ci];
                if (zl > z_combined[ci]) {
                    z_combined[ci] = zl;
                }
                z_sum[ci] += zl;
            }
        }

        const float mean_weight = 0.30f / static_cast<float>(use_layers);
        std::vector<std::int32_t> page_to_ci(unpinned_end, -1);
        for (std::size_t ci = 0u; ci < n_cands; ++ci) {
            z_combined[ci] += mean_weight * z_sum[ci];
            page_to_ci[cand_pages[ci]] = static_cast<std::int32_t>(ci);
        }

        // Causal Neighbor Halo: top-40 anchor spikes pull in `[g-1, g, g+1, g+2]` (256-token contiguous passage)
        // so key->value spans split across a 64-token page boundary are retrieved intact!
        std::vector<std::size_t> anchor_order(n_cands);
        std::iota(anchor_order.begin(), anchor_order.end(), 0u);
        const std::size_t n_anchors = std::min<std::size_t>(n_cands, 40u);
        std::partial_sort(
            anchor_order.begin(),
            anchor_order.begin() + static_cast<std::ptrdiff_t>(n_anchors),
            anchor_order.end(),
            [&](std::size_t a, std::size_t b) { return z_combined[a] > z_combined[b]; });

        std::vector<float> z_halo = z_combined;
        for (std::size_t ai = 0u; ai < n_anchors; ++ai) {
            const std::size_t ci = anchor_order[ai];
            const float za = z_combined[ci];
            if (za <= 0.5f) break;
            const std::uint32_t g = cand_pages[ci];
            if (g + 1u < unpinned_end && page_to_ci[g + 1u] >= 0) {
                auto & zn = z_halo[static_cast<std::size_t>(page_to_ci[g + 1u])];
                zn = std::max(zn, 0.94f * za);
            }
            if (ai < 28u && g + 2u < unpinned_end && page_to_ci[g + 2u] >= 0) {
                auto & zn2 = z_halo[static_cast<std::size_t>(page_to_ci[g + 2u])];
                zn2 = std::max(zn2, 0.80f * za);
            }
            if (g > kSinkPinnedPages && page_to_ci[g - 1u] >= 0) {
                auto & zp = z_halo[static_cast<std::size_t>(page_to_ci[g - 1u])];
                zp = std::max(zp, 0.78f * za);
            }
        }

        if (!preserve_existing_epoch || quest_epoch_ == 0u) {
            ++quest_epoch_;
        }
        for (std::uint32_t g = unpinned_end; g < limit_page; ++g) {
            if (!page_archived_[g]) continue;
            if (page_to_frame_[g] >= 0) {
                const auto f = static_cast<std::uint32_t>(page_to_frame_[g]);
                if (f < kResidentPoolFrames) {
                    frame_quest_epoch_[f] = quest_epoch_;
                    frame_quest_score_[f] = 1e6f;
                }
            }
        }

        const std::size_t k_budget = std::min<std::size_t>({
            n_cands,
            static_cast<std::size_t>(kQuestRetrievedPages),
            preserve_existing_epoch ? static_cast<std::size_t>(max_swaps) : static_cast<std::size_t>(kQuestRetrievedPages)
        });
        std::vector<std::size_t> top_order(n_cands);
        std::iota(top_order.begin(), top_order.end(), 0u);
        std::partial_sort(
            top_order.begin(),
            top_order.begin() + static_cast<std::ptrdiff_t>(k_budget),
            top_order.end(),
            [&](std::size_t a, std::size_t b) { return z_halo[a] > z_halo[b]; });

        if (!preserve_existing_epoch) {
            for (std::size_t ci = 0u; ci < n_cands; ++ci) {
                const std::uint32_t g = cand_pages[ci];
                const std::int16_t rf = page_to_frame_[g];
                if (rf >= 0 && static_cast<std::uint32_t>(rf) < kResidentPoolFrames) {
                    frame_quest_score_[static_cast<std::uint32_t>(rf)] = z_halo[ci];
                }
            }
        }

        std::vector<std::pair<std::uint32_t, float>> missing_want;
        missing_want.reserve(k_budget);
        for (std::size_t ti = 0u; ti < k_budget; ++ti) {
            const std::size_t ci = top_order[ti];
            const std::uint32_t g = cand_pages[ci];
            const std::int16_t rf = page_to_frame_[g];
            if (rf >= 0) {
                if (static_cast<std::uint32_t>(rf) < kResidentPoolFrames) {
                    frame_quest_epoch_[static_cast<std::uint32_t>(rf)] = quest_epoch_;
                    frame_quest_score_[static_cast<std::uint32_t>(rf)] =
                        std::max(frame_quest_score_[static_cast<std::uint32_t>(rf)], z_halo[ci]);
                    frame_last_touch_[static_cast<std::uint32_t>(rf)]  = ++touch_tick_;
                }
            } else {
                missing_want.emplace_back(g, z_halo[ci]);
            }
        }

        std::uint32_t swapped = 0u;
        for (std::uint32_t g = unpinned_end; g < limit_page && swapped < max_swaps; ++g) {
            if (!page_archived_[g] || page_to_frame_[g] >= 0) continue;
            const std::int32_t vic = pick_quest_victim_frame_unlocked(limit_page, 1e9f);
            if (vic < 0) break;
            if (swap_archived_page_into_frame_unlocked(backend_ctx, g, static_cast<std::uint32_t>(vic))) {
                frame_quest_epoch_[static_cast<std::uint32_t>(vic)] = quest_epoch_;
                frame_quest_score_[static_cast<std::uint32_t>(vic)] = 1e6f;
                ++swapped;
            }
        }

        for (const auto & [g_want, z_want] : missing_want) {
            if (swapped >= max_swaps) break;
            const std::int32_t vic = pick_quest_victim_frame_unlocked(limit_page, z_want - hysteresis_z);
            if (vic < 0) break;
            if (swap_archived_page_into_frame_unlocked(backend_ctx, g_want, static_cast<std::uint32_t>(vic))) {
                frame_quest_epoch_[static_cast<std::uint32_t>(vic)] = quest_epoch_;
                frame_quest_score_[static_cast<std::uint32_t>(vic)] = z_want;
                ++swapped;
            }
        }

        quest_total_us_ += (clock_us() - t_q0);
        return swapped;
    }

    // Export Head's currently protected/retrieved historical pages `< query_pos_limit` (excluding Sink & Recent)
    // so Tail can mirror the exact same historical pages for 100% 52-layer Head+Tail KV coherence!
    void export_resident_retrieved_pages(
        std::int32_t query_pos_limit,
        std::vector<std::uint16_t> & out_pages,
        std::uint32_t max_export = 152u) const
    {
        out_pages.clear();
        std::lock_guard<std::mutex> lk(mtx_);
        if (!enabled_ || !paging_active_.load(std::memory_order_relaxed)) return;
        const std::uint32_t limit_page = std::min<std::uint32_t>(
            (query_pos_limit > 0) ? (static_cast<std::uint32_t>(query_pos_limit) / kPageTokens) : 0u,
            kMaxLogicalPages);
        if (limit_page <= kSinkPinnedPages + kRecentPinnedPages) return;
        const std::uint32_t unpinned_end = limit_page - kRecentPinnedPages;

        std::vector<std::pair<float, std::uint16_t>> scored;
        scored.reserve(kQuestRetrievedPages);
        for (std::uint32_t f = kSinkPinnedPages; f < kResidentPoolFrames; ++f) {
            const std::int32_t gp = frame_to_page_[f];
            if (gp < static_cast<std::int32_t>(kSinkPinnedPages) ||
                gp >= static_cast<std::int32_t>(unpinned_end)) {
                continue;
            }
            if (quest_epoch_ > 0u && frame_quest_epoch_[f] == quest_epoch_) {
                scored.emplace_back(frame_quest_score_[f], static_cast<std::uint16_t>(gp));
            }
        }
        std::sort(scored.begin(), scored.end(),
                  [](const auto & a, const auto & b) { return a.first > b.first; });
        const std::size_t take = std::min<std::size_t>(scored.size(), max_export);
        out_pages.reserve(take);
        for (std::size_t i = 0u; i < take; ++i) {
            out_pages.push_back(scored[i].second);
        }
    }

    // Mirror Head's selected historical pages into Tail's `kv_base` and protect them in `quest_epoch_`
    // BEFORE Tail runs its final query chunk (leaving remaining slots free for Tail 2-hop additions!).
    std::uint32_t force_swap_in_pages(
        void * backend_ctx,
        std::int32_t query_pos_limit,
        const std::uint16_t * pages,
        std::uint32_t n_pages)
    {
        if (!enabled_ || !backend_ctx || !pages || n_pages == 0u) return 0u;
        std::lock_guard<std::mutex> lk(mtx_);
        if (paging_active_.load(std::memory_order_relaxed) ||
            query_pos_limit >= static_cast<std::int32_t>(kResidentPoolFrames * kPageTokens)) {
            if (!sync_and_make_frontier_room_unlocked(backend_ctx, query_pos_limit, kPageTokens)) {
                return 0u;
            }
        }
        std::array<std::int32_t, kPhysicalFrames> pos0{};
        std::array<std::uint8_t, kPhysicalFrames> cnt{};
        if (ops_.scan_frames(backend_ctx, pos0.data(), cnt.data()) < 0) return 0u;
        if (!archive_completed_from_scan_unlocked(backend_ctx, pos0, cnt)) return 0u;
        rebuild_resident_mapping_from_scan_unlocked(pos0, cnt);

        const std::uint32_t limit_page = std::min<std::uint32_t>(
            (query_pos_limit > 0) ? (static_cast<std::uint32_t>(query_pos_limit) / kPageTokens) : 0u,
            kMaxLogicalPages);
        if (limit_page <= kSinkPinnedPages + kRecentPinnedPages) return 0u;
        const std::uint32_t unpinned_end = limit_page - kRecentPinnedPages;

        ++quest_epoch_;
        for (std::uint32_t g = unpinned_end; g < limit_page; ++g) {
            if (page_archived_[g] && page_to_frame_[g] >= 0) {
                const auto f = static_cast<std::uint32_t>(page_to_frame_[g]);
                if (f < kResidentPoolFrames) {
                    frame_quest_epoch_[f] = quest_epoch_;
                    frame_quest_score_[f] = 1e6f;
                }
            }
        }

        std::vector<std::uint32_t> missing;
        missing.reserve(n_pages);
        const std::uint32_t cap = std::min<std::uint32_t>(n_pages, kQuestRetrievedPages);
        for (std::uint32_t i = 0u; i < cap; ++i) {
            const std::uint32_t g = pages[i];
            if (g < kSinkPinnedPages || g >= unpinned_end || !page_archived_[g]) continue;
            const std::int16_t rf = page_to_frame_[g];
            if (rf >= 0) {
                if (static_cast<std::uint32_t>(rf) < kResidentPoolFrames) {
                    frame_quest_epoch_[static_cast<std::uint32_t>(rf)] = quest_epoch_;
                    frame_quest_score_[static_cast<std::uint32_t>(rf)] = 1e5f - static_cast<float>(i);
                    frame_last_touch_[static_cast<std::uint32_t>(rf)]  = ++touch_tick_;
                }
            } else {
                missing.push_back(g);
            }
        }

        std::uint32_t swapped = 0u;
        for (std::uint32_t i = 0u; i < missing.size(); ++i) {
            const std::uint32_t g_want = missing[i];
            const std::int32_t vic = pick_quest_victim_frame_unlocked(limit_page, 1e9f);
            if (vic < 0) break;
            if (swap_archived_page_into_frame_unlocked(backend_ctx, g_want, static_cast<std::uint32_t>(vic))) {
                frame_quest_epoch_[static_cast<std::uint32_t>(vic)] = quest_epoch_;
                frame_quest_score_[static_cast<std::uint32_t>(vic)] = 1e5f - static_cast<float>(i);
                ++swapped;
            }
        }
        return swapped;
    }

    // Direct inspection helpers for unit testing
    bool is_page_archived(std::uint32_t page_id) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return page_id < kMaxLogicalPages && page_archived_[page_id];
    }

    bool is_page_on_ssd(std::uint32_t page_id) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return page_id < kMaxLogicalPages && page_on_ssd_[page_id];
    }

    std::int32_t get_page_resident_frame(std::uint32_t page_id) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return (page_id < kMaxLogicalPages) ? static_cast<std::int32_t>(page_to_frame_[page_id]) : -1;
    }

private:
    mutable std::mutex mtx_;
    bool               enabled_            = false;
    std::atomic<bool>  paging_active_{false};
    std::uint32_t      logical_n_ctx_      = 0u;
    std::uint32_t      physical_gpu_cells_ = 0u;
    std::uint32_t      n_layers_           = 0u;
    std::uint32_t      k_row_bytes_        = 0u;
    std::uint32_t      v_row_bytes_        = 0u;
    std::uint32_t      hot_ram_cap_pages_  = kDefaultHotRamPages;
    std::size_t        k_layer_page_bytes_ = 0u;
    std::size_t        v_layer_page_bytes_ = 0u;
    std::size_t        layer_page_bytes_   = 0u;
    std::size_t        page_bytes_         = 0u;
    std::string        ssd_dir_;
    std::string        ssd_path_;
    int                ssd_fd_             = -1;
    Glimmer1mKvBackendOps ops_{};

    // Per-page & per-frame state tables (fixed lightweight footprint: ~130 KiB total for 1M tokens!)
    std::array<bool, kMaxLogicalPages>          page_archived_{};
    std::array<bool, kMaxLogicalPages>          page_on_ssd_{};
    std::array<std::int16_t, kMaxLogicalPages>  page_to_ram_slot_{};
    std::array<std::int16_t, kMaxLogicalPages>  page_to_frame_{};
    std::array<std::int32_t, kPhysicalFrames>   frame_to_page_{};
    std::array<std::uint64_t, kPhysicalFrames>  frame_last_touch_{};
    std::array<std::uint32_t, kPhysicalFrames>  frame_quest_epoch_{};
    std::array<float, kPhysicalFrames>          frame_quest_score_{};

    // Tier 1: Lazy Hot RAM Ring (`hot_ram_cap_pages_ * page_bytes_`)
    std::vector<std::uint8_t>                   hot_ram_storage_;
    std::vector<std::int32_t>                   ram_slot_to_page_;
    std::uint32_t                               ram_ring_hand_ = 0u;
    std::vector<std::uint8_t>                   scratch_page_;

    // Quest FP16 `(min_K, max_K)` slabs (`16` lazy slabs x `1,024` pages x `n_layers_` x `1,024 B`)
    std::array<std::unique_ptr<std::uint16_t[]>, kMaxIndexSlabs> index_slabs_{};

    // Telemetry & epoch counters
    std::uint64_t touch_tick_            = 0u;
    std::uint32_t quest_epoch_           = 0u;
    std::uint32_t active_archived_pages_ = 0u;
    std::uint32_t active_ssd_pages_      = 0u;
    std::int32_t  max_logical_pos_seen_  = -1;
    std::uint64_t pages_archived_total_  = 0u;
    std::uint64_t pages_evicted_total_   = 0u;
    std::uint64_t pages_swapped_in_      = 0u;
    std::uint64_t ram_tier_hits_         = 0u;
    std::uint64_t ssd_tier_writes_       = 0u;
    std::uint64_t ssd_tier_reads_        = 0u;
    std::uint64_t quest_queries_         = 0u;
    std::uint64_t quest_total_us_        = 0u;

    static std::uint64_t clock_us() noexcept {
#if !defined(_WIN32)
        struct timespec ts{};
        if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
            return static_cast<std::uint64_t>(ts.tv_sec) * 1000000ull +
                   static_cast<std::uint64_t>(ts.tv_nsec / 1000);
        }
#endif
        return 0u;
    }

    void close_ssd_unlocked() noexcept {
#if !defined(_WIN32)
        if (ssd_fd_ >= 0) {
            ::close(ssd_fd_);
            ssd_fd_ = -1;
        }
        if (!ssd_path_.empty()) {
            (void)::unlink(ssd_path_.c_str());
        }
#endif
    }

    void reset_tables_unlocked() noexcept {
        paging_active_.store(false, std::memory_order_relaxed);
        page_archived_.fill(false);
        page_on_ssd_.fill(false);
        page_to_ram_slot_.fill(-1);
        page_to_frame_.fill(-1);
        frame_to_page_.fill(-1);
        frame_last_touch_.fill(0u);
        frame_quest_epoch_.fill(0u);
        frame_quest_score_.fill(0.0f);
        if (!ram_slot_to_page_.empty()) {
            std::fill(ram_slot_to_page_.begin(), ram_slot_to_page_.end(), -1);
        }
        ram_ring_hand_         = 0u;
        active_archived_pages_ = 0u;
        active_ssd_pages_      = 0u;
    }

    void invalidate_archived_page_unlocked(std::uint32_t g) noexcept {
        if (g >= kMaxLogicalPages || !page_archived_[g]) return;
        page_archived_[g] = false;
        if (active_archived_pages_ > 0u) --active_archived_pages_;
        if (page_on_ssd_[g]) {
            page_on_ssd_[g] = false;
            if (active_ssd_pages_ > 0u) --active_ssd_pages_;
        }
        const std::int16_t rs = page_to_ram_slot_[g];
        if (rs >= 0 && static_cast<std::size_t>(rs) < ram_slot_to_page_.size()) {
            ram_slot_to_page_[static_cast<std::size_t>(rs)] = -1;
        }
        page_to_ram_slot_[g] = -1;
    }

    bool ensure_hot_ram_allocated_unlocked() {
        if (page_bytes_ == 0u) return false;
        const std::size_t want_bytes = std::size_t(hot_ram_cap_pages_) * page_bytes_;
        if (hot_ram_storage_.size() != want_bytes) {
            hot_ram_storage_.assign(want_bytes, 0u);
            ram_slot_to_page_.assign(hot_ram_cap_pages_, -1);
            ram_ring_hand_ = 0u;
        }
        if (scratch_page_.size() != page_bytes_) {
            scratch_page_.assign(page_bytes_, 0u);
        }
        return true;
    }

    bool ensure_ssd_open_unlocked() {
#if !defined(_WIN32)
        if (ssd_fd_ >= 0) return true;
        if (ssd_path_.empty()) return false;
        if (!ssd_dir_.empty()) {
            (void)::mkdir(ssd_dir_.c_str(), 0777);
        }
        (void)::unlink(ssd_path_.c_str());
        ssd_fd_ = ::open(ssd_path_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
        return ssd_fd_ >= 0;
#else
        return false;
#endif
    }

    bool pwrite_page_to_ssd_unlocked(std::uint32_t page_id, const std::uint8_t * src) {
#if !defined(_WIN32)
        if (!ensure_ssd_open_unlocked() || !src || page_id >= kMaxLogicalPages) return false;
        const off_t base_off = static_cast<off_t>(std::uint64_t(page_id) * page_bytes_);
        std::size_t done = 0u;
        while (done < page_bytes_) {
            const ssize_t w = ::pwrite(ssd_fd_, src + done, page_bytes_ - done, base_off + static_cast<off_t>(done));
            if (w <= 0) return false;
            done += static_cast<std::size_t>(w);
        }
        if (!page_on_ssd_[page_id]) {
            page_on_ssd_[page_id] = true;
            ++active_ssd_pages_;
        }
        ++ssd_tier_writes_;
        return true;
#else
        (void)page_id;
        (void)src;
        return false;
#endif
    }

    bool pread_page_from_ssd_unlocked(std::uint32_t page_id, std::uint8_t * dst) {
#if !defined(_WIN32)
        if (ssd_fd_ < 0 || !dst || page_id >= kMaxLogicalPages || !page_on_ssd_[page_id]) return false;
        const off_t base_off = static_cast<off_t>(std::uint64_t(page_id) * page_bytes_);
        std::size_t done = 0u;
        while (done < page_bytes_) {
            const ssize_t r = ::pread(ssd_fd_, dst + done, page_bytes_ - done, base_off + static_cast<off_t>(done));
            if (r <= 0) return false;
            done += static_cast<std::size_t>(r);
        }
        ++ssd_tier_reads_;
        return true;
#else
        (void)page_id;
        (void)dst;
        return false;
#endif
    }

    std::uint8_t * insert_into_hot_ram_ring_unlocked(std::uint32_t page_id) {
        if (!ensure_hot_ram_allocated_unlocked()) return nullptr;
        const std::int16_t existing = page_to_ram_slot_[page_id];
        if (existing >= 0) {
            return hot_ram_storage_.data() + std::size_t(existing) * page_bytes_;
        }
        const std::uint32_t slot = ram_ring_hand_;
        ram_ring_hand_ = (ram_ring_hand_ + 1u) % hot_ram_cap_pages_;
        std::uint8_t * slot_ptr = hot_ram_storage_.data() + std::size_t(slot) * page_bytes_;

        const std::int32_t old_page = ram_slot_to_page_[slot];
        if (old_page >= 0 && static_cast<std::uint32_t>(old_page) < kMaxLogicalPages) {
            const auto ug = static_cast<std::uint32_t>(old_page);
            if (page_archived_[ug] && !page_on_ssd_[ug]) {
                if (!pwrite_page_to_ssd_unlocked(ug, slot_ptr)) {
                    return nullptr;
                }
            }
            page_to_ram_slot_[ug] = -1;
        }

        ram_slot_to_page_[slot]    = static_cast<std::int32_t>(page_id);
        page_to_ram_slot_[page_id] = static_cast<std::int16_t>(slot);
        return slot_ptr;
    }

    const std::uint8_t * fetch_archived_page_bytes_unlocked(std::uint32_t page_id) {
        if (page_id >= kMaxLogicalPages || !page_archived_[page_id]) return nullptr;
        const std::int16_t rs = page_to_ram_slot_[page_id];
        if (rs >= 0) {
            ++ram_tier_hits_;
            return hot_ram_storage_.data() + std::size_t(rs) * page_bytes_;
        }
        if (!page_on_ssd_[page_id]) return nullptr;
        std::uint8_t * prom_ptr = insert_into_hot_ram_ring_unlocked(page_id);
        if (!prom_ptr) return nullptr;
        if (!pread_page_from_ssd_unlocked(page_id, prom_ptr)) {
            ram_slot_to_page_[static_cast<std::size_t>(page_to_ram_slot_[page_id])] = -1;
            page_to_ram_slot_[page_id] = -1;
            return nullptr;
        }
        return prom_ptr;
    }

    std::uint16_t * ensure_index_box_ptr_unlocked(std::uint32_t page_id, std::uint32_t layer_idx) {
        if (page_id >= kMaxLogicalPages || layer_idx >= n_layers_) return nullptr;
        const std::uint32_t slab_idx = page_id / kIndexSlabPages;
        const std::uint32_t in_slab  = page_id % kIndexSlabPages;
        constexpr std::size_t kU16PerLayerPage = 2u * kKvDim; // 512 uint16_t = 1,024 B
        if (!index_slabs_[slab_idx]) {
            const std::size_t total_u16 = std::size_t(kIndexSlabPages) * std::size_t(n_layers_) * kU16PerLayerPage;
            index_slabs_[slab_idx] = std::make_unique<std::uint16_t[]>(total_u16);
        }
        return index_slabs_[slab_idx].get() +
               (std::size_t(in_slab) * std::size_t(n_layers_) + std::size_t(layer_idx)) * kU16PerLayerPage;
    }

    const std::uint16_t * get_index_box_ptr_unlocked(std::uint32_t page_id, std::uint32_t layer_idx) const noexcept {
        if (page_id >= kMaxLogicalPages || layer_idx >= n_layers_) return nullptr;
        const std::uint32_t slab_idx = page_id / kIndexSlabPages;
        if (!index_slabs_[slab_idx]) return nullptr;
        const std::uint32_t in_slab = page_id % kIndexSlabPages;
        constexpr std::size_t kU16PerLayerPage = 2u * kKvDim;
        return index_slabs_[slab_idx].get() +
               (std::size_t(in_slab) * std::size_t(n_layers_) + std::size_t(layer_idx)) * kU16PerLayerPage;
    }

    void index_page_k_q8_0_unlocked(std::uint32_t page_id, const std::uint8_t * page_data) {
        constexpr std::uint32_t kBlocksPerRow = kKvDim / 32u; // 8 blocks of 32 dims = 256 dims
        for (std::uint32_t l = 0u; l < n_layers_; ++l) {
            std::uint16_t * box_dst = ensure_index_box_ptr_unlocked(page_id, l);
            if (!box_dst) continue;
            const std::uint8_t * k_base = page_data + std::size_t(l) * layer_page_bytes_;

            alignas(32) float min_v[kKvDim];
            alignas(32) float max_v[kKvDim];
            for (std::uint32_t d = 0u; d < kKvDim; ++d) {
                min_v[d] =  std::numeric_limits<float>::infinity();
                max_v[d] = -std::numeric_limits<float>::infinity();
            }

            for (std::uint32_t t = 0u; t < kPageTokens; ++t) {
                const auto * row_blks = reinterpret_cast<const detail_kv1m::BlockQ8_0 *>(
                    k_base + std::size_t(t) * k_row_bytes_);
                for (std::uint32_t b = 0u; b < kBlocksPerRow; ++b) {
                    const detail_kv1m::BlockQ8_0 & blk = row_blks[b];
#if defined(__AVX2__) && defined(__F16C__)
                    const float d_scale = _cvtsh_ss(blk.d);
                    const __m256 vd     = _mm256_set1_ps(d_scale);
                    for (std::uint32_t sub = 0u; sub < 4u; ++sub) {
                        const std::uint32_t off = b * 32u + sub * 8u;
                        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(blk.qs + sub * 8u));
                        const __m256i q32 = _mm256_cvtepi8_epi32(q8);
                        const __m256  vf  = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vd);
                        __m256 cur_min    = _mm256_load_ps(min_v + off);
                        __m256 cur_max    = _mm256_load_ps(max_v + off);
                        _mm256_store_ps(min_v + off, _mm256_min_ps(cur_min, vf));
                        _mm256_store_ps(max_v + off, _mm256_max_ps(cur_max, vf));
                    }
#else
                    const float d_scale = detail_kv1m::fp16_to_fp32_scalar(blk.d);
                    float * mn = min_v + b * 32u;
                    float * mx = max_v + b * 32u;
                    for (std::uint32_t j = 0u; j < 32u; ++j) {
                        const float vf = static_cast<float>(blk.qs[j]) * d_scale;
                        if (vf < mn[j]) mn[j] = vf;
                        if (vf > mx[j]) mx[j] = vf;
                    }
#endif
                }
            }

            std::uint16_t * dst_min = box_dst;
            std::uint16_t * dst_max = box_dst + kKvDim;
#if defined(__AVX2__) && defined(__F16C__)
            for (std::uint32_t d = 0u; d < kKvDim; d += 8u) {
                const __m256 vmin = _mm256_load_ps(min_v + d);
                const __m256 vmax = _mm256_load_ps(max_v + d);
                const __m128i hmin = _mm256_cvtps_ph(vmin, _MM_FROUND_TO_NEG_INF);
                const __m128i hmax = _mm256_cvtps_ph(vmax, _MM_FROUND_TO_POS_INF);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_min + d), hmin);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_max + d), hmax);
            }
#else
            for (std::uint32_t d = 0u; d < kKvDim; ++d) {
                dst_min[d] = detail_kv1m::fp32_to_fp16_scalar(min_v[d], -1);
                dst_max[d] = detail_kv1m::fp32_to_fp16_scalar(max_v[d], +1);
            }
#endif
        }
    }

    static void eval_page_subqueries_128(
        const float q_pos[kMaxSubQueries][kHeadDim],
        const float q_neg[kMaxSubQueries][kHeadDim],
        const bool * subq_active,
        std::uint32_t n_spans,
        const std::uint16_t * k_min_h,
        const std::uint16_t * k_max_h,
        float * dst_col,
        std::size_t col_stride,
        double * sum1,
        double * sum2) noexcept
    {
#if defined(__AVX2__) && defined(__F16C__)
        __m256 kmin_kv[2][kHeadDim / 8u];
        __m256 kmax_kv[2][kHeadDim / 8u];
        for (std::uint32_t hkv = 0u; hkv < 2u; ++hkv) {
            const std::uint16_t * mn_ptr = k_min_h + hkv * kHeadDim;
            const std::uint16_t * mx_ptr = k_max_h + hkv * kHeadDim;
            for (std::uint32_t u = 0u; u < kHeadDim / 8u; ++u) {
                kmin_kv[hkv][u] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(mn_ptr + u * 8u)));
                kmax_kv[hkv][u] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(mx_ptr + u * 8u)));
            }
        }
        const std::uint32_t n_subq = n_spans * kTotalHeadSubGroups;
        for (std::uint32_t m = 0u; m < n_subq; ++m) {
            if (!subq_active[m]) continue;
            const std::uint32_t sg  = m % kTotalHeadSubGroups;
            const std::uint32_t hkv = sg / kSubGroupsPerKvHead; // 0 for sg 0..1, 1 for sg 2..3
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            const float * qp = q_pos[m];
            const float * qn = q_neg[m];
            for (std::uint32_t u = 0u; u < kHeadDim / 8u; u += 2u) {
                const __m256 qp0 = _mm256_load_ps(qp + u * 8u);
                const __m256 qn0 = _mm256_load_ps(qn + u * 8u);
                const __m256 qp1 = _mm256_load_ps(qp + (u + 1u) * 8u);
                const __m256 qn1 = _mm256_load_ps(qn + (u + 1u) * 8u);
#if defined(__FMA__)
                acc0 = _mm256_fmadd_ps(qp0, kmax_kv[hkv][u], _mm256_fmadd_ps(qn0, kmin_kv[hkv][u], acc0));
                acc1 = _mm256_fmadd_ps(qp1, kmax_kv[hkv][u + 1u], _mm256_fmadd_ps(qn1, kmin_kv[hkv][u + 1u], acc1));
#else
                acc0 = _mm256_add_ps(acc0, _mm256_add_ps(_mm256_mul_ps(qp0, kmax_kv[hkv][u]), _mm256_mul_ps(qn0, kmin_kv[hkv][u])));
                acc1 = _mm256_add_ps(acc1, _mm256_add_ps(_mm256_mul_ps(qp1, kmax_kv[hkv][u + 1u]), _mm256_mul_ps(qn1, kmin_kv[hkv][u + 1u])));
#endif
            }
            const __m256 acc = _mm256_add_ps(acc0, acc1);
            const __m128 hi  = _mm256_extractf128_ps(acc, 1);
            const __m128 lo  = _mm256_castps256_ps128(acc);
            __m128 s128      = _mm_add_ps(lo, hi);
            s128             = _mm_hadd_ps(s128, s128);
            s128             = _mm_hadd_ps(s128, s128);
            const float sc   = _mm_cvtss_f32(s128);
            dst_col[std::size_t(m) * col_stride] = sc;
            sum1[m] += static_cast<double>(sc);
            sum2[m] += static_cast<double>(sc) * static_cast<double>(sc);
        }
#else
        float kmin_f[kKvDim];
        float kmax_f[kKvDim];
        for (std::uint32_t d = 0u; d < kKvDim; ++d) {
            kmin_f[d] = detail_kv1m::fp16_to_fp32_scalar(k_min_h[d]);
            kmax_f[d] = detail_kv1m::fp16_to_fp32_scalar(k_max_h[d]);
        }
        const std::uint32_t n_subq = n_spans * kTotalHeadSubGroups;
        for (std::uint32_t m = 0u; m < n_subq; ++m) {
            if (!subq_active[m]) continue;
            const std::uint32_t sg  = m % kTotalHeadSubGroups;
            const std::uint32_t hkv = sg / kSubGroupsPerKvHead;
            const float * mn = kmin_f + hkv * kHeadDim;
            const float * mx = kmax_f + hkv * kHeadDim;
            const float * qp = q_pos[m];
            const float * qn = q_neg[m];
            float sc = 0.0f;
            for (std::uint32_t d = 0u; d < kHeadDim; ++d) {
                sc += qp[d] * mx[d] + qn[d] * mn[d];
            }
            dst_col[std::size_t(m) * col_stride] = sc;
            sum1[m] += static_cast<double>(sc);
            sum2[m] += static_cast<double>(sc) * static_cast<double>(sc);
        }
#endif
    }

    bool archive_frame_unlocked(void * backend_ctx, std::uint32_t frame_idx, std::uint32_t page_id) {
        if (page_id >= kMaxLogicalPages) return false;
        if (page_archived_[page_id]) return true;
        std::uint8_t * dst_ram = insert_into_hot_ram_ring_unlocked(page_id);
        if (!dst_ram) return false;
        if (!ops_.read_frame(backend_ctx, frame_idx, dst_ram, page_bytes_)) {
            ram_slot_to_page_[static_cast<std::size_t>(page_to_ram_slot_[page_id])] = -1;
            page_to_ram_slot_[page_id] = -1;
            return false;
        }
        index_page_k_q8_0_unlocked(page_id, dst_ram);
        page_archived_[page_id] = true;
        ++active_archived_pages_;
        ++pages_archived_total_;
        return true;
    }

    bool archive_completed_from_scan_unlocked(
        void * backend_ctx,
        const std::array<std::int32_t, kPhysicalFrames> & pos0,
        const std::array<std::uint8_t, kPhysicalFrames> & cnt)
    {
        for (std::uint32_t f = 0u; f < kPhysicalFrames; ++f) {
            if (cnt[f] == kPageTokens && pos0[f] >= 0 && (static_cast<std::uint32_t>(pos0[f]) % kPageTokens) == 0u) {
                const std::uint32_t g = static_cast<std::uint32_t>(pos0[f]) / kPageTokens;
                if (g < kMaxLogicalPages && !page_archived_[g]) {
                    if (!archive_frame_unlocked(backend_ctx, f, g)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    void rebuild_resident_mapping_from_scan_unlocked(
        const std::array<std::int32_t, kPhysicalFrames> & pos0,
        const std::array<std::uint8_t, kPhysicalFrames> & cnt) noexcept
    {
        page_to_frame_.fill(-1);
        frame_to_page_.fill(-1);
        for (std::uint32_t f = 0u; f < kPhysicalFrames; ++f) {
            if (cnt[f] == kPageTokens && pos0[f] >= 0 && (static_cast<std::uint32_t>(pos0[f]) % kPageTokens) == 0u) {
                const std::uint32_t g = static_cast<std::uint32_t>(pos0[f]) / kPageTokens;
                if (g < kMaxLogicalPages) {
                    frame_to_page_[f] = static_cast<std::int32_t>(g);
                    page_to_frame_[g] = static_cast<std::int16_t>(f);
                    if (frame_last_touch_[f] == 0u) {
                        frame_last_touch_[f] = ++touch_tick_;
                    }
                }
            }
        }
    }

    std::int32_t pick_promotion_victim_frame_unlocked(std::uint32_t cur_max_page) const noexcept {
        const std::uint32_t recent_floor =
            (cur_max_page > kRecentPinnedPages) ? (cur_max_page - kRecentPinnedPages) : 0u;
        std::int32_t best_f      = -1;
        int          best_tier   = 99;
        float        best_qscore = std::numeric_limits<float>::infinity();
        std::uint64_t best_touch = std::numeric_limits<std::uint64_t>::max();

        for (std::uint32_t f = kSinkPinnedPages; f < kResidentPoolFrames; ++f) {
            const std::int32_t gp = frame_to_page_[f];
            if (gp < 0) {
                return static_cast<std::int32_t>(f);
            }
            const auto ug = static_cast<std::uint32_t>(gp);
            if (ug < kSinkPinnedPages || ug >= recent_floor) {
                continue; // Never evict Sink [0..3] or Recent [recent_floor .. cur_max_page]
            }
            const int tier = (quest_epoch_ > 0u && frame_quest_epoch_[f] == quest_epoch_) ? 1 : 0;
            const float qs = (tier == 1) ? frame_quest_score_[f] : 0.0f;
            const std::uint64_t tc = frame_last_touch_[f];
            if (tier < best_tier ||
                (tier == best_tier && qs < best_qscore) ||
                (tier == best_tier && qs == best_qscore && tc < best_touch)) {
                best_f      = static_cast<std::int32_t>(f);
                best_tier   = tier;
                best_qscore = qs;
                best_touch  = tc;
            }
        }
        if (best_f >= 0) return best_f;
        // Fallback: oldest frame in `[kSinkPinnedPages .. kResidentPoolFrames - 1]`
        for (std::uint32_t f = kSinkPinnedPages; f < kResidentPoolFrames; ++f) {
            if (best_f < 0 || frame_last_touch_[f] < frame_last_touch_[static_cast<std::uint32_t>(best_f)]) {
                best_f = static_cast<std::int32_t>(f);
            }
        }
        return best_f;
    }

    std::int32_t pick_quest_victim_frame_unlocked(std::uint32_t limit_page, float score_ceiling) const noexcept {
        const std::uint32_t recent_floor =
            (limit_page > kRecentPinnedPages) ? (limit_page - kRecentPinnedPages) : 0u;
        std::int32_t best_f     = -1;
        int          best_tier  = 99;
        float        best_score = std::numeric_limits<float>::infinity();
        std::uint64_t best_touch = std::numeric_limits<std::uint64_t>::max();

        for (std::uint32_t f = kSinkPinnedPages; f < kResidentPoolFrames; ++f) {
            const std::int32_t gp = frame_to_page_[f];
            if (gp < 0) return static_cast<std::int32_t>(f);
            const auto ug = static_cast<std::uint32_t>(gp);
            if (ug < kSinkPinnedPages || ug >= recent_floor) continue;
            if (frame_quest_epoch_[f] == quest_epoch_) continue; // Protected by current Top-K set

            const float sc = frame_quest_score_[f];
            if (sc >= score_ceiling) continue;
            const int tier = 0;
            const std::uint64_t tc = frame_last_touch_[f];
            if (tier < best_tier ||
                (tier == best_tier && sc < best_score) ||
                (tier == best_tier && sc == best_score && tc < best_touch)) {
                best_f     = static_cast<std::int32_t>(f);
                best_tier  = tier;
                best_score = sc;
                best_touch = tc;
            }
        }
        return best_f;
    }

    bool swap_archived_page_into_frame_unlocked(void * backend_ctx, std::uint32_t page_id, std::uint32_t dst_frame) {
        const std::uint8_t * src_bytes = fetch_archived_page_bytes_unlocked(page_id);
        if (!src_bytes) return false;
        const std::int32_t old_g = frame_to_page_[dst_frame];
        if (old_g >= 0 && static_cast<std::uint32_t>(old_g) < kMaxLogicalPages) {
            page_to_frame_[static_cast<std::uint32_t>(old_g)] = -1;
            ++pages_evicted_total_;
        }
        if (!ops_.write_frame(
                backend_ctx,
                dst_frame,
                static_cast<std::int32_t>(page_id * kPageTokens),
                kPageTokens,
                src_bytes,
                page_bytes_)) {
            return false;
        }
        frame_to_page_[dst_frame] = static_cast<std::int32_t>(page_id);
        page_to_frame_[page_id]   = static_cast<std::int16_t>(dst_frame);
        frame_last_touch_[dst_frame] = ++touch_tick_;
        ++pages_swapped_in_;
        return true;
    }

    bool sync_and_make_frontier_room_unlocked(
        void * backend_ctx,
        std::int32_t batch_pos0,
        std::uint32_t batch_count)
    {
        std::array<std::int32_t, kPhysicalFrames> pos0{};
        std::array<std::uint8_t, kPhysicalFrames> cnt{};
        if (ops_.scan_frames(backend_ctx, pos0.data(), cnt.data()) < 0) {
            return false;
        }
        if (!archive_completed_from_scan_unlocked(backend_ctx, pos0, cnt)) {
            return false;
        }
        rebuild_resident_mapping_from_scan_unlocked(pos0, cnt);

        // Count empty cells in Resident Pool `[0..239]` vs Frontier `[240..255]`.
        std::uint32_t resident_full_frames = 0u;
        for (std::uint32_t f = 0u; f < kResidentPoolFrames; ++f) {
            if (cnt[f] == kPageTokens) ++resident_full_frames;
        }
        if (resident_full_frames < kResidentPoolFrames && !paging_active_.load(std::memory_order_relaxed)) {
            // Still filling `[0..239]` + Frontier naturally; no eviction required yet!
            return true;
        }

        paging_active_.store(true, std::memory_order_relaxed);

        // Inspect Frontier `[240..255]`: collect completed 64-token frames and any partial (<64-token) tail frame.
        std::vector<std::pair<std::uint32_t, std::uint32_t>> completed_frontier; // (frame_idx, page_id)
        std::int32_t partial_frame = -1;
        std::uint32_t partial_cnt  = 0u;
        std::int32_t partial_pos0  = -1;
        std::uint32_t empty_frontier_frames = 0u;

        for (std::uint32_t f = kFrontierBaseFrame; f < kPhysicalFrames; ++f) {
            if (cnt[f] == 0u) {
                ++empty_frontier_frames;
            } else if (cnt[f] == kPageTokens && pos0[f] >= 0 && (static_cast<std::uint32_t>(pos0[f]) % kPageTokens) == 0u) {
                const std::uint32_t g = static_cast<std::uint32_t>(pos0[f]) / kPageTokens;
                completed_frontier.emplace_back(f, g);
            } else if (cnt[f] > 0u && cnt[f] < kPageTokens && pos0[f] >= 0) {
                partial_frame = static_cast<std::int32_t>(f);
                partial_cnt   = cnt[f];
                partial_pos0  = pos0[f];
            }
        }

        const std::uint32_t needed_cells  = partial_cnt + batch_count + 16u; // +16 cells safety for CTree-6 + Prefetch
        const std::uint32_t needed_frames = (needed_cells + kPageTokens - 1u) / kPageTokens;
        const std::uint32_t avail_cells   =
            (empty_frontier_frames * kPageTokens) + ((partial_frame >= 0) ? (kPageTokens - partial_cnt) : 0u);
        const bool on_page_boundary       = ((static_cast<std::uint32_t>(batch_pos0) % kPageTokens) == 0u);

        if (completed_frontier.empty() ||
            (!on_page_boundary && avail_cells >= batch_count + 32u && empty_frontier_frames + 1u >= needed_frames)) {
            return true;
        }

        // Promote completed Frontier pages into victim frames in Resident Pool `[4..239]`.
        std::sort(completed_frontier.begin(), completed_frontier.end(),
                  [](const auto & a, const auto & b) { return a.second < b.second; });

        const std::uint32_t cur_max_page =
            std::max<std::uint32_t>(static_cast<std::uint32_t>(batch_pos0) / kPageTokens, completed_frontier.back().second + 1u);

        for (const auto & [f_front, g_done] : completed_frontier) {
            const std::int32_t vic = pick_promotion_victim_frame_unlocked(cur_max_page);
            if (vic < 0) return false;
            const auto uvic = static_cast<std::uint32_t>(vic);

            // `g_done` was just archived into Hot RAM Ring in `archive_completed_from_scan_unlocked`.
            const std::int16_t rs = page_to_ram_slot_[g_done];
            const std::uint8_t * page_ptr = (rs >= 0)
                ? (hot_ram_storage_.data() + std::size_t(rs) * page_bytes_)
                : fetch_archived_page_bytes_unlocked(g_done);
            if (!page_ptr) return false;

            const std::int32_t old_g = frame_to_page_[uvic];
            if (old_g >= 0 && static_cast<std::uint32_t>(old_g) < kMaxLogicalPages) {
                page_to_frame_[static_cast<std::uint32_t>(old_g)] = -1;
                ++pages_evicted_total_;
            }

            if (!ops_.write_frame(
                    backend_ctx,
                    uvic,
                    static_cast<std::int32_t>(g_done * kPageTokens),
                    kPageTokens,
                    page_ptr,
                    page_bytes_)) {
                return false;
            }
            if (!ops_.evict_frame(backend_ctx, f_front, false)) {
                return false;
            }

            frame_to_page_[f_front]   = -1;
            frame_to_page_[uvic]      = static_cast<std::int32_t>(g_done);
            page_to_frame_[g_done]    = static_cast<std::int16_t>(uvic);
            frame_last_touch_[uvic]   = ++touch_tick_;
            frame_quest_epoch_[uvic]  = 0u;
            frame_quest_score_[uvic]  = 0.0f;
        }

        // Compact any remaining partial Frontier tail (`1..63` tokens) to `kFrontierBaseFrame` (240)
        // and reset `v_heads[0]` to `240 * 64 + partial_cnt` so Frontier stays 100% contiguous!
        if (partial_frame >= 0 && partial_cnt > 0u) {
            if (ops_.compact_frontier_tail != nullptr) {
                if (!ops_.compact_frontier_tail(
                        backend_ctx,
                        static_cast<std::uint32_t>(partial_frame),
                        partial_cnt,
                        partial_pos0)) {
                    return false;
                }
            }
        } else {
            (void)ops_.evict_frame(backend_ctx, kFrontierBaseFrame, /*set_head_to_frame=*/true);
        }
        return true;
    }
};

inline Glimmer1mTieredKvPager & glimmer15_tiered_kv_1m() {
    static Glimmer1mTieredKvPager s_pager;
    return s_pager;
}

} // namespace glimmer15
